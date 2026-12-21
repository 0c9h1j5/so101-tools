
import csv
import math
import os
import tempfile
import threading
import time
from dataclasses import dataclass, field
from types import SimpleNamespace

import so101_gui as g
from domain.types import strict_finite_float

HARD_MAX_VEL_DEG_S = 15.0
HARD_MAX_ACCEL_DEG_S2 = 40.0
HARD_MAX_STEP_DEG = 0.30
HARD_MAX_LEAD_DEG = 5.0
HARD_MAX_DT = 0.05

STATES = ("INIT", "READY", "TRACKING", "HOLD", "DEADMAN_OFF", "FOCUS_LOST", "ESTOP", "SHUTDOWN")
STOPPED_STATES = ("HOLD", "DEADMAN_OFF", "FOCUS_LOST", "ESTOP")
CAMERA_STALE_S = 0.5
ARRIVAL_DT_FLOOR_S = 0.005
TPD = g.TPD

def _default_windows():
    return {
        "shoulder_pan": (-30.0, 30.0), "shoulder_lift": (-10.0, 10.0), "elbow_flex": (-10.0, 10.0),
        "wrist_flex": (0.0, 0.0), "wrist_roll": (0.0, 0.0), "gripper": (0.0, 0.0),
    }

_CAPS = {
    "v_max_deg_s": HARD_MAX_VEL_DEG_S, "a_max_deg_s2": HARD_MAX_ACCEL_DEG_S2,
    "max_step_deg": HARD_MAX_STEP_DEG, "max_lead_deg": HARD_MAX_LEAD_DEG,
}
_POSITIVE = ("v_max_deg_s", "a_max_deg_s2", "max_step_deg", "test_limit_deg", "max_lead_deg",
             "max_cmd_delta_deg", "watchdog_timeout_s")

@dataclass
class GovernorConfig:
    v_max_deg_s: float = 5.0
    a_max_deg_s2: float = 20.0
    max_step_deg: float = 0.16
    test_limit_deg: float = 3.0
    active_joints: tuple = ("shoulder_pan",)
    workspace_window_deg: dict = field(default_factory=_default_windows)
    max_lead_deg: float = 5.0
    max_cmd_delta_deg: float = 3.0
    require_deadman: bool = True
    deadman_debounce_s: float = 0.15
    watchdog_timeout_s: float = 0.10
    allow_gripper: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        if not self.allow_gripper and "gripper" in self.active_joints:
            raise ValueError("unsupported active joint: gripper")

    def __setattr__(self, name, value):
        if name in _POSITIVE:
            fval = strict_finite_float(value)
            if fval is None or fval <= 0:
                raise ValueError(f"{name} must be a positive finite number")
            value = min(fval, _CAPS[name]) if name in _CAPS else fval
        elif name == "deadman_debounce_s":
            fval = strict_finite_float(value)
            if fval is None or fval < 0:
                raise ValueError("deadman_debounce_s must be >= 0")
            value = fval
        elif name == "active_joints":
            value = tuple(value)
            allow_gripper = self.__dict__["allow_gripper"] if "allow_gripper" in self.__dict__ else True
            for j in value:
                if j not in g.JOINTS or (j == "gripper" and not allow_gripper):
                    detail = j if isinstance(j, str) else type(j).__name__
                    raise ValueError(f"unsupported active joint: {detail}")
        elif name == "allow_gripper":
            value = bool(value)
            if not value and "gripper" in getattr(self, "active_joints", ()):
                raise ValueError("unsupported active joint: gripper")
        elif name == "workspace_window_deg":
            merged = _default_windows()
            for j, (lo, hi) in value.items():
                if not isinstance(j, str):
                    raise ValueError("workspace_window_deg keys must be strings")
                lo_v, hi_v = strict_finite_float(lo), strict_finite_float(hi)
                if lo_v is None or hi_v is None or lo_v > hi_v:
                    raise ValueError(f"bad workspace window for {j}")
                merged[j] = (lo_v, hi_v)
            value = merged
        object.__setattr__(self, name, value)

@dataclass
class GovernorTelemetry:
    state: str = "INIT"
    hold_reason: str = ""
    active_joints: tuple = ()
    target_deg: dict = field(default_factory=dict)
    governed_deg: dict = field(default_factory=dict)
    cmd_deg: dict = field(default_factory=dict)
    velocity_deg_s: float = 0.0
    accel_deg_s2: float = 0.0
    last_tick_delta_deg: float = 0.0
    dist_to_limit_deg: float = float("inf")
    deadman_active: bool = False
    focus_ok: bool = True
    tick_count: int = 0

    def to_dict(self):
        d = dict(self.__dict__)
        d["active_joints"] = list(self.active_joints)
        for k in ("target_deg", "governed_deg", "cmd_deg"):
            d[k] = dict(d[k])
        return d

class SafetyGovernor:
    def __init__(self, arm, config=None, clock=time.monotonic):
        self.arm, self.cfg, self.clock = arm, config or GovernorConfig(), clock
        self.state = "INIT"
        self.hold_reason = ""
        self._hold = None
        self.operator_hold = False
        self._estop = False
        self.stop_pending = False
        self.estop_stop_detail = ""
        self.saturation = None
        self._shutdown = False
        self._initialized = False
        self._deadman = False
        self._deadman_released_at = None
        self._focus = True
        self._camera_ok = None
        self._camera_at = None
        self._last_t = None
        self._tick = 0
        self._cmd, self._vel, self._target, self._lo, self._hi = {}, {}, {}, {}, {}
        self._coordination = {}
        self._tel = GovernorTelemetry(active_joints=self.cfg.active_joints)

    def set_deadman(self, pressed, now=None):
        now = self.clock() if now is None else now
        if pressed:
            self._deadman, self._deadman_released_at = True, None
        elif self._deadman_released_at is None:
            self._deadman_released_at = now

    def clear_deadman(self):
        self._deadman, self._deadman_released_at = False, None

    def set_focus(self, focused):
        self._focus = bool(focused)

    def mark_camera_healthy(self, ok, now=None):
        self._camera_ok = bool(ok)
        self._camera_at = self.clock() if now is None else now

    def hold(self, reason, *, operator=False):
        if operator:
            self.operator_hold = True
            self._hold = str(reason)
        else:
            self._hold = self._hold or str(reason)

    def release_hold(self):
        if not self._estop:
            self._hold = None
            self.operator_hold = False

    @property
    def has_pending_target(self):
        return any(abs(target - self._cmd[j]) > 1e-9 or abs(self._vel[j]) > 1e-9
                   for j, target in self._target.items())

    def has_pending_body(self, present, tolerance):
        return any(j != "gripper" and (
            abs(target - self._cmd[j]) > 1e-9 or abs(self._vel[j]) > 1e-9
            or abs(self.arm.anchor[j] + self._cmd[j] * TPD - present.get(j, math.inf)) > tolerance * TPD
        ) for j, target in self._target.items())

    def anchor_to_command(self):
        self._coordination.clear()
        for j in self._target:
            self._cmd[j] = (self.arm.cmd[j] - self.arm.anchor[j]) / TPD
            self._target[j] = self._cmd[j]
            self._vel[j] = 0.0
        return self.step(0.0)

    def braking_targets(self, dt, motor_braking_deg_s2=None):
        horizon = max(0.0, min(dt, HARD_MAX_DT))
        acceleration = self.cfg.a_max_deg_s2
        if motor_braking_deg_s2 is not None:
            acceleration = min(acceleration, motor_braking_deg_s2)
        return {
            j: self._clamp(j, cmd + v * horizon
                           + v * abs(v) / (2.0 * acceleration * self._coordination.get(j, 1.0)))
            for j, cmd in self._cmd.items() for v in (self._vel[j],)
        }

    def coordinate_targets(self):
        spans = {j: abs(goal - self._cmd[j]) for j, goal in self._target.items()
                 if abs(goal - self._cmd[j]) > 1e-9}
        self._coordination = {j: span / max(spans.values()) for j, span in spans.items()}

    @property
    def estop_latched(self):
        return bool(self._estop)

    def trigger_estop(self):
        self._estop = True
        if hasattr(self.arm, "estop_active"):
            self.arm.estop_active = True
        for j in self._target:
            self._target[j] = self._cmd[j]
            self._vel[j] = 0.0
        return self.retry_estop_hold()

    def retry_estop_hold(self):
        try:
            if not self.arm.stop_hold("ESTOP: 현재 위치 유지 (힘 유지)"):
                return self.record_estop_hold(False, self.arm.message)
            return self.record_estop_hold(self.arm.state == "held", self.arm.message)
        except Exception as exc:
            return self.record_estop_hold(False, str(exc))

    def record_estop_hold(self, ok, detail):
        self.stop_pending = not ok
        self.estop_stop_detail = "" if ok else detail
        self.hold_reason = "estop" if ok else "estop_stop_failed"
        self._publish("ESTOP", self.hold_reason, 0.0, 0.0, 0.0)
        return ok

    def release_estop(self):
        if not self._estop:
            return False
        if getattr(self.arm, "state", None) == "on":
            return False
        if self.stop_pending and self.arm.state != "off":
            return False
        self._estop = False
        if hasattr(self.arm, "estop_active"):
            self.arm.estop_active = False
        self._hold = self._hold if self.operator_hold else None
        self._initialized = False
        self.state = "INIT"
        self.hold_reason = ""
        return True

    def begin_safe_shutdown(self, targets=None):
        if self._estop or self.operator_hold or not self._sync():
            return False
        if targets is not None:
            if not self._apply_request(targets, relative=False, reject_saturation=True):
                return False
        else:
            for j in self.cfg.active_joints:
                self._target[j] = self._clamp(j, 0.0)
        self._shutdown = True
        self._hold = None
        self._external_shutdown_confirmation = targets is not None
        return True

    def request_target_deg(self, joint, deg):
        return self.request_targets_deg({joint: deg})

    def request_targets_deg(self, targets, *, reject_saturation=False):
        return self._request(targets, relative=False, reject_saturation=reject_saturation)

    def request_relative_step_deg(self, deltas, *, reject_saturation=False):
        return self._request(deltas, relative=True, reject_saturation=reject_saturation)

    def _request(self, values, relative, reject_saturation):
        self.saturation = None
        if self._estop or self._shutdown or not self._sync():
            return False
        try:
            return self._apply_request(values, relative, reject_saturation)
        finally:
            self._tel.target_deg = {j: self._target[j] for j in self.cfg.active_joints}

    def _apply_request(self, values, relative, reject_saturation):
        parsed = {j: strict_finite_float(v) for j, v in values.items()}
        if any(v is None for v in parsed.values()):
            self.hold("non_finite")
            return False
        values = parsed
        if any(j not in self.cfg.active_joints for j in values):
            return False
        if relative and any(abs(v) > self.cfg.max_cmd_delta_deg + 1e-12 for v in values.values()):
            return False
        requested = {j: self._target[j] + v if relative else v for j, v in values.items()}
        for j in requested:
            self._bounds(j)
        bounded = {j: self._clamp(j, want) for j, want in requested.items()}
        if reject_saturation:
            for j, want in requested.items():
                if abs(bounded[j] - want) > 0.05:
                    self.saturation = {"stage": "target_saturated", "joint": j,
                                       "requested_deg": want, "clamped_deg": bounded[j]}
                    return False
        self._target.update(bounded)
        self._coordination.clear()
        return True

    def _sync(self):
        if self._initialized:
            return True
        arm = self.arm
        if arm.state not in ("on", "returning") or arm.anchor is None or not arm.cmd:
            return False
        for j in self.cfg.active_joints:
            self._cmd[j] = (arm.cmd[j] - arm.anchor[j]) / TPD
            self._vel[j] = 0.0
            self._target[j] = self._cmd[j]
            self._bounds(j)
        self._initialized = True
        return True

    def _bounds(self, j):
        a = self.arm
        c = self.cfg
        wlo, whi = c.workspace_window_deg[j]
        anchor = a.anchor[j]
        old = self._cmd[j]
        arm_lo, arm_hi = a.limits[j]
        if hasattr(a, "motion_limits"):
            arm_lo, arm_hi = a.motion_limits(j, anchor + old * TPD)
        lo = max(-c.test_limit_deg, wlo, (arm_lo - anchor) / TPD)
        hi = min(c.test_limit_deg, whi, (arm_hi - anchor) / TPD)
        if lo > hi:
            lo = hi = self._cmd[j]
        self._lo[j], self._hi[j] = lo, hi

    def _clamp(self, j, deg):
        return min(self._hi[j], max(self._lo[j], deg))

    def _stop_reason(self, raw_dt, now):
        if self._estop:
            return "ESTOP", "estop"
        if self._hold:
            return "HOLD", self._hold
        if self.arm.state not in ("on", "returning"):
            return "HOLD", "arm_off"
        if not math.isfinite(raw_dt):
            return "HOLD", "non_finite"
        if not self._focus:
            return "FOCUS_LOST", "focus"
        if self.cfg.require_deadman and not self._shutdown:
            if not self._deadman or (self._deadman_released_at is not None
                                     and now - self._deadman_released_at > self.cfg.deadman_debounce_s):
                return "DEADMAN_OFF", "deadman"
        if raw_dt > self.cfg.watchdog_timeout_s:
            return "HOLD", "watchdog"
        if self._camera_ok is not None and not self._shutdown and (
                not self._camera_ok or now - self._camera_at > CAMERA_STALE_S):
            return "HOLD", "camera_stale"
        return None

    def step(self, dt=None):
        now = self.clock()
        raw_dt = dt if dt is not None else (0.0 if self._last_t is None else now - self._last_t)
        self._last_t = now
        self._tick += 1
        if self._estop:
            return self._publish("ESTOP", self.hold_reason or "estop", 0.0, 0.0, 0.0)
        if self._shutdown and getattr(self.arm, "state", None) == "off":
            return self._publish("SHUTDOWN", "", 0.0, 0.0, 0.0)
        if not self._sync():
            return self._publish("INIT", "", 0.0, 0.0, 0.0)
        stop = self._stop_reason(raw_dt, now)
        if stop:
            for j in self.cfg.active_joints:
                self._target[j] = self._cmd[j]
                self._vel[j] = 0.0
            if self.arm.state in ("on", "returning"):
                for j in g.JOINTS:
                    self.arm.goal[j] = self.arm.cmd[j]
            if self._shutdown and self.arm.state == "off":
                return self._publish("SHUTDOWN", "", 0.0, 0.0, 0.0)
            return self._publish(stop[0], stop[1], 0.0, 0.0, 0.0)

        dt = max(0.0, min(raw_dt, HARD_MAX_DT))
        c = self.cfg
        if dt > 0:
            for j in c.active_joints:
                self._bounds(j)
                old = self._cmd[j]
                adt2 = c.a_max_deg_s2 * self._coordination.get(j, 1.0) * dt * dt
                center = old + self._vel[j] * dt
                if center - adt2 > old + c.max_step_deg + 1e-12 or center + adt2 < old - c.max_step_deg - 1e-12:
                    self._hold = "step_limit"
                    for k in c.active_joints:
                        self._target[k] = self._cmd[k]
                        self._vel[k] = 0.0
                    if self.arm.state in ("on", "returning"):
                        for k in g.JOINTS:
                            self.arm.goal[k] = self.arm.cmd[k]
                    return self._publish("HOLD", "step_limit", 0.0, 0.0, 0.0)
        max_delta = max_vel = max_acc = 0.0
        lead_targets = {}
        lead_fraction = 1.0
        for j in c.active_joints:
            old = self._cmd[j]
            present = (self.arm.present[j] - self.arm.anchor[j]) / TPD if j in self.arm.present else old
            requested = self._target[j] - old
            lead_targets[j] = min(max(old, present + c.max_lead_deg),
                                  max(min(old, present - c.max_lead_deg), self._target[j]))
            if j in self._coordination and abs(requested) > 1e-9:
                lead_fraction = min(lead_fraction, abs((lead_targets[j] - old) / requested))
        for j in c.active_joints:
            self._bounds(j)
            self._target[j] = self._clamp(j, self._target[j])
            old = self._cmd[j]
            p = (self.arm.present[j] - self.arm.anchor[j]) / TPD if j in self.arm.present else old
            lead_target = (old + lead_fraction * (self._target[j] - old)
                           if j in self._coordination else lead_targets[j])
            scale = self._coordination.get(j, 1.0)
            new, vel = self._profile(j, dt, lead_target, scale)
            if new > old:
                new = min(new, max(old, p + c.max_lead_deg))
            elif new < old:
                new = max(new, min(old, p - c.max_lead_deg))
            if dt > 0:
                adt2 = c.a_max_deg_s2 * scale * dt * dt
                center = old + self._vel[j] * dt
                new = min(center + adt2, max(center - adt2, new))
            new = self._clamp(j, new)
            delta = new - old
            vel = delta / dt if dt else 0.0
            acc = abs(vel - self._vel[j]) / dt if dt else 0.0
            self._cmd[j], self._vel[j] = new, vel
            max_delta, max_vel, max_acc = (max(max_delta, abs(delta)), max(max_vel, abs(vel)),
                                           max(max_acc, acc))
            self.arm.set_goal(j, self.arm.anchor[j] + new * TPD)
            self.arm.speed[j] = c.v_max_deg_s * TPD
        moving = max_delta > 0 or any(abs(self._target[j] - self._cmd[j]) > 1e-9 for j in c.active_joints)
        if self._shutdown:
            state = "SHUTDOWN"
            if not self._external_shutdown_confirmation and not moving and all(
                j in self.arm.present and abs(self.arm.present[j] - (self.arm.anchor[j] + self._cmd[j] * TPD)) <= TPD
                for j in c.active_joints
            ):
                self.arm.power_off("안전 종료: 힘 꺼짐")
                if self.arm.state != "off":
                    return self._publish("HOLD", "shutdown_power_off_failed", max_delta, max_vel, max_acc)
        else:
            state = "TRACKING" if moving else "READY"
        return self._publish(state, "", max_delta, max_vel, max_acc)

    def _profile(self, j, dt, target, scale=1.0):
        c = self.cfg
        cmd, v, e = self._cmd[j], self._vel[j], target - self._cmd[j]
        if dt <= 0:
            return cmd, 0.0
        cap = min(c.max_step_deg, c.v_max_deg_s * dt) * scale
        if abs(e) < 1e-12:
            return cmd, 0.0
        a = c.a_max_deg_s2 * scale
        adt, ae = a * dt, abs(e)
        v_stop = -adt + math.sqrt(adt * adt + 2 * a * ae)
        if v != 0.0 and (v * e <= 0 or abs(v) - adt > v_stop + 1e-12):
            run = max(0.0, (v * v - adt * adt) / (2 * a))
            e = self._clamp(j, cmd + math.copysign(run, v)) - cmd
            ae = abs(e)
            if ae < 1e-12:
                return cmd, 0.0
            v_stop = -adt + math.sqrt(adt * adt + 2 * a * ae)
        if ae <= cap and ae / dt <= a * min(dt, ARRIVAL_DT_FLOOR_S) and abs(math.copysign(ae / dt, e) - v) <= adt + 1e-9:
            return cmd + e, e / dt
        v_cruise = cruise_limit_deg_s(c) * scale
        v_des = math.copysign(min(v_cruise, v_stop), e)
        dv = max(-adt, min(adt, v_des - v))
        step = max(-cap, min(cap, (v + dv) * dt))
        if abs(step) > ae:
            step = e
        return cmd + step, step / dt

    def _publish(self, state, reason, delta, vel, acc):
        self.state, self.hold_reason = state, reason
        a, c = self.arm, self.cfg
        joints = c.active_joints
        dist = min((min(self._cmd[j] - self._lo[j], self._hi[j] - self._cmd[j]) for j in joints
                    if j in self._cmd), default=float("inf"))
        self._tel = GovernorTelemetry(
            state=state, hold_reason=reason, active_joints=joints,
            target_deg={j: self._target.get(j, 0.0) for j in joints},
            governed_deg={j: self._cmd.get(j, 0.0) for j in joints},
            cmd_deg={j: ((a.cmd[j] - a.anchor[j]) / TPD if a.cmd and a.anchor else 0.0) for j in joints},
            velocity_deg_s=vel, accel_deg_s2=acc, last_tick_delta_deg=delta, dist_to_limit_deg=dist,
            deadman_active=self._deadman_effective(), focus_ok=self._focus, tick_count=self._tick,
        )
        return self._tel

    def _deadman_effective(self):
        if not self.cfg.require_deadman:
            return True
        if not self._deadman:
            return False
        return (self._deadman_released_at is None
                or self._last_t - self._deadman_released_at <= self.cfg.deadman_debounce_s)

    def telemetry(self):
        return self._tel

def cruise_limit_deg_s(config):
    dt = min(HARD_MAX_DT, math.sqrt(config.max_step_deg / config.a_max_deg_s2))
    return min(config.v_max_deg_s, config.max_step_deg / dt + config.a_max_deg_s2 * dt)


REGISTER_WRITABLE = ("Acceleration", "Goal_Velocity", "Torque_Limit", "Torque_Enable", "Goal_Position", "Lock")
REGISTER_READABLE = REGISTER_WRITABLE + ("Present_Position", "Present_Temperature", "Status")
UNCAPPED_STEPS_S = 3400.0

class DryRunBus:

    def __init__(self, initial_ticks=None, calibration=None, clock=None, joints=None):
        self.joints = list(joints or g.JOINTS)
        pos = dict(initial_ticks or g.REST)
        self._pos = {j: float(pos[j]) for j in self.joints}
        self.registers = {
            "Acceleration": {j: 0 for j in self.joints},
            "Goal_Velocity": {j: 0 for j in self.joints},
            "Torque_Limit": {j: 1000 for j in self.joints},
            "Torque_Enable": {j: 0 for j in self.joints},
            "Goal_Position": {j: int(round(self._pos[j])) for j in self.joints},
            "Lock": {j: 1 for j in self.joints},
            "Present_Temperature": {j: 28 for j in self.joints},
            "Status": {j: 0 for j in self.joints},
        }
        self.write_log = []
        self.calibration = calibration
        self.clock, self._last = clock, (clock() if clock else None)
        self.connected = True
        self.blocked = set()
        self.fail = False

    @property
    def torque(self):
        return any(self.registers["Torque_Enable"].values())

    def _io(self):
        if self.fail:
            raise ConnectionError("dry-run communication error")

    def _tick_clock(self):
        if self.clock:
            now = self.clock()
            self.step(now - self._last)
            self._last = now

    def step(self, dt):
        for j in self.joints:
            if not self.registers["Torque_Enable"][j] or j in self.blocked:
                continue
            speed = self.registers["Goal_Velocity"][j] or UNCAPPED_STEPS_S
            err = self.registers["Goal_Position"][j] - self._pos[j]
            self._pos[j] += max(-speed * dt, min(speed * dt, err))

    def _names(self, motors):
        return self.joints if motors is None else ([motors] if isinstance(motors, str) else list(motors))

    def _get(self, name):
        if name == "Present_Position":
            return {j: int(round(self._pos[j])) for j in self.joints}
        if name not in self.registers:
            raise ValueError(f"unknown register: {name}")
        return self.registers[name]

    def sync_read(self, name, motors=None, **_):
        self._io()
        self._tick_clock()
        data = self._get(name)
        return {j: data[j] for j in self._names(motors)}

    def read(self, name, motor, **_):
        return self.sync_read(name, motor)[motor]

    def write(self, name, motor, value, **_):
        self._io()
        self._tick_clock()
        if name not in REGISTER_WRITABLE:
            raise ValueError(f"register not writable on DryRunBus: {name}")
        self.write_log.append((name, motor, value))
        self.registers[name][motor] = value

    def sync_write(self, name, values, **kw):
        for motor, value in (values.items() if isinstance(values, dict) else
                             ((j, values) for j in self.joints)):
            self.write(name, motor, value, **kw)

    def enable_torque(self, motors=None, **_):
        for j in self._names(motors):
            self.write("Lock", j, 1)
            self.write("Torque_Enable", j, 1)

    def disable_torque(self, motors=None, **_):
        for j in self._names(motors):
            self.write("Torque_Enable", j, 0)
            self.write("Lock", j, 0)

    def configure_motors(self, *_, **__):
        raise RuntimeError("configure_motors() is forbidden (EEPROM / Maximum_Acceleration)")

    def read_calibration(self):
        if self.calibration is None:
            raise RuntimeError("DryRunBus has no calibration")
        return {j: SimpleNamespace(range_min=c["range_min"], range_max=c["range_max"],
                                   homing_offset=c["homing_offset"]) for j, c in self.calibration.items()}

    def connect(self, *_, **__):
        self.connected = True

    def disconnect(self, *_, **__):
        self.connected = False

CSV_COLUMNS = ("t", "tick_count", "state", "hold_reason", "deadman_active", "focus_ok",
               "last_tick_delta_deg", "velocity_deg_s", "accel_deg_s2", "dist_to_limit_deg",
               "target_deg", "governed_deg", "cmd_deg")

def default_log_dir():
    return os.path.join(tempfile.gettempdir(), "side_arm_logs")

class CsvTelemetryLogger:

    def __init__(self, path=None):
        if path is None:
            os.makedirs(default_log_dir(), exist_ok=True)
            path = os.path.join(default_log_dir(), time.strftime("telemetry_%Y%m%d_%H%M%S.csv"))
        self.path = os.fspath(path)
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        self._f = open(self.path, "w", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        self._lock = threading.Lock()
        self._w.writerow(CSV_COLUMNS)

    def log(self, tel, t=None):
        d = tel.to_dict() if hasattr(tel, "to_dict") else dict(tel)
        d["t"] = time.monotonic() if t is None else t
        row = []
        for col in CSV_COLUMNS:
            v = d.get(col, "")
            if isinstance(v, dict):
                v = ";".join(f"{k}={x!r}" for k, x in v.items())
            row.append(v)
        with self._lock:
            if not self._f.closed:
                self._w.writerow(row)
                self._f.flush()

    def close(self):
        with self._lock:
            if not self._f.closed:
                self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

def verify_telemetry_csv(csv_path, max_step_deg=0.16, max_accel_deg_s2=40.0):
    rows = 0
    hold_rows = 0
    max_delta = max_acc = 0.0
    with open(csv_path, newline="", encoding="utf-8") as f:
        for n, r in enumerate(csv.DictReader(f), start=2):
            rows += 1
            delta = abs(float(r["last_tick_delta_deg"]))
            acc = abs(float(r["accel_deg_s2"]))
            assert delta <= max_step_deg + 1e-6, f"line {n}: |delta| {delta} > {max_step_deg}"
            if r["state"] in STOPPED_STATES:
                hold_rows += 1
                assert float(r["last_tick_delta_deg"]) == 0.0, f"line {n}: moved {delta} in {r['state']}"
                continue
            assert acc <= max_accel_deg_s2 + 1e-6, f"line {n}: accel {acc} > {max_accel_deg_s2}"
            max_delta, max_acc = max(max_delta, delta), max(max_acc, acc)
    return {"rows": rows, "hold_rows": hold_rows, "max_abs_delta_deg": max_delta,
            "max_abs_accel_deg_s2": max_acc}

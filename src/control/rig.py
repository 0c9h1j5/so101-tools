from __future__ import annotations

import math
import threading
import time
from collections import deque


import so101_gui as g
from domain.types import BODY_JOINTS, JOINTS, REST_JOINT_DEG
from safety.governor import (
    STOPPED_STATES,
    DryRunBus,
    GovernorConfig,
    SafetyGovernor,
)

CONTACT_ERR_DEG = 3.0
CONTACT_DURATION_S = 0.8
CONTACT_WINDOW_S = 2.0
CONTACT_DURATION_SIM_S = 0.5
CONTACT_WINDOW_SIM_S = 0.5
CONTACT_PROGRESS_DEG = 0.1
STALL_TICKS = 20
SETTLE_TOL_DEG = 0.35
TARGET_EPS_DEG = 0.05
GRIP_UNLOADED_ERROR_DEG = math.ceil(2.5 * g.TPD) / g.TPD
TICK_S = 0.02


from control.arm_filter import (
    FilteredArm,
    SimClock,
    load_robot_calibration,
    synthetic_calibration,
)

from control.rig_safety import RigSafetyMixin

from control.rig_sim import RigSimMixin

def _governor_config(v_max=5.0, a_max=20.0, max_cmd_delta_deg=3.0, max_step_deg=0.16,
                     test_limit_deg=110.0, workspace_window_deg=None):
    windows = dict(workspace_window_deg) if workspace_window_deg is not None else {j: (-110.0, 110.0) for j in JOINTS}
    return GovernorConfig(
        v_max_deg_s=float(v_max),
        a_max_deg_s2=float(a_max),
        max_step_deg=float(max_step_deg),
        max_cmd_delta_deg=float(max_cmd_delta_deg),
        test_limit_deg=float(test_limit_deg),
        active_joints=tuple(JOINTS),
        workspace_window_deg=windows,
        require_deadman=False,
        allow_gripper=True,
    )

def _real_governor_bounds(cal, anchor):
    windows = {}
    max_span = 110.0
    for j in JOINTS:
        rmin = float(cal[j]["range_min"])
        rmax = float(cal[j]["range_max"])
        anc = float(anchor[j])
        lo_deg = min(0.0, (rmin - anc) / g.TPD) - 1.0
        hi_deg = max(0.0, (rmax - anc) / g.TPD) + 1.0
        windows[j] = (lo_deg, hi_deg)
        max_span = max(max_span, abs(lo_deg), abs(hi_deg))
    return windows, max_span + 5.0

class ArmRig(RigSafetyMixin, RigSimMixin):
    def __init__(self, arm, governor, bus, clock, mode, logger=None, sim_clock=None,
                 sim_dt=TICK_S, real_sleep=True, contact_guard=True, strict_feedback=False):
        self.arm = arm
        self.governor = governor
        self.bus = bus
        self.clock = clock
        self.mode = mode
        self.logger = logger
        self.sim_clock = sim_clock
        self.sim_dt = float(sim_dt)
        self.real_sleep = bool(real_sleep) and mode == "real"
        self.contact_guard_enabled = bool(contact_guard)
        self.strict_feedback = bool(strict_feedback)
        self.record_probe_contact = False
        self.last_tool_contact_q = None
        self.last_contact_onset_q = None
        self.contact_error_deg = 6.0 if mode == "real" else CONTACT_ERR_DEG
        self.contact_guard_joint = None
        self.last_contact_joint = None
        self.last_contact_err_deg = None
        self.last_contact_sign = None
        self._contact_since = {}
        self._contact_err = {}
        self._contact_hist = {}
        self._contact_onsets = {}
        self._last_t = None
        self.last_error = None
        self.last_move_failure = None
        self.gripper_contact = False
        self._closed = False
        self._closing = False
        self._closing_thread = None
        self.io_lock = threading.RLock()
        self.pose_snapshot = None
        self._cancel_lock = threading.Lock()
        self._cancel_local = threading.local()
        self._hold_pending = None
        self._motion_stop = None
        self._motion_stop_generation = 0
        self._motion_stop_pose = None
        self._unconfirmed_stop = False
        self._active_step_guard = None
        self._tick_driver = threading.RLock()
        self._stop_request = None
        self._stop_released = None

    @classmethod
    def create_dry_run(cls, robot_cal=None, v_max=5.0, a_max=20.0, torque_limit=800,
                       gripper_torque=500, logger=None, contact_guard=False):
        cal = robot_cal or synthetic_calibration()
        bus = DryRunBus(initial_ticks=g.REST, calibration=cal)
        for j in JOINTS:
            bus.write("Goal_Velocity", j, max(1, round(v_max * g.TPD)))
            bus.write("Acceleration", j, max(1, math.floor(a_max * g.TPD / 100)))
            tlim = min(int(torque_limit), int(gripper_torque), 500) if j == "gripper" else int(torque_limit)
            bus.write("Torque_Limit", j, tlim)
        sim_clock = SimClock(0.0)
        arm = FilteredArm(bus, cal, clock=sim_clock, test_limit_deg=110.0)
        if not arm.power_on():
            raise RuntimeError(arm.message)
        gov = SafetyGovernor(arm, _governor_config(v_max, a_max), clock=sim_clock)
        return cls(arm, gov, bus, sim_clock, "dry_run", logger=logger, sim_clock=sim_clock,
                   real_sleep=False, contact_guard=contact_guard)

    @classmethod
    def create_mujoco(cls, env, v_max=10.0, a_max=30.0, logger=None, robot_cal=None, contact_guard=True,
                      robot_model=None, strict_feedback=False):
        from sim.mujoco_sim import MuJoCoBus, simulated_calibration

        eff_model = robot_model if robot_model is not None else getattr(env, "robot_model", None)
        cal = robot_cal or simulated_calibration(robot_model=eff_model)
        bus = MuJoCoBus(env, calibration=cal, robot_model=eff_model)
        sim_clock = SimClock(1000.0)
        has_offsets = eff_model is not None and any(
            abs(float(v)) > 1e-9 for v in (eff_model.joint_offset_deg or {}).values()
        )
        arm = FilteredArm(bus, cal, clock=sim_clock, test_limit_deg=None if has_offsets else 110.0)
        if not arm.power_on():
            raise RuntimeError(arm.message)
        if has_offsets:
            windows, test_lim = _real_governor_bounds(cal, arm.anchor)
            cfg = _governor_config(max(10.0, v_max), max(30.0, a_max),
                                   test_limit_deg=test_lim, workspace_window_deg=windows)
        else:
            cfg = _governor_config(max(10.0, v_max), max(30.0, a_max))
        gov = SafetyGovernor(arm, cfg, clock=sim_clock)
        return cls(arm, gov, bus, sim_clock, "mujoco", logger=logger, sim_clock=sim_clock,
                   real_sleep=False, contact_guard=contact_guard, strict_feedback=strict_feedback)

    @classmethod
    def create_real(cls, robot_cal_path, port="COM3", v_max=5.0, a_max=20.0, torque_limit=800,
                    gripper_torque=500, enable_torque=True, logger=None, bus_factory=None,
                    find_port_fn=None, real_sleep=True, contact_guard=True):
        cal = load_robot_calibration(robot_cal_path)
        _governor_config(v_max, a_max)
        from hardware.win_bus import open_windows_real_bus

        eff_gripper = min(int(torque_limit), int(gripper_torque), 500)
        if not 1 <= int(torque_limit) <= 1000 or eff_gripper < 1:
            raise ValueError("torque limits must be in 1..1000")
        torques = {j: eff_gripper if j == "gripper" else int(torque_limit) for j in JOINTS}
        bus = open_windows_real_bus(
            cal,
            port=port,
            vel_deg_s=v_max,
            accel_deg_s2=a_max,
            torque_limit=torques,
            enable_torque=False,
            bus_factory=bus_factory,
            find_port_fn=find_port_fn,
            joints=g.JOINTS,
        )
        try:
            arm = FilteredArm(bus, cal, clock=time.perf_counter, test_limit_deg=None)
            arm.read_present()
            arm.check_health()
            if enable_torque and not arm.power_on():
                raise RuntimeError(arm.message)
            anchor = arm.anchor if arm.anchor is not None else arm.present
            windows, test_lim = _real_governor_bounds(cal, anchor)
            gov = SafetyGovernor(
                arm,
                _governor_config(v_max, a_max, test_limit_deg=test_lim, workspace_window_deg=windows),
                clock=time.monotonic,
            )
            return cls(arm, gov, bus, time.monotonic, "real", logger=logger,
                       real_sleep=real_sleep, contact_guard=contact_guard)
        except BaseException:
            bus.disconnect(disable_torque=True)
            raise

    def _anchor_deg(self):
        return self.ticks_to_deg(self.arm.anchor or self.arm.present or g.REST)

    def present_ticks(self):
        with self.io_lock:
            ticks = self.bus.sync_read("Present_Position", list(JOINTS), normalize=False, num_retry=2)
            self.arm.present = {j: float(ticks[j]) for j in JOINTS}
            observed = {j: int(round(float(ticks[j]))) for j in JOINTS}
            self.pose_snapshot = (self.clock(), self.ticks_to_deg(observed))
            return observed

    def ticks_to_deg(self, ticks):
        return {j: REST_JOINT_DEG[j] + (float(ticks[j]) - float(g.REST[j])) / g.TPD for j in ticks}

    def rest_joint_deg(self, *, robot_model=None):
        if self.arm is None or not getattr(self.arm, "cal", None):
            return dict(REST_JOINT_DEG)
        from control.cartesian import effective_joint_limits_deg
        from control.gripper import gripper_limits_deg

        limits = effective_joint_limits_deg(self.arm, self, robot_model)
        close, opening = gripper_limits_deg(self.arm, self, robot_model)
        margin_deg = g.MARGIN / g.TPD
        goal = {}
        for j in JOINTS:
            lo, hi = (close, opening) if j == "gripper" else limits[j]
            if hi - lo > 2.0 * margin_deg:
                lo, hi = lo + margin_deg, hi - margin_deg
            goal[j] = float(max(lo, min(hi, float(REST_JOINT_DEG[j]))))
        return goal

    def present_deg(self):
        return self.ticks_to_deg(self.present_ticks())

    def governor_target_deg(self, targets_deg):
        anchor = self._anchor_deg()
        return {j: float(targets_deg[j]) - anchor[j] for j in targets_deg if j in JOINTS}

    def tick(self, dt=None):
        with self._tick_driver:
            with self.io_lock:
                tel = self._tick_locked()
            if self.real_sleep:
                time.sleep(self.sim_dt)
            return tel

    def _tick_locked(self):
        if self._closed:
            return self.governor.telemetry()
        with self._cancel_lock:
            pending_hold = self._hold_pending
            self._hold_pending = None
        if pending_hold is not None:
            self.governor.hold(pending_hold[0], operator=pending_hold[1])
        if self.estopped and not self.governor.estop_latched:
            self.governor.trigger_estop()
        elif self.governor.estop_latched and self.arm.state != "held":
            self.governor.retry_estop_hold()
        if self.mode in ("dry_run", "mujoco"):
            self.sim_clock.advance(self.sim_dt)
            step_dt = self.sim_dt
            t_log = self.sim_clock()
        else:
            now = self.clock()
            step_dt = self.sim_dt if self._last_t is None else max(0.0, now - self._last_t)
            self._last_t = now
            t_log = now
        if self.motion_stop_pending and not self.estopped:
            self._confirm_motion_stop()
            return self.governor.telemetry()
        guard = self._active_step_guard
        try:
            measured = self.present_deg() if guard is not None and not self.estopped else None
            motion_pending = self.governor.has_pending_target
            step_result = self.governor.step(step_dt)
            if motion_pending and step_result.hold_reason == "watchdog":
                self.governor.hold("watchdog")
                self.cancel_motion(preserve_grip=True)
                return self.governor.telemetry()
            if measured is not None and self.governor.state in ("READY", "TRACKING"):
                anchor = self._anchor_deg()
                governed = self.governor.telemetry().governed_deg
                commanded = {j: anchor[j] + governed[j] for j in JOINTS}
                motor_braking = getattr(self.bus, "_side_arm_braking_deg_s2", None)
                braking = {j: anchor[j] + v for j, v in self.governor.braking_targets(step_dt, motor_braking).items()}
                if not guard(measured, commanded, braking):
                    self.last_move_failure = self._move_failure("tick_clearance_refused")
                    self.cancel_motion(preserve_grip=True)
                    return self.governor.telemetry()
        except Exception:
            self.cancel_motion(preserve_grip=True)
            raise
        if self.governor.state in ("READY", "TRACKING"):
            from hardware.win_bus import sync_motion_speed

            try:
                sync_motion_speed(self.bus, JOINTS, self.governor.cfg.v_max_deg_s)
            except Exception:
                self.governor.hold("speed_register")
                self.cancel_motion(preserve_grip=True)
                raise
        if self.motion_stop_pending and not self.estopped:
            self._confirm_motion_stop()
            return self.governor.telemetry()
        self.arm.tick()
        if self.governor.estop_latched and self.arm.state == "held":
            self.governor.record_estop_hold(self.arm.hold_confirmed, self.arm.message)
        tel = self.governor.telemetry()
        if self.mode != "real" and hasattr(self.bus, "step"):
            try:
                self.bus.step(step_dt)
                env = getattr(self.bus, "env", None)
                if self.record_probe_contact and self.last_tool_contact_q is None and env is not None:
                    if env.desk_tool_contact():
                        self.last_tool_contact_q = self.present_deg()
            except Exception as exc:
                self.last_error = f"bus_step:{type(exc).__name__}:{exc}"
        if self.arm.state == "off" and self.governor.state not in ("ESTOP", "SHUTDOWN", "INIT"):
            self.governor.hold("arm_off")
        self._check_contact_guard()
        if self.logger is not None:
            self.logger.log(tel, t=t_log)
        return tel

    def _check_contact_guard(self):
        if not self.contact_guard_enabled:
            return
        if self.arm.state not in ("on", "returning") or self.governor.state in STOPPED_STATES:
            return
        now = self.clock() if self.mode == "real" else self.sim_clock()
        tel = self.governor.telemetry()
        anchor = self._anchor_deg()
        for j in (getattr(self, "contact_guard_joints", None) or BODY_JOINTS):
            if j not in self.arm.present or j not in tel.governed_deg:
                continue
            present_deg = REST_JOINT_DEG[j] + (float(self.arm.present[j]) - float(g.REST[j])) / g.TPD
            governed_deg = anchor[j] + float(tel.governed_deg.get(j, 0.0))
            err = governed_deg - present_deg
            win = CONTACT_WINDOW_S if self.mode == "real" else CONTACT_WINDOW_SIM_S
            dur = CONTACT_DURATION_S if self.mode == "real" else CONTACT_DURATION_SIM_S
            hist = self._contact_hist.setdefault(j, deque())
            hist.append((now, present_deg))
            while len(hist) > 1 and now - hist[0][0] > win:
                hist.popleft()
            if abs(err) > self.contact_error_deg:
                if j not in self._contact_onsets:
                    self._contact_onsets[j] = self.ticks_to_deg(self.arm.present)
                moved = (present_deg - hist[0][1]) * (1.0 if err > 0 else -1.0)
                if moved >= CONTACT_PROGRESS_DEG:
                    self._contact_since[j] = now
                elif now - self._contact_since.setdefault(j, now) >= dur:
                    self.contact_guard_joint = j
                    self.last_contact_joint = j
                    self.last_contact_onset_q = self._contact_onsets[j]
                    self.last_contact_err_deg = float(err)
                    self.last_contact_sign = 1 if err > 0 else -1
                    self.governor.hold("contact_guard")
                    try:
                        self.governor.step(0.0)
                    except Exception:
                        pass
                    return
            else:
                self._contact_since.pop(j, None)
                self._contact_onsets.pop(j, None)

    def clear_contact_guard(self):
        self.contact_guard_joint = None
        self.last_contact_joint = None
        self.last_contact_err_deg = None
        self.last_contact_sign = None
        self.last_contact_onset_q = None
        self._contact_onsets.clear()
        self._contact_since.clear()
        self._contact_err.clear()
        self._contact_hist.clear()

    def _feedback_errors_deg(self, tel):
        errors = {}
        anchor = self.arm.anchor or g.REST
        for j in tel.active_joints:
            if j == "gripper" and self.gripper_contact:
                continue
            goal = anchor[j] + float(tel.governed_deg.get(j, 0.0)) * g.TPD
            if j == "gripper" and self.mode == "real":
                goal = round(goal)
            errors[j] = (goal - self.arm.present[j]) / g.TPD if j in self.arm.present else math.inf
        return errors

    def feedback_error_deg(self, tel=None):
        if not self.arm.present or self.arm.anchor is None:
            return math.inf
        return max((abs(e) for e in self._feedback_errors_deg(tel or self.governor.telemetry()).values()), default=0.0)

    def settle(self, max_ticks=700, tol_deg=SETTLE_TOL_DEG):
        with self._tick_driver:
            body_pending = self.governor.has_pending_body(self.arm.present, tol_deg)
            try:
                settled = self._settle(max_ticks, tol_deg)
            except Exception:
                if body_pending:
                    self.cancel_motion(preserve_grip=True)
                raise
            if not settled and body_pending:
                self.cancel_motion(preserve_grip=True)
            return settled

    def _settle(self, max_ticks, tol_deg):
        progress = {}
        generation = self._motion_stop_generation
        if self.governor.state in ("INIT", "READY") and not self.governor.has_pending_target:
            self._last_t = None
        for _ in range(int(max_ticks)):
            tel = self.tick()
            if self._motion_stop_generation != generation or self.motion_stop_pending:
                if self.last_move_failure is None:
                    self.last_move_failure = self._move_failure("motion_cancelled")
                return False
            if tel is None or tel.state in STOPPED_STATES or tel.state == "SHUTDOWN":
                return False
            errors = self._feedback_errors_deg(tel)
            if any(not math.isfinite(err) for err in errors.values()):
                return False
            pending = {j: err for j, err in errors.items() if abs(err) > tol_deg}
            if tel.state == "READY" and not pending:
                return True
            if self.arm.state != "on":
                continue
            now = self.clock() if self.mode == "real" else self.sim_clock()
            win = (1.8 if not self.contact_guard_enabled else CONTACT_WINDOW_S) if self.mode == "real" else CONTACT_WINDOW_SIM_S
            progress = {j: state for j, state in progress.items() if j in pending}
            for j, err in pending.items():
                direction = math.copysign(1.0, err)
                present = float(self.arm.present[j])
                started, start_ticks, sign = progress.setdefault(j, (now, present, direction))
                if sign != direction or (present - start_ticks) * direction > 2.0:
                    progress[j] = now, present, direction
                elif now - started >= win:
                    if self.mode == "mujoco" and not self.strict_feedback and tel.state == "READY" and all(
                        abs(value) <= CONTACT_ERR_DEG for value in pending.values()
                    ):
                        return True
                    deadband = (
                        (4.5 if self.mode == "real" else 1.2)
                        if j in BODY_JOINTS
                        else GRIP_UNLOADED_ERROR_DEG
                    )
                    if (self.contact_guard_joint is None and j not in self._contact_onsets
                            and abs(err) <= deadband and abs(err) < self.contact_error_deg):
                        continue
                    self.last_move_failure = self._move_failure("stalled")
                    return False
            if (
                tel.state == "READY"
                and self.contact_guard_joint is None
                and not self._contact_onsets
                and pending
                and all(
                    abs(err) <= (
                        (4.5 if self.mode == "real" else 1.2)
                        if j in BODY_JOINTS
                        else GRIP_UNLOADED_ERROR_DEG
                    )
                    and abs(err) < self.contact_error_deg
                    for j, err in pending.items()
                )
                and all(j in progress and now - progress[j][0] >= (0.5 if self.mode == "real" else win) for j in pending)
            ):
                return True
        self.last_move_failure = self._move_failure("timeout")
        return False

    def request_relative(self, deltas):
        with self.io_lock:
            if self._closed or (self._closing and threading.get_ident() != self._closing_thread):
                return False
            with self._cancel_lock:
                if self._hold_pending is not None or self.motion_stop_pending or self.estopped:
                    return False
                guard = getattr(self._cancel_local, "check", None)
                if guard is not None and not guard():
                    return False
                idle = not self.governor.has_pending_target and self.governor.state in ("INIT", "READY")
                ok = not deltas or self.governor.request_relative_step_deg(
                    deltas, reject_saturation=True
                )
            if ok and deltas and idle and self.mode == "real":
                self._last_t = self.clock()
            if ok and "gripper" in deltas:
                self.gripper_contact = False
            return ok

    def request_absolute(self, targets_deg):
        with self.io_lock:
            if self._closed or (self._closing and threading.get_ident() != self._closing_thread):
                return False
            with self._cancel_lock:
                if self._hold_pending is not None or self.motion_stop_pending or self.estopped:
                    return False
                guard = getattr(self._cancel_local, "check", None)
                if guard is not None and not guard():
                    return False
                idle = not self.governor.has_pending_target and self.governor.state in ("INIT", "READY")
                ok = self.governor.request_targets_deg(
                    self.governor_target_deg(targets_deg), reject_saturation=True
                )
            if ok and targets_deg and idle and self.mode == "real":
                self._last_t = self.clock()
            if ok and "gripper" in targets_deg:
                self.gripper_contact = False
            return ok

    def move_smooth_deg(self, targets_deg, max_iters=3000, *, tick_guard=None, synchronized=False):
        with self._tick_driver:
            self._active_step_guard = tick_guard
            try:
                return self._move_smooth_deg(targets_deg, max_iters, synchronized)
            finally:
                self._active_step_guard = None

    def _move_smooth_deg(self, targets_deg, max_iters, synchronized):
        self.last_move_failure = None
        if not self.settle():
            self.last_move_failure = self._move_failure("settle_before_move")
            return False
        with self.io_lock:
            if not self.request_absolute(targets_deg):
                self.last_move_failure = self.governor.saturation or self._move_failure("request_rejected")
                return False
            if synchronized:
                self.governor.coordinate_targets()
        if not self.settle(max_ticks=max_iters):
            if self.last_move_failure is None:
                self.last_move_failure = self._move_failure("settle_after_move")
            return False
        return True

    def _move_failure(self, stage):
        tel = self.governor.telemetry()
        per_joint = {}
        try:
            anchor = self._anchor_deg()
            for j in tel.active_joints:
                present = REST_JOINT_DEG[j] + (float(self.arm.present[j]) - float(g.REST[j])) / g.TPD
                per_joint[j] = round(anchor[j] + float(tel.governed_deg.get(j, 0.0)) - present, 2)
        except Exception:
            per_joint = {}
        return {"stage": stage, "state": tel.state, "hold_reason": tel.hold_reason,
                "contact_guard_joint": self.contact_guard_joint, "arm_state": self.arm.state,
                "cmd_minus_present_deg": per_joint}

    def move_abs_deg(self, targets_deg, step_deg=3.0, max_iters=600, step_limiter=None, max_step_override=None,
                     guard_step=None, prepare_step=None, tick_guard=None, synchronized=False):
        with self._tick_driver:
            body = any(j in BODY_JOINTS for j in targets_deg)
            generation = self._motion_stop_generation
            self._active_step_guard = tick_guard
            ok = False
            try:
                ok = self._move_abs_deg(targets_deg, step_deg, max_iters, step_limiter,
                                        max_step_override, guard_step, prepare_step, synchronized)
                return ok
            finally:
                self._active_step_guard = None
                if body and not ok and not self.estopped and self._motion_stop_generation == generation:
                    self.cancel_motion(preserve_grip=True)

    def _move_abs_deg(self, targets_deg, step_deg, max_iters, step_limiter, max_step_override,
                      guard_step, prepare_step, synchronized):
        self.last_move_failure = None
        if not self.settle():
            return False
        anchor = self._anchor_deg()
        for _ in range(int(max_iters)):
            tel = self.governor.telemetry()
            cur = tel.governed_deg
            body_cap = float(step_deg) if max_step_override is None else float(max_step_override)
            if step_limiter is not None:
                try:
                    body_cap = min(body_cap, float(step_limiter(self.present_deg())))
                except Exception:
                    body_cap = min(body_cap, 0.5)
            remaining = {}
            fraction = 1.0
            deltas = {}
            for j, target in targets_deg.items():
                if j not in JOINTS:
                    continue
                cap = min(self.governor.cfg.max_cmd_delta_deg, float(step_deg) if j == "gripper" else body_cap)
                want = float(target) - anchor[j]
                diff = want - float(cur.get(j, 0.0))
                if abs(diff) > TARGET_EPS_DEG:
                    remaining[j] = diff
                    fraction = min(fraction, cap / abs(diff))
                    deltas[j] = math.copysign(min(cap, abs(diff)), diff)
            if synchronized:
                deltas = {j: diff * fraction for j, diff in remaining.items()}
            if not deltas:
                present = self.present_deg()
                arr_tol = self.arrival_tolerance_deg
                for j, target in targets_deg.items():
                    real_tol = 4.5 if j in BODY_JOINTS else GRIP_UNLOADED_ERROR_DEG
                    sim_tol = 1.2 if j in BODY_JOINTS else GRIP_UNLOADED_ERROR_DEG
                    joint_tol = max(arr_tol, real_tol if self.mode == "real" else sim_tol)
                    if j in present and abs(float(present[j]) - float(target)) > joint_tol:
                        self.last_move_failure = self._move_failure("arrival_error")
                        return False
                return True
            if synchronized and guard_step is not None:
                while not guard_step(deltas):
                    if max(map(abs, deltas.values())) <= 0.25:
                        self.last_move_failure = self._move_failure("step_clearance_refused")
                        return False
                    deltas = {j: value * 0.5 for j, value in deltas.items()}
            if prepare_step is not None and not prepare_step(deltas):
                self.last_move_failure = self._move_failure("step_clearance_refused")
                return False
            tel_before = self.governor.telemetry()
            before_tgt = {j: float(tel_before.target_deg.get(j, 0.0)) for j in deltas}
            with self.io_lock:
                if guard_step is not None and not guard_step(deltas):
                    self.last_move_failure = self._move_failure("step_clearance_refused")
                    return False
                if not self.request_relative(deltas):
                    guard = getattr(self._cancel_local, "check", None)
                    if guard is not None and not guard():
                        self.last_move_failure = self._move_failure("step_clearance_refused")
                    else:
                        self.last_move_failure = self.governor.saturation or self._move_failure("request_rejected")
                    return False
                if synchronized:
                    self.governor.coordinate_targets()
            tel_after = self.governor.telemetry()
            new_tgt = {j: float(tel_after.target_deg.get(j, 0.0)) for j in deltas}
            progressed = any(abs(new_tgt[j] - before_tgt[j]) > 1e-9 for j in deltas)
            if not progressed:
                self.last_move_failure = self._move_failure("target_saturated")
                return False
            if not self.settle():
                return False
            after = self.governor.telemetry().governed_deg
            moved = any(abs(float(after.get(j, 0.0)) - float(cur.get(j, 0.0))) > 1e-9 for j in deltas)
            if not moved:
                self.last_move_failure = self._move_failure("stalled")
                return False
        self.last_move_failure = self._move_failure("timeout")
        return False

    @property
    def arrival_tolerance_deg(self):
        return CONTACT_ERR_DEG if self.mode == "mujoco" and not self.strict_feedback else max(SETTLE_TOL_DEG, 0.5)

    def move_relative(self, deltas_deg, step_deg=None, max_iters=250, step_limiter=None):
        cur = self.present_deg()
        targets = {j: cur[j] + float(d) for j, d in deltas_deg.items()}
        return self.move_abs_deg(targets, step_deg=step_deg or 3.0, max_iters=max_iters, step_limiter=step_limiter)

    def check_health(self):
        return self.arm.check_health()

    def max_temp(self):
        temps = [v for v in (self.arm.temps or {}).values() if v is not None]
        return max(temps) if temps else None

    def telemetry(self):
        return self.governor.telemetry()

    def status(self):
        tel = self.governor.telemetry()
        temps = {j: self.arm.temps.get(j) for j in JOINTS}
        if hasattr(self.bus, "torque"):
            torque_enabled = bool(self.bus.torque)
        else:
            torque_enabled = self.arm.state in ("on", "held", "returning")
        return {
            "mode": self.mode,
            "state": tel.state,
            "motion_stop_pending": self.motion_stop_pending,
            "unconfirmed_stop": self._unconfirmed_stop,
            "hold_reason": tel.hold_reason,
            "arm_state": self.arm.state,
            "torque_enabled": torque_enabled,
            "temps": temps,
            "max_temp_c": self.max_temp(),
            "temp_glitches": int(getattr(self.arm, "temp_glitches", 0)),
            "stalls": int(getattr(self.arm, "stalls", 0)),
            "grip_stalls": int(getattr(self.arm, "grip_stalls", 0)),
            "contact_guard_joint": self.contact_guard_joint,
            "telemetry": tel.to_dict(),
        }

    def close(self, *, park_rest=True, manage_torque=True):
        with self.io_lock:
            if self._closed or self._closing:
                return
            self._closing = True
            self._closing_thread = threading.get_ident()
        try:
            if self.arm is not None and manage_torque:
                if self.governor.operator_hold:
                    self.arm.message = "rig closed: operator hold latched; torque kept on"
                elif self.mode == "real" and self.arm.state in ("on", "held", "returning"):
                    at_rest = False
                    try:
                        if not self.estopped and self.governor.state not in STOPPED_STATES and self.arm.state == "on":
                            rest_goal = self.rest_joint_deg()
                            if park_rest:
                                reached = self.move_smooth_deg(rest_goal)
                                cur = self.present_deg()
                                at_rest = reached and all(abs(float(cur[j]) - float(rest_goal[j])) <= 3.0
                                                          for j in BODY_JOINTS)
                            else:
                                cur = self.present_deg()
                                at_rest = all(abs(float(cur[j]) - float(rest_goal[j])) <= 3.0
                                              for j in BODY_JOINTS)
                    except Exception:
                        at_rest = False
                    if at_rest:
                        self.arm.power_off("rig closed (rest pose)")
                    elif self.estopped:
                        self.arm.message = "rig closed: estop latched; torque kept on"
                    else:
                        self.arm.message = "rig closed: rest pose not reached; torque kept on"
                else:
                    self.arm.power_off("rig closed")
        except Exception:
            pass
        finally:
            with self.io_lock:
                self._closed = True
                self._closing = False
                self._closing_thread = None
        if self.bus is not None:
            try:
                if self.mode == "real":
                    self.bus.disconnect(disable_torque=False)
                elif hasattr(self.bus, "close"):
                    self.bus.close()
            except Exception:
                pass
        if self.logger is not None:
            try:
                self.logger.close()
            except Exception:
                pass

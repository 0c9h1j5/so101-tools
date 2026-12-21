from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path


import so101_gui as g
from domain.types import JOINTS, JOINT_LIMITS_DEG, REST_JOINT_DEG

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
GRIP_TORQUE_LOAD_THRESH = 105.0
GRIP_TORQUE_CURRENT_THRESH = 6.0
TICK_S = 0.02


def gripper_torque_loaded(torque):
    if torque is None:
        return False
    load, current = float(torque[0]), float(torque[1])
    if not (math.isfinite(load) and math.isfinite(current)):
        return False
    return load >= GRIP_TORQUE_LOAD_THRESH or (load > 0.0 and current >= GRIP_TORQUE_CURRENT_THRESH)


def synthetic_calibration():
    out = {}
    for i, j in enumerate(JOINTS):
        lo, hi = JOINT_LIMITS_DEG[j]
        rmin = int(round(g.REST[j] + (lo - REST_JOINT_DEG[j]) * g.TPD))
        rmax = int(round(g.REST[j] + (hi - REST_JOINT_DEG[j]) * g.TPD))
        out[j] = {
            "id": i + 1, "drive_mode": 0, "homing_offset": 0,
            "range_min": max(0, min(4095, rmin)), "range_max": max(0, min(4095, rmax)),
        }
    return out

def load_robot_calibration(path, joints=None):
    names = list(joints or JOINTS)
    in_path = Path(path).expanduser()
    if not in_path.is_file():
        raise FileNotFoundError(f"calibration file not found: {in_path}")
    try:
        data = json.loads(in_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise ValueError(f"robot calibration file unreadable: {in_path} ({exc})") from exc
    if not isinstance(data, dict):
        raise ValueError(f"robot calibration must be a JSON object: {in_path}")
    for i, joint in enumerate(names, 1):
        entry = data.get(joint)
        if not isinstance(entry, dict):
            raise ValueError(f"robot calibration missing joint: {joint}")
        lo, hi, offset = (entry.get(k) for k in ("range_min", "range_max", "homing_offset"))
        if (any(type(x) is not int for x in (lo, hi, offset))
                or not 0 <= lo < hi <= 4095 or entry.get("id", i) != i):
            raise ValueError(f"robot calibration invalid for joint: {joint}")
    return data

class SimClock:

    def __init__(self, start=0.0):
        self.t = float(start)

    def __call__(self):
        return self.t

    def advance(self, dt=TICK_S):
        self.t += float(dt)
        return self.t

class ServoHealthFault(RuntimeError):
    pass

class FilteredArm(g.Arm):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.temp_glitches = 0
        self.estop_active = False
        self.hold_confirmed = False
        self.protect_shutdown_feedback = False
        self.gripper_load = None
        self.gripper_current = None

    def read_gripper_torque(self):
        if getattr(self.bus, "env", None) is not None or not hasattr(self.bus, "sync_read"):
            return None
        try:
            load_map = self.bus.sync_read("Present_Load", ["gripper"], normalize=False, num_retry=1)
            curr_map = self.bus.sync_read("Present_Current", ["gripper"], normalize=False, num_retry=1)
        except Exception:
            return None
        if not isinstance(load_map, dict) or "gripper" not in load_map:
            return None
        load = float(load_map["gripper"])
        curr = float(curr_map["gripper"]) if isinstance(curr_map, dict) and "gripper" in curr_map else 0.0
        if not (math.isfinite(load) and math.isfinite(curr)):
            return None
        self.gripper_load = load
        self.gripper_current = curr
        return (load, curr)

    def power_on(self):
        try:
            self.read_present()
            self.check_health()
            self.anchor = dict(self.present)
            self.cmd = {j: float(self.present[j]) for j in JOINTS}
            self.goal = dict(self.cmd)
            self._compute_limits()
            for j in JOINTS:
                self.bus.write("Goal_Position", j, int(round(self.cmd[j])), normalize=False, num_retry=2)
            self.bus.enable_torque(num_retry=2)
        except Exception as exc:
            self.fault(f"켜기 실패: {exc}")
            return False
        self.speed = dict.fromkeys(JOINTS, g.VMAX)
        self._stall_since = {}
        self._arrived_at = None
        self._last = self._last_health = self.clock()
        self.state = "on"
        self.message = "힘 켜짐"
        return True

    def _compute_limits(self):
        super()._compute_limits()
        if "gripper" in self.limits and "gripper" in self.cal:
            rmin = int(self.cal["gripper"]["range_min"])
            lo, hi = self.limits["gripper"]
            if self.test_limit is not None and self.anchor is not None:
                rmin = max(rmin, self.anchor["gripper"] - self.test_limit)
            self.limits["gripper"] = (min(lo, float(rmin)), hi)

    def _check_stall(self, now):
        for j in JOINTS:
            if abs(self.cmd[j] - self.present[j]) <= g.STALL_ERR:
                self._stall_since.pop(j, None)
                continue
            if now - self._stall_since.setdefault(j, now) < g.STALL_TIME:
                continue
            self._stall_since.pop(j)
            if j == "gripper":
                bite = 3.5 * g.TPD if self.cmd[j] > self.present[j] else -3.5 * g.TPD
                self.cmd[j] = self.goal[j] = self.clamp(j, self.present[j] + bite)
                self.grip_stalls += 1
                continue
            for k in JOINTS:
                if k == "gripper":
                    continue
                self.cmd[k] = self.goal[k] = float(self.present[k])
            self.state = "on"
            self.stalls += 1
            self.message = f"{g.LABELS[JOINTS.index(j)]} 막힘 → 그 자리에서 멈춤. 걸린 것을 확인하세요."
            return

    def motion_limits(self, joint, cmd):
        lo, hi = self.limits[joint]
        return min(lo, cmd), max(hi, cmd)

    def clamp(self, joint, raw):
        lo, hi = self.motion_limits(joint, self.cmd[joint])
        return min(hi, max(lo, raw))

    def stop_hold(self, message="정지: 현재 위치 유지 (힘 유지)", *, preserve_grip=False,
                  verify_position=False, stop_pose=None):
        if self.state == "off":
            return False
        self.hold_confirmed = False
        self.hold_goal_written = False
        try:
            if stop_pose is None:
                self.read_present()
                stop_pose = dict(self.present)
                if preserve_grip:
                    stop_pose["gripper"] = self.cmd["gripper"]
            self.cmd = {j: float(stop_pose[j]) for j in JOINTS}
            self.goal = dict(self.cmd)
            self.speed = {j: float(getattr(g, "VMAX", 300.0)) for j in JOINTS}
            self._stall_since = {}
            self._arrived_at = None
            self._write_confirmed_hold(verify_position=verify_position, preserve_grip=preserve_grip)
        except Exception as exc:
            self.hold_confirmed = False
            self.message = f"정지 위치 유지 명령 실패: {exc}"
            return False
        self.state = "held"
        self.message = message
        return True

    def resume_hold(self):
        if self.state != "held":
            return False
        self._last = self._last_health = self.clock()
        self._stall_since = {}
        self._arrived_at = None
        self.state = "on"
        self.message = "힘 켜짐 (정지 해제)"
        return True

    @property
    def has_calibrated_rest(self):
        fingerprint = hashlib.sha256(json.dumps(self.cal, sort_keys=True).encode()).hexdigest()
        return fingerprint == g.REST_CAL_SHA256

    def _write_confirmed_hold(self, *, verify_position=False, preserve_grip=False):
        goal = {j: int(round(self.cmd[j])) for j in JOINTS}
        if self.bus.sync_write("Goal_Position", goal, normalize=False) is False:
            raise RuntimeError("hold goal write refused")
        readback = self.bus.sync_read("Goal_Position", normalize=False, num_retry=1)
        self.hold_goal_written = all(readback[j] == goal[j] for j in JOINTS)
        torque = ({j: int(self.bus.torque) for j in JOINTS} if isinstance(self.bus, g.FakeBus)
                  else self.bus.sync_read("Torque_Enable", normalize=False, num_retry=1))
        self.read_present()
        if any(readback[j] != goal[j] or torque[j] != 1 or not math.isfinite(float(self.present[j]))
               or ((self.estop_active or (verify_position and (j != "gripper" or not preserve_grip)))
                   and abs(self.present[j] - goal[j]) > g.TPD * 0.5) for j in JOINTS):
            raise RuntimeError("hold position or torque could not be verified")
        self.hold_confirmed = True

    def tick(self):
        if self.state != "held" and not self.estop_active:
            if self.protect_shutdown_feedback:
                try:
                    self.read_present()
                    self.check_health()
                except ServoHealthFault as exc:
                    super().fault(str(exc))
                    return
                except Exception as exc:
                    self.message = f"REST feedback failed: {exc}"
                    self.stop_hold(self.message)
                    return
            if self.state in ("on", "returning"):
                return self._tick_motion()
            return super().tick()
        if self.state == "off":
            return
        now = self.clock()
        self._last = now
        try:
            if now - self._last_health >= 0.5:
                self.check_health()
                self._last_health = now
            if self.state == "held":
                was_confirmed = self.hold_confirmed
                self._write_confirmed_hold()
                if not was_confirmed:
                    self.message = "정지: 현재 위치 유지 (힘 유지)"
        except ServoHealthFault as exc:
            self.hold_confirmed = False
            self.fault(str(exc))
        except Exception as exc:
            self.hold_confirmed = False
            self.message = f"정지 위치 유지 명령 실패: {exc}"

    def _tick_motion(self):
        now = self.clock()
        dt = max(0.0, min(now - self._last, g.MAX_DT))
        self._last = now
        try:
            self.read_present()
            if now - self._last_health >= 0.5:
                self._last_health = now
                self.check_health()
            for j in JOINTS:
                cmd = self.cmd[j]
                self.goal[j] = self.clamp(j, self.goal[j])
                step = self.speed[j] * dt
                if not self.cal[j]["range_min"] <= cmd <= self.cal[j]["range_max"]:
                    step = min(step, 5.0 * g.TPD * dt, math.floor(0.16 * g.TPD))
                self.cmd[j] += max(-step, min(step, self.goal[j] - cmd))
            self._check_stall(now)
            self.bus.sync_write("Goal_Position", {j: int(round(self.cmd[j])) for j in JOINTS}, normalize=False)
            self._check_arrival(now)
        except Exception as exc:
            self.fault(str(exc))

    def fault(self, reason):
        if self.protect_shutdown_feedback and self.state not in ("off", "held"):
            self.message = f"REST feedback failed: {reason}"
            self.stop_hold(self.message)
            return
        super().fault(reason)

    def set_goal(self, joint, raw):
        if not self.estop_active and self.state in ("on", "returning"):
            self.goal[joint] = self.clamp(joint, raw)
            self.speed[joint] = g.VMAX

    def move_pose(self, pose):
        if not self.estop_active:
            super().move_pose(pose)

    def begin_shutdown(self):
        if self.state in ("on", "held"):
            self.state = "returning"
            self._arrived_at = None
            self.message = "쉬는 자세로 가는 중… (정지: 스페이스)"
            self.move_pose(self.rest_pose())

    def _read_health_regs(self):
        status = self.bus.sync_read("Status", normalize=False, num_retry=2)
        temps = self.bus.sync_read("Present_Temperature", normalize=False, num_retry=2)
        return status, temps

    def _health_error(self, status, temps):
        for j in g.JOINTS:
            if status[j]:
                return f"{j} 서보 경보(Status=0x{status[j]:02x}, 과부하·전압·온도)"
            if temps[j] >= g.TEMP_LIMIT:
                return f"{j} 온도 {temps[j]}°C"
        return None

    def power_off(self, message="힘 꺼짐"):
        try:
            self.bus.disable_torque(num_retry=5)
        except Exception as exc:
            self.off_failed = True
            self.message = f"힘 끄기 실패! 전원 어댑터를 뽑으세요. ({exc})"
            return False
        self.off_failed = False
        self.state = "off"
        self.message = message
        return True

    def check_health(self):
        status, temps = self._read_health_regs()
        err = self._health_error(status, temps)
        if err is not None:
            if self.clock is time.perf_counter or self.clock is time.monotonic:
                time.sleep(0.02)
            status, temps = self._read_health_regs()
            err = self._health_error(status, temps)
            if err is None:
                self.temp_glitches += 1
                self.temps = temps
                return
            self.temps = temps
            raise ServoHealthFault(err)
        self.temps = temps

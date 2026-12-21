from __future__ import annotations

import math
from contextlib import contextmanager


import so101_gui as g
from domain.types import JOINTS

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


class RigSafetyMixin:
    @contextmanager
    def submission_guard(self, check):
        previous = getattr(self._cancel_local, "check", None)
        self._cancel_local.check = check
        try:
            yield
        finally:
            self._cancel_local.check = previous

    def request_hold(self, reason, *, operator=True):
        with self._cancel_lock:
            self._hold_pending = (str(reason), bool(operator))

    @property
    def motion_stop_pending(self):
        return self._motion_stop is not None

    def request_motion_stop(self, *, preserve_grip=False):
        with self._cancel_lock:
            self._request_motion_stop_locked(preserve_grip)

    def _request_motion_stop_locked(self, preserve_grip):
        if self._motion_stop is None or (self._motion_stop[1] and not preserve_grip):
            self._motion_stop_generation += 1
            self._motion_stop = (self._motion_stop_generation, preserve_grip)

    def _confirm_motion_stop(self):
        request = self._motion_stop
        if request is None or self.estopped or self._unconfirmed_stop:
            return
        self.governor.anchor_to_command()
        if self.arm.state != "off":
            stopped = False
            for _ in range(3):
                if self._write_motion_stop(request[1]):
                    stopped = True
                    break
            if not stopped:
                self._unconfirmed_stop = True
            if self._unconfirmed_stop:
                self.governor.hold("unconfirmed_stop", operator=True)
                if not stopped and not self.arm.hold_goal_written:
                    self.arm.power_off("unconfirmed stop: torque disabled")
                self.governor.anchor_to_command()
                self.last_move_failure = self._move_failure("unconfirmed_stop")
                return
        with self._cancel_lock:
            if self._motion_stop is not request or self.estopped:
                return
            if self.arm.state == "held" and self._hold_pending is None and not self.governor._hold:
                self.arm.resume_hold()
            self.governor.anchor_to_command()
            self._motion_stop = None
            self._motion_stop_pose = None

    def _write_motion_stop(self, preserve_grip):
        if self._motion_stop_pose is None:
            self.arm.hold_goal_written = False
            try:
                self.arm.read_present()
                self._motion_stop_pose = dict(self.arm.present), self.arm.cmd["gripper"]
            except Exception:
                return False
        measured, grip = self._motion_stop_pose
        grip_closing = float(measured["gripper"]) - float(grip) > 1.5 * g.TPD
        preserve_grip = preserve_grip and (self.gripper_contact or grip_closing)
        stop_pose = dict(measured)
        if preserve_grip:
            stop_pose["gripper"] = grip
        return self.arm.stop_hold(preserve_grip=preserve_grip, verify_position=True, stop_pose=stop_pose)

    def cancel_motion(self, *, preserve_grip=False):
        self.request_motion_stop(preserve_grip=preserve_grip)
        with self.io_lock:
            self._confirm_motion_stop()
            return not self.motion_stop_pending

    @property
    def estopped(self):
        return self._stop_request is not self._stop_released or self.governor.estop_latched

    def hold(self, reason, *, operator=True):
        self.request_hold(reason, operator=operator)
        with self.io_lock:
            with self._cancel_lock:
                self._hold_pending = None
            self.governor.hold(reason, operator=operator)
            self.governor.step(0.0)

    def release_hold(self):
        with self.io_lock:
            if self.estopped:
                return False
            if self._unconfirmed_stop:
                request = self._motion_stop
                if self.arm.state == "off":
                    try:
                        self.arm.read_present()
                        self.arm.check_health()
                        pose = {j: int(round(self.arm.present[j])) for j in JOINTS}
                        torque = self.bus.sync_read("Torque_Enable", normalize=False, num_retry=1)
                        if any(torque[j] != 0 for j in JOINTS):
                            return False
                        if self.bus.sync_write("Goal_Position", pose, normalize=False) is False:
                            return False
                        if self.bus.sync_read("Goal_Position", normalize=False, num_retry=1) != pose:
                            return False
                        self.arm.read_present()
                        if any(abs(self.arm.present[j] - pose[j]) > g.TPD * 0.5 for j in JOINTS):
                            return False
                    except Exception:
                        return False
                    self._motion_stop_pose = pose, pose["gripper"]
                    anchor = dict(self.arm.anchor)
                    if not self.arm.power_on():
                        return False
                    self.arm.anchor = anchor
                    self.arm._compute_limits()
                    self.governor._initialized = False
                if not self._write_motion_stop(request[1]):
                    if not self.arm.hold_goal_written:
                        self.arm.power_off("unconfirmed stop: torque disabled")
                    return False
                with self._cancel_lock:
                    if self._motion_stop is not request or self.estopped:
                        return False
                    self._unconfirmed_stop = False
                    self._motion_stop = None
                    self._motion_stop_pose = None
                self.governor.anchor_to_command()
            with self._cancel_lock:
                self._hold_pending = None
            self.clear_contact_guard()
            self.governor.release_hold()
            if self.arm.state == "held" and not self.motion_stop_pending:
                self.arm.resume_hold()
            self.governor.step(0.0)
            return True

    def recover_probe_contact(self):
        with self.io_lock:
            if self.estopped:
                return False
            probe_hold = self.governor.state == "HOLD" and self.governor.hold_reason == "contact_guard"
            probe_touch = self.governor.state in ("READY", "TRACKING") and self.last_tool_contact_q is not None
            if not self.record_probe_contact or not (probe_hold or probe_touch):
                return False
            if not self.arm.stop_hold() or self.estopped or not self.arm.resume_hold():
                return False
            self.governor._initialized = False
            return self.release_hold()

    def request_estop(self):
        self._stop_request = object()

    def estop(self):
        self.request_estop()
        if not self.io_lock.acquire(blocking=False):
            return {"ok": False, "state": "ESTOP", "held": False, "error": "estop_stop_pending"}
        try:
            self._tick_locked()
            held = self.governor.estop_latched and not self.governor.stop_pending and self.arm.state == "held"
            result = {"ok": held, "state": "ESTOP", "held": held}
            if not held:
                result.update(error="estop_stop_failed", detail=self.governor.estop_stop_detail or self.arm.message)
            return result
        finally:
            self.io_lock.release()

    def release_estop(self):
        with self.io_lock:
            request = self._stop_request
            if not self.governor.release_estop():
                return False
            self._stop_released = request
            if self.estopped:
                return False
            if getattr(self.arm, "state", None) == "held" and hasattr(self.arm, "resume_hold"):
                self.arm.resume_hold()
            self.governor.step(0.0)
            return True

    def power_off(self, message="힘 꺼짐"):
        with self.io_lock:
            return self.arm.power_off(message)

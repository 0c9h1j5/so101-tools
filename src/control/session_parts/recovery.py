from __future__ import annotations

import math
import os
import threading
import time

import cv2

import so101_gui as g
from control.cartesian import cartesian_move, tick_clearance_guard
from control.gripper import gripper_move
from domain.types import (
    BODY_JOINTS,
    REST_JOINT_DEG,
    JOINTS,
    jsonable,
    strict_finite_float,
)
from safety.governor import STOPPED_STATES
from vision.overlays import compose_views

SAFE_TEMP_MAX = 55.0

class SessionRecoveryMixin:
    def jog(self, joint, delta_deg, observed_t_mono=None):
        with self._motion_lock:
            if self._estopped:
                return {"ok": False, "error": "estop", "outcome": "estop", "blocked": ["estop"]}
            if self._done:
                return {"ok": False, "error": "session_done", "outcome": "session_done", "blocked": ["session_done"]}
            if self._step_idx >= self.max_steps:
                return {"ok": False, "error": "max_steps_reached", "outcome": "max_steps_reached",
                        "blocked": ["max_steps_reached"]}
            if joint == "gripper" and self._drag_locked():
                return {"ok": False, "error": "grasp_active_gripper_locked"}
            if joint not in JOINTS:
                return {"ok": False, "error": "joint_not_allowed", "joint": joint}
            if joint in BODY_JOINTS and self._place_retract_pending():
                return {"ok": False, "error": "grasped_motion_refused", "outcome": "grasped_motion_refused"}
            if joint == "wrist_roll" and (self.flags.closed or (self.flags.picked and not self.flags.placed)):
                return {"ok": False, "error": "grasped_motion_refused", "outcome": "grasped_motion_refused"}
            delta = strict_finite_float(delta_deg)
            if delta is None or delta == 0.0:
                return {"ok": False, "error": "invalid_delta_deg"}
            if abs(delta) > 1.0 + 1e-12:
                return {"ok": False, "error": "delta_exceeds_1deg", "requested_deg": delta, "max_deg": 1.0}
            now = self.clock()
            if observed_t_mono is None:
                return {"ok": False, "error": "observed_t_mono_required"}
            obs_t = strict_finite_float(observed_t_mono)
            if obs_t is None:
                return {"ok": False, "error": "invalid_observed_t_mono"}
            if abs(now - obs_t) > self._obs_max_age_s():
                return {"ok": False, "error": "stale_command_observation"}
            obs = self._last_obs
            if obs is None:
                return {"ok": False, "error": "observation_required"}
            if abs(obs.t_mono - obs_t) > 0.001 or obs.command_epoch != self._stop_epoch:
                return {"ok": False, "error": "stale_command_observation"}
            drag_dependent = (
                (obs.target is not None and obs.target.source == "gui_drag_2cam")
                or (self.operator_drag_target is not None and not self._drag_consumed)
            )
            drag_gen = self._drag_generation
            if drag_dependent and not self._drag_fresh():
                self._expire_drag_state()
                return {"ok": False, "error": "drag_expired", "outcome": "drag_expired"}
            reasons = [reason for reason in self._motion_block_reasons(obs) if reason != "target_missing"]
            if reasons:
                return {"ok": False, "error": "blocked", "reasons": reasons}
            q_deg = self.rig.present_deg()
            cap = min(1.0, self.floor_guard.cmd_delta_limit_deg(q_deg))
            if abs(delta) > cap + 1e-12:
                return {"ok": False, "error": "near_floor_step_limit", "requested_deg": delta, "max_deg": round(cap, 3)}
            tpd = float(g.TPD)
            max_ticks = int(math.floor(cap * tpd + 1e-9))
            ticks = int(round(delta * tpd))
            if ticks == 0:
                return {"ok": False, "error": "tick_rounding_zero", "requested_deg": delta}
            ticks = max(-max_ticks, min(max_ticks, ticks))
            applied_deg = ticks / tpd
            tel = self.rig.governor.telemetry()
            cur = float(q_deg[joint])
            governed = tel.governed_deg.get(joint)
            anchor_deg = self.rig._anchor_deg()[joint]
            cur_anchor = cur - anchor_deg
            if governed is not None and abs(float(governed) - cur_anchor) > 0.05:
                return {"ok": False, "error": "not_settled_at_measured_pose", "governed_deg": float(governed),
                        "measured_deg": round(cur_anchor, 4)}
            present_raw = float(self.rig.arm.present[joint])
            target_raw = present_raw + ticks
            cal = self.rig.arm.cal[joint]
            lo_raw, hi_raw = cal["range_min"], cal["range_max"]
            if hasattr(self.rig.arm, "limits") and joint in self.rig.arm.limits:
                lo_raw = max(lo_raw, float(self.rig.arm.limits[joint][0]))
                hi_raw = min(hi_raw, float(self.rig.arm.limits[joint][1]))
            if target_raw < lo_raw - 1e-9 or target_raw > hi_raw + 1e-9:
                return {"ok": False, "error": "joint_limit", "joint": joint}
            if joint in BODY_JOINTS and (self._vertical_retract_active() or self.flags.closed
                                        or (self.flags.picked and not self.flags.placed)):
                sim_path = self._simulate_path(relative_deltas={joint: applied_deg})
                if not sim_path or len(sim_path) < 2:
                    return {"ok": False, "error": "path_simulation_failed", "outcome": "path_simulation_failed"}
                for q_pt in sim_path[1:]:
                    pt_xyz = tuple(float(v) for v in self.robot_model.fk_pinch_center(q_pt))
                    pt_yaw = float(self.robot_model.world_yaw_deg(q_pt))
                    pt_pitch = float(self.robot_model.pitch_deg(q_pt))
                    ok_gm, gm_outcome = self._authorize_grasped_motion(obs, "jog", pt_xyz, pt_yaw, pt_pitch)
                    if not ok_gm:
                        return {"ok": False, "error": gm_outcome, "outcome": gm_outcome}
            ok_guard, reason = self._guard_targets(relative_deltas={joint: applied_deg})
            if not ok_guard:
                return {"ok": False, "error": "clearance_refused", "detail": reason}
            epoch = obs.command_epoch

            def check_cancel():
                if not (epoch == self._stop_epoch and not self._shutdown_requested
                        and not self._shutdown_in_progress
                        and not self._estopped and self._drag_pending is None):
                    return False
                if drag_dependent and (self._drag_generation != drag_gen or not self._drag_fresh()):
                    return False
                return True

            with self.rig.submission_guard(check_cancel):
                if not check_cancel() or not self.rig.request_relative({joint: applied_deg}):
                    if drag_dependent and not self._drag_fresh():
                        self._expire_drag_state()
                        return {"ok": False, "error": "drag_expired", "outcome": "drag_expired"}
                    return {"ok": False, "error": "governor_rejected"}
            settled = self.rig.settle()
            self.bump_epoch()
            out = {
                "ok": bool(settled),
                "joint": joint,
                "requested_deg": delta,
                "applied_deg": round(applied_deg, 6),
                "ticks": ticks,
                "settled": bool(settled),
                "state": self.rig.telemetry().state,
                "present_ticks": self.rig.present_ticks(),
                "present_deg": self.rig.present_deg(),
            }
            self.history.append({"action": f"jog:{joint}", "outcome": round(applied_deg, 3)})
            return out

    def _recovery_cancelled_by_hold(self, expected_epoch, expected_operator_hold):
        if self._estopped or self.rig._hold_pending is not None:
            return True
        if expected_epoch is not None and self._stop_epoch != expected_epoch:
            return True
        if expected_operator_hold is False and self.rig.governor.operator_hold:
            return True
        return False

    def _check_operator_recovery_ready(self, expected_epoch=None, expected_operator_hold=None):
        if expected_epoch is not None or expected_operator_hold is not None:
            with self.rig._cancel_lock:
                if self._recovery_cancelled_by_hold(expected_epoch, expected_operator_hold):
                    return False, {"ok": False, "outcome": "cancelled_by_hold", "error": "cancelled_by_hold"}, False, ""
        if self._estopped:
            return False, {"ok": False, "outcome": "estop", "error": "estop"}, False, ""
        if self.rig._hold_pending is not None:
            return False, {"ok": False, "outcome": "cancelled_by_hold", "error": "cancelled_by_hold"}, False, ""
        if self._shutdown_requested or self._shutdown_in_progress:
            return False, {"ok": False, "outcome": "shutdown_requested", "error": "shutdown_requested"}, False, ""
        if self.rig.arm is None or self.rig.arm.state not in ("on", "held") or self.rig.arm.anchor is None:
            return False, {"ok": False, "outcome": "arm_off", "error": "arm_off"}, False, ""
        if self.rig.contact_guard_joint is not None:
            return False, {"ok": False, "outcome": "contact_guard", "error": "contact_guard"}, False, ""
        max_temp = self.rig.max_temp()
        if max_temp is not None and max_temp > SAFE_TEMP_MAX:
            return False, {"ok": False, "outcome": f"over_temp:{max_temp}", "error": f"over_temp:{max_temp}"}, False, ""
        if self.floor_guard is None or not self.floor_guard.ready or self.clearance_config is None:
            return False, {"ok": False, "outcome": "floor_uncalibrated", "error": "floor_uncalibrated"}, False, ""
        tel = self.rig.telemetry()
        if tel.state == "TRACKING":
            return False, {"ok": False, "outcome": "motion_active", "error": "motion_active"}, False, ""
        was_held = False
        held_reason = ""
        if tel.state in STOPPED_STATES:
            if tel.state == "HOLD" and self.rig.governor.operator_hold:
                was_held = True
                held_reason = tel.hold_reason or "operator_hold"
            else:
                err = f"state:{tel.state}:{tel.hold_reason}"
                return False, {"ok": False, "outcome": err, "error": err}, False, ""
        elif self.rig.arm.state != "on":
            return False, {"ok": False, "outcome": "arm_off", "error": "arm_off"}, False, ""
        return True, None, was_held, held_reason

    def _begin_operator_recovery(self, expected_epoch, expected_operator_hold, was_held):
        with self._stop_lock, self.rig.io_lock:
            with self.rig._cancel_lock:
                if self._recovery_cancelled_by_hold(expected_epoch, expected_operator_hold):
                    return None, False, {"ok": False, "outcome": "cancelled_by_hold", "error": "cancelled_by_hold"}
                self._stop_epoch += 1
                epoch = self._stop_epoch
            if was_held:
                if not self.rig.release_hold():
                    return None, False, {"ok": False, "outcome": "hold_release_failed", "error": "hold_release_failed"}
                with self.rig._cancel_lock:
                    cancelled = (
                        self._stop_epoch != epoch
                        or self.rig._hold_pending is not None
                        or self._estopped
                    )
                if cancelled:
                    if not self._estopped and not self.rig.governor.operator_hold:
                        try:
                            self.rig.hold("operator_hold", operator=True)
                        except Exception:
                            pass
                    return None, False, {"ok": False, "outcome": "cancelled_by_hold", "error": "cancelled_by_hold"}
                return epoch, True, None
            return epoch, False, None

    def operator_manual_open(self, expected_epoch=None, *, step_deg=None, expected_operator_hold=None):
        if not self._motion_lock.acquire(timeout=0.35):
            return {"ok": False, "outcome": "motion_active", "error": "motion_active"}
        released_hold = False
        held_reason = ""
        try:
            ok_ready, err_res, was_held, held_reason = self._check_operator_recovery_ready(
                expected_epoch=expected_epoch,
                expected_operator_hold=expected_operator_hold,
            )
            if not ok_ready:
                return err_res
            epoch, released_hold, begin_err = self._begin_operator_recovery(
                expected_epoch, expected_operator_hold, was_held,
            )
            if begin_err is not None:
                return begin_err
            fast_open = step_deg is None and self.mode == "real"
            cfg = self.rig.governor.cfg
            saved_cfg = (cfg.v_max_deg_s, cfg.a_max_deg_s2, cfg.max_step_deg, cfg.max_cmd_delta_deg)
            open_step = (
                min(15.0, max(0.25, float(saved_cfg[3])))
                if fast_open
                else max(0.25, min(3.0, min(float(self.step_deg), 1.5 if step_deg is None else float(step_deg))))
            )

            def cancel_check():
                return (epoch == self._stop_epoch and not self._shutdown_requested
                        and not self._shutdown_in_progress and not self._estopped
                        and self.rig._hold_pending is None and not self.rig.governor.operator_hold)

            open_droop = float(getattr(self, "droop_reserve_deg", 2.4))
            try:
                if fast_open:
                    cfg.v_max_deg_s = min(float(saved_cfg[0]), 15.0)
                    cfg.a_max_deg_s2 = min(float(saved_cfg[1]), 40.0)
                    cfg.max_step_deg = min(float(saved_cfg[2]), 0.30)
                    cfg.max_cmd_delta_deg = min(float(saved_cfg[3]), 15.0)
                with self.rig.submission_guard(cancel_check):
                    res = gripper_move(
                        self.rig,
                        "open",
                        floor_guard=self.floor_guard,
                        clearance_config=self.clearance_config,
                        guard=lambda t: self._guard(t, droop_deg=open_droop, directional=True),
                        step_deg=open_step,
                        robot_model=self.robot_model,
                        guard_step=lambda _: cancel_check(),
                        droop_deg=open_droop,
                    )
            finally:
                if fast_open:
                    cfg.v_max_deg_s, cfg.a_max_deg_s2, cfg.max_step_deg, cfg.max_cmd_delta_deg = saved_cfg
            still_loaded = self._contact_present() or self._has_encoder_grip_load()
            if res.get("ok") and not still_loaded:
                self.flags.reset_all()
                self._grasp_uncertain = False
                self._pickup_id = None
                self._picked_label = None
                self._initial_object_z_m = None
                self._target_radius = None
                self._target_opening_deg = None
                self._held_offset = None
                self._close_pinch_z_m = None
                self._pickup_pinch_xyz_m = None
                self._pickup_yaw_deg = None
                self._place_release_xyz_m = None
                self._place_release_yaw_deg = None
                self._lift_stalled_steps = 0
                self._retract_stalled_steps = 0
                self._retract_stalled = False
                self._clear_pickup_desk_spot()
                self.rig.gripper_contact = False
                self._done = False
                self._step_idx = 0
                self.bump_epoch()
                self.history.append({"action": "operator_manual_open", "outcome": "manual_open_complete"})
                return {"ok": True, "outcome": "manual_open_complete", "result": res}
            self._grasp_uncertain = True
            self.flags.closed = True
            if still_loaded:
                self.rig.gripper_contact = True
            self.bump_epoch()
            outcome = "manual_open_load_remaining" if res.get("ok") else str(res.get("outcome") or "manual_open_failed")
            self.history.append({"action": "operator_manual_open", "outcome": outcome})
            return {"ok": False, "outcome": outcome, "error": outcome, "result": res}
        finally:
            if released_hold and not self._estopped and not self.rig.governor.operator_hold:
                try:
                    self.rig.hold(held_reason, operator=True)
                except Exception:
                    pass
            self._motion_lock.release()

    def operator_return_rest(self, expected_epoch=None, *, step_deg=None, expected_operator_hold=None):
        if not self._motion_lock.acquire(timeout=0.35):
            return {"ok": False, "outcome": "motion_active", "error": "motion_active"}
        released_hold = False
        held_reason = ""
        try:
            ok_ready, err_res, was_held, held_reason = self._check_operator_recovery_ready(
                expected_epoch=expected_epoch,
                expected_operator_hold=expected_operator_hold,
            )
            if not ok_ready:
                return err_res
            if (self.flags.closed or self.flags.picked or self._contact_present()
                    or self._has_encoder_grip_load() or self._grasp_uncertain):
                return {
                    "ok": False,
                    "outcome": "release_object_first",
                    "error": "먼저 수동 열기로 물체를 풀어 주세요",
                }
            epoch, released_hold, begin_err = self._begin_operator_recovery(
                expected_epoch, expected_operator_hold, was_held,
            )
            if begin_err is not None:
                return begin_err
            fast_rest = step_deg is None and self.mode == "real"
            cfg = self.rig.governor.cfg
            saved_cfg = (cfg.v_max_deg_s, cfg.a_max_deg_s2, cfg.max_step_deg, cfg.max_cmd_delta_deg)
            move_step = (
                min(15.0, max(0.25, float(saved_cfg[3])))
                if fast_rest
                else max(0.25, min(3.0, min(float(self.step_deg), 1.5 if step_deg is None else float(step_deg))))
            )

            def cancel_check():
                return (epoch == self._stop_epoch and not self._shutdown_requested
                        and not self._shutdown_in_progress and not self._estopped
                        and self.rig._hold_pending is None and not self.rig.governor.operator_hold)

            rest_droop = self.droop_reserve_deg
            live_guard = tick_clearance_guard(self.rig, self.clearance_config, self.robot_model, rest_droop)

            def rest_guard_step(deltas):
                return cancel_check() and self._guard_targets(
                    relative_deltas=deltas, droop_deg=rest_droop, directional=True,
                )[0]

            rest_goal = self.rig.rest_joint_deg(robot_model=self.robot_model)
            try:
                if fast_rest:
                    cfg.v_max_deg_s = min(float(saved_cfg[0]), 15.0)
                    cfg.a_max_deg_s2 = min(float(saved_cfg[1]), 40.0)
                    cfg.max_step_deg = min(float(saved_cfg[2]), 0.30)
                    cfg.max_cmd_delta_deg = min(float(saved_cfg[3]), 15.0)
                with self.rig.submission_guard(cancel_check):
                    if fast_rest and self.floor_guard is not None and self.floor_guard.ready:
                        q_cur = self.rig.present_deg()
                        cur_p = self.robot_model.fk_pinch_center(q_cur)
                        lift_z = float(self.floor_guard.floor.z_m) + 0.070
                        if float(cur_p[2]) < lift_z:
                            cur_yaw = float(self.robot_model.world_yaw_deg(q_cur))
                            cur_pitch = float(self.robot_model.pitch_deg(q_cur))
                            cartesian_move(
                                self.rig, (float(cur_p[0]), float(cur_p[1]), lift_z),
                                yaw_deg=cur_yaw, pitch_deg=cur_pitch,
                                floor_guard=self.floor_guard, clearance_config=self.clearance_config,
                                guard=lambda t: self._guard(t, droop_deg=rest_droop, directional=True),
                                step_deg=3.0, robot_model=self.robot_model,
                                guard_step=lambda _: cancel_check(), droop_deg=rest_droop, directional_droop=True,
                            )
                    reached = self.rig.move_abs_deg(
                        rest_goal,
                        step_deg=move_step,
                        guard_step=rest_guard_step,
                        tick_guard=live_guard,
                        synchronized=fast_rest,
                    )
            finally:
                if fast_rest:
                    cfg.v_max_deg_s, cfg.a_max_deg_s2, cfg.max_step_deg, cfg.max_cmd_delta_deg = saved_cfg
            cur = self.rig.present_deg()
            at_rest = bool(reached) and all(
                abs(float(cur[j]) - float(rest_goal[j])) <= 3.0 for j in BODY_JOINTS
            )
            self.bump_epoch()
            if at_rest:
                self.history.append({"action": "operator_return_rest", "outcome": "returned_to_rest"})
                return {"ok": True, "outcome": "returned_to_rest", "present_deg": cur}
            self.history.append({"action": "operator_return_rest", "outcome": "return_rest_failed"})
            failure = self.rig.last_move_failure
            err_msg = f"return_rest_failed:{failure}" if failure else "return_rest_failed"
            return {
                "ok": False,
                "outcome": "return_rest_failed",
                "error": err_msg,
                "motion_failure": failure,
            }
        finally:
            if released_hold and not self._estopped and not self.rig.governor.operator_hold:
                try:
                    self.rig.hold(held_reason, operator=True)
                except Exception:
                    pass
            self._motion_lock.release()

    def make_step_loop(self, timeout=None, failure_limit=3, on_recovery=None):
        from policy.loop import AsyncStepLoop

        session = self
        if timeout is None:
            loop_timeout = self._policy_max_wait_s()
        else:
            loop_timeout = strict_finite_float(timeout)
            if loop_timeout is None or loop_timeout <= 0.0:
                raise ValueError("timeout must be a positive finite number")
        if isinstance(failure_limit, bool) or not isinstance(failure_limit, int) or failure_limit < 1 or failure_limit > 10 ** 9:
            raise ValueError("failure_limit must be a positive integer")

        class _Policy:
            def decide(self, state):
                images = session._policy_images_for_id(state["observation_id"])
                decision = session.policy.decide(state, images)
                return session._validate_policy_decision(decision, state["observation_id"])

        def observe():
            nonlocal epoch
            with session._motion_lock:
                epoch = session._stop_epoch
                obs = session.observe()
                return session.build_policy_state(obs)

        epoch = session._stop_epoch

        def execute(decision):
            if epoch != session._stop_epoch or session._estopped:
                return {"ok": False, "executed": False, "outcome": "estop"}
            action = getattr(decision, "action", None)
            if action not in (None, "hold", "estop") and (
                session.mode == "real" or session._requires_target_refresh(decision)
            ):
                return session.execute_refreshed_action(decision)
            return session.execute_action(decision)

        def recovery(event):
            if (isinstance(event, dict) and event.get("event") in ("stopped", "recovery_required")
                    and event.get("reason") not in ("auto_stopped", "target_replaced", "target_cleared", "mode_changed", "operator_hold")):
                try:
                    session.hold("loop:" + str(event.get("reason") or "recovery"))
                except Exception:
                    pass
            if on_recovery is not None:
                on_recovery(event)

        return AsyncStepLoop(observe, _Policy(), execute, timeout=loop_timeout,
                             failure_limit=failure_limit, on_recovery=recovery)

    def request_hold(self, reason="hold", *, operator=True):
        with self.rig._cancel_lock:
            self._stop_epoch += 1
            self.rig._hold_pending = (str(reason), bool(operator))
            return self._stop_epoch

    def apply_hold(self, reason="hold", *, operator=True):
        with self._stop_lock:
            self.rig.hold(reason, operator=operator)
            return {"ok": True, "state": self.rig.telemetry().state, "reason": reason}

    def hold(self, reason="hold"):
        self.request_hold(reason, operator=True)
        return self.apply_hold(reason, operator=True)

    def release_hold(self):
        if self.rig.estopped:
            return {"ok": False, "state": "ESTOP", "blocked": ["estop"]}
        if not self._motion_lock.acquire(blocking=False):
            return {"ok": False, "state": self.rig.telemetry().state, "blocked": ["moving"]}
        try:
            with self._stop_lock:
                ok = self.rig.release_hold()
                state = self.rig.telemetry().state
                if self.rig.estopped:
                    return {"ok": False, "state": "ESTOP", "blocked": ["estop"]}
                if not ok:
                    return {"ok": False, "state": state, "blocked": [self.rig.telemetry().hold_reason or state.lower()]}
                if state != "READY":
                    return {"ok": False, "state": state,
                            "blocked": ["moving" if state == "TRACKING" else state.lower()]}
                if not self._has_encoder_grip_load() and not self.flags.closed and not self.flags.picked:
                    self._grasp_uncertain = False
                self.bump_epoch()
                return {"ok": True, "state": state}
        finally:
            self._motion_lock.release()

    @property
    def _estopped(self):
        return self.rig.estopped

    def estop(self):
        self.rig.request_estop()
        self.bump_epoch()
        return self.rig.estop()

    def release_estop(self):
        with self._motion_lock, self._stop_lock, self.rig.io_lock:
            if not self.rig.release_estop():
                return {"ok": False, "error": "not_estopped"}
            if self.rig.arm.state != "on":
                if not self.rig.arm.power_on():
                    return {"ok": False, "error": "power_on_failed", "detail": self.rig.arm.message}
            self.bump_epoch()
            return {"ok": True, "state": self.rig.telemetry().state}

    def shutdown(self):
        with self.rig._cancel_lock:
            self._shutdown_in_progress = True
            self._stop_epoch += 1
        try:
            with self._motion_lock:
                at_rest = self.rig.mode != "real" or self.rig.arm.state == "off"
                try:
                    if self.rig.estopped or self.rig.governor.operator_hold:
                        return {"ok": False, "state": self.rig.telemetry().state,
                                "torque_enabled": self.rig.status()["torque_enabled"], "error": "stop_latched"}
                    if self.rig.mode == "real" and (self.flags.closed or self._contact_present() or self._grasp_uncertain or self._has_encoder_grip_load()):
                        return {"ok": False, "state": self.rig.telemetry().state,
                                "torque_enabled": self.rig.status()["torque_enabled"], "error": "holding_object"}
                    if self.rig.mode == "real" and self.rig.arm.state == "on":
                        if self.floor_guard is not None and self.floor_guard.ready:
                            q_cur = self.rig.present_deg()
                            cur_p = self.robot_model.fk_pinch_center(q_cur)
                            lift_z = float(self.floor_guard.floor.z_m) + 0.070
                            if float(cur_p[2]) < lift_z:
                                cartesian_move(
                                    self.rig, (float(cur_p[0]), float(cur_p[1]), lift_z),
                                    yaw_deg=float(self.robot_model.world_yaw_deg(q_cur)),
                                    pitch_deg=float(self.robot_model.pitch_deg(q_cur)),
                                    floor_guard=self.floor_guard, clearance_config=self.clearance_config,
                                    guard=lambda t: self._guard(t, droop_deg=self.droop_reserve_deg, directional=True),
                                    step_deg=3.0, robot_model=self.robot_model,
                                    droop_deg=self.droop_reserve_deg, directional_droop=True,
                                )
                        rest_goal = self.rig.rest_joint_deg(robot_model=self.robot_model)
                        reached = self.rig.move_abs_deg(
                            rest_goal, step_deg=3.0,
                            guard_step=lambda deltas: self._guard_targets(relative_deltas=deltas)[0],
                            synchronized=True,
                        )
                        cur = self.rig.present_deg()
                        at_rest = reached and all(abs(float(cur[j]) - float(rest_goal[j])) <= 3.0
                                                  for j in BODY_JOINTS)
                    if at_rest and self.rig.power_off("session shutdown (rest pose)"):
                        self._shutdown_requested = True
                        return {"ok": True, "state": "SHUTDOWN", "torque_enabled": False}
                except Exception as exc:
                    self.last_error = f"shutdown:{type(exc).__name__}:{exc}"
                return {"ok": False, "state": self.rig.telemetry().state, "torque_enabled": self.rig.status()["torque_enabled"],
                        "error": "torque_off_failed" if at_rest else "rest_not_reached"}
        finally:
            with self.rig._cancel_lock:
                self._shutdown_in_progress = False

    def tick(self, dt=None):
        if self.mode == "real" and self.camera is not None:
            healthy = getattr(self.camera, "is_healthy", None)
            if healthy is not None:
                self.rig.governor.mark_camera_healthy(healthy())
        if not self.rig._tick_driver.acquire(blocking=False):
            return self.rig.telemetry()
        try:
            tel = self.rig.tick(dt)
            self._last_tick_t = self.clock()
            return tel
        finally:
            self.rig._tick_driver.release()

    def start_tick(self, hz=50.0):
        hz_val = strict_finite_float(hz)
        if hz_val is None or hz_val <= 0.0:
            raise ValueError("hz must be a positive finite number")
        if self._tick_thread is not None and self._tick_thread.is_alive():
            return
        self._tick_stop.clear()

        def loop():
            period = 1.0 / max(1.0, hz_val)
            while not self._tick_stop.is_set():
                started = time.monotonic()
                try:
                    self.tick()
                except Exception as exc:
                    self.last_error = f"tick:{type(exc).__name__}:{exc}"
                    try:
                        self.rig.hold("internal_error", operator=False)
                    except Exception:
                        pass
                left = period - (time.monotonic() - started)
                if left > 0:
                    time.sleep(left)

        self._tick_thread = threading.Thread(target=loop, name="GraspTick", daemon=True)
        self._tick_thread.start()

    def stop_tick(self):
        self._tick_stop.set()
        if self._tick_thread is not None:
            self._tick_thread.join(timeout=3.0)
            self._tick_thread = None

    def status(self):
        with self.lock:
            rig_status = self.rig.status()
            obs = self._last_obs
            q_deg = obs.q_deg if obs is not None else None
            return jsonable({
                "ok": True,
                "mode": self.mode,
                "simulation_metrics": self.mujoco_env.metrics() if self.mujoco_env is not None else None,
                "policy": self.policy_name,
                "target_spec": self.target_spec.describe(),
                "state": rig_status["state"],
                "hold_reason": rig_status["hold_reason"],
                "arm_state": rig_status["arm_state"],
                "torque_enabled": rig_status["torque_enabled"],
                "temps": rig_status["temps"],
                "max_temp_c": rig_status["max_temp_c"],
                "temp_glitches": rig_status["temp_glitches"],
                "stalls": rig_status["stalls"],
                "grip_stalls": rig_status["grip_stalls"],
                "contact_guard_joint": rig_status["contact_guard_joint"],
                "calibration": {
                    "loaded": bool(self.calibration_valid),
                    "metrics": self.calibration_metrics,
                },
                "floor": None if self.floor_guard.floor is None else self.floor_guard.floor.to_dict(),
                "clearance": self.floor_guard.to_dict(q_deg) if q_deg is not None else self.floor_guard.to_dict(),
                "last_clearance_verdict": None if self.last_clearance_verdict is None else self.last_clearance_verdict.to_dict(),
                "target": None if obs is None or obs.target is None else obs.target.to_dict(),
                "cameras": None if obs is None else obs.cameras,
                "ir": None if obs is None else {k: obs.ir.get(k) for k in (
                    "available", "valid", "status", "observation_valid", "brightness_status", "frame_stale",
                    "frame_id", "age_s", "reason")},
                "markerless": None if obs is None else obs.markerless,
                "ir_view": {"available": self._last_ir_frame is not None, "projection": self.p_ir is not None},
                "target_info": dict(self._last_target_info),
                "observation": None if obs is None else {
                    "id": obs.observation_id, "t_mono": obs.t_mono, "valid": obs.valid, "reasons": obs.reasons,
                    "drift_detected": obs.drift_detected, "drift_error_px": self._last_drift_err_px,
                },
                "step_index": self._step_idx,
                "max_steps": self.max_steps,
                "done": self._done,
                "flags": self.flags.to_dict(),
                "last_decision": None if self._last_decision is None else {
                    "action": self._last_decision.action, "confidence": self._last_decision.confidence,
                    "reason": self._last_decision.reason, "observation_id": self._last_decision.observation_id},
                "last_outcome": self._last_outcome,
                "history": list(self.history[-10:]),
                "block_reasons": self._motion_block_reasons(obs),
                "estopped": self._estopped,
                "telemetry": rig_status["telemetry"],
            })

    def snapshot(self, overlay=True):
        with self._observe_lock:
            views = self.view_frames(grid=True)
            obs = self._last_obs
        if not views:
            return {"ok": False, "error": "no_frame"}
        if overlay:
            views = {cid: self._annotate(img, cid, obs) for cid, img in views.items()}
        combo = compose_views(views, grid=False, tile_w=480, tile_h=360)
        snap_dir = os.path.join(self.out_dir, "snapshots")
        os.makedirs(snap_dir, exist_ok=True)
        path = os.path.join(snap_dir, f"snapshot_{os.getpid()}_{int(time.time() * 1000)}.png")
        if not cv2.imwrite(path, combo):
            return {"ok": False, "error": "snapshot_write_failed"}
        return {"ok": True, "snapshot_path": path, "views": list(views)}

    def close(self):
        with self.lock:
            if self._closed:
                return
            self._closed = True
        if self.mode == "real" and self.rig.arm is not None and self.rig.arm.state == "on":
            try:
                self.shutdown()
            except Exception:
                pass
        self.stop_tick()
        try:
            if self.mode == "real" and (self.flags.closed or self._contact_present() or self._grasp_uncertain or self._has_encoder_grip_load()):
                self.rig.hold("close_while_holding_object", operator=True)
            try:
                self.rig.close(park_rest=False)
            except TypeError:
                self.rig.close()
        except Exception:
            pass
        if self.camera is not None:
            try:
                if hasattr(self.camera, "close"):
                    self.camera.close()
            except Exception:
                pass
        if self.ir_source is not None:
            try:
                self.ir_source.close()
            except Exception:
                pass
        if self.mujoco_env is not None:
            self.mujoco_env.close()

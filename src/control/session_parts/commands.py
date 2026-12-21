from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from control.cartesian import cartesian_move
from control.gripper import gripper_limits_deg, gripper_move
from control.rig import SETTLE_TOL_DEG
from domain.types import TargetObservation, finite_float, finite_vec3
from vision.tracking_parts import DESK_CONFIRM_MAX_AGE_S, STEREO_CONTINUITY_MAX_AGE_S

CLOSE_SQUEEZE_MAX_AGE_S = 5.0
CLOSE_SQUEEZE_MAX_TRAVEL_DEG = 7.0

class SessionCommandsMixin:
    def _execute_command(self, decision, obs):
        action = decision.action
        q_now = obs.q_deg
        before_retract_z = None
        epoch = obs.command_epoch if obs.command_epoch is not None else self._stop_epoch
        if self._drag_pending is not None:
            return {"ok": False, "outcome": "drag_pending"}
        drag_dependent = (
            (obs.target is not None and obs.target.source == "gui_drag_2cam")
            or (self.operator_drag_target is not None and not self._drag_consumed)
        )
        drag_gen = self._drag_generation
        if drag_dependent and not self._drag_fresh():
            self._expire_drag_state()
            return {"ok": False, "outcome": "drag_expired"}
        drag_command = drag_dependent and (
            action in ("move_to", "move_toward_target", "move_delta", "lower")
            or (action == "gripper" and decision.gripper == "close")
        )
        if drag_command and not self._drag_evidence_matches(obs.target):
            return {"ok": False, "outcome": "target_missing"}
        if action != "hold" and (epoch != self._stop_epoch or self._estopped):
            return {"ok": False, "outcome": "observation_invalidated"}
        if self._drag_expired_latch:
            return {"ok": False, "outcome": "drag_expired"}
        if self.flags.placed and self.flags.retracted and action == "raise":
            return {"ok": False, "outcome": "already_retracted"}

        close_target = self.effective_target(obs) if action == "gripper" and decision.gripper == "close" else None
        close_uses_drag = (
            close_target is not None
            and close_target.source == "gui_drag_2cam"
        )
        close_evidence = obs if close_target is not None and close_target.kind in ("pen", "object") else None
        close_pair = self._close_capture_pair(obs) if close_evidence is not None else None
        close_start_pinch = self.robot_model.fk_pinch_center(q_now) if close_evidence is not None else None
        close_inside_jaws = False
        squeeze_frame = None
        squeeze_started = None
        squeeze_travel = 0.0
        close_refusal = None
        open_needs_support = self._placement_open_requested(decision)
        open_evidence = {
            "obs": obs,
            "sim_ok": True if open_needs_support else None,
        }
        initial_gripper_target = self.rig.governor.telemetry().target_deg.get("gripper", 0.0) if open_needs_support else None
        open_not_ready = False

        def refresh_open_evidence(deltas=None):
            if not open_needs_support:
                return True
            if self.mode == "real":
                if self.support_reader is None:
                    cur_obs = open_evidence["obs"]
                    cur_cap = None if cur_obs is None else finite_float(cur_obs.captured_monotonic)
                    frame_is_fresh = cur_cap is not None and 0.0 <= self.clock() - cur_cap <= self._obs_max_age_s()
                    if frame_is_fresh and (deltas is None or self.camera is None):
                        return self._real_sensorless_place_ready(cur_obs, q_deg=self.rig.present_deg())
                    if self.camera is not None:
                        fresh = self.observe()
                        if self._real_sensorless_place_ready(fresh, q_deg=self.rig.present_deg()):
                            open_evidence["obs"] = fresh
                            return True
                    open_evidence["obs"] = None
                    return False
                cur_obs = open_evidence["obs"]
                now_ev = self.clock()
                need_obs = cur_obs is None
                if not need_obs:
                    cur_cap = finite_float(cur_obs.captured_monotonic)
                    cur_tgt = None if cur_obs.target is None else finite_float(cur_obs.target.t_mono)
                    if (cur_cap is None or cur_tgt is None
                            or not 0.0 <= now_ev - cur_cap <= 0.1
                            or not 0.0 <= now_ev - cur_tgt <= 0.1):
                        need_obs = True
                if need_obs and self.camera is not None:
                    fresh = self.observe()
                    if self._real_place_supported(fresh, 0.005):
                        open_evidence["obs"] = fresh
                        return True
                    open_evidence["obs"] = None
                    return False
                try:
                    proof = self.support_reader()
                except Exception:
                    open_evidence["obs"] = None
                    return False
                if cur_obs is not None:
                    candidate = replace(cur_obs, support=proof)
                    if self._real_place_supported(candidate, 0.005):
                        open_evidence["obs"] = candidate
                        return True
                open_evidence["obs"] = None
                return False
            if self.mujoco_env is not None:
                ok_sim = self._sim_place_supported(self.mujoco_env.metrics(), 0.004)
                open_evidence["sim_ok"] = ok_sim
                return ok_sim
            open_evidence["sim_ok"] = self.mode == "dry_run"
            return open_evidence["sim_ok"]

        def open_support_still_valid():
            nonlocal open_not_ready
            if not open_needs_support:
                return True
            if open_not_ready:
                return False
            if self.mode == "real":
                ev_obs = open_evidence["obs"]
                try:
                    q_measured = self.rig.present_deg()
                except Exception:
                    open_not_ready = True
                    return False
                if self.support_reader is None:
                    ready = self._at_place_pose(q_measured, sensorless=True)
                else:
                    ready = (ev_obs is not None and self._real_place_supported(ev_obs, 0.005)
                             and self._at_place_pose(q_measured, sensorless=False))
            elif self.mujoco_env is not None:
                ready = bool(open_evidence["sim_ok"])
            else:
                ready = self.mode == "dry_run"
            target_gripper = self.rig.governor.telemetry().target_deg.get("gripper", 0.0)
            if target_gripper <= initial_gripper_target and not self._contact_present():
                ready = False
            open_not_ready |= not ready
            return ready

        def prepare_open_step(deltas):
            nonlocal open_not_ready
            if not refresh_open_evidence(deltas) or not open_support_still_valid():
                open_not_ready = True
                return False
            return True

        def squeeze_valid(fresh):
            previous = close_evidence.target
            stereo_at = previous.stereo_confirmed_t_mono
            now = self.clock()
            max_age = 20.0 if self.mode == "real" else CLOSE_SQUEEZE_MAX_AGE_S
            stereo_ok = (self.mode == "real") or (
                stereo_at is not None and 0 <= now - stereo_at < STEREO_CONTINUITY_MAX_AGE_S
                and (previous.source != "desk_plane_confirmed" or now - stereo_at <= DESK_CONFIRM_MAX_AGE_S)
            )
            return (self._close_capture_pair(fresh) is not None
                    and not (set(fresh.reasons) - {"target_missing", "drag_locked"})
                    and previous.selection_generation == self._drag_generation
                    and previous.calibration_version == self._calibration_version
                    and stereo_ok
                    and 0 <= now - squeeze_started <= max_age
                    and self._sim_target_enclosed(fresh, close_target, close_start_pinch))

        def prepare_close_step(deltas):
            nonlocal close_evidence, close_pair, close_inside_jaws, close_refusal
            nonlocal squeeze_frame, squeeze_started, squeeze_travel
            fresh = self.observe(close_increment=True, enclosed_squeeze=squeeze_frame is not None)
            current = fresh.target
            pair = self._close_capture_pair(fresh)
            if (pair is None or close_pair is None or not all(
                seq > old_seq and at > old_at for (seq, at), (old_seq, old_at) in zip(pair, close_pair)
            )):
                close_refusal = "close_target_unconfirmed"
                return False
            close_refusal = self._close_evidence_refusal(fresh, current)
            if close_refusal is not None:
                if current is not None or not deltas:
                    return False
                if squeeze_started is None:
                    last_confirmed = close_evidence.captured_monotonic
                    if not close_inside_jaws or not 0 <= self.clock() - last_confirmed < DESK_CONFIRM_MAX_AGE_S:
                        return False
                    squeeze_started = last_confirmed
                travel = -deltas.get("gripper", 0.0)
                max_travel = 25.0 if self.mode == "real" else CLOSE_SQUEEZE_MAX_TRAVEL_DEG
                if not 0 < travel <= max_travel - squeeze_travel or not squeeze_valid(fresh):
                    return False
                squeeze_travel += travel
                squeeze_frame = fresh
            elif ((current.source == "gui_drag_2cam") != close_uses_drag or current.label != close_target.label
                  or current.selection_generation != close_target.selection_generation
                  or current.calibration_version != close_target.calibration_version
                  or (
                      (math.dist(current.xyz_m, close_target.xyz_m) > 0.015
                       or abs(float(current.xyz_m[2]) - float(close_target.xyz_m[2])) > 0.008
                       or math.dist(current.xyz_m[:2], close_start_pinch[:2]) > 0.025
                       or abs((current.yaw_deg - close_target.yaw_deg + 90.0) % 180.0 - 90.0) > 15.0)
                      if (self.mode == "real" and close_uses_drag)
                      else (math.dist(current.xyz_m, close_target.xyz_m) > 0.005
                            or abs((current.yaw_deg - close_target.yaw_deg + 90.0) % 180.0 - 90.0) > 8.0)
                  )):
                close_refusal = "close_target_changed"
                return False
            else:
                close_evidence = fresh
                close_inside_jaws = self._sim_target_enclosed(fresh, close_target, close_start_pinch)
                squeeze_frame = None
                if self.mode == "real":
                    squeeze_started = None
                    squeeze_travel = 0.0
                elif squeeze_started is not None and deltas:
                    squeeze_travel += max(0.0, -deltas.get("gripper", 0.0))
            close_refusal = None
            close_pair = pair
            return True

        def cancel_check():
            if not (epoch == self._stop_epoch and not self._shutdown_requested
                    and not self._shutdown_in_progress
                    and not self._estopped and self._drag_pending is None):
                return False
            if drag_dependent and (self._drag_generation != drag_gen or (
                not (self.mode == "real" and close_evidence is not None) and not self._drag_fresh()
            )):
                return False
            if drag_command and squeeze_frame is None and not (self.mode == "real" and close_evidence is not None) and not self._drag_evidence_matches(obs.target):
                return False
            if open_needs_support and not open_support_still_valid():
                return False
            if action == "clear_view" and (self.flags.closed or not self.flags.placed or not self.flags.retracted
                                           or self._contact_present() or self._has_encoder_grip_load()):
                return False
            if squeeze_frame is not None:
                return squeeze_valid(squeeze_frame)
            if close_evidence is not None and self.mode != "real" and self._close_evidence_refusal(close_evidence, close_evidence.target):
                return False
            return True

        directional = self.mode == "real" and (action in ("move_to", "move_toward_target", "move_delta", "raise", "lower", "gripper"))
        cmd_droop = float(getattr(self, "droop_reserve_deg", 2.4))

        def guard(targets):
            return self._guard(targets, droop_deg=cmd_droop, directional=directional) and (open_needs_support or guard_step(None))

        def guard_step(_):
            return cancel_check()

        common = dict(floor_guard=self.floor_guard, clearance_config=self.clearance_config,
                      guard=guard, step_deg=self.step_deg, robot_model=self.robot_model, guard_step=guard_step,
                      droop_deg=cmd_droop, directional_droop=directional)
        release_tick_refused = False

        def release_motion_guard(measured):
            nonlocal release_tick_refused
            phase_ok = self.flags.retracted if action == "clear_view" else self._place_retract_pending()
            release_tick_refused |= not (phase_ok and self.flags.placed and not self.flags.closed
                                         and self._release_is_unloaded(measured))
            return not release_tick_refused

        def aligned_eraser_approach(point, target, *, lowering=False):
            if (target is None or (target.label or "").casefold() != "eraser" or self.flags.closed
                    or not self.floor_guard.ready or target.grasp_point_m is None
                    or (not lowering and np.linalg.norm(np.asarray(point) - np.asarray(target.grasp_point_m)) > 0.001)):
                return point, common
            pinch = self.robot_model.fk_pinch_center(q_now)
            hover_offset = 0.015 if self.mode == "real" else 0.010
            hover_z = max(self.floor_guard.floor.z_m + 0.045, float(target.grasp_point_m[2]) + hover_offset)
            rectangular = target.length_m is not None and target.height_m is not None
            xy_tol = self._mode_strategy.xy_tol_m(rectangular)
            vertical_limit = 0.012 if self.mode == "real" else 0.002
            misaligned = math.dist(pinch[:2], point[:2]) > xy_tol
            if misaligned and rectangular and pinch[2] < hover_z:
                return (*pinch[:2], hover_z + 0.002), dict(common, vertical_xy=pinch[:2], vertical_limit_m=vertical_limit)
            if misaligned and pinch[2] >= hover_z - 0.002:
                return (point[0], point[1], max(hover_z + 0.002, min(float(pinch[2]), hover_z + 0.006))), common
            if rectangular and not misaligned and point[2] < hover_z:
                return point, dict(common, step_deg=min(self.step_deg, 0.75), vertical_xy=point[:2], vertical_limit_m=vertical_limit)
            if pinch[2] <= float(point[2]) + 0.020:
                return point, dict(common, step_deg=min(self.step_deg, 0.75))
            return point, common

        cur = None
        if action == "set_target":
            return self._cmd_set_target(decision)
        if action in ("move_to", "move_toward_target", "move_delta", "raise", "lower", "clear_view") and decision.gripper is not None:
            return {"ok": False, "outcome": "combined_motion_and_gripper_refused"}
        if action == "clear_view":
            res = self._cmd_clear_view(obs, cancel_check, release_motion_guard, common)
            if not res.get("ok") and res.get("outcome") == "clear_view_refused":
                return res
        elif action in ("move_to", "move_toward_target", "move_delta"):
            res = self._cmd_move(decision, obs, q_now, aligned_eraser_approach, cancel_check, common)
            if res.get("_early"):
                res.pop("_early")
                return res
        elif action in ("raise", "lower"):
            res, cur, before_retract_z = self._cmd_raise_lower(
                decision, obs, q_now, aligned_eraser_approach, cancel_check, release_motion_guard, common
            )
            if res.get("_early"):
                res.pop("_early")
                return res
        elif action == "gripper":
            res = self._cmd_gripper(
                decision, obs, q_now, open_needs_support, refresh_open_evidence, open_evidence,
                close_uses_drag, close_evidence, prepare_open_step, prepare_close_step,
                guard, guard_step, cmd_droop, cancel_check,
            )
            if res.get("_early"):
                res.pop("_early")
                return res
            if not res.get("ok") and close_refusal is not None:
                res = dict(res, outcome=close_refusal)
            if not res.get("ok") and open_not_ready:
                res = dict(res, outcome="place_not_ready")
            self._cmd_finalize_gripper(decision, obs, res, open_needs_support, close_uses_drag)
        elif action == "hold":
            return {"ok": True, "outcome": "hold"}
        elif action == "done":
            return self._cmd_done(obs)
        else:
            return {"ok": False, "outcome": f"unknown_action:{action}"}
        return self._cmd_post_motion(action, res, cur, before_retract_z, release_tick_refused, drag_dependent)

    def _cmd_set_target(self, decision):
        if self._mode_strategy.is_real:
            return {"ok": False, "outcome": "set_target_disabled_in_real"}
        if self.operator_drag_target is not None:
            return {"ok": False, "outcome": "drag_target_active"}
        if decision.xyz_m is None:
            return {"ok": False, "outcome": "missing_xyz_m"}
        self.target_override = TargetObservation(
            kind="policy", label="policy", xyz_m=tuple(float(v) for v in decision.xyz_m),
            yaw_deg=float(decision.yaw_deg or 0.0), confidence=float(decision.confidence),
            source="policy", t_mono=self.clock(),
        )
        self.bump_epoch()
        self._held_offset = None
        self.flags.lifted = False
        return {"ok": True, "outcome": "target_updated", "target": self.target_override.to_dict()}

    def _cmd_clear_view(self, obs, cancel_check, release_motion_guard, common):
        goal = self._view_clear_goal(obs)
        if goal is None:
            return {"ok": False, "outcome": "clear_view_refused"}
        actual = self.rig.present_deg()
        if not self._release_is_unloaded(actual) or not self._placement_view_occluded(actual, self._last_desk_spot):
            return {"ok": False, "outcome": "clear_view_refused"}
        height = float(self.robot_model.fk_pinch_center(actual)[2])
        if height < self._retracted_z_m - 0.001:
            return {"ok": False, "outcome": "clear_view_refused"}
        with self.rig.submission_guard(cancel_check):
            return cartesian_move(
                self.rig, goal, yaw_deg=self.robot_model.world_yaw_deg(actual),
                pitch_deg=self.robot_model.pitch_deg(actual),
                minimum_path_z=self._retracted_z_m - 0.001,
                measured_guard=release_motion_guard, **common,
            )

    def _cmd_move(self, decision, obs, q_now, aligned_eraser_approach, cancel_check, common):
        action = decision.action
        if action == "move_to":
            if decision.xyz_m is None:
                return {"ok": False, "outcome": "missing_xyz_m", "_early": True}
            point, options = aligned_eraser_approach(decision.xyz_m, self.effective_target(obs))
            ok_gm, gm_outcome = self._authorize_grasped_motion(obs, action, point, decision.yaw_deg, decision.pitch_deg)
            if not ok_gm:
                return {"ok": False, "outcome": gm_outcome, "_early": True}
            fast = self._fast_transit_allowed(action, q_now, point)
            move_opts = dict(options, step_deg=12.0) if fast else options
            with self.rig.submission_guard(cancel_check):
                return self._run_with_speed(
                    fast,
                    lambda: cartesian_move(self.rig, point, yaw_deg=decision.yaw_deg, pitch_deg=decision.pitch_deg,
                                           gripper=decision.gripper, **move_opts),
                )
        if action == "move_toward_target":
            target = self.effective_target(obs)
            if target is None or not self._target_geometry_valid(target):
                return {"ok": False, "outcome": "no_target", "_early": True}
            point = self._target_point(target)
            yaw = target.yaw_deg if decision.yaw_deg is None else decision.yaw_deg
            if target.label.casefold() != "eraser" and target.kind == "object" and self.floor_guard.ready and not self.flags.closed:
                pinch = self.robot_model.fk_pinch_center(q_now)
                hover_z = self.floor_guard.floor.z_m + 0.045
                if np.linalg.norm(np.asarray(point[:2]) - pinch[:2]) > 0.015:
                    point = (point[0], point[1], max(hover_z, min(float(pinch[2]), hover_z + 0.01)))
            point, options = aligned_eraser_approach(point, target)
            ok_gm, gm_outcome = self._authorize_grasped_motion(obs, action, point, yaw, decision.pitch_deg)
            if not ok_gm:
                return {"ok": False, "outcome": gm_outcome, "_early": True}
            fast = self._fast_transit_allowed(action, q_now, point)
            move_opts = dict(options, step_deg=12.0) if fast else options
            with self.rig.submission_guard(cancel_check):
                return self._run_with_speed(
                    fast,
                    lambda: cartesian_move(self.rig, point, yaw_deg=yaw, pitch_deg=decision.pitch_deg,
                                           gripper=decision.gripper, **move_opts),
                )
        if decision.delta_m is None:
            return {"ok": False, "outcome": "missing_delta_m", "_early": True}
        cur = self.robot_model.fk_pinch_center(q_now)
        tgt = (float(cur[0]) + decision.delta_m[0], float(cur[1]) + decision.delta_m[1], float(cur[2]) + decision.delta_m[2])
        ok_gm, gm_outcome = self._authorize_grasped_motion(obs, action, tgt, decision.yaw_deg, decision.pitch_deg)
        if not ok_gm:
            return {"ok": False, "outcome": gm_outcome, "_early": True}
        with self.rig.submission_guard(cancel_check):
            return cartesian_move(self.rig, tgt, yaw_deg=decision.yaw_deg, pitch_deg=decision.pitch_deg,
                                  gripper=decision.gripper, **common)

    def _cmd_raise_lower(self, decision, obs, q_now, aligned_eraser_approach, cancel_check, release_motion_guard, common):
        action = decision.action
        before_retract_z = None
        if action == "lower":
            if self._place_ready(obs):
                return {"ok": False, "outcome": "place_already_supported", "_early": True}, None, None
            if (not self.flags.closed and self._gripper_state(q_now) != "open"
                    and not (self._mode_strategy.is_dry_run and self.target_spec.kind == "xyz")):
                return {"ok": False, "outcome": "open_jaws_before_lower", "_early": True}, None, None
        cur = self.robot_model.fk_pinch_center(q_now)
        if action == "raise" and self._place_retract_pending():
            before_retract_z = float(self.robot_model.fk_pinch_center(self.rig.present_deg())[2])
        step_m = self.floor_guard.step_limit_m(q_now) if self.floor_guard.ready else 0.01
        if action == "raise" and (self._mode_strategy.is_real or before_retract_z is not None):
            step_m = max(step_m, 0.030)
        elif action == "raise" and self.rig.feedback_error_deg() > SETTLE_TOL_DEG:
            step_m = max(step_m, 0.012)
        elif (action == "raise" and self.flags.closed and (self.target_spec.label or "").casefold() == "eraser"
                and self._close_pinch_z_m is not None and cur[2] - self._close_pinch_z_m >= 0.020):
            step_m = min(step_m, 0.012)
        if action == "lower":
            if (self._mode_strategy.is_real and (self.flags.picked or self.flags.closed)
                    and self._pickup_pinch_xyz_m is not None
                    and float(cur[2]) > float(self._pickup_pinch_xyz_m[2]) + 0.025):
                step_m = max(step_m, 0.025)
            elif self._mode_strategy.is_real and (self.flags.picked or self.flags.closed):
                step_m = max(step_m, 0.015)
            else:
                step_m = max(step_m, 0.008)
        dz = step_m if action == "raise" else -step_m
        target = self.effective_target(obs)
        if action == "lower" and (self.flags.picked or self.flags.closed):
            if self._lower_stalled_steps >= 2 and not self._at_place_pose(q_now, sensorless=self.support_reader is None):
                return {"ok": False, "outcome": "lower_no_progress", "blocked": ["lower_no_progress"], "_early": True}, cur, before_retract_z
            if not self._lower_allowed(obs):
                return {"ok": False, "outcome": "lower_target_mismatch", "_early": True}, cur, before_retract_z
            px, py, pz = self._place_target_xyz_m()
            seat_z = float(pz) - (0.0008 if self.mujoco_env is not None else 0.002)
            if self._place_offset_active() and math.hypot(float(cur[0]) - float(px), float(cur[1]) - float(py)) > 0.010:
                tgt = (float(px), float(py), max(float(cur[2]), float(pz) + 0.035))
            else:
                next_z = max(seat_z, float(cur[2]) - step_m)
                tgt = (float(px), float(py), next_z)
            yaw = self._pickup_yaw_deg if decision.yaw_deg is None else decision.yaw_deg
        elif action == "lower" and target is not None:
            pt = self._target_point(target)
            approach_z = float(cur[2]) + dz
            if getattr(target, "length_m", None) is not None and getattr(target, "height_m", None) is not None:
                approach_z = max(float(pt[2]), approach_z)
            tgt = (float(pt[0]), float(pt[1]), approach_z)
            yaw = target.yaw_deg if decision.yaw_deg is None else decision.yaw_deg
        else:
            z = float(cur[2]) + dz
            if (action == "raise" and self._close_pinch_z_m is not None
                    and (self._vertical_retract_active() or self._contact_retract_allowed(obs))):
                z = min(z, self._close_pinch_z_m + self._mode_strategy.retract_max_m)
            anchor = self._place_release_xyz_m if self._place_retract_pending() else self._pickup_pinch_xyz_m
            xy = anchor[:2] if action == "raise" and anchor is not None and (self.flags.closed or self.flags.placed) else cur[:2]
            jaw_clearances = getattr(self.mujoco_env, "object_jaw_clearances_m", None)
            if (jaw_clearances is not None and before_retract_z is not None and anchor is not None
                    and cur[2] < anchor[2] + 0.010):
                xy = cur[:2]
                if (cur[2] < anchor[2] + 0.003 and self._release_is_unloaded(q_now)
                        and jaw_clearances(0.002)[0] < 0.0005):
                    outward = self.robot_model.link_frames(q_now)["roll"][1][:2, 0]
                    xy = np.asarray(anchor[:2]) + 0.0014 * outward
                    z = float(cur[2]) + 0.003
            tgt = (float(xy[0]), float(xy[1]), z)
            yaw = decision.yaw_deg
        pitch = decision.pitch_deg
        ok_gm, gm_outcome = self._authorize_grasped_motion(obs, action, tgt, yaw, pitch)
        if not ok_gm:
            if action == "raise":
                self._vertical_block = gm_outcome
            return {"ok": False, "outcome": gm_outcome, "_early": True}, cur, before_retract_z
        if action == "raise" and self._vertical_retract_active():
            yaw = self._vertical_retract_yaw(q_now)
            pitch = self._place_release_pitch_deg if self.flags.placed else self._pickup_pitch_deg
            if pitch is None:
                pitch = float(self.robot_model.pitch_deg(q_now))
        elif action == "raise" and self.flags.placed and decision.yaw_deg is None:
            yaw = self._vertical_retract_yaw(q_now)
            pitch = self._place_release_pitch_deg if pitch is None else pitch
        elif action == "raise" and self.flags.closed:
            yaw = self._pickup_yaw_deg if yaw is None else yaw
            pitch = self._pickup_pitch_deg if pitch is None else pitch
        fast_vert = not self._place_retract_pending() and self._fast_transit_allowed(action, q_now, tgt)
        move_opts = dict(common)
        if action == "lower" and target is not None and not (self.flags.picked or self.flags.closed):
            tgt, move_opts = aligned_eraser_approach(tgt, target, lowering=True)
        if action == "raise" and (self.flags.closed or self._place_retract_pending()):
            move_opts["vertical_xy"] = tgt[:2]
            move_opts["vertical_limit_m"] = 0.002 if self._place_retract_pending() else 0.005
        if action == "raise" and self._place_retract_pending():
            move_opts["measured_guard"] = release_motion_guard
            move_opts["vertical_xy"] = self._place_release_xyz_m[:2]
        if fast_vert:
            move_opts["step_deg"] = 6.0 if self.flags.closed else 10.0
        elif (self._mode_strategy.is_real and action == "lower" and (self.flags.picked or self.flags.closed)
                and self._pickup_pinch_xyz_m is not None
                and float(cur[2]) <= float(self._pickup_pinch_xyz_m[2]) + 0.025):
            move_opts["step_deg"] = min(float(self.step_deg), 1.5)
        with self.rig.submission_guard(cancel_check):
            res = self._run_with_speed(
                fast_vert,
                lambda: cartesian_move(self.rig, tgt, yaw_deg=yaw, pitch_deg=pitch,
                                       gripper=decision.gripper, **move_opts),
                v_max=10.0 if self.flags.closed else 15.0,
                max_delta=8.0 if self.flags.closed else 12.0,
            )
        return res, cur, before_retract_z

    def _cmd_gripper(
        self, decision, obs, q_now, open_needs_support, refresh_open_evidence, open_evidence,
        close_uses_drag, close_evidence, prepare_open_step, prepare_close_step,
        guard, guard_step, cmd_droop, cancel_check,
    ):
        target = self.effective_target(obs)
        opening = None
        if decision.gripper == "open":
            if self._grasp_uncertain:
                return {"ok": False, "outcome": "airborne_open_refused", "_early": True}
            if open_needs_support:
                if not refresh_open_evidence() or not self._place_ready(open_evidence["obs"]):
                    return {"ok": False, "outcome": "airborne_open_refused", "_early": True}
            elif self._mode_strategy.is_real:
                if not self._unloaded_open_allowed():
                    return {"ok": False, "outcome": "airborne_open_refused", "_early": True}
            else:
                holding_load = self._contact_present() or self._has_encoder_grip_load()
                if self.flags.picked and not self.flags.placed:
                    if not self._place_ready(obs):
                        return {"ok": False, "outcome": "airborne_open_refused", "_early": True}
                elif holding_load:
                    if self.place_after_lift and not self._place_ready(obs):
                        return {"ok": False, "outcome": "airborne_open_refused", "_early": True}
                    if self.floor_guard is None or not self.floor_guard.ready:
                        return {"ok": False, "outcome": "airborne_open_refused", "_early": True}
                    pinch_z = float(self.robot_model.fk_pinch_center(q_now)[2])
                    if pinch_z - self.floor_guard.floor.z_m > 0.055:
                        return {"ok": False, "outcome": "airborne_open_refused", "_early": True}
        if decision.gripper == "close":
            refusal = self._close_refusal(obs, target, self._gripper_state(q_now))
            if refusal:
                return {"ok": False, "outcome": refusal, "_early": True}
        if decision.gripper == "open":
            if open_needs_support and self._mode_strategy.is_real:
                close_l, full_open_l = gripper_limits_deg(self.rig.arm, self.rig, self.robot_model)
                cur_g = float(q_now.get("gripper", close_l))
                desired = min(float(full_open_l), cur_g + 38.0)
                if self._target_opening_deg is not None:
                    desired = min(desired, float(self._target_opening_deg))
                opening = max(float(close_l) + 15.0, desired)
            elif target is not None and target.radius_m:
                close, full_open = gripper_limits_deg(self.rig.arm, self.rig, self.robot_model)
                margin_m = self._mode_strategy.eraser_close_margin_m if target.label.casefold() == "eraser" else 0.012
                opening = self.robot_model.gripper_angle_for_width(2.0 * target.radius_m + margin_m, close, full_open)
        with self.lock:
            pickup_boxes, pickup_ref, pickup_position = self._pickup_reference(obs) if decision.gripper == "close" else ({}, {}, None)
        prev_releasing = self._releasing_for_place
        self._releasing_for_place = bool(open_needs_support)
        try:
            fast_grip = self._fast_transit_allowed("gripper", q_now, decision_gripper=decision.gripper)
            grip_step = (
                12.0 if (fast_grip and decision.gripper == "open")
                else 3.0 if (fast_grip and decision.gripper == "close")
                else min(float(self.step_deg), 3.0) if (self._mode_strategy.is_real and open_needs_support)
                else self.step_deg
            )
            with self.rig.submission_guard(cancel_check):
                res = self._run_with_speed(
                    fast_grip,
                    lambda: gripper_move(
                        self.rig, decision.gripper, floor_guard=self.floor_guard,
                        clearance_config=self.clearance_config, guard=guard,
                        step_deg=grip_step, robot_model=self.robot_model,
                        guard_step=guard_step,
                        droop_deg=cmd_droop,
                        prepare_step=(None if (self.mode == "real" and self.support_reader is None)
                                      else prepare_open_step if open_needs_support
                                      else None if self.mode == "real"
                                      else prepare_close_step if close_evidence is not None else None),
                        opening_deg=opening, contact_limited=target is not None and target.kind in ("pen", "object"),
                        min_contact_force_n=8.0 if target is not None and target.label.casefold() == "eraser" else 0.0,
                        object_width_m=2.0 * target.radius_m if target is not None and target.radius_m else None,
                    ),
                    v_max=12.0 if decision.gripper == "close" else 15.0,
                    max_delta=3.0 if decision.gripper == "close" else 12.0,
                )
        finally:
            self._releasing_for_place = prev_releasing
        res["_gripper_ctx"] = (target, opening, pickup_boxes, pickup_ref, pickup_position)
        return res

    def _cmd_finalize_gripper(self, decision, obs, res, open_needs_support, close_uses_drag):
        target, opening, pickup_boxes, pickup_ref, pickup_position = res.pop("_gripper_ctx")
        if not res.get("ok"):
            if self._contact_present() or self._has_encoder_grip_load() or open_needs_support:
                self.flags.closed = True
                if self._contact_present() or self._has_encoder_grip_load():
                    self.rig.gripper_contact = True
                self._grasp_uncertain = True
            else:
                if self.flags.picked:
                    self.flags.reset()
                else:
                    self.flags.reset_all()
                    self._initial_object_z_m = None
                    self._target_radius = None
                    self._pickup_id = None
                    self._picked_label = None
                    self._pickup_yaw_deg = None
                self._held_offset = None
                self.rig.gripper_contact = self._contact_present()
            return
        if decision.gripper == "close":
            self.flags.closed = True
            self._lift_stalled_steps = 0
            self._lower_stalled_steps = 0
            self._vertical_block = None
            self._drag_consumed = close_uses_drag
            if self._drag_frame_seq is not None:
                self._consumed_drag_stamps = dict(zip(("cam0", "cam1"), self._drag_frame_seq))
            self._pickup_orig_boxes = pickup_boxes
            self._pickup_ref_info = pickup_ref
            self._desk_pickup_position = pickup_position
            self._pickup_shape = None
            if (pickup_position is not None and target is not None and target.radius_m is not None
                    and target.height_m is not None and target.length_m is not None):
                self._pickup_shape = (target.yaw_deg, (2 * target.radius_m, target.length_m, target.height_m))
            self._last_desk_spot = None
            self.operator_drag_target = None
            self._drag_boxes = {}
            self._drag_created_t_mono = None
            self._drag_frame_seq = None
            self._drag_confirmed_at = None
            self._drag_expired_latch = False
            self._drag_generation += 1
            self._pickup_id = obs.observation_id
            self._picked_label = target.label if target is not None else (
                self.target_spec.label if self.target_spec.kind == "object" else self.target_spec.kind
            )
            pinch = self.robot_model.fk_pinch_center(obs.q_deg)
            self._close_pinch_z_m = float(pinch[2])
            self._pickup_pinch_xyz_m = tuple(float(v) for v in pinch)
            self._pickup_pitch_deg = float(self.robot_model.pitch_deg(obs.q_deg))
            self._pickup_yaw_deg = (
                float(target.yaw_deg) if target is not None
                else float(self.robot_model.world_yaw_deg(obs.q_deg))
            )
            if target is not None:
                self._held_offset = tuple(float(target.xyz_m[i]) - float(pinch[i]) for i in range(3))
            return
        was_placing = self.place_after_lift and self.flags.picked and self.flags.closed
        was_closed = self.flags.closed
        self._target_opening_deg = opening
        self.flags.reset()
        if was_placing:
            self.flags.placed = True
            self._retract_stalled_steps = 0
            self._retract_stalled = False
            release_q = self.rig.present_deg()
            self._place_release_xyz_m = tuple(float(v) for v in self.robot_model.fk_pinch_center(release_q))
            self._place_release_yaw_deg = float(self.robot_model.world_yaw_deg(release_q))
            self._place_release_pitch_deg = float(self.robot_model.pitch_deg(release_q))
            self._lower_stalled_steps = 0
            self._vertical_block = None
        else:
            self._lift_stalled_steps = 0
            if was_closed:
                self._clear_pickup_desk_spot()
        self._held_offset = None
        self.rig.gripper_contact = False

    def _cmd_done(self, obs):
        if self.place_after_lift:
            if not self._place_verified(obs):
                return {"ok": False, "outcome": "place_unverified"}
        elif not (
            self._lift_verified(obs)
            or (self._mode_strategy.sensorless_real(self) and self._real_sensorless_lift_verified(obs))
        ):
            return {"ok": False, "outcome": "lift_unverified"}
        self._done = True
        return {"ok": True, "outcome": "done"}

    def _cmd_post_motion(self, action, res, cur, before_retract_z, release_tick_refused, drag_dependent):
        if release_tick_refused:
            res = dict(res, ok=False, outcome="release_motion_invariant_refused")
        if not res.get("ok") and drag_dependent and not self._drag_fresh():
            self._expire_drag_state()
            res = dict(res, outcome="drag_expired")
        if res.get("ok") and action == "raise" and self.flags.closed:
            self.flags.lifted = True
        if action == "raise":
            self._vertical_block = None if res.get("ok") else res.get("outcome")
        if action == "lower" and (self.flags.picked or self.flags.closed) and self._close_pinch_z_m is not None:
            measured = self.rig.present_deg()
            after_p = self.robot_model.fk_pinch_center(measured)
            after_z = float(after_p[2])
            sensorless = self._mode_strategy.sensorless_real(self)
            tolerance = 0.008 if sensorless else 0.004
            above_place = after_z > self._close_pinch_z_m + tolerance
            progress = float(cur[2]) - after_z
            xy_progress = math.hypot(float(after_p[0]) - float(cur[0]), float(after_p[1]) - float(cur[1]))
            made_progress = progress >= 0.0005 or (self._place_offset_active() and xy_progress >= 0.003)
            self._lower_stalled_steps = self._lower_stalled_steps + 1 if above_place and not made_progress else 0
            res = dict(res, vertical_progress_mm=round(progress * 1000.0, 3),
                       place_pose_reached=self._at_place_pose(measured, sensorless=sensorless))
            if self._lower_stalled_steps >= 2:
                res = dict(res, ok=False, outcome="lower_no_progress", blocked=["lower_no_progress"])
        if action == "raise" and self._mode_strategy.is_real and self.flags.closed and not self.flags.picked:
            after_z = float(self.robot_model.fk_pinch_center(self.rig.present_deg())[2])
            self._lift_stalled_steps = self._lift_stalled_steps + 1 if after_z - float(cur[2]) < 0.003 else 0
        if before_retract_z is not None and self._place_retract_pending() and not release_tick_refused:
            after = self.robot_model.fk_pinch_center(self.rig.present_deg())
            after_z = float(after[2])
            min_retract = 0.035 if self._mode_strategy.sensorless_real(self) else 0.050
            if res.get("ok") and self._close_pinch_z_m is not None and after_z >= float(self._close_pinch_z_m) + min_retract:
                self.flags.retracted = True
                self._retracted_z_m = after_z
                self._retracted_xy = tuple(after[:2])
                self._retract_stalled_steps = 0
            else:
                commanded = finite_vec3(res.get("commanded_xyz_m"))
                expected_rise = 0.006 if commanded is None else max(0.0, commanded[2] - before_retract_z)
                min_progress = min(0.003, 0.5 * expected_rise) if expected_rise > 0 else 0.003
                self._retract_stalled_steps = self._retract_stalled_steps + 1 if after_z - before_retract_z < min_progress else 0
                self._retract_stalled = self._retract_stalled_steps >= 2
                if self._retract_stalled and not res.get("ok"):
                    res = dict(res, outcome="retract_no_progress")
        return res

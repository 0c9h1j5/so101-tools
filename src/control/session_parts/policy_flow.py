from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from control.gripper import gripper_limits_deg, gripper_state
from domain.types import (
    COMMAND_ACTIONS,
    JOINTS,
    PolicyDecision,
    finite_float,
    finite_vec3,
    jsonable,
    strict_finite_float,
)
from policy.jev import build_policy_state as _build_policy_state


class SessionPolicyFlowMixin:
    def _gripper_state(self, q_deg):
        close_deg, open_deg = gripper_limits_deg(self.rig.arm, self.rig, self.robot_model)
        state = gripper_state(q_deg["gripper"], close_deg, open_deg)
        if (self._target_opening_deg is not None and not self.flags.closed
                and q_deg["gripper"] >= self._target_opening_deg - 2.0):
            return "open"
        return state

    def _close_refusal(self, obs, target, jaw_state):
        if self.flags.closed or self.flags.picked or self._grasp_uncertain or self._has_encoder_grip_load():
            return "close_phase_refused"
        if obs is None or target is None or not self._target_geometry_valid(target):
            return "close_target_unconfirmed"
        point = finite_vec3(self._target_point(target))
        if point is None:
            return "close_target_unconfirmed"
        q = obs.q_deg
        pinch = self.robot_model.fk_pinch_center(q)
        radius = finite_float(target.radius_m) or 0.008
        height = finite_float(getattr(target, "height_m", None)) or (2.0 * radius)
        angle = self.robot_model.physical_deg_of("gripper", q["gripper"])
        xy_tol = min(0.008, max(0.003, radius * 0.65))
        z_tol = min(0.009, max(0.003, height * 0.35))
        yaw_tol = 15.0
        z_above = float(pinch[2]) - float(point[2])
        if self.mode == "real":
            xy_tol = max(xy_tol, 0.012)
            z_ok = -0.020 <= z_above <= 0.008
            yaw_tol = 22.0
        else:
            z_ok = abs(z_above) <= z_tol
        yaw_error = abs((self.robot_model.world_yaw_deg(q) - target.yaw_deg + 90.0) % 180.0 - 90.0)
        if (math.dist(pinch[:2], point[:2]) > xy_tol or not z_ok
                or yaw_error > yaw_tol):
            return "close_alignment_refused"
        if target.kind in ("pen", "object") or self.target_spec.kind in ("pen", "object"):
            refusal = self._close_evidence_refusal(obs, target)
            if refusal is not None:
                return refusal
        if jaw_state != "open" or (target.kind in ("pen", "object")
                                   and self.robot_model.jaw_gap_m(angle) < 2.0 * radius + 0.002):
            return "close_jaw_not_open"
        if not self._guard(q, droop_deg=self.droop_reserve_deg, directional=self.mode == "real"):
            return "close_clearance_refused"
        return None

    def _command_phase(self, obs, *, target=None, gripper=None):
        blocks = self._motion_block_reasons(obs)
        hard_blocks = [r for r in blocks if r != "target_missing"]
        phase, reason, evidence = "approach", "", "fresh_target_and_open_jaws"
        options = []
        place_ready = self._place_ready(obs)
        place_verified = self._place_verified(obs)
        close_refusal = "close_phase_refused"
        if self._done:
            phase, reason = "done", "session_done"
        elif hard_blocks:
            phase, reason = "hold", hard_blocks[0]
        elif self.flags.placed:
            phase, evidence = "verify_place", "upright_stereo_return"
            if place_verified:
                options = ["done"]
            elif self._place_retract_pending() and not self._retract_stalled:
                phase, options = "retract", ["raise"]
            elif self._view_clear_goal(obs) is not None:
                phase, options = "clear_placement_view", ["clear_view"]
            else:
                reason = "retract_no_progress" if self._retract_stalled else "place_verification_failed"
        elif self.flags.closed:
            evidence = "jaw_contact_and_object_lift"
            if self.place_after_lift and self.flags.picked:
                phase, evidence = "seat", "verified_placement_support"
                if place_ready:
                    phase, options = "release", ["open_gripper"]
                elif self._lower_stalled_steps >= 2:
                    reason = "lower_no_progress"
                elif self._lower_allowed(obs):
                    options = ["lower"]
                else:
                    reason = "lower_target_mismatch"
            elif not self.place_after_lift and (self._lift_verified(obs) or self._real_sensorless_lift_verified(obs)):
                phase, options = "verify_lift", ["done"]
            elif self._contact_retract_allowed(obs) or (self._holding_target(obs) and not self._lift_block_reason(obs)):
                phase, options = "lift", ["raise"]
            elif self._unloaded_open_allowed():
                phase, options, evidence = "open", ["open_gripper"], "unloaded_jaws"
            else:
                phase, reason = "verify_lift", self._lift_block_reason(obs) or "lift_unconfirmed"
        elif self.flags.picked:
            phase, reason = "hold", "grasp_state_uncertain"
        elif obs is not None:
            q = obs.q_deg
            gripper = gripper or self._gripper_state(q)
            if self.mode == "dry_run" and self.target_spec.kind == "xyz":
                options = ["move_to", "move_toward_target", "move_delta", "raise", "lower"]
                close_refusal = self._close_refusal(obs, target, gripper)
                if gripper != "open":
                    options.append("open_gripper")
                if close_refusal is None:
                    options.append("close_gripper")
            elif target is None:
                reason = "target_missing"
                if gripper == "closed" and self._unloaded_open_allowed():
                    phase, evidence = "open", "unloaded_jaws"
                    options = ["open_gripper"]
            else:
                close_refusal = self._close_refusal(obs, target, gripper)
                options = ["move_to", "move_toward_target", "move_delta"]
                options.append("lower")
                if target.kind == "policy":
                    options.append("raise")
                if gripper != "open" and (self._unloaded_open_allowed() or
                                           (self.mode == "dry_run" and not self._contact_present())):
                    phase, evidence = "open", "unloaded_jaws"
                    options.append("open_gripper")
                elif close_refusal is None:
                    phase = "close"
                    options.append("close_gripper")
            if self.mode != "real" and target is not None and self.operator_drag_target is None:
                options.append("set_target")
        return {"phase": phase, "allowed_actions": [*options, "hold"], "can_close": close_refusal is None,
                "close_refusal": close_refusal, "required_evidence": evidence, "next_recovery": reason,
                "place_ready": place_ready, "place_verified": place_verified}

    def build_policy_state(self, obs=None):
        obs = obs or self._last_obs
        tel = self.rig.telemetry()
        q_deg = obs.q_deg if obs is not None else self.rig.present_deg()
        close_deg, open_deg = gripper_limits_deg(self.rig.arm, self.rig, self.robot_model)
        target = self.effective_target(obs)
        gs = self._gripper_state(q_deg)
        phase = self._command_phase(obs, target=target, gripper=gs)
        if self._pickup_orig_boxes and self._last_desk_spot is None:
            self._inspect_pickup_desk_spot()
        last_res = (self._last_command or {}).get("result") or {}
        z_clamped = bool(last_res.get("z_clamped_at_floor_limit"))
        state = _build_policy_state(
            self._step_idx + 1,
            self.max_steps,
            target,
            q_deg,
            self.flags,
            self.history,
            gripper_state=gs,
            robot_model=self.robot_model,
            lift_visual_mm=obs.lift_visual_mm if obs is not None else 0.0,
            visible_cams=target.visible_cams if target is not None else (),
            lock_source=target.source if target is not None else "",
            floor=obs.floor if obs is not None else None,
            markerless=obs.markerless if obs is not None else {},
            safety={
                "state": tel.state,
                "hold_reason": tel.hold_reason,
                "arm_state": self.rig.arm.state,
                "max_temp_c": self.rig.max_temp(),
                "contact_guard_joint": self.rig.contact_guard_joint,
                "stalls": int(getattr(self.rig.arm, "stalls", 0)),
                "grip_stalls": int(getattr(self.rig.arm, "grip_stalls", 0)),
            },
            extra={
                "observation_id": obs.observation_id if obs is not None else None,
                "captured_monotonic": (obs.t_mono if obs.captured_monotonic is None else obs.captured_monotonic) if obs else None,
                "observed_t_mono": obs.t_mono if obs else None,
                "frame_sequences": {name: item["sequence"] for name, item in obs.cameras.get("captures", {}).items()}
                if obs else {},
                "mode": self.mode,
                "calibration_valid": self.calibration_valid,
                "observation_valid": bool(obs is not None and obs.valid),
                "hold_reasons": ([] if obs is None else list(obs.reasons))
                + ([lift_block] if (lift_block := self._lift_block_reason(obs)) else []),
                "block_reasons": self._motion_block_reasons(obs),
                "cameras": {"ok": obs.cameras.get("ok") if obs is not None else None,
                            "brightness": obs.cameras.get("brightness") if obs is not None else {}},
                "ir": {} if obs is None else {k: obs.ir.get(k) for k in (
                    "available", "valid", "status", "observation_valid", "brightness_status", "frame_stale", "reason")},
                "clearance": self.floor_guard.to_dict(q_deg) if self.floor_guard is not None else None,
                "drift_error_px": self._last_drift_err_px,
                "gripper_limits_deg": {"close": round(close_deg, 2), "open": round(open_deg, 2)},
                "last_command": self._last_command,
                "z_clamped_at_floor_limit": z_clamped,
                "holding_target": self._holding_target(obs) or self._real_sensorless_holding(obs),
                "contact_estimated": self._contact_present(),
                "contact_retract_available": self._contact_retract_allowed(obs),
                "lift_block_reason": lift_block,
                "retract_stalled": self._retract_stalled,
                "lower_block_reason": "lower_no_progress" if self._lower_stalled_steps >= 2 else None,
                "vertical_block_reason": self._vertical_block,
                "lift_verified": (
                    self._lift_verified(obs)
                    or (self.mode == "real" and self.support_reader is None and self._real_sensorless_lift_verified(obs))
                ),
                "gripper_load_deg": self._encoder_grip_load_deg(),
                "optical_lift_mm": round(float(self._live_track_lift_mm), 1),
                "desk_spot": self._last_desk_spot,
                "task_mode": "pick_and_place" if self.place_after_lift else "pick_and_lift",
                **phase,
                "place_target_mm": (
                    {"x": round(place_tgt[0] * 1000.0, 1),
                     "y": round(place_tgt[1] * 1000.0, 1),
                     "z": round(place_tgt[2] * 1000.0, 1)}
                    if self.place_after_lift and self.flags.picked and (place_tgt := self._place_target_xyz_m()) is not None else None
                ),
            },
        )
        return jsonable(state)

    @staticmethod
    def _coerce_decision(value):
        if isinstance(value, PolicyDecision):
            value = {
                "action": value.action, "confidence": value.confidence, "reason": value.reason,
                "observation_id": value.observation_id, "xyz_m": value.xyz_m, "delta_m": value.delta_m,
                "yaw_deg": value.yaw_deg, "pitch_deg": value.pitch_deg, "gripper": value.gripper,
            }
        if isinstance(value, dict):
            raw_action = value.get("action")
            if not isinstance(raw_action, str):
                return None
            action = raw_action.strip()
            if action not in COMMAND_ACTIONS:
                return None
            xyz = value.get("xyz_m")
            delta = value.get("delta_m")
            if xyz is not None:
                xyz = finite_vec3(xyz)
                if xyz is None:
                    return None
            if delta is not None:
                delta = finite_vec3(delta)
                if delta is None:
                    return None
            raw_conf = value.get("confidence", 1.0)
            if isinstance(raw_conf, bool) or not isinstance(raw_conf, (int, float)):
                return None
            confidence = finite_float(raw_conf)
            if confidence is None:
                return None
            raw_yaw = value.get("yaw_deg")
            yaw = None if raw_yaw is None else finite_float(raw_yaw)
            if raw_yaw is not None and yaw is None:
                return None
            raw_pitch = value.get("pitch_deg")
            pitch = None if raw_pitch is None else finite_float(raw_pitch)
            if raw_pitch is not None and pitch is None:
                return None
            raw_reason = value.get("reason")
            reason = raw_reason if isinstance(raw_reason, str) else ""
            raw_obs_id = value.get("observation_id")
            obs_id = None if raw_obs_id is None else (raw_obs_id if isinstance(raw_obs_id, str) else "")
            raw_gripper = value.get("gripper")
            gripper = None if raw_gripper is None else (raw_gripper if isinstance(raw_gripper, str) else "")
            return PolicyDecision(action, confidence, reason, obs_id,
                                  xyz_m=xyz, delta_m=delta, yaw_deg=yaw, pitch_deg=pitch, gripper=gripper)
        return None

    def execute_action(self, command, obs=None):
        action = command.get("action") if isinstance(command, dict) else getattr(command, "action", None)
        if action == "estop":
            return self.estop()
        with self._motion_lock:
            if (action == "lower" and isinstance(command, PolicyDecision) and (self.flags.closed or self.flags.picked)
                    and command.pitch_deg is not None and finite_float(command.pitch_deg) is None):
                return {"ok": False, "executed": False, "outcome": "grasped_motion_refused"}
            decision = self._coerce_decision(command)
            if decision is None:
                return {"ok": False, "error": "invalid_command"}
            if self._estopped:
                return {"ok": False, "executed": False, "blocked": ["estop"], "action": decision.action}
            if decision.action == "hold":
                reason_str = decision.reason if isinstance(decision.reason, str) else ""
                error = reason_str.startswith("jev_error:")
                return {"ok": not error, "executed": False, "action": "hold",
                        "outcome": reason_str if error else "hold"}
            if decision.action in ("move_to", "move_toward_target", "move_delta", "raise", "lower", "clear_view") and decision.gripper is not None:
                return {"ok": False, "executed": False, "outcome": "combined_motion_and_gripper_refused"}
            if decision.action in ("move_to", "set_target") and decision.xyz_m is None:
                return {"ok": False, "executed": False, "outcome": "missing_xyz_m"}
            if decision.action == "set_target" and self.mode == "real":
                return {"ok": False, "executed": False, "outcome": "set_target_disabled_in_real"}
            if decision.action == "gripper" and (not isinstance(decision.gripper, str)
                                                  or decision.gripper not in ("open", "close")):
                return {"ok": False, "executed": False, "outcome": "invalid_gripper_state"}
            if decision.action == "clear_view" and any(value is not None for value in (
                decision.xyz_m, decision.delta_m, decision.yaw_deg, decision.pitch_deg,
            )):
                return {"ok": False, "executed": False, "outcome": "clear_view_refused"}
            if self._done:
                return {"ok": False, "executed": False, "blocked": ["session_done"],
                        "outcome": "session_done", "action": decision.action}
            if self._step_idx >= self.max_steps:
                return {"ok": False, "executed": False, "blocked": ["max_steps_reached"],
                        "outcome": "max_steps_reached", "action": decision.action}
            if not decision.observation_id:
                return {"ok": False, "executed": False, "outcome": "observation_id_required"}
            obs = self._last_obs if obs is None else obs
            if (obs is None or self._last_obs is not obs or obs.observation_id != decision.observation_id
                    or not 0 <= self.clock() - obs.t_mono <= self._obs_max_age_s()):
                return {"ok": False, "executed": False, "outcome": "stale_command_observation"}
            if decision.action == "raise" and self._place_retract_pending() and self._retract_stalled:
                return {"ok": False, "executed": False, "outcome": "retract_no_progress", "blocked": ["retract_no_progress"]}
            lift_block = self._lift_block_reason(obs) if decision.action == "raise" else None
            if lift_block:
                return {"ok": False, "executed": False, "outcome": lift_block, "blocked": [lift_block]}
            reasons = self._motion_block_reasons(obs)
            retract_ok = (
                decision.action == "raise" and decision.gripper is None and self._contact_retract_allowed(obs)
            )
            place_step_ok = self.place_after_lift and (
                (decision.action == "lower" and self._lower_allowed(obs))
                or self._placement_open_requested(decision)
                or (decision.action == "raise" and self.flags.placed and not self.flags.closed
                    and not self.flags.retracted)
                or (decision.action == "done" and (self.mujoco_env is not None or (self.mode == "real" and self.support_reader is None))
                    and (self._place_verified(obs) or (self._pickup_orig_boxes and self.flags.placed and self.flags.retracted)))
            )
            real_lift_done_ok = (
                not self.place_after_lift
                and decision.action == "done"
                and self.mode == "real"
                and self.support_reader is None
                and self._real_sensorless_lift_verified(obs)
            )
            sim_lift_done_ok = (not self.place_after_lift and decision.action == "done"
                                and self.mujoco_env is not None and self._lift_verified(obs))
            view_clear_ok = decision.action == "clear_view" and self._view_clear_goal(obs) is not None
            unloaded_open = decision.action == "gripper" and decision.gripper == "open" and self._unloaded_open_allowed()
            if retract_ok or place_step_ok or real_lift_done_ok or sim_lift_done_ok or unloaded_open or view_clear_ok:
                reasons = [reason for reason in reasons if reason != "target_missing"]
            if reasons:
                return {"ok": False, "executed": False, "blocked": reasons, "action": decision.action}
            phase = self._command_phase(obs, target=self.effective_target(obs))
            requested = f"{decision.gripper}_gripper" if decision.action == "gripper" else decision.action
            if requested not in phase["allowed_actions"]:
                reason = phase["close_refusal"] if requested == "close_gripper" else phase["next_recovery"]
                if decision.action == "lower" and phase["place_ready"]:
                    reason = "place_already_supported"
                if decision.action == "gripper" and decision.gripper == "open":
                    reason = "airborne_open_refused"
                return {"ok": False, "executed": False, "outcome": reason or "phase_action_refused",
                        "action": decision.action}
            result = self._execute_command(decision, obs)
            if decision.action in ("move_to", "move_toward_target", "move_delta", "raise", "lower", "gripper", "clear_view"):
                self._desk_action_at = self.clock()
                if self.mode == "mujoco" and self.rig.pose_snapshot is not None:
                    self._pose_snapshot = (self._desk_action_at, self.rig.pose_snapshot[1])
                self.bump_epoch()
            self._last_outcome = result.get("outcome")
            self._last_command = {"action": decision.action, "outcome": result.get("outcome"), "result": result}
            self.history.append({"action": decision.action, "outcome": result.get("outcome")})
            if decision.action != "set_target" and result.get("ok"):
                self._step_idx += 1
            return {"ok": bool(result.get("ok")), "executed": True, "action": decision.action, **result}

    def _validate_policy_decision(self, decision, obs_id):
        safe_obs_id = obs_id if isinstance(obs_id, str) else None
        if (not isinstance(decision, PolicyDecision)
                or not isinstance(decision.action, str)
                or decision.action not in COMMAND_ACTIONS):
            return PolicyDecision("hold", 0.0, "invalid_decision", safe_obs_id)
        conf = strict_finite_float(decision.confidence)
        if conf is None or not (0.0 <= conf <= 1.0):
            return PolicyDecision("hold", 0.0, "invalid_decision", safe_obs_id)
        xyz = None
        if decision.xyz_m is not None:
            xyz = finite_vec3(decision.xyz_m)
            if xyz is None:
                return PolicyDecision("hold", 0.0, "invalid_decision", safe_obs_id)
        delta = None
        if decision.delta_m is not None:
            delta = finite_vec3(decision.delta_m)
            if delta is None:
                return PolicyDecision("hold", 0.0, "invalid_decision", safe_obs_id)
        yaw = None
        if decision.yaw_deg is not None:
            yaw = strict_finite_float(decision.yaw_deg)
            if yaw is None:
                return PolicyDecision("hold", 0.0, "invalid_decision", safe_obs_id)
        pitch = None
        if decision.pitch_deg is not None:
            pitch = strict_finite_float(decision.pitch_deg)
            if pitch is None:
                return PolicyDecision("hold", 0.0, "invalid_decision", safe_obs_id)
        gripper = (
            None if decision.gripper is None
            else (decision.gripper if isinstance(decision.gripper, str) else "")
        )
        reason_str = decision.reason if isinstance(decision.reason, str) else ""
        dec_obs_id = (
            None if decision.observation_id is None
            else (decision.observation_id if isinstance(decision.observation_id, str) else "")
        )
        normalized = PolicyDecision(
            decision.action,
            conf,
            reason_str,
            dec_obs_id,
            xyz_m=xyz,
            delta_m=delta,
            yaw_deg=yaw,
            pitch_deg=pitch,
            gripper=gripper,
        )
        if normalized.action == "hold" and reason_str.startswith("jev_error:"):
            return normalized
        if conf < self.min_confidence:
            return PolicyDecision("hold", conf, "low_confidence", safe_obs_id)
        return normalized

    def _refresh_command_observation(self, decision, obs):
        fresh = self.observe()
        if self._grasp_uncertain or "grasp_state_uncertain" in fresh.reasons:
            return None, fresh
        pose_tol = 0.5 if self.mode == "real" else 0.25
        xyz_tol = 0.005
        yaw_tol = 8.0
        stable_pose = all(abs(fresh.q_deg[j] - obs.q_deg[j]) <= pose_tol for j in JOINTS)
        if not stable_pose and self.mode == "real":
            changes = [abs(fresh.q_deg[j] - obs.q_deg[j]) for j in JOINTS]
            displacement = np.linalg.norm(self.robot_model.fk_pinch_center(fresh.q_deg)
                                          - self.robot_model.fk_pinch_center(obs.q_deg))
            stable_pose = sum(delta > pose_tol for delta in changes) == 1 and max(changes) <= 0.55 and displacement <= 0.002
        old_target, new_target = obs.target, fresh.target
        stable_target = old_target is not None and new_target is not None and (
            old_target.kind == new_target.kind and old_target.label == new_target.label
            and np.linalg.norm(np.asarray(old_target.xyz_m) - np.asarray(new_target.xyz_m)) <= xyz_tol
            and (decision.action in ("raise", "done")
                 or abs((old_target.yaw_deg - new_target.yaw_deg + 90.0) % 180.0 - 90.0) <= yaw_tol)
        )
        withdrawal = decision.action == "raise" and self._contact_retract_allowed(fresh)
        fresh_other_blocks = [r for r in self._motion_block_reasons(fresh) if r != "target_missing"]
        lowering = decision.action == "lower" and (self.flags.picked or self.flags.closed)
        if lowering and not self._lower_allowed(fresh):
            return None, fresh
        place_step_ok = (
            self.place_after_lift
            and not fresh_other_blocks
            and (
                lowering
                or self._placement_open_requested(decision)
                or (decision.action == "raise" and self.flags.placed and not self.flags.closed
                    and not self.flags.retracted)
                or (decision.action == "done" and (self.mujoco_env is not None or (self.mode == "real" and self.support_reader is None)) and self._place_verified(fresh))
            )
        )
        real_lift_done_ok = (
            not self.place_after_lift
            and not fresh_other_blocks
            and decision.action == "done"
            and self.mode == "real"
            and self.support_reader is None
            and self._real_sensorless_lift_verified(fresh)
        )
        sim_lift_done_ok = (not self.place_after_lift and not fresh_other_blocks and decision.action == "done"
                            and self.mujoco_env is not None and self._lift_verified(fresh))
        unloaded_open = (not fresh_other_blocks and decision.action == "gripper" and decision.gripper == "open"
                         and self._unloaded_open_allowed())
        view_clear_ok = (not fresh_other_blocks and decision.action == "clear_view"
                         and self._view_clear_goal(fresh) is not None)
        verified_completion = decision.action == "done" and (place_step_ok or real_lift_done_ok or sim_lift_done_ok)
        authorized_motion = stable_pose and (
            stable_target or withdrawal or place_step_ok or unloaded_open or view_clear_ok
        )
        if obs.command_epoch == fresh.command_epoch == self._stop_epoch and (authorized_motion or verified_completion):
            updates = {"observation_id": fresh.observation_id}
            if decision.action == "move_to":
                if old_target is None or new_target is None or decision.xyz_m is None:
                    return None, fresh
                dec_xyz = np.asarray(decision.xyz_m, dtype=float)
                old_points = (self._target_point(old_target), old_target.xyz_m)
                point_index = min(range(len(old_points)), key=lambda i: math.dist(dec_xyz[:2], old_points[i][:2]))
                old_point = old_points[point_index]
                matches_xyz = (np.all(np.isfinite(dec_xyz)) and math.dist(dec_xyz[:2], old_point[:2]) <= 0.001
                               and dec_xyz[2] >= old_point[2] - 0.001)
                matches_yaw = (
                    decision.yaw_deg is None
                    or abs(((float(decision.yaw_deg) - float(old_target.yaw_deg) + 90.0) % 180.0) - 90.0) <= 1.0
                )
                if not (matches_xyz and matches_yaw):
                    return None, fresh
                point = (self._target_point(new_target), new_target.xyz_m)[point_index]
                updates["xyz_m"] = (float(point[0]), float(point[1]), float(point[2] + dec_xyz[2] - old_point[2]))
                updates["yaw_deg"] = float(new_target.yaw_deg)
            return replace(decision, **updates), fresh
        return None, fresh

    def execute_refreshed_action(self, command):
        with self._motion_lock:
            decision = self._coerce_decision(command)
            obs = self._last_obs
            if decision is None or obs is None or decision.observation_id != obs.observation_id:
                return {"ok": False, "executed": False, "outcome": "stale_command_observation"}
            max_wait = self._policy_max_wait_s()
            age = self.clock() - obs.t_mono
            cap_age = self.clock() - obs.captured_monotonic if obs.captured_monotonic is not None else age
            if not 0 <= age <= max_wait or obs.command_epoch != self._stop_epoch or self._estopped:
                return {"ok": False, "executed": False, "outcome": "stale_command_observation"}
            if decision.action == "hold":
                return self.execute_action(decision, obs)
            refresh_camera = decision.action != "clear_view" and cap_age > 0.75 * self._obs_max_age_s()
            if self._requires_target_refresh(decision) or age > 0.75 * self._obs_max_age_s() or refresh_camera:
                was_placement_open = self._placement_open_requested(decision)
                decision, obs = self._refresh_command_observation(decision, obs)
                if decision is None:
                    if self._grasp_uncertain or "grasp_state_uncertain" in obs.reasons:
                        outcome = "grasp_state_uncertain"
                    elif was_placement_open and not self._contact_present():
                        outcome = "place_not_ready"
                    else:
                        outcome = "scene_changed_during_policy"
                    return {"ok": False, "executed": False, "outcome": outcome}
            return self.execute_action(decision, obs)

    def _requires_target_refresh(self, decision):
        if decision.action == "done":
            return True
        return self.target_spec.kind != "xyz" and not self.flags.closed and (
            decision.action in ("move_to", "move_toward_target", "move_delta", "lower")
            or (decision.action == "gripper" and decision.gripper == "close")
        )

    def run_step(self):
        if self._done:
            return {"ok": False, "executed": False, "blocked": ["session_done"],
                    "outcome": "session_done", "action": "hold"}
        if self._step_idx >= self.max_steps:
            return {"ok": False, "executed": False, "blocked": ["max_steps_reached"],
                    "outcome": "max_steps_reached", "action": "hold"}
        obs = self.observe()
        if self._estopped:
            return {"ok": False, "executed": False, "blocked": ["estop"], "outcome": "blocked", "action": "hold"}
        state = self.build_policy_state(obs)
        if self.policy is None:
            return {"ok": False, "executed": False, "error": "no_policy", "state": state}
        images = self._policy_images(obs) if self.allow_image_upload else None
        decision = self.policy.decide(state, images)
        if self._estopped or obs.command_epoch != self._stop_epoch:
            return {"ok": False, "executed": False, "blocked": ["estop"], "outcome": "blocked", "action": "hold"}
        decision = self._validate_policy_decision(decision, obs.observation_id)
        max_wait = self._policy_max_wait_s()
        age = self.clock() - obs.t_mono
        if decision.action != "hold" and not 0 <= age <= max_wait:
            decision = PolicyDecision("hold", decision.confidence, "policy_decision_expired", obs.observation_id)
        elif (decision.action != "hold" and decision.observation_id == obs.observation_id
                and (self._requires_target_refresh(decision) or age > 0.75 * self._obs_max_age_s()
                     or (obs.captured_monotonic is not None and self.clock() - obs.captured_monotonic > 0.75 * self._obs_max_age_s()))):
            refreshed, obs = self._refresh_command_observation(decision, obs)
            if refreshed is None:
                reason = ("grasp_state_uncertain" if self._grasp_uncertain or "grasp_state_uncertain" in obs.reasons
                          else "scene_changed_during_policy")
                self._last_decision = decision
                self._last_outcome = reason
                result = {"ok": False, "executed": False, "outcome": reason, "action": decision.action}
                return {"confidence": decision.confidence, "reason": reason, "state": state, "result": result, **result}
            decision = refreshed
        self._last_decision = decision
        result = self.execute_action(decision, obs)
        action = decision.action if result.get("ok") or decision.action != "done" else "hold"
        return {"confidence": decision.confidence, "reason": decision.reason,
                "state": state, "result": result, **result, "action": action}

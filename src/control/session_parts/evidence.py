from __future__ import annotations

import math

import numpy as np

from domain.types import finite_float, finite_vec3
from safety.clearance import check_path
from safety.governor import STOPPED_STATES
from vision.tracking_parts import (
    DESK_CONFIRM_MAX_AGE_S,
    OCCLUDED_CLOSE_MAX_AGE_S,
    STEREO_CONTINUITY_MAX_AGE_S,
)

SAFE_TEMP_MAX = 55.0
MAX_TARGET_REPROJ_PX = 12.0
CLOSE_ENCLOSURE_MARGIN_M = 0.004


class SessionEvidenceMixin:
    def _close_capture_pair(self, obs):
        if (obs is None or self._obs_drift_detected(obs) or obs.cameras.get("live_pair") is not True
                or obs.command_epoch != self._stop_epoch or self._drag_pending is not None):
            return None
        captures = obs.cameras.get("captures", {})
        if set(captures) != {"cam0", "cam1"}:
            return None
        pair = tuple(captures[cid] for cid in ("cam0", "cam1"))
        timestamps = tuple(finite_float(f["captured_monotonic"]) for f in pair)
        now = self.clock()
        if (any(t is None or not 0 <= now - t <= OCCLUDED_CLOSE_MAX_AGE_S for t in timestamps)
                or obs.captured_monotonic != min(timestamps)
                or abs(timestamps[0] - timestamps[1]) > getattr(self.camera, "max_pair_skew_s", 0.1)):
            return None
        if self.mode == "real" or self.mujoco_env is not None:
            verdicts = obs.cameras.get("reference_reprojection", {})
            if not self._camera_references_verified(verdicts):
                return None
        return tuple((f["sequence"], t) for f, t in zip(pair, timestamps))

    def _close_evidence_refusal(self, obs, target):
        refused = "close_target_unconfirmed"
        if (obs is None or target is None or obs.target is not target or not self._target_geometry_valid(target)
                or obs.reasons or target.selection_generation != self._drag_generation
                or target.calibration_version != self._calibration_version):
            return refused
        pair = self._close_capture_pair(obs)
        captured = finite_float(target.confirmed_capture_t_mono)
        if (pair is None or captured is None or captured != obs.captured_monotonic
                or target.frame_sequences != tuple(seq for seq, _ in pair)):
            return refused
        now = self.clock()
        error = finite_float(target.confirmed_reproj_err_px)
        if error is None or not 0 <= error <= MAX_TARGET_REPROJ_PX:
            return refused
        if target.source == "gui_drag_2cam":
            if (not self._drag_evidence_matches(target) or self._drag_authorized is None
                    or self._drag_authorized.label != target.label):
                return refused
        elif target.kind != self.target_spec.kind or target.label != (self.target_spec.label or self.target_spec.kind):
            return refused
        if target.self_occluded_cam is not None:
            if (target.source not in ("approach_self_occluded", "gui_drag_2cam")
                    or target.confirmed_source != "approach_self_occluded"
                    or not isinstance(target.visible_cams, (list, tuple)) or len(target.visible_cams) != 1
                    or (target.visible_cams[0], target.self_occluded_cam) not in (
                        ("side_cam", "top_cam"), ("top_cam", "side_cam")
                    )):
                return refused
            stereo = finite_float(target.stereo_confirmed_t_mono)
            mono = finite_float(target.mono_confirmed_t_mono)
            if (mono != captured or mono != target.object_confirmed_t_mono or stereo is None
                    or not 0 <= now - stereo < STEREO_CONTINUITY_MAX_AGE_S or stereo >= mono):
                return "occluded_close_requires_recent_confirmation"
            return None
        if (target.confirmed_source != target.source or target.mono_confirmed_t_mono is not None
                or not self._stereo_evidence_valid(
                    obs, target, allowed_sources=("triangulated_2cam", "desk_plane_confirmed", "yolo_2cam", "gui_drag_2cam")
                )):
            return refused
        if target.source == "desk_plane_confirmed":
            stereo = finite_float(target.stereo_confirmed_t_mono)
            if stereo is None or not 0 <= now - stereo <= DESK_CONFIRM_MAX_AGE_S:
                return refused
        elif target.stereo_confirmed_t_mono != captured:
            return refused
        return None

    def _sim_target_enclosed(self, obs, target, close_start_pinch):
        jaw_clearances = getattr(self.mujoco_env, "object_jaw_clearances_m", None)
        if jaw_clearances is None:
            if self.mode != "real" or target is None or not target.radius_m:
                return False
            if set(obs.reasons) - {"target_missing", "drag_locked"}:
                return False
            pinch = self.robot_model.fk_pinch_center(obs.q_deg)
            xy_limit = max(0.018, 2.0 * float(target.radius_m))
            return (math.dist(pinch[:2], target.xyz_m[:2]) <= xy_limit
                    and math.dist(pinch, close_start_pinch) <= 0.005)
        if target.label.casefold() != "eraser" or not target.radius_m:
            return False
        gaps = jaw_clearances(0.010)
        if (len(gaps) != 2 or not all(math.isfinite(gap) for gap in gaps)
                or sum(max(0.0, gap) for gap in gaps) > CLOSE_ENCLOSURE_MARGIN_M):
            return False
        metrics = self.mujoco_env.metrics()
        point = finite_vec3(metrics["pen_pos"])
        tilt = finite_float(metrics["object_tilt_deg"])
        return (point is not None and math.dist(point, target.xyz_m) <= 0.005
                and tilt is not None and 0 <= tilt <= 8.0 and not metrics["desk_arm_collision_now"]
                and math.dist(self.robot_model.fk_pinch_center(obs.q_deg), close_start_pinch) <= 0.003)

    def _motion_block_reasons(self, obs=None):
        reasons = []
        tel = self.rig.telemetry()
        if self._estopped:
            reasons.append("estop")
        if self.rig.motion_stop_pending:
            reasons.append("motion_stop_pending")
        if tel.state in STOPPED_STATES:
            reasons.append(f"state:{tel.state}:{tel.hold_reason}")
        if self.rig.arm.state != "on" or self.rig.arm.anchor is None:
            reasons.append("arm_off")
        if not self.calibration_valid:
            reasons.append("calibration_missing")
        if obs is not None:
            reasons.extend(obs.reasons)
            if self._obs_drift_detected(obs):
                reasons.append("camera_drift")
            if obs.command_epoch != self._stop_epoch or obs.floor is not self.floor_guard.floor:
                reasons.append("observation_invalidated")
        if self._drag_pending is not None:
            reasons.append("drag_pending")
        if self.operator_drag_target is not None and not self._drag_consumed and not self._drag_fresh():
            self._expire_drag_state()
            reasons.append("drag_expired")
        elif self._drag_expired_latch:
            reasons.append("drag_expired")
        if obs is not None and obs.target is not None:
            if obs.target.source == "gui_drag_2cam" and not self._drag_fresh():
                if self.operator_drag_target is not None and not self._drag_consumed:
                    self._expire_drag_state()
                reasons.append("drag_expired")
            elif obs.target.source == "gui_drag_2cam" and not self._drag_evidence_matches(obs.target):
                reasons.append("target_missing")
            if not self._target_geometry_valid(obs.target):
                reasons.append("invalid_target_geometry")
        if self._shutdown_requested or self._shutdown_in_progress:
            reasons.append("shutdown_requested")
        if obs is None and self.mode == "real":
            reasons.append("camera_reference_unverified")
        if self.mode == "real" and (
            obs is None or obs.captured_monotonic is None or not 0 <= self.clock() - obs.captured_monotonic <= self._obs_max_age_s()
        ):
            reasons.append("camera_frame_stale")
        if self.rig.contact_guard_joint is not None:
            reasons.append("contact_guard")
        if self._grasp_uncertain:
            reasons.append("grasp_state_uncertain")
        max_temp = self.rig.max_temp()
        if max_temp is not None and max_temp > SAFE_TEMP_MAX:
            reasons.append(f"over_temp:{max_temp}")
        if self.floor_guard is None or not self.floor_guard.ready:
            reasons.append("floor_uncalibrated")
        if self.clearance_config is None:
            reasons.append("clearance_config_missing")
        return sorted(set(reasons))

    def _grasp_point_for(self, target, *, seed=None):
        radius = float(getattr(target, "radius_m", None) or 0.0)
        if radius <= 0.0:
            return tuple(float(v) for v in target.xyz_m)
        tx, ty, tz = (float(v) for v in target.xyz_m)
        if target.kind == "pen" and not self.flags.closed and self.floor_guard.ready:
            tz = max(tz, float(self.floor_guard.floor.z_m) + min(radius, 0.008))
        if target.kind == "object" and not self.flags.closed and self.floor_guard.ready:
            floor_z = float(self.floor_guard.floor.z_m)
            if target.source == "gui_drag_2cam":
                min_h = (0.018 if self.mode == "real" else 0.012) if (target.label or "").casefold() == "eraser" else 0.012
                moving_reach = math.hypot(
                    float(self.robot_model.moving_jaw_tip_local_m[0]),
                    float(self.robot_model.moving_jaw_tip_local_m[2]),
                )
                tip_drop = max(
                    0.0,
                    float(self.robot_model.fixed_jaw_tip_local_m[2]) - float(self.robot_model.pinch_local_m[2]),
                    float(self.robot_model.jaw_pivot_local_m[2]) + moving_reach
                    - float(self.robot_model.pinch_local_m[2]),
                )
                tip_margin = 0.018 if self.mode == "real" else 0.0065
                min_h = max(min_h, tip_drop + tip_margin)
                if tz < floor_z + min_h:
                    tz = floor_z + min_h
            else:
                tz += 0.30 * max(0.0, tz - floor_z)
        pan = math.degrees(math.atan2(ty, tx))
        yaw = (float(target.yaw_deg) + 90.0) % 180.0 - 90.0
        if seed is None:
            seed = self.rig.present_deg()
        height = finite_float(getattr(target, "height_m", None))
        length = finite_float(getattr(target, "length_m", None))
        if target.kind == "object" and not self.flags.closed and height is not None and length is not None:
            if self.floor_guard.ready:
                tz = max(tz, float(self.floor_guard.floor.z_m) + height - min(radius, 0.20 * height))
            nominal = (tx, ty, tz)
            q = self.robot_model.solve_ik_6dof(nominal, yaw_deg=yaw, seed_deg=seed)
            normal = self.robot_model.link_frames(q)["roll"][1][:2, 0]
            magnitude = float(np.linalg.norm(normal))
            if magnitude > 1e-6:
                normal = normal / magnitude
                rad = math.radians(yaw)
                width_axis = (math.cos(rad), math.sin(rad))
                length_axis = (-width_axis[1], width_axis[0])
                half_extent = abs(float(normal @ width_axis)) * radius + abs(float(normal @ length_axis)) * length / 2
                pinch = self.robot_model.fk_pinch_center(q)
                fixed_pad = [float((vertex[:2] - pinch[:2]) @ normal)
                             for name, vertex in self.robot_model.tool_points(q) if name == "fixed_pad"]
                fixed_edge = min(fixed_pad)
                positional_margin_m = 0.001 if self.mode == "real" else 0.5 * (max(fixed_pad) - fixed_edge)
                offset = (half_extent + positional_margin_m - fixed_edge) * normal
                return (tx + float(offset[0]), ty + float(offset[1]), tz)
        seed_roll = self.robot_model.physical_deg_of("wrist_roll", seed.get("wrist_roll", 0.0))
        lo_roll, hi_roll = self.robot_model.joint_limits_deg["wrist_roll"]
        base_roll = (pan - yaw + 180.0) % 360.0 - 180.0
        roll_cands = [base_roll + 180.0 * k for k in (-2, -1, 0, 1, 2)
                      if lo_roll - 1e-9 <= base_roll + 180.0 * k <= hi_roll + 1e-9]
        natural_roll = float(min(roll_cands, key=lambda c: (abs(c - seed_roll), abs(c)))) if roll_cands else (
            (pan - yaw + 90.0) % 180.0 - 90.0
        )
        if abs(natural_roll) < 80.0 or (self.mode == "real" and roll_cands):
            q_orient = {"shoulder_pan": pan, "shoulder_lift": 90.0, "elbow_flex": 0.0,
                        "wrist_flex": 0.0, "wrist_roll": natural_roll, "gripper": 10.0}
            offset = self.robot_model.fk_grasp_offset_physical(q_orient, radius)
            return (tx - float(offset[0]), ty - float(offset[1]), tz)
        candidates = []
        for candidate_yaw in (yaw, yaw + 180.0):
            q = self.robot_model.solve_ik_6dof((tx, ty, tz), yaw_deg=candidate_yaw, seed_deg=seed)
            offset = self.robot_model.fk_grasp_offset(q, radius)
            point = (tx - float(offset[0]), ty - float(offset[1]), tz)
            q = self.robot_model.solve_ik_6dof(point, yaw_deg=candidate_yaw, seed_deg=q)
            safe = self.clearance_config is not None and check_path([q], self.clearance_config, robot_model=self.robot_model).ok
            residual = self.robot_model.ik_position_error_m(point, q)
            candidates.append((not safe, residual, abs(q["wrist_roll"] - seed["wrist_roll"]), candidate_yaw, point))
        _, _, _, target.yaw_deg, grasp_point = min(candidates)
        return grasp_point

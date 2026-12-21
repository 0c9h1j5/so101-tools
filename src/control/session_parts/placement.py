from __future__ import annotations

import math

import numpy as np

import so101_gui as g
from control.cartesian import DEFAULT_PITCH_DEG, clearance_with_droop, real_tips_clear_of_floor
from control.gripper import gripper_limits_deg
from control.arm_filter import gripper_torque_loaded
from control.rig import GRIP_UNLOADED_ERROR_DEG
from control.session_parts.modes import REAL_RETRACT_MAX_M
from domain.types import (
    BODY_JOINTS,
    PlacementSupport,
    finite_float,
    finite_vec3,
)
from safety.clearance import check_path
from vision.target_geometry import dark_box_silhouette, fit_returned_eraser
from vision.target_spot import inspect_desk_spot, sample_dark_box_appearance
from vision.geometry import triangulate_dlt
from vision.tracking_parts import tool_occludes_box

RELEASE_LOAD_LIMIT_N = 0.02

class SessionPlacementMixin:
    def _simulate_path(self, *, relative_deltas=None, targets_deg=None, max_ticks=None):
        return self.rig.simulate_path(relative_deltas=relative_deltas, targets_deg=targets_deg, max_ticks=max_ticks)

    @staticmethod
    def _targets_move_body(targets_deg=None, relative_deltas=None):
        if relative_deltas is not None:
            return any(j in BODY_JOINTS and abs(float(v)) > 1e-6 for j, v in relative_deltas.items())
        if targets_deg is not None:
            return any(j in BODY_JOINTS for j in targets_deg)
        return True

    def _effective_clearance_config(self, path, *, body_moving=True, droop_deg=None, directional=False):
        cfg = self.clearance_config
        eff_droop = float(getattr(self, "droop_reserve_deg", 2.4)) if droop_deg is None else float(droop_deg)
        if cfg is None or self.mode != "real" or not path or not body_moving or eff_droop <= 0.0:
            return cfg
        jaw_range = gripper_limits_deg(self.rig.arm, self.rig, self.robot_model)
        return clearance_with_droop(
            cfg, path, self.robot_model, self.mode, jaw_range,
            droop_deg=eff_droop, vertical=directional,
        )

    def _guard_targets(self, targets_deg=None, *, relative_deltas=None, droop_deg=None, directional=False):
        if self.clearance_config is None:
            return False, "clearance_config_missing"
        path = self._simulate_path(targets_deg=targets_deg, relative_deltas=relative_deltas)
        if not path:
            return False, "path_simulation_failed"
        if self.rig.estopped:
            return False, "estop"
        if self.mode == "real":
            if not all(real_tips_clear_of_floor(q, self.clearance_config, self.robot_model, 0.002) for q in path):
                return False, "clearance:real_floor:tip_below_floor"
            return True, ""
        try:
            body_moving = self._targets_move_body(targets_deg, relative_deltas)
            eff_cfg = self._effective_clearance_config(path, body_moving=body_moving or directional,
                                                      droop_deg=droop_deg, directional=directional)
        except (KeyError, TypeError, ValueError, OverflowError):
            return False, "clearance_config_invalid"
        verdict = check_path(path, eff_cfg, robot_model=self.robot_model)
        self.last_clearance_verdict = verdict
        if not verdict.ok:
            return False, "clearance:" + str(verdict.status) + ":" + ",".join(verdict.reasons[:3])
        return True, ""

    def _guard(self, targets_deg, *, droop_deg=None, directional=False):
        ok, _reason = self._guard_targets(targets_deg, droop_deg=droop_deg, directional=directional)
        return ok

    def _grip_load_readable(self):
        env = getattr(self.rig.bus, "env", None)
        if env is not None:
            return callable(getattr(env, "gripper_object_contact", None))
        arm = self.rig.arm
        if arm is None:
            return False
        present = getattr(arm, "present", None)
        goal = getattr(arm, "goal", None)
        if not isinstance(present, dict) or not isinstance(goal, dict):
            return False
        if "gripper" not in present or "gripper" not in goal:
            return False
        return (
            isinstance(getattr(self.rig, "gripper_contact", None), bool)
            and finite_float(present["gripper"]) is not None
            and finite_float(goal["gripper"]) is not None
        )

    def _encoder_grip_load_deg(self):
        arm = self.rig.arm
        if arm is None or "gripper" not in getattr(arm, "present", {}) or "gripper" not in getattr(arm, "goal", {}):
            return None
        pres = finite_float(arm.present["gripper"])
        goal = finite_float(arm.goal["gripper"])
        if pres is None or goal is None:
            return None
        return round((pres - goal) / float(g.TPD), 2)

    def _has_encoder_grip_load(self):
        env = getattr(self.rig.bus, "env", None)
        if env is not None:
            return bool(getattr(env, "gripper_object_contact", lambda: False)())
        arm = self.rig.arm
        if arm is None or "gripper" not in getattr(arm, "present", {}) or "gripper" not in getattr(arm, "goal", {}):
            return self._mode_strategy.grip_load_unreadable_default()
        if self.mode == "real" and hasattr(arm, "read_gripper_torque"):
            with self.rig.io_lock:
                torque = arm.read_gripper_torque()
            if gripper_torque_loaded(torque):
                return True
        pres = finite_float(arm.present["gripper"])
        goal = finite_float(arm.goal["gripper"])
        if pres is None or goal is None:
            return self._mode_strategy.grip_load_unreadable_default()
        threshold = self._mode_strategy.grip_load_threshold(self.rig.gripper_contact)
        return (pres - goal) / float(g.TPD) > threshold

    def _contact_present(self):
        env = getattr(self.rig.bus, "env", None)
        contact_feedback = getattr(env, "both_jaws_object_contact", None)
        if contact_feedback is not None:
            return contact_feedback()
        if self._mode_strategy.is_real and not self._grip_load_readable():
            return False
        return self.rig.gripper_contact and self._has_encoder_grip_load()

    def _unloaded_open_allowed(self):
        return (self._mode_strategy.allows_unloaded_open(self)
                and not self.flags.picked
                and not self._grasp_uncertain and not self._contact_present())

    def _lift_block_reason(self, obs):
        if (self.mode != "real" or obs is None or not self.flags.closed or self.flags.picked
                or self._close_pinch_z_m is None or not self._contact_present()):
            return None
        height = float(self.robot_model.fk_pinch_center(obs.q_deg)[2])
        if height >= self._close_pinch_z_m + REAL_RETRACT_MAX_M - 0.002:
            return "lift_unconfirmed_at_ceiling"
        if self._lift_stalled_steps >= 2:
            return "lift_no_progress"
        return None

    def _contact_retract_allowed(self, obs):
        label_ok = (self.target_spec.label or "").casefold() == "eraser" or (
            self.mode == "real" and self._pickup_id is not None
        )
        if (obs is None or not self.flags.closed or self.flags.picked or self._held_offset is None
                or self._close_pinch_z_m is None or not self._contact_present()
                or not label_ok or self._lift_block_reason(obs)
                or not obs.cameras.get("live_pair") or obs.captured_monotonic is None
                or not 0 <= self.clock() - obs.t_mono <= self._obs_max_age_s()
                or (self.mode == "real" and self.clock() - obs.captured_monotonic > self._obs_max_age_s())):
            return False
        visible = obs.target is not None and self._valid_stereo_cams(obs.target.visible_cams)
        if visible and not self._holding_target(obs):
            return False
        height = float(self.robot_model.fk_pinch_center(obs.q_deg)[2])
        ceiling = REAL_RETRACT_MAX_M if self.mode == "real" else 0.060
        return self._close_pinch_z_m + ceiling - height > 0.001

    def _holding_target(self, obs):
        target = None if obs is None else obs.target
        if not self.flags.closed or target is None or target.kind not in ("pen", "object"):
            return False
        if not self._contact_present() or self._held_offset is None:
            return False
        if not self._stereo_evidence_valid(
            obs, target, allowed_sources=("triangulated_2cam", "held_shape_fit_2cam", "yolo_2cam")
        ):
            return False
        predicted = self.robot_model.fk_pinch_center(obs.q_deg) + np.asarray(self._held_offset)
        return bool(np.linalg.norm(predicted - np.asarray(target.xyz_m)) <= 0.015)

    def _lower_allowed(self, obs):
        if not (self.place_after_lift and self.flags.picked and self.flags.closed and not self.flags.placed
                and not self._grasp_uncertain and self._contact_present() and self._pickup_pinch_xyz_m is not None
                and self._held_offset is not None):
            return False
        if obs.target is None:
            if self.mode == "real" and self.support_reader is None:
                return self._real_frame_fresh_for_place(obs)
            return (
                self.mujoco_env is not None
                and self.mode == "mujoco"
                and isinstance(obs.cameras, dict)
                and obs.cameras.get("live_pair") is True
                and not self._obs_drift_detected(obs)
            )
        if self._picked_label and self._picked_label.casefold() != (obs.target.label or "").casefold():
            return False
        return self._holding_target(obs)

    def _real_sensorless_holding(self, obs):
        return bool(
            obs is not None
            and self.mode == "real"
            and self.support_reader is None
            and self._pickup_id is not None
            and self.flags.closed
            and self.flags.picked
            and not self._grasp_uncertain
            and self._contact_present()
            and self._real_frame_fresh_for_place(obs)
        )

    def _clear_pickup_desk_spot(self):
        self._pickup_orig_boxes.clear()
        self._pickup_ref_info.clear()
        self._last_desk_spot = None
        self._desk_pickup_position = None
        self._pickup_shape = None
        self._desk_candidate = None

    def _matching_pickup_reference(self, obs):
        if self._desk_candidate is not None and obs.target is not None:
            target, selection_id, calibration_version, observed_at, reference = self._desk_candidate
            if ((selection_id, calibration_version) == (self._selection_id, self._calibration_version)
                    and target.label == obs.target.label
                    and 0.0 <= self.clock() - observed_at <= self.drag_max_age_s):
                if (math.dist(target.xyz_m, obs.target.xyz_m) <= 0.007
                        and abs((target.yaw_deg - obs.target.yaw_deg + 90.0) % 180.0 - 90.0) <= 8.0):
                    return reference
                pinch = self.robot_model.fk_pinch_center(obs.q_deg)
                pinch_near = (
                    math.dist(pinch[:2], target.xyz_m[:2]) < 0.035
                    and float(pinch[2]) < float(target.xyz_m[2]) + 0.045
                )
                if pinch_near and math.dist(target.xyz_m[:2], obs.target.xyz_m[:2]) <= 0.020:
                    return reference
        return None

    def _pickup_reference(self, obs):
        original = self._matching_pickup_reference(obs)
        if original is not None:
            boxes, refs, xyz = original
            return {cid: list(box) for cid, box in boxes.items()}, {cid: dict(info) for cid, info in refs.items()}, xyz
        boxes, refs, xyz = self._sample_pickup_reference(obs)
        if xyz is not None or obs.target is None:
            return boxes, refs, xyz
        if obs.target.source == "gui_drag_2cam":
            return ({cid: list(box) for cid, box in self._drag_boxes.items()},
                    {cid: dict(info) for cid, info in self._drag_desk_ref_info.items()}, None)
        return {}, {}, None

    def _sample_pickup_reference(self, obs):
        if (self._last_desk_frames is None or obs is not self._last_obs
                or self.p_cam0 is None or self.p_cam1 is None or not self._stereo_evidence_valid(obs)):
            return {}, {}, None
        boxes = dict(self._drag_boxes)
        target = obs.target
        shape_lock = (target is not None and target.length_m is not None and target.height_m is not None
                      and target.source in ("triangulated_2cam", "desk_plane_confirmed", "gui_drag_2cam"))
        if not boxes:
            for cid, field in (("cam0", "pen_box_side"), ("cam1", "pen_box_top")):
                contour = getattr(self._last_tracker_obs, field, ())
                if len(contour) >= 4:
                    bounds = np.asarray(contour, dtype=float).reshape(-1, 2)
                    boxes[cid] = (*bounds.min(axis=0), *bounds.max(axis=0))
        refs = {}
        centers = []
        for cid, image, projection in zip(("cam0", "cam1"), self._last_desk_frames, (self.p_cam0, self.p_cam1)):
            box = boxes.get(cid)
            if box is None:
                return {}, {}, None
            drag_ref = self._drag_desk_ref_info.get(cid)
            occluded = (
                drag_ref is not None and target is not None and projection is not None
                and tool_occludes_box(self.robot_model, obs.q_deg, projection, target.xyz_m,
                                      self._view_clear_bounds(box), image=image, min_overlap=0.005)
            )
            sampled = None if occluded else sample_dark_box_appearance(image, box)
            refs[cid] = sampled or drag_ref
            if refs[cid] is None:
                return {}, {}, None
            if shape_lock:
                continue
            view = inspect_desk_spot(image, box, refs[cid])
            center = view.get("center_px")
            if center is None:
                silhouette = dark_box_silhouette(image, box)
                if silhouette is None:
                    return {}, {}, None
                center = 0.5 * (silhouette.min(axis=0) + silhouette.max(axis=0))
            centers.append(center)
        if shape_lock:
            return boxes, refs, tuple(target.xyz_m)
        xyz, error = triangulate_dlt(self.p_cam0, centers[0], self.p_cam1, centers[1])
        return (boxes, refs, xyz) if xyz is not None and error <= 4.0 else ({}, {}, None)

    def _observed_appearance_mismatch(self, frames, tracker_obs):
        for cid, field, frame in zip(("cam0", "cam1"), ("pen_box_side", "pen_box_top"), frames):
            reference = self._pickup_ref_info.get(cid) or {}
            contrast = finite_float(reference.get("contrast"))
            outline = getattr(tracker_obs, field, ())
            if contrast is None or len(outline) < 4:
                continue
            points = np.asarray(outline, dtype=float).reshape(-1, 2)
            current = sample_dark_box_appearance(frame, (*points.min(axis=0), *points.max(axis=0)))
            if current is not None and current["contrast"] < contrast - 32.0:
                return True
        return False

    def _inspect_pickup_desk_spot(self):
        if (not self._pickup_orig_boxes or self._last_desk_frames is None
                or (self._desk_action_at is not None
                    and (self._desk_frames_at is None or self._desk_frames_at <= self._desk_action_at))
                or (self._desk_frames_at is not None and not 0 <= self.clock() - self._desk_frames_at <= self._obs_max_age_s())):
            self._last_desk_spot = None
            return None
        key = (self._desk_frames_at, self.flags.placed, self.flags.retracted,
               tuple((cid, tuple(box)) for cid, box in self._pickup_orig_boxes.items()),
               tuple((cid, tuple(sorted(reference.items()))) for cid, reference in self._pickup_ref_info.items()))
        if (self._last_desk_frames is self._desk_spot_frames and key == self._desk_spot_key
                and self._last_desk_spot is not None):
            return self._last_desk_spot
        f0, f1 = self._last_desk_frames
        s0 = inspect_desk_spot(f0, self._pickup_orig_boxes.get("cam0"), self._pickup_ref_info.get("cam0"))
        s1 = inspect_desk_spot(f1, self._pickup_orig_boxes.get("cam1"), self._pickup_ref_info.get("cam1"))
        same_spot = False
        if (self._desk_pickup_position is not None and self.p_cam0 is not None and self.p_cam1 is not None
                and s0.get("center_px") is not None and s1.get("center_px") is not None):
            xyz, error = triangulate_dlt(self.p_cam0, s0["center_px"], self.p_cam1, s1["center_px"])
            same_spot = xyz is not None and error <= 4.0 and math.dist(xyz, self._desk_pickup_position) <= 0.009
        cleared = s0["status"] == s1["status"] == "cleared"
        upright = same_spot and s0["upright"] and s1["upright"]
        shape_verified = False
        if self._pickup_shape is not None and self.flags.placed and self.flags.retracted:
            shape = self._verify_returned_shape((f0, f1)) if upright else None
            if shape is not None:
                dz, bottom, tilt, z_uncertainty, errors = shape
                if tilt >= 10.0:
                    for view in (s0, s1):
                        view.update(status="tipped_or_partial", upright=False)
                elif max(abs(dz), abs(bottom)) + z_uncertainty < 0.0025 and max(errors) <= 1.5:
                    shape_verified = True
            if s0["upright"] and s1["upright"] and not shape_verified:
                for view in (s0, s1):
                    if view["status"] == "upright_present":
                        view.update(status="unknown", upright=False)
            upright = upright and shape_verified
        possible_desk_object = any(
            view["occupied"] and view.get("center_px") is not None and
            math.dist(view["center_px"], ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)) <= 6.0
            for view, box in ((s0, self._pickup_orig_boxes.get("cam0")), (s1, self._pickup_orig_boxes.get("cam1")))
            if box is not None
        )
        info = {
            "cam0": s0,
            "cam1": s1,
            "cleared": cleared,
            "still_on_desk": same_spot or possible_desk_object,
            "seated_stereo": same_spot,
            "upright": upright,
            "stereo_shape_verified": shape_verified,
        }
        self._desk_spot_key = key
        self._desk_spot_frames = self._last_desk_frames
        self._last_desk_spot = info
        return info

    def _verify_returned_shape(self, frames):
        obs = self._last_obs
        xyz = self._desk_pickup_position
        if (obs is None or xyz is None or self._pickup_shape is None or not self.floor_guard.ready
                or not self._real_frame_fresh_for_place(obs)):
            return None
        projections = (self.p_cam0, self.p_cam1)
        contours = []
        baselines = []
        for cid, image, projection in zip(("cam0", "cam1"), frames, projections):
            box = self._pickup_orig_boxes.get(cid)
            if box is None or projection is None:
                return None
            silhouette = dark_box_silhouette(image, box)
            if silhouette is None:
                return None
            reference = self._pickup_ref_info.get(cid) or {}
            expected_contrast = finite_float(reference.get("contrast"))
            ref_gray = finite_float(reference.get("gray"))
            current = sample_dark_box_appearance(image, (*silhouette.min(axis=0), *silhouette.max(axis=0)))
            baseline = reference.get("outline_px")
            if baseline is None or expected_contrast is None or current is None:
                return None
            ref_desk = max(1.0, (ref_gray or 0.0) + expected_contrast)
            cur_desk = max(1.0, current["gray"] + current["contrast"])
            if cur_desk >= 245.0:
                if current["contrast"] < max(24.0, 0.45 * expected_contrast) or current["contrast"] > expected_contrast + 45.0:
                    return None
            else:
                scale = max(0.15, min(2.0, cur_desk / ref_desk))
                scaled_expected = expected_contrast * scale
                if abs(current["contrast"] - scaled_expected) > max(35.0, 0.35 * scaled_expected):
                    return None
            contours.append(silhouette)
            baselines.append(baseline)
        return fit_returned_eraser(contours, baselines, projections, xyz, self.floor_guard.floor.z_m, self._pickup_shape)

    def _real_sensorless_lift_verified(self, obs):
        if (obs is None or self.mode != "real" or self.support_reader is not None
                or not self.flags.closed or not self.flags.lifted or self._grasp_uncertain
                or not self._contact_present() or not self.floor_guard.ready
                or self._close_pinch_z_m is None):
            return False
        if not self._real_frame_fresh_for_place(obs):
            return False
        pinch_z = float(self.robot_model.fk_pinch_center(obs.q_deg)[2])
        if pinch_z - float(self._close_pinch_z_m) < 0.035:
            return False
        spot = self._inspect_pickup_desk_spot()
        visible = obs.target is not None and self._valid_stereo_cams(obs.target.visible_cams)
        if visible and not self._holding_target(obs):
            return False
        if not spot:
            return False
        if spot["cleared"]:
            return True
        return bool(
            not spot["still_on_desk"]
            and any(spot[cid]["status"] == "cleared" for cid in ("cam0", "cam1"))
        )

    def _lift_verified(self, obs):
        target = None if obs is None else obs.target
        env = self.mujoco_env
        if (env is not None and obs is not None and self.flags.closed and self.flags.lifted
                and self.floor_guard.ready and self._held_offset is not None and self._close_pinch_z_m is not None
                and obs.cameras.get("live_pair") is True and not self._obs_drift_detected(obs)
                and all(reason == "target_missing" for reason in obs.reasons)):
            metrics = env.metrics()
            pinch = self.robot_model.fk_pinch_center(obs.q_deg)
            expected = pinch + np.asarray(self._held_offset)
            if (metrics["pen_lifted_success"] and metrics["object_desk_contact_count"] == 0
                    and metrics["pen_lift_m"] >= 0.050 and pinch[2] - self._close_pinch_z_m >= 0.055
                    and math.dist(metrics["pen_pos"], expected) <= 0.015):
                return True
        if obs is None or not obs.valid:
            return False
        sustained = env is None or env.metrics()["pen_lifted_success"]
        eraser = target is not None and (target.label or "").casefold() == "eraser"
        visual_lift_mm = 50.0 if eraser else 25.0
        travel_verified = not eraser or (
            self._close_pinch_z_m is not None
            and self.robot_model.fk_pinch_center(obs.q_deg)[2] - self._close_pinch_z_m >= 0.055
        )
        verified = bool(sustained and travel_verified and self.floor_guard.ready and self.flags.lifted and self._holding_target(obs)
                    and target is not None and self._valid_stereo_cams(target.visible_cams)
                    and obs.lift_visual_mm >= visual_lift_mm
                    and target.xyz_m[2] - self.floor_guard.floor.z_m >= 0.025)
        if verified and self.mode == "real" and self.support_reader is None:
            spot = self._inspect_pickup_desk_spot()
            return bool(spot and spot["cleared"])
        return verified

    def _real_place_supported(self, obs, z_tolerance):
        t, proof = obs.target, obs.support
        if (not obs.valid or t is None or not self._picked_label or self._initial_object_z_m is None
                or self._pickup_pinch_xyz_m is None or not self._pickup_id
                or not self._stereo_evidence_valid(
                    obs, t, allowed_sources=("triangulated_2cam", "held_shape_fit_2cam", "yolo_2cam")
                )
                or (t.label or "").casefold() != self._picked_label.casefold()
                or not isinstance(proof, PlacementSupport) or proof.pickup_id != self._pickup_id):
            return False
        obs_cap = finite_float(obs.captured_monotonic)
        t_mono = finite_float(t.t_mono)
        p_cap = finite_float(getattr(proof, "captured_monotonic", None))
        p_since = finite_float(getattr(proof, "supported_since", None))
        p_force = finite_float(getattr(proof, "normal_force_n", None))
        p_speed = finite_float(getattr(proof, "speed_mps", None))
        p_tilt = finite_float(getattr(proof, "tilt_deg", None))
        if None in (obs_cap, t_mono, p_cap, p_since, p_force, p_speed, p_tilt):
            return False
        now = self.clock()
        max_age = self._obs_max_age_s()
        return bool(
            0.0 <= now - obs_cap <= max_age
            and 0.0 <= now - t_mono <= max_age
            and abs(obs_cap - t_mono) <= 0.1
            and 0.0 <= now - p_cap <= 0.25
            and abs(obs_cap - p_cap) <= 0.1
            and abs(t_mono - p_cap) <= 0.1
            and p_cap - p_since >= 0.1
            and p_force > 0.0
            and 0.0 <= p_speed <= 0.01
            and 0.0 <= p_tilt <= 10.0
            and np.linalg.norm(np.asarray(t.xyz_m[:2]) - self._pickup_pinch_xyz_m[:2]) <= 0.025
            and abs(t.xyz_m[2] - self._initial_object_z_m) <= z_tolerance
        )

    def _real_frame_fresh_for_place(self, obs):
        if obs is None or self._obs_drift_detected(obs):
            return False
        if any(r != "target_missing" for r in (obs.reasons or ())):
            return False
        if not isinstance(obs.cameras, dict) or obs.cameras.get("live_pair") is not True:
            return False
        obs_cap = finite_float(obs.captured_monotonic)
        if obs_cap is None:
            return False
        return 0.0 <= self.clock() - obs_cap <= self._obs_max_age_s()

    def _place_offset_active(self):
        dx, dy = getattr(self, "place_offset_xy_m", (0.0, 0.0))
        return math.hypot(float(dx), float(dy)) > 1e-4

    def _place_target_xyz_m(self):
        if self._pickup_pinch_xyz_m is None:
            return None
        dx, dy = getattr(self, "place_offset_xy_m", (0.0, 0.0))
        return (
            float(self._pickup_pinch_xyz_m[0]) + float(dx),
            float(self._pickup_pinch_xyz_m[1]) + float(dy),
            float(self._pickup_pinch_xyz_m[2]),
        )

    def _at_place_pose(self, q_deg, *, sensorless):
        place_xyz = self._place_target_xyz_m()
        if place_xyz is None or self._close_pinch_z_m is None:
            return False
        pinch = self.robot_model.fk_pinch_center(q_deg)
        xy_err = float(np.linalg.norm(pinch[:2] - np.asarray(place_xyz[:2])))
        z_above_close = float(pinch[2]) - float(self._close_pinch_z_m)
        if sensorless:
            return xy_err <= 0.015 and -0.008 <= z_above_close <= 0.008
        return xy_err <= 0.012 and -0.004 <= z_above_close <= 0.004

    def _real_sensorless_place_ready(self, obs, *, q_deg=None):
        if (obs is None or not self.place_after_lift or not self.flags.picked
                or not self.flags.closed or self.flags.placed or self._grasp_uncertain
                or not self.floor_guard.ready or self._pickup_pinch_xyz_m is None
                or self._close_pinch_z_m is None):
            return False
        if not self._real_frame_fresh_for_place(obs):
            return False
        return self._at_place_pose(obs.q_deg if q_deg is None else q_deg, sensorless=True)

    def _place_retract_pending(self):
        return self.place_after_lift and self.flags.placed and not self.flags.retracted

    def _vertical_retract_active(self):
        return self.mode == "real" and (
            self._place_retract_pending()
            or (self.flags.closed and not self.flags.picked and self._close_pinch_z_m is not None)
        )

    def _vertical_retract_yaw(self, q_deg):
        if self.flags.placed and self._place_release_yaw_deg is not None:
            return self._place_release_yaw_deg
        return float(self.robot_model.world_yaw_deg(q_deg))

    def _authorize_grasped_motion(self, obs, action, tgt_xyz, yaw_deg, pitch_deg=None):
        place_retracting = self._place_retract_pending()
        retracting = place_retracting or self._vertical_retract_active()
        if not (retracting or self.flags.closed or (self.flags.picked and not self.flags.placed)):
            return True, ""
        if place_retracting and action != "raise":
            return False, "grasped_motion_refused"
        vec = finite_vec3(tgt_xyz)
        if vec is None:
            return False, "invalid_target_geometry"
        if yaw_deg is not None and finite_float(yaw_deg) is None:
            return False, "invalid_target_geometry"
        if pitch_deg is not None:
            pitch = finite_float(pitch_deg)
            if pitch is None or abs((pitch - DEFAULT_PITCH_DEG + 180.0) % 360.0 - 180.0) > 5.0:
                return False, "retract_orientation_conflict" if retracting else "grasped_motion_refused"
        cur = self.robot_model.fk_pinch_center(obs.q_deg)
        dz = vec[2] - float(cur[2])
        dxy = math.hypot(vec[0] - float(cur[0]), vec[1] - float(cur[1]))
        pickup = self._pickup_pinch_xyz_m
        anchor_xy = self._place_target_xyz_m() if (self.flags.picked and not self.flags.placed) else pickup
        if (not place_retracting and anchor_xy is not None
                and math.hypot(vec[0] - float(anchor_xy[0]), vec[1] - float(anchor_xy[1])) > 0.005):
            return False, "lower_target_mismatch" if action == "lower" else "grasped_motion_refused"
        if self.mode == "real" and self._close_pinch_z_m is not None and dz > 0.0:
            if vec[2] > self._close_pinch_z_m + REAL_RETRACT_MAX_M:
                return False, "retract_ceiling_exceeded"
        if retracting or (self.mode == "real" and self.flags.closed and action == "raise"):
            if place_retracting and self._retract_stalled:
                return False, "retract_no_progress"
            lift_block = self._lift_block_reason(obs)
            if lift_block and (action == "raise" or dz > 0.0):
                return False, lift_block
            for requested, current in ((yaw_deg, self._vertical_retract_yaw(obs.q_deg)),
                                       (pitch_deg, self.robot_model.pitch_deg(obs.q_deg))):
                if requested is not None and (finite_float(requested) is None
                        or abs((float(requested) - current + 180.0) % 360.0 - 180.0) > 1.0):
                    return False, "retract_orientation_conflict"
            if place_retracting:
                release = self._place_release_xyz_m
                xy_drift_tol = 0.015 if self.mode == "real" else 0.002
                if (release is None or dz <= 0.0 or dxy > xy_drift_tol
                        or math.hypot(vec[0] - release[0], vec[1] - release[1]) > 0.002):
                    return False, "grasped_motion_refused"
                return True, ""
        current_yaw = float(self.robot_model.world_yaw_deg(obs.q_deg))
        ref_yaw = self._pickup_yaw_deg if self._pickup_yaw_deg is not None else current_yaw
        yaw = current_yaw if yaw_deg is None else float(yaw_deg)
        dyaw = abs((yaw - ref_yaw + 90.0) % 180.0 - 90.0)
        if dyaw > (1.0 if action == "jog" else 5.0):
            return False, "lower_target_mismatch" if action == "lower" else "grasped_motion_refused"
        if dz < -1e-4:
            if not self._lower_allowed(obs) or self._pickup_pinch_xyz_m is None:
                return False, "lower_target_mismatch" if action == "lower" else "grasped_motion_refused"
            if vec[2] < float(pickup[2]) - 0.0025:
                return False, "lower_target_mismatch" if action == "lower" else "grasped_motion_refused"
            return True, ""
        if (self.flags.picked and not self.flags.placed and self._place_offset_active()
                and pickup is not None and vec[2] >= float(pickup[2]) + 0.025):
            if not self._lower_allowed(obs):
                return False, "lower_target_mismatch" if action == "lower" else "grasped_motion_refused"
            max_shift = math.hypot(*self.place_offset_xy_m) + 0.020
            if dxy <= max_shift:
                return True, ""
        lift_dxy_tol = 0.015 if self.mode == "real" else 0.005
        if dxy > lift_dxy_tol:
            return False, "grasped_motion_refused"
        return True, ""

    def _sim_place_supported(self, metrics, z_tolerance):
        pos = metrics.get("pen_pos")
        return bool(
            self._pickup_pinch_xyz_m is not None and pos is not None
            and np.linalg.norm(np.asarray(pos[:2]) - self._pickup_pinch_xyz_m[:2]) <= 0.025
            and not metrics.get("desk_arm_collision")
            and metrics.get("object_support_stable") is True
            and int(metrics.get("object_desk_contact_count", 0)) > 0
            and float(metrics.get("object_desk_normal_force_n", 0.0)) >= 0.02
            and abs(float(metrics.get("object_vz_mps", 1.0))) <= 0.01
            and float(metrics.get("object_speed_mps", 1.0)) <= 0.02
            and float(metrics.get("object_tilt_deg", 90.0)) <= 10.0
            and abs(float(metrics.get("pen_lift_m", 1.0))) <= z_tolerance
            and float(metrics.get("pen_displacement_m", 1.0)) <= 0.025
        )

    def _place_ready(self, obs):
        if (obs is None or not self.place_after_lift or not self.flags.picked
                or not self.flags.closed or self.flags.placed or self._grasp_uncertain
                or not self._contact_present() or self._pickup_pinch_xyz_m is None
                or self._close_pinch_z_m is None or not self.floor_guard.ready):
            return False
        if any(r != "target_missing" for r in (obs.reasons or ())):
            return False
        return self._mode_strategy.place_ready(self, obs)

    def _placement_open_requested(self, decision):
        return (decision.action == "gripper" and decision.gripper == "open"
                and self.place_after_lift and self.flags.picked and not self.flags.placed)

    def _place_verified(self, obs):
        if (obs is None or not self.place_after_lift or not self.flags.picked
                or not self.flags.placed or not self.flags.retracted or self._grasp_uncertain
                or self.flags.closed or self._contact_present()
                or not self.floor_guard.ready or self._close_pinch_z_m is None):
            return False
        if any(r != "target_missing" for r in (obs.reasons or ())):
            return False
        pinch_z = float(self.robot_model.fk_pinch_center(obs.q_deg)[2])
        min_retract = 0.035 if (self.mode == "real" and self.support_reader is None) else 0.050
        if pinch_z < float(self._close_pinch_z_m) + min_retract:
            return False
        return self._mode_strategy.verify_place(self, obs)

    def _release_is_unloaded(self, q_deg):
        if self._gripper_state(q_deg) != "open" or self._contact_present() or self._grasp_uncertain:
            return False
        forces = getattr(getattr(self.rig.bus, "env", None), "jaw_contact_forces_n", None)
        if forces is not None:
            loads = tuple(finite_float(force) for force in forces())
            if len(loads) != 2 or any(load is None or load < 0.0 for load in loads):
                return False
            return min(loads) < RELEASE_LOAD_LIMIT_N and max(loads) < 0.25
        if self.mode == "real":
            if hasattr(self.rig.arm, "read_gripper_torque"):
                with self.rig.io_lock:
                    torque = self.rig.arm.read_gripper_torque()
                if gripper_torque_loaded(torque):
                    return False
            load = self._encoder_grip_load_deg()
            return load is not None and abs(load) <= GRIP_UNLOADED_ERROR_DEG
        return not self._has_encoder_grip_load()

    def _view_clear_goal(self, obs):
        if (obs is None or not self.flags.picked or not self.flags.placed or not self.flags.retracted
                or self.flags.closed or self._standby_xy is None or self._retracted_z_m is None
                or self._retracted_xy is None
                or not self.floor_guard.ready or self.clearance_config is None
                or self._obs_drift_detected(obs) or obs.cameras.get("live_pair") is not True
                or not 0 <= self.clock() - obs.t_mono <= self._obs_max_age_s()
                or any(reason != "target_missing" for reason in obs.reasons)
                or not self._release_is_unloaded(obs.q_deg)
                or self._desk_pickup_position is None):
            return None
        pinch = self.robot_model.fk_pinch_center(obs.q_deg)
        if pinch[2] < self._retracted_z_m - 0.001:
            return None
        if self.mujoco_env is not None:
            if self.mujoco_env.gripper_object_contact() or not self._sim_place_supported(self.mujoco_env.metrics(), 0.005):
                return None
        spot = self._inspect_pickup_desk_spot()
        if (spot is not None and spot["upright"]) or not self._placement_view_occluded(obs.q_deg, spot):
            return None
        high_z = self._retracted_z_m + 0.010
        if pinch[2] < high_z - 0.002:
            return (*pinch[:2], high_z)
        if self._view_clear_plan is not None and self._view_clear_plan[0] is obs:
            return self._view_clear_plan[1]
        start = np.asarray(self._retracted_xy)
        pullback = np.asarray(self._standby_xy) - start
        z = max(high_z, float(pinch[2]))
        yaw = self.robot_model.world_yaw_deg(obs.q_deg)
        pitch = self.robot_model.pitch_deg(obs.q_deg)
        for scale in (1.0, 1.25, 1.5, 1.75, 2.0):
            xy = start + scale * pullback
            if not 0.005 < math.dist(start, xy) <= 0.160 or math.dist(pinch[:2], xy) <= 0.005:
                continue
            if float((xy - pinch[:2]) @ pullback) <= 0.0:
                continue
            candidate = (*xy, z)
            predicted = self.robot_model.solve_ik_6dof(candidate, yaw_deg=yaw, pitch_deg=pitch, seed_deg=obs.q_deg)
            if self.robot_model.ik_position_error_m(candidate, predicted) > 0.002:
                continue
            if not any(
                self._pickup_orig_boxes.get(cid) is not None and projection is not None
                and tool_occludes_box(self.robot_model, predicted, projection, self._desk_pickup_position,
                                      self._view_clear_bounds(self._pickup_orig_boxes[cid]), min_overlap=0.005)
                for cid, projection in (("cam0", self.p_cam0), ("cam1", self.p_cam1))
            ):
                self._view_clear_plan = (obs, candidate)
                return candidate
        self._view_clear_plan = (obs, None)
        return None

    def _placement_view_occluded(self, joints, spot=None):
        frames = self._last_desk_frames
        if (frames is None or self._desk_frames_at is None
                or not 0 <= self.clock() - self._desk_frames_at <= self._obs_max_age_s()):
            frames = (None, None)
        return any(
            self._pickup_orig_boxes.get(cid) is not None and projection is not None
            and (spot is None or not spot[cid]["upright"])
            and tool_occludes_box(self.robot_model, joints, projection, self._desk_pickup_position,
                                  self._view_clear_bounds(self._pickup_orig_boxes[cid]), image=image,
                                  min_overlap=0.005)
            for cid, projection, image in zip(("cam0", "cam1"), (self.p_cam0, self.p_cam1), frames)
        )

    @staticmethod
    def _view_clear_bounds(box):
        x0, y0, x1, y1 = box
        margin = max(5.0, float(round(0.2 * max(x1 - x0, y1 - y0)))) + 2.0
        return x0 - margin, y0 - margin, x1 + margin, y1 + margin

    def _fast_transit_allowed(self, action, q_now, tgt_xyz=None, decision_gripper=None):
        if (self.mode != "real" and self.mujoco_env is None) or self.floor_guard is None or not self.floor_guard.ready:
            return False
        floor_z = float(self.floor_guard.floor.z_m)
        cur = self.robot_model.fk_pinch_center(q_now)
        cur_h = float(cur[2]) - floor_z
        if action == "gripper":
            if decision_gripper == "open":
                return not self.flags.closed and not self.flags.picked and not self._contact_present()
            if decision_gripper == "close":
                return True
        if action in ("move_to", "move_toward_target") and not self.flags.closed and not self.flags.picked:
            return cur_h >= 0.045
        if action == "raise":
            return True
        if action == "lower" and (self.flags.picked or self.flags.closed):
            return self._pickup_pinch_xyz_m is not None and float(cur[2]) > float(self._pickup_pinch_xyz_m[2]) + 0.025
        return False

    def _run_with_speed(self, fast, fn, *, v_max=15.0, a_max=40.0, max_step=0.30, max_delta=12.0):
        if not fast:
            return fn()
        cfg = self.rig.governor.cfg
        saved = (cfg.v_max_deg_s, cfg.a_max_deg_s2, cfg.max_step_deg, cfg.max_cmd_delta_deg)
        try:
            cfg.v_max_deg_s = float(v_max)
            cfg.a_max_deg_s2 = float(a_max)
            cfg.max_step_deg = float(max_step)
            cfg.max_cmd_delta_deg = float(max_delta)
            return fn()
        finally:
            cfg.v_max_deg_s, cfg.a_max_deg_s2, cfg.max_step_deg, cfg.max_cmd_delta_deg = saved

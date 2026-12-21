from __future__ import annotations

from dataclasses import replace
import math

import cv2
import numpy as np

from control.session_parts.modes import OBSERVATION_MAX_AGE_S
from domain.types import Observation, finite_float, finite_vec3
from vision.joint_markers import evaluate_camera_reference, evaluate_markerless_reprojection
from vision.kinematics_math import camera_center_from_p, compute_ray_angle_deg
from vision.overlays import normalize_for_vision, normalize_gray
from vision.ir import ir_sample
from vision.markerless_obs import append_jsonl, build_observation, markerless_summary
from vision.target_geometry import triangulate_drag_boxes
from vision.target_spot import track_dark_stereo_pair
from vision.targets import resolve_target
from vision.geometry import ensure_projection_matrix
from vision.tracking import DualCamVisionTracker
from vision.tracking_parts import OCCLUDED_CLOSE_MAX_AGE_S

MAX_TARGET_REPROJ_PX = 12.0

def _markerless_state(pair):
    if pair is None:
        return {"status": "idle", "views": {}}
    views = {}
    for cam, view in pair.views.items():
        views[cam] = {
            "status": view.status,
            "confirmed": int(view.confirmed_count),
            "candidates": int(view.candidate_count),
            "estimated": int(view.estimated_count),
            "two_view": view.two_view,
            "fixed_tip": view.fixed_tip.status if view.fixed_tip else "missing",
            "moving_tip": view.moving_tip.status if view.moving_tip else "missing",
            "tip_midpoint": list(view.tip_midpoint) if view.tip_midpoint else None,
            "joint_points": {
                name: {"uv": p.get("uv"), "status": p.get("status")}
                for name, p in (view.joint_points or {}).items()
                if isinstance(p, dict)
            },
        }
    return {"status": pair.status, "summary": markerless_summary(pair), "views": views}

def _landmark_summary(obs):
    if not obs:
        return {"valid": False, "reason": "unavailable", "valid_landmarks": {}}
    tri = obs.get("triangulated") or {}
    valid = {}
    for name, item in tri.items():
        if isinstance(item, dict) and item.get("valid") and item.get("xyz") is not None:
            valid[name] = {
                "xyz_m": [round(float(x), 4) for x in item["xyz"]],
                "reprojection_error_px": (None if item.get("reprojection_error_px") is None
                                          else round(float(item["reprojection_error_px"]), 2)),
            }
    return {
        "valid": bool(obs.get("valid")),
        "reasons": list(obs.get("reasons") or []),
        "valid_landmarks": valid,
        "endpoints_3d": obs.get("endpoints_3d"),
    }

class SessionObservationMixin:
    @staticmethod
    def _target_point(target):
        gp = getattr(target, "grasp_point_m", None)
        return target.xyz_m if gp is None else gp

    @staticmethod
    def _tracker_drift_detected(tracker_obs):
        if tracker_obs is None:
            return False
        return bool(
            getattr(tracker_obs, "camera_drift_detected", False)
            or getattr(tracker_obs, "drift_detected", False)
        )

    @staticmethod
    def _obs_drift_detected(obs):
        if obs is None:
            return False
        return bool(
            getattr(obs, "drift_detected", False)
            or getattr(obs, "camera_drift_detected", False)
        )

    @staticmethod
    def _target_geometry_valid(target):
        if target is None:
            return False
        if finite_vec3(getattr(target, "xyz_m", None)) is None:
            return False
        if finite_float(getattr(target, "yaw_deg", None)) is None:
            return False
        raw_radius = getattr(target, "radius_m", None)
        if raw_radius is not None:
            rad = finite_float(raw_radius)
            if rad is None or rad < 0.0:
                return False
        raw_height = getattr(target, "height_m", None)
        if raw_height is not None:
            height = finite_float(raw_height)
            if height is None or height <= 0.0:
                return False
        raw_grasp = getattr(target, "grasp_point_m", None)
        if raw_grasp is not None and finite_vec3(raw_grasp) is None:
            return False
        return True

    def _valid_stereo_cams(self, visible_cams):
        if not isinstance(visible_cams, (list, tuple)) or len(visible_cams) != 2:
            return False
        if not all(isinstance(c, str) and c for c in visible_cams):
            return False
        if visible_cams[0] == visible_cams[1]:
            return False
        cam_set = frozenset(visible_cams)
        allowed = {frozenset(("cam0", "cam1")), frozenset(self.mujoco_cams)}
        return cam_set in allowed

    def _stereo_evidence_valid(self, obs, target=None, *, allowed_sources=None):
        if obs is None or self._obs_drift_detected(obs) or "camera_reference_unverified" in obs.reasons:
            return False
        if not isinstance(obs.cameras, dict) or obs.cameras.get("live_pair") is not True:
            return False
        tgt = obs.target if target is None else target
        if tgt is None or not self._target_geometry_valid(tgt):
            return False
        if allowed_sources is not None and tgt.source not in allowed_sources:
            return False
        if not self._valid_stereo_cams(tgt.visible_cams):
            return False
        reproj = finite_float(tgt.reproj_err_px)
        limit = self._drag_max_reproj_px() if getattr(tgt, "source", None) == "gui_drag_2cam" else MAX_TARGET_REPROJ_PX
        if reproj is None or not 0.0 <= reproj <= limit:
            return False
        return True

    def _read_frames(self):
        self._captured_frames = None
        if self.mode == "mujoco" and self.mujoco_env is not None:
            c0, c1 = self.mujoco_cams
            frames = self.mujoco_env.render_multicam((c0, c1))
            return np.asarray(frames[c0]), np.asarray(frames[c1])
        if self.camera is not None:
            if hasattr(self.camera, "read_captured_pair"):
                self._captured_frames = self.camera.read_captured_pair()
                return tuple(frame.image for frame in self._captured_frames)
            f0, f1 = self.camera.read_pair()
            return np.asarray(f0), np.asarray(f1)
        return None

    def _read_ir_sample(self):
        ir, frame = ir_sample(self.ir_source, "ir source not configured")
        captured_at = frame.get("t_mono") if isinstance(frame, dict) else None
        frame_age_ok = isinstance(captured_at, (int, float)) and 0 <= self.clock() - captured_at <= OBSERVATION_MAX_AGE_S
        skew_ok = frame_age_ok and self._captured_frames is not None and all(
            abs(capture.captured_monotonic - captured_at) <= getattr(self.camera, "max_pair_skew_s", 0.1)
            for capture in self._captured_frames
        )
        if self.p_ir is not None and not (ir.get("valid") is True and not ir.get("frame_stale") and skew_ok):
            ir.update(frame_stale=True, reason="ir_frame_stale")
        if frame is None or ir.get("frame_stale") or ir.get("valid") is not True:
            return ir, None, None
        return ir, normalize_gray(np.asarray(frame["gray"])), captured_at

    def _camera_reference_matches(self, verdict):
        error = finite_float(verdict.get("mean_err_px"))
        return (verdict.get("status") == "match" and not verdict.get("drift_detected")
                and error is not None and 0.0 <= error <= self.max_joint_drift_px)

    def _camera_references_verified(self, verdicts):
        if not isinstance(verdicts, dict) or set(verdicts) != {"cam0", "cam1"}:
            return False
        vals = tuple(verdicts.values())
        if all(self._camera_reference_matches(v) for v in vals):
            return True
        if self.mode == "real" and self.calibration_valid:
            if any(v.get("drift_detected") for v in vals):
                return False
            if any(self._camera_reference_matches(v) for v in vals) and all(
                self._camera_reference_matches(v) or v.get("status") == "insufficient_reference_points"
                for v in vals
            ):
                return True
        return False

    def _promote_camera_projections(self, pair, updates, frames):
        with self.lock:
            self.bump_epoch()
            self.p_cam0, self.p_cam1 = pair
            self._calibration_version += 1
            self._online_refinement_mode.update({cid: entry["mode"] for cid, entry in updates.items()})
            self._last_obs = None
            self._obs_view_cache.clear()
            self._last_tracker_obs = None
            self._desk_candidate = None
            self._preview_pair_cache.clear()
            self._pinned_preview_pair = None
            self.target_override = None
            if isinstance(self.tracker, DualCamVisionTracker):
                self.tracker.p_side, self.tracker.p_top = pair
                self.tracker.reset_lock()
            if self.operator_drag_target is not None and not self._drag_consumed:
                try:
                    self._reconstruct_drag_after_refinement(frames)
                except Exception:
                    self._expire_drag_state()
            else:
                self._clear_live_track()

    def _reconstruct_drag_after_refinement(self, frames):
        boxes = self._live_track_boxes
        if self._drag_pending is not None or not self._drag_fresh() or not {"cam0", "cam1"} <= boxes.keys():
            self._expire_drag_state()
            return
        previous = self.operator_drag_target
        refs = self._drag_ref_sizes
        floor = self.floor_guard.floor
        floor_z = floor.z_m if floor is not None else None
        limit = self._drag_max_reproj_px()
        b0, b1, tracked = track_dark_stereo_pair(
            *frames, boxes["cam0"], boxes["cam1"], self.p_cam0, self.p_cam1,
            ref0=refs.get("cam0"), ref1=refs.get("cam1"), floor_z_m=floor_z, max_reproj_px=limit,
            label=previous.label, clock=self.clock,
        )
        if tracked is None:
            self._expire_drag_state()
            return
        target, _ = triangulate_drag_boxes(b0, b1, self.p_cam0, self.p_cam1, label=previous.label,
                                           floor_z_m=floor_z, max_reproj_px=limit, frames=frames, clock=self.clock)
        if (not self._target_geometry_valid(target) or target.reproj_err_px > limit
                or math.dist(target.xyz_m, previous.xyz_m) > max(0.004, previous.radius_m or 0.0)):
            self._expire_drag_state()
            return
        self._clear_live_track()
        self._drag_calibration_version = self._calibration_version
        self.operator_drag_target = self._live_track_target = replace(target, t_mono=previous.t_mono)
        self._drag_boxes = {"cam0": list(b0), "cam1": list(b1)}
        self._live_track_boxes = {"cam0": list(b0), "cam1": list(b1)}
        self._drag_ref_sizes = refs
        self._drag_confirmed_at = None
        self._initial_object_z_m = self._live_track_base_z_m = target.xyz_m[2]
        self._live_shape_offset = np.subtract(target.xyz_m, tracked.xyz_m)

    def _observe_camera_references(self, frames, q_deg, *, refine, raw_frames=None):
        slots = ("cam0", "cam1")
        pair = (self.p_cam0, self.p_cam1)
        if any(p is None for p in pair):
            return {}, None, {}
        if self.mujoco_env is not None:
            references = {}
            for slot, camera, projection in zip(slots, self.mujoco_cams, pair, strict=True):
                rendered = ensure_projection_matrix(self.mujoco_env.camera_matrices(camera))
                rendered_unit = rendered / np.linalg.norm(rendered)
                projection_unit = projection / np.linalg.norm(projection)
                matches = np.allclose(rendered_unit, projection_unit) or np.allclose(rendered_unit, -projection_unit)
                references[slot] = {"status": "match" if matches else "mismatch",
                                    "mean_err_px": 0.0 if matches else None, "drift_detected": not matches}
            return references, None, {}
        fast = [evaluate_camera_reference(frame, None, q_deg, projection, self.robot_model, self.max_joint_drift_px)
                for frame, projection in zip(frames, pair, strict=True)]
        if raw_frames is not None:
            for idx, (verdict, raw_img, projection) in enumerate(zip(fast, raw_frames, pair, strict=True)):
                if verdict.get("status") == "insufficient_reference_points" and raw_img is not None:
                    alt = evaluate_camera_reference(raw_img, None, q_deg, projection, self.robot_model, self.max_joint_drift_px)
                    if alt.get("status") != "insufficient_reference_points" or alt.get("matched_count", 0) > verdict.get("matched_count", 0):
                        fast[idx] = alt
        updates = {}
        if refine and self._extrinsic_refiner is not None:
            active_task = bool(
                (self.operator_drag_target is not None and not self._drag_consumed)
                or self.flags.closed
                or self.flags.picked
            )
            for idx, cid in enumerate(slots):
                if self.mode == "real" and active_task and self._camera_reference_matches(fast[idx]):
                    continue
                try:
                    src_img = raw_frames[idx] if (raw_frames is not None and raw_frames[idx] is not None) else frames[idx]
                    entry = self._extrinsic_refiner.update(cid, src_img, q_deg, self.robot_model,
                                                          pair[idx], pair[1 - idx], self.max_joint_drift_px)
                    if entry is not None:
                        updates[cid] = entry
                except (ValueError, cv2.error, np.linalg.LinAlgError):
                    continue
        markerless = None
        aruco_already_matched = self.mode == "real" and any(self._camera_reference_matches(v) for v in fast)
        if (self.markerless is not None and not aruco_already_matched
                and (any(v.get("status") == "insufficient_reference_points" for v in fast)
                     or any(u["mode"] == "single_frame_recovery" for u in updates.values()))):
            try:
                markerless = self.markerless.observe_pair("cam0", frames[0], "cam1", frames[1], p0=pair[0], p1=pair[1])
            except Exception:
                pass
        views = [None if markerless is None else markerless.views.get(cid) for cid in slots]
        for idx, verdict in enumerate(fast):
            if views[idx] is not None and verdict.get("status") == "insufficient_reference_points":
                fast[idx] = evaluate_camera_reference(frames[idx], views[idx], q_deg, pair[idx], self.robot_model,
                                                       self.max_joint_drift_px)
        verdicts = dict(zip(slots, fast, strict=True))
        if updates:
            candidate = list(pair)
            verified = dict(verdicts)
            for idx, cid in enumerate(slots):
                if cid not in updates:
                    continue
                update = updates[cid]
                candidate[idx] = ensure_projection_matrix(update["projection"])
                src_img = raw_frames[idx] if (raw_frames is not None and raw_frames[idx] is not None) else frames[idx]
                if update["mode"] == "single_frame_recovery" and self.mode != "real":
                    verified[cid] = evaluate_markerless_reprojection(views[idx], q_deg, candidate[idx],
                                                                    self.robot_model, self.max_joint_drift_px)
                else:
                    verified[cid] = evaluate_camera_reference(src_img, views[idx], q_deg, candidate[idx],
                                                              self.robot_model, self.max_joint_drift_px)
            baseline = np.linalg.norm(camera_center_from_p(candidate[0]) - camera_center_from_p(candidate[1]))
            if (self._camera_references_verified(verified) and baseline >= 0.15
                    and 20.0 <= compute_ray_angle_deg(*candidate) <= 160.0):
                self._promote_camera_projections(tuple(candidate), updates, frames)
                return verified, markerless, {cid: {k: v for k, v in entry.items() if k != "projection"}
                                              for cid, entry in updates.items()}
        return verdicts, markerless, {}

    def observe(self, *, close_increment=False, enclosed_squeeze=False) -> Observation:
        with self._observe_lock:
            epoch = self._stop_epoch
            floor_at_capture = self.floor_guard.floor
            q_deg = self.rig.present_deg()
            now = self.clock()
            self._pose_snapshot = (now, dict(q_deg))
            self._obs_seq += 1
            oid = f"{self._obs_seq}-{now:.3f}"
            reasons = []
            frames = None
            cam_info = {"available": False, "ok": False, "reason": "no camera configured", "brightness": {}}
            try:
                frames = self._read_frames()
                if frames is not None and (len(frames) != 2 or any(
                    not isinstance(frame, np.ndarray) or frame.ndim not in (2, 3)
                    or (frame.ndim == 3 and frame.shape[2] not in (3, 4))
                    or min(frame.shape[:2]) < 8 for frame in frames
                )):
                    frames = None
                    reasons.append("camera_read_failed")
            except Exception as exc:
                cam_info = {"available": True, "ok": False, "reason": f"{type(exc).__name__}: {exc}", "brightness": {}}
                reasons.append("camera_read_failed")
            if frames is not None:
                f0, f1 = frames
                raw_frames = frames
                for cid, frame in (("cam0", f0), ("cam1", f1)):
                    want = self.expected_frame_sizes.get(cid)
                    got = (int(frame.shape[1]), int(frame.shape[0]))
                    if want is not None and got != want:
                        reasons.append(f"{cid}_frame_size_mismatch:{got[0]}x{got[1]}_expected_{want[0]}x{want[1]}")
                self._last_frames_t = (min(f.captured_monotonic for f in self._captured_frames)
                                       if self._captured_frames is not None else self.clock())
                self._last_frames_seq += 1
                if self.mode == "real":
                    samples = tuple((f.sequence, f.captured_monotonic) for f in self._captured_frames or ())
                    read_at = self.clock()
                    valid_pair = (len(samples) == 2
                                  and all(0 <= read_at - t <= self._obs_max_age_s()
                                          for _, t in samples)
                                  and abs(samples[0][1] - samples[1][1]) <= getattr(self.camera, "max_pair_skew_s", 0.1)
                                  and (not self._last_capture_pair or all(
                                      seq > prev and at > old for (seq, at), (prev, old) in zip(samples, self._last_capture_pair)
                                  )))
                    if valid_pair:
                        self._last_capture_pair = samples
                    else:
                        reasons.append("camera_frame_stale")
                n0, q0 = normalize_for_vision(f0)
                n1, q1 = normalize_for_vision(f1)
                frames = (n0, n1)
                cam_info = {"available": True, "ok": True, "reason": "",
                            "live_pair": all(float(cv2.meanStdDev(frame)[1].max()) >= 8.0 for frame in frames),
                            "brightness": {"cam0": q0, "cam1": q1},
                            "enhanced": {"cam0": q0["status"] == "washed_out", "cam1": q1["status"] == "washed_out"}}
                if self._captured_frames is not None:
                    cam_info["captures"] = {
                        name: {"captured_monotonic": f.captured_monotonic, "sequence": f.sequence}
                        for name, f in zip(("cam0", "cam1"), self._captured_frames)
                    }
                    track_pair = tuple((f.sequence, f.captured_monotonic) for f in self._captured_frames)
                else:
                    track_pair = tuple((self._last_frames_seq, self._last_frames_t) for _ in (0, 1))
                    cam_info["captures"] = {
                        cid: {"sequence": seq, "captured_monotonic": at}
                        for cid, (seq, at) in zip(("cam0", "cam1"), track_pair)
                    }
                if self.mode != "mujoco":
                    for cid, q in (("cam0", q0), ("cam1", q1)):
                        if q["status"] == "dark":
                            reasons.append(f"{cid}_frame_dark")
            ir, ir_frame, ir_capture_t = self._read_ir_sample()
            self._last_ir_frame = ir_frame
            tracker_obs = None
            markerless_pair = None
            landmark_obs = None
            target = None
            target_info = {}
            drift = False
            drift_err = None
            lift_visual = 0.0
            if frames is not None:
                f0, f1 = frames
                uses_camera_calibration = self.p_cam0 is not None or self.p_cam1 is not None or self.target_spec.kind != "xyz"
                if self.mode == "real" or (self.mujoco_env is not None and uses_camera_calibration):
                    reprojection, markerless_pair, refined = self._observe_camera_references(
                        frames, q_deg, refine=self.mode == "real" and not reasons and cam_info["live_pair"],
                        raw_frames=raw_frames,
                    )
                    cam_info["reference_reprojection"] = reprojection
                    if refined:
                        cam_info["online_refined"] = refined
                    if not self._camera_references_verified(reprojection):
                        reasons.append("camera_reference_unverified")
                    measured = [finite_float(v.get("mean_err_px")) for v in reprojection.values()]
                    drift_err = max((err for err in measured if err is not None), default=None)
                    drift = any(v.get("drift_detected") for v in reprojection.values())
                if not enclosed_squeeze and not reasons and self.mode != "dry_run":
                    self._update_live_drag_track(*raw_frames, pair=track_pair, capture_domain="observe")
                allow_occlusion = (
                    (self.target_spec.label or "").casefold() == "eraser"
                    and not reasons
                    and (self.mode == "mujoco" or self._captured_frames is not None)
                    and 0 <= self.clock() - self._last_frames_t <= OCCLUDED_CLOSE_MAX_AGE_S
                )
                skip_real_tracker = (
                    isinstance(self.tracker, DualCamVisionTracker)
                    and (
                        (self.mode == "dry_run" and self.camera is not None)
                        or (self.flags.placed and self._pickup_orig_boxes and self.support_reader is None)
                        or (self.operator_drag_target is not None and not self._drag_consumed and self._drag_fresh())
                    )
                )
                if self.tracker is not None and not skip_real_tracker and not enclosed_squeeze:
                    try:
                        model_arg = {"robot_model": self.robot_model,
                                     "floor_z_m": floor_at_capture.z_m if floor_at_capture else 0.0,
                                     "captured_monotonic": self._last_frames_t,
                                     "allow_approach_occlusion": allow_occlusion,
                                     } if isinstance(self.tracker, DualCamVisionTracker) else {}
                        tracker_obs = self.tracker.observe(
                            *(raw_frames if allow_occlusion else frames),
                            expect_lift=self.flags.closed, joint_deg=q_deg,
                            marker_mode=self.marker_mode, max_joint_drift_px=self.max_joint_drift_px,
                            object_radius_m=self._target_radius,
                            held_offset_m=self._held_offset if self.flags.closed else None,
                            **model_arg,
                        )
                    except Exception as exc:
                        self.last_error = f"tracker:{type(exc).__name__}:{exc}"
                        tracker_obs = None
                        reasons.append("tracker_error")
                need_markerless = (
                    self.mode != "real" and self.markerless is not None
                    and not (close_increment and self.mujoco_env is not None)
                    and not (self.mode == "dry_run" and self.camera is not None)
                    and not (self.mode == "mujoco" and (
                        self.flags.placed or (self._drag_authorized is not None and not self._drag_consumed)
                        or (tracker_obs is not None and tracker_obs.pen_lock_source == "approach_self_occluded")
                    ))
                )
                if need_markerless:
                    try:
                        markerless_pair = self.markerless.observe_pair(
                            "cam0", f0, "cam1", f1, p0=self.p_cam0, p1=self.p_cam1
                        )
                    except Exception:
                        markerless_pair = None
                if markerless_pair is not None and self.p_cam0 is not None and self.p_cam1 is not None:
                    try:
                        views = []
                        for cid in ("cam0", "cam1"):
                            view = markerless_pair.views.get(cid)
                            if view is not None:
                                views.append(self.markerless.to_landmark_view(view, camera_id=cid))
                        if len(views) == 2:
                            landmark_obs = build_observation(
                                views,
                                calibration={"cameras": {"cam0": self.p_cam0.tolist(), "cam1": self.p_cam1.tolist()}},
                            )
                    except Exception:
                        landmark_obs = None
                target, target_info = resolve_target(
                    self.target_spec, tracker_obs, frames, self.p_cam0, self.p_cam1,
                    detector=self.detector, clock=self.clock,
                    ir_frame=ir_frame, p_ir=self.p_ir if self.ir_calibration_accepted else None,
                    q_deg=q_deg, ir_capture_t=ir_capture_t, allow_approach_occlusion=allow_occlusion,
                    robot_model=self.robot_model, floor_z_m=floor_at_capture.z_m if floor_at_capture else 0.0,
                    captured_monotonic=self._last_frames_t,
                    frame_sequences=tuple(seq for seq, _ in track_pair),
                    expect_lift=self.flags.closed,
                )
                if target is not None and target.confirmed_capture_t_mono is not None:
                    target = replace(target, selection_generation=self._drag_generation,
                                     calibration_version=self._calibration_version)
                if (target is not None and self.flags.closed and self._pickup_ref_info and tracker_obs is not None
                        and self._observed_appearance_mismatch(raw_frames, tracker_obs)):
                    target = None
                    target_info = {"reason": "pickup_appearance_mismatch"}
                if (self.mode == "real" and self._drag_consumed and self.flags.closed
                        and self._held_offset is not None):
                    predicted_held = self.robot_model.fk_pinch_center(q_deg) + np.asarray(self._held_offset)
                    pickup_pos = self._desk_pickup_position
                    if target is not None and target.source == "triangulated_2cam":
                        dist_held = float(np.linalg.norm(predicted_held - np.asarray(target.xyz_m)))
                        dist_pick = (float(np.linalg.norm(np.asarray(pickup_pos) - np.asarray(target.xyz_m)))
                                     if pickup_pos is not None else dist_held)
                        if dist_held > 0.020 and dist_pick > 0.020:
                            target = None
                            target_info = {"reason": "held_background_distractor"}
                    if (target is None and self._live_track_target is not None
                            and not any(self._live_track_misses.values())
                            and self._tracked_pair == ("observe", track_pair)
                            and self._live_track_target.frame_sequences == tuple(seq for seq, _ in track_pair)
                            and self._drag_calibration_version == self._calibration_version):
                        lt = self._live_track_target
                        lt_reproj = finite_float(lt.reproj_err_px)
                        if (lt_reproj is not None and 0.0 <= lt_reproj <= self._drag_max_reproj_px()
                                and self._target_geometry_valid(lt)):
                            target = replace(
                                lt,
                                source="held_shape_fit_2cam",
                                object_confirmed_t_mono=self._last_frames_t,
                                confirmed_capture_t_mono=self._last_frames_t,
                                stereo_confirmed_t_mono=self._last_frames_t,
                                confirmed_source="held_shape_fit_2cam",
                                frame_sequences=tuple(seq for seq, _ in track_pair),
                                selection_generation=self._drag_generation,
                                calibration_version=self._calibration_version,
                            )
                            target_info = {
                                "source": "held_shape_fit_2cam",
                                "lift_visual_mm": float(self._live_track_lift_mm),
                            }
                if target is not None and not self._target_geometry_valid(target):
                    reasons.append("invalid_target_geometry")
                    target = None
                elif target is None and target_info.get("reason") == "invalid_target_geometry":
                    reasons.append("invalid_target_geometry")
                if not enclosed_squeeze and self.operator_drag_target is not None and not self._drag_consumed:
                    drag = self._drag_authorized
                    drag_reproj = finite_float(drag.reproj_err_px) if drag is not None else None
                    closing_with_fresh_track = (close_increment and not self.flags.closed and not self.flags.picked
                                                and not self._grasp_uncertain)
                    if self._drag_locked() and not closing_with_fresh_track:
                        reasons.append("drag_locked")
                        target = None
                    elif not self._drag_fresh():
                        self._expire_drag_state()
                        reasons.append("drag_expired")
                        target = None
                    elif reasons:
                        target = None
                    elif cam_info.get("live_pair") is not True:
                        reasons.append("camera_not_live")
                        target = None
                    elif drag is None or self._drag_calibration_version != self._calibration_version:
                        target = None
                    elif not self._target_geometry_valid(drag):
                        reasons.append("invalid_target_geometry")
                        target = None
                    elif drag_reproj is None or not 0.0 <= drag_reproj <= self._drag_max_reproj_px():
                        reasons.append("target_reproj_error")
                        target = None
                    elif not self._valid_stereo_cams(drag.visible_cams) and drag.self_occluded_cam is None:
                        reasons.append("drag_invalid_cameras")
                        target = None
                    else:
                        target = drag
                        target_info = {
                            "source": "gui_drag_2cam",
                            "drag_age_s": now - self._drag_created_t_mono,
                        }
                        if drag.self_occluded_cam is not None:
                            target_info["self_occluded_cam"] = drag.self_occluded_cam
                elif self._drag_expired_latch:
                    reasons.append("drag_expired")
                    target = None
                lift_visual = float(target_info.get("lift_visual_mm", 0.0) or 0.0)
                if target is not None and target.kind == "object" and target.source == "yolo_2cam":
                    if self._initial_object_z_m is not None:
                        lift_visual = max(0.0, (target.xyz_m[2] - self._initial_object_z_m) * 1000.0)
                if target is not None and target.source == "last_locked_2cam":
                    lift_visual = 0.0
                    if self.mode == "real":
                        reasons.append("target_lock_unconfirmed")
                drift = drift or self._tracker_drift_detected(tracker_obs)
                if drift:
                    reasons.append("camera_drift")
                if target is not None and target.source == "approach_self_occluded" and reasons:
                    target = None
            else:
                if self.mode != "dry_run" or self.target_spec.kind != "xyz":
                    reasons.append("camera_unavailable")
                if self.target_spec.kind == "xyz":
                    target, target_info = resolve_target(self.target_spec, None, None, None, None, clock=self.clock)
            if target is not None and not self._target_geometry_valid(target):
                reasons.append("invalid_target_geometry")
                target = None
            if target is None and "target_missing" not in reasons and self.target_spec.kind != "xyz":
                reasons.append("target_missing")
            max_reproj = self._drag_max_reproj_px() if (target is not None and target.source == "gui_drag_2cam") else MAX_TARGET_REPROJ_PX
            if target is not None and target.kind != "xyz":
                reproj_val = finite_float(target.reproj_err_px)
                if reproj_val is None or not 0.0 <= reproj_val <= max_reproj:
                    reasons.append("target_reproj_error")
            if (not reasons and target is not None and target.kind in ("pen", "object")
                    and self._valid_stereo_cams(target.visible_cams) and self._initial_object_z_m is None
                    and not self.flags.closed and not self.flags.picked):
                self._initial_object_z_m = float(target.xyz_m[2])
            if not reasons and target is not None and getattr(target, "radius_m", None):
                self._target_radius = float(target.radius_m)
            if (not self._releasing_for_place and self.flags.closed and self._held_offset is not None
                    and self.target_spec.kind in ("pen", "object")):
                separated = not self._contact_present()
                if target is not None and self._valid_stereo_cams(target.visible_cams):
                    predicted = self.robot_model.fk_pinch_center(q_deg) + np.asarray(self._held_offset)
                    visual_consistent = np.linalg.norm(predicted - np.asarray(target.xyz_m)) <= 0.015
                    separated |= not visual_consistent
                if separated:
                    still_loaded = self._has_encoder_grip_load()
                    if still_loaded or self.flags.picked:
                        self._grasp_uncertain = True
                        self.flags.picked = False
                        self.flags.lifted = False
                        self.flags.placed = False
                        self.flags.retracted = False
                        if not still_loaded:
                            self.flags.closed = False
                        self._held_offset = None
                        self._pickup_pinch_xyz_m = None
                        self._close_pinch_z_m = None
                        self.rig.gripper_contact = bool(still_loaded)
                        reasons.append("grasp_state_uncertain")
                    else:
                        self.flags.reset_all()
                        self._held_offset = None
                        self._pickup_pinch_xyz_m = None
                        self._close_pinch_z_m = None
                        self._initial_object_z_m = None
                        self._target_radius = None
                        self._pickup_id = None
                        self._picked_label = None
                        self._pickup_yaw_deg = None
                        self._lift_stalled_steps = 0
                        self._clear_pickup_desk_spot()
                        self.rig.gripper_contact = False
            if not close_increment and target is not None and getattr(target, "grasp_point_m", None) is None:
                try:
                    gp = self._grasp_point_for(target)
                except Exception:
                    gp = tuple(float(v) for v in target.xyz_m)
                if finite_vec3(gp) is None:
                    reasons.append("invalid_target_geometry")
                    target = None
                else:
                    target.grasp_point_m = gp
            if self.target_spec.kind in ("pen", "object") and not self.calibration_valid:
                reasons.append("calibration_missing")
            if self.require_ir:
                if ir.get("frame_stale"):
                    reasons.append("ir_frame_stale")
                elif not ir.get("valid"):
                    reasons.append("ir_missing" if ir.get("status") != "stale" else "ir_stale")
                elif not ir.get("observation_valid"):
                    reasons.append("ir_observation_invalid")
            floor = self.floor_guard.floor if self.floor_guard is not None else None
            if floor is None or not floor.calibrated:
                reasons.append("floor_uncalibrated")
            markerless_state = _markerless_state(markerless_pair)
            markerless_state["landmarks"] = _landmark_summary(landmark_obs)
            if epoch != self._stop_epoch or floor_at_capture is not floor:
                reasons.append("observation_invalidated")
            ready_at = self.clock()
            obs = Observation(
                t_mono=ready_at,
                command_epoch=epoch,
                captured_monotonic=self._last_frames_t if frames is not None else None,
                lift_visual_mm=lift_visual,
                observation_id=oid,
                q_deg=q_deg,
                target=target,
                target_spec=self.target_spec,
                markerless=markerless_state,
                ir=ir,
                cameras=cam_info,
                floor=floor,
                drift_detected=drift,
                gripper_visual_3d_mm=dict(getattr(tracker_obs, "gripper_visual_3d_mm", {}) or {}),
                pen_analysis=dict(target_info),
                reasons=sorted(set(reasons)),
            )
            if self.support_reader is not None and self._pickup_id is not None:
                try:
                    obs.support = self.support_reader()
                except Exception:
                    obs.reasons.append("placement_support_unavailable")
            self._last_tracker_obs = tracker_obs
            self._last_frames = frames
            self._last_desk_frames = raw_frames if frames is not None else None
            self._desk_frames_at = obs.captured_monotonic
            self._last_observed_pair = track_pair if frames is not None else None
            self._last_desk_spot = None
            self._last_lift_visual_mm = lift_visual
            self._last_drift_err_px = drift_err
            self._last_target_info = dict(target_info or {})
            self._last_markerless_pair = markerless_pair
            self._last_obs = obs
            self._obs_view_cache[obs.observation_id] = (
                self._last_frames,
                self._last_markerless_pair,
                self._last_tracker_obs,
                self._last_ir_frame,
            )
            while len(self._obs_view_cache) > 4:
                self._obs_view_cache.pop(next(iter(self._obs_view_cache)))
            if (not close_increment and not self.flags.closed and not self.flags.picked and not obs.reasons
                    and target is not None and target.source in ("triangulated_2cam", "desk_plane_confirmed", "gui_drag_2cam")):
                pinch = self.robot_model.fk_pinch_center(obs.q_deg)
                unobstructed = (
                    math.dist(pinch[:2], target.xyz_m[:2]) >= 0.035
                    or float(pinch[2]) >= float(target.xyz_m[2]) + 0.045
                )
                if (self._standby_xy is None and self._valid_stereo_cams(target.visible_cams)
                        and math.dist(pinch[:2], target.xyz_m[:2]) >= 0.035):
                    self._standby_xy = tuple(pinch[:2])
                if self._matching_pickup_reference(obs) is None and (unobstructed or self._desk_candidate is None):
                    reference = self._sample_pickup_reference(obs)
                    if reference[2] is not None:
                        self._desk_candidate = (target, self._selection_id, self._calibration_version, obs.t_mono, reference)
            if self.place_after_lift and not self.flags.picked and (
                self._lift_verified(obs)
                or (self.mode == "real" and self.support_reader is None and self._real_sensorless_lift_verified(obs))
            ):
                self.flags.picked = True
            try:
                append_jsonl(self._obs_log_path, {
                    "observation_id": oid, "t_mono": now, "mode": self.mode, "q_deg": q_deg,
                    "target": None if target is None else target.to_dict(),
                    "reasons": list(obs.reasons), "markerless": markerless_state,
                    "cameras": obs.cameras, "ir": {k: obs.ir.get(k) for k in ("valid", "status", "observation_valid")},
                })
            except Exception:
                pass
            return obs

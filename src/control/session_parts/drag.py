from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from domain.types import TargetObservation, finite_float
from vision.target_geometry import dark_box_silhouette, triangulate_drag_boxes
from vision.target_spot import (
    sample_dark_box_appearance,
    snap_drag_box_to_dark_object,
    track_dark_box,
    track_dark_stereo_pair,
)
from vision.geometry import project_point, triangulate_dlt
from vision.tracking_parts import (
    APPROACH_CONFIRM_MAX_GAP_S,
    DESK_CONFIRM_MAX_AGE_S,
    OCCLUDED_CLOSE_MAX_AGE_S,
    STEREO_CONTINUITY_MAX_AGE_S,
    verify_approach_views,
)

MAX_TARGET_REPROJ_PX = 12.0

class SessionDragMixin:
    def set_drag_pending(self, ticket, *, bump=True):
        with self.rig._cancel_lock:
            self._drag_pending = ticket
            if bump:
                self._stop_epoch += 1
            return self._stop_epoch

    def _drag_max_reproj_px(self):
        max_w = 0
        if self._last_frames is not None:
            for f in self._last_frames:
                if f is not None and hasattr(f, "shape") and len(f.shape) >= 2:
                    max_w = max(max_w, int(f.shape[1]))
        if max_w > 1280:
            return round(MAX_TARGET_REPROJ_PX * float(max_w) / 1280.0, 1)
        return MAX_TARGET_REPROJ_PX

    def _drag_fresh(self):
        drag = self.operator_drag_target
        if drag is None or self._drag_consumed:
            return False
        created_t = finite_float(drag.t_mono if self._drag_created_t_mono is None else self._drag_created_t_mono)
        confirmed = finite_float(self._drag_confirmed_at) if self._drag_confirmed_at is not None else created_t
        max_age = float(getattr(self, "drag_max_age_s", 30.0))
        now = self.clock()
        return bool(created_t is not None and confirmed is not None and created_t <= confirmed
                    and 0.0 <= now - confirmed <= now - created_t <= max_age)

    def _drag_matches(self, target):
        drag = self.operator_drag_target
        if (target is None or drag is None
                or not self._target_geometry_valid(target) or not self._target_geometry_valid(drag)
                or len(set(target.visible_cams)) < 2
                or target.source not in ("triangulated_2cam", "desk_plane_confirmed", "yolo_2cam")
                or target.label.casefold() != drag.label.casefold()):
            return False
        reproj = finite_float(target.reproj_err_px)
        if reproj is None or not 0.0 <= reproj <= MAX_TARGET_REPROJ_PX:
            return False
        if target.source == "desk_plane_confirmed":
            conf_t = finite_float(target.object_confirmed_t_mono)
            if conf_t is None or not 0.0 <= self.clock() - conf_t <= DESK_CONFIRM_MAX_AGE_S:
                return False
        if not math.dist(drag.xyz_m, target.xyz_m) <= 0.010:
            return False
        if self.mode != "real":
            return True
        return bool(self._drag_frame_seq and self._last_capture_pair and all(
            seq > prev and when > old
            for (seq, when), (prev, old) in zip(self._last_capture_pair, self._drag_frame_seq)
        ))

    def _drag_locked(self):
        return bool(
            self.flags.closed
            or self._contact_present()
            or self._grasp_uncertain
            or self._has_encoder_grip_load()
            or (self.flags.picked and not (self.flags.placed and self.flags.retracted and self._done))
        )

    def _clear_live_track(self):
        self._drag_authorized = None
        self._drag_outlines = None
        self._drag_stereo_reference = None
        self._tracked_pair = None
        self._drag_calibration_version = None
        self._drag_ref_sizes = {}
        self._live_track_boxes = {}
        self._live_track_misses = {"cam0": 0, "cam1": 0}
        self._live_track_target = None
        self._live_track_base_z_m = None
        self._live_shape_offset = np.zeros(3)
        self._live_track_lift_mm = 0.0
        self._pickup_orig_boxes = {}
        self._pickup_ref_info = {}
        self._last_desk_spot = None
        self._drag_desk_ref_info = {}

    def _expire_drag_state(self):
        self.operator_drag_target = None
        self._drag_boxes = {}
        self._clear_live_track()
        self._drag_created_t_mono = None
        self._drag_frame_seq = None
        self._drag_confirmed_at = None
        self._drag_expired_latch = True
        self._drag_generation += 1
        if not self._drag_locked():
            self._initial_object_z_m = None
            self._target_radius = None

    def _clear_editing_drag_selection(self):
        self._selection_id += 1
        self.operator_drag_target = None
        self._drag_boxes = {}
        self._clear_live_track()
        self._drag_created_t_mono = None
        self._drag_frame_seq = None
        self._drag_confirmed_at = None
        if not self._drag_locked() and not self._done:
            self._initial_object_z_m = None
            self._target_radius = None
        self.bump_epoch()

    def _reset_drag_state(self, *, clear_consumed_stamps=False, bump_generation=True):
        self.operator_drag_target = None
        self._drag_boxes = {}
        self._clear_live_track()
        self._drag_created_t_mono = None
        self._drag_frame_seq = None
        self._drag_consumed = False
        self._drag_confirmed_at = None
        self._drag_expired_latch = False
        if bump_generation:
            self._drag_generation += 1
        if clear_consumed_stamps:
            self._consumed_drag_stamps = {}
        self._grasp_uncertain = False
        self._picked_label = None
        self._pickup_id = None
        self.flags.reset_all()
        self._done = False
        self._step_idx = 0
        self._initial_object_z_m = None
        self._target_radius = None
        self._close_pinch_z_m = None
        self._pickup_pinch_xyz_m = None
        self._pickup_yaw_deg = None
        self._pickup_pitch_deg = None
        self._last_obs = None
        self._obs_view_cache.clear()
        self.target_override = None
        self._held_offset = None
        self._target_opening_deg = None
        self._place_release_xyz_m = None
        self._place_release_yaw_deg = None
        self._place_release_pitch_deg = None
        self._standby_xy = None
        self._retracted_z_m = None
        self._retracted_xy = None
        self._lift_stalled_steps = 0
        self._lower_stalled_steps = 0
        self._vertical_block = None
        self._retract_stalled_steps = 0
        self._retract_stalled = False
        self.bump_epoch()

    def _validate_drag_stamps(self, frame_stamps):
        if not isinstance(frame_stamps, dict):
            return None
        parsed = []
        now = self.clock()
        for cid in ("cam0", "cam1"):
            stamp = frame_stamps.get(cid)
            if not isinstance(stamp, (tuple, list)) or len(stamp) != 2:
                return None
            seq, raw_t = stamp[0], stamp[1]
            if type(seq) is not int or seq < 0:
                return None
            t_val = finite_float(raw_t)
            if t_val is None or not 0.0 <= now - t_val <= 10.0:
                return None
            prev = self._consumed_drag_stamps.get(cid)
            if prev is not None and (t_val <= prev[1] or (seq > 0 and prev[0] > 0 and seq <= prev[0])):
                return None
            parsed.append((seq, t_val))
        skew = abs(parsed[0][1] - parsed[1][1])
        limit = min(0.25, getattr(self.camera, "max_pair_skew_s", 0.25))
        return tuple(parsed) if skew <= limit or math.isclose(skew, limit, abs_tol=1e-9) else None

    def pin_drag_preview(self, frame_stamps):
        with self.lock:
            if set(frame_stamps) != {"cam0", "cam1"}:
                return
            pair = tuple(frame_stamps[cid] for cid in ("cam0", "cam1"))
            entry = self._preview_pair_cache.get(pair)
            if entry is not None:
                self._pinned_preview_pair = (pair, entry)

    def set_drag_target(self, cam0_box, cam1_box, label=None, *, frame_stamps=None, ticket=None):
        with self._motion_lock, self._observe_lock, self.lock:
            if ticket != self._drag_pending:
                return {"ok": False, "error": "superseded"}
            if self._drag_locked():
                return {"ok": False, "error": "grasp_active_drag_locked"}
            if self.rig.telemetry().state == "TRACKING":
                return {"ok": False, "error": "motion_active_drag_locked"}
            floor_z = (
                None if self.mode == "dry_run"
                else (self.floor_guard.floor.z_m if (self.floor_guard is not None and self.floor_guard.floor is not None) else None)
            )
            use_label = label or self.target_spec.label or self.target_spec.kind
            stamps = None
            if self.mode == "real" or frame_stamps is not None:
                stamps = self._validate_drag_stamps(frame_stamps)
                if stamps is None:
                    self._clear_editing_drag_selection()
                    return {"ok": False, "error": "drag_frame_stale"}
            cached = self._preview_pair_cache.get(stamps)
            if cached is None and self._pinned_preview_pair is not None and stamps == self._pinned_preview_pair[0]:
                cached = self._pinned_preview_pair[1]
            if cached is not None and cached[0] != self._calibration_version:
                return {"ok": False, "error": "drag_calibration_changed"}
            selected_frames = cached[1] if cached is not None else None
            if selected_frames is None and stamps is not None and stamps == self._last_observed_pair:
                selected_frames = self._last_desk_frames
            if selected_frames is None and stamps is not None and hasattr(self.camera, "latest_captured_pair"):
                captures = self.camera.latest_captured_pair()
                if tuple((f.sequence, f.captured_monotonic) for f in captures) == stamps:
                    selected_frames = tuple(f.image for f in captures)
            if selected_frames is None and stamps is None:
                selected_frames = self._last_desk_frames
                stamps = self._last_observed_pair
            fs0 = fs1 = None
            if selected_frames is not None:
                f0, f1 = selected_frames
                if f0 is not None:
                    fs0 = (f0.shape[1], f0.shape[0])
                    cam0_box = snap_drag_box_to_dark_object(f0, cam0_box)
                if f1 is not None:
                    fs1 = (f1.shape[1], f1.shape[0])
                    cam1_box = snap_drag_box_to_dark_object(f1, cam1_box)
            if self.mode == "dry_run" and (self.p_cam0 is None or self.p_cam1 is None):
                target = TargetObservation(
                    kind="object", label=str(use_label), xyz_m=(0.2, 0.0, 0.0),
                    yaw_deg=0.0, confidence=1.0, reproj_err_px=0.0,
                    source="gui_drag_2cam", visible_cams=("side_cam", "top_cam"),
                    t_mono=self.clock(), radius_m=0.008, object_confirmed_t_mono=self.clock(),
                )
                err = ""
            else:
                target, err = triangulate_drag_boxes(
                    cam0_box, cam1_box, self.p_cam0, self.p_cam1,
                    label=use_label, floor_z_m=floor_z, frame_size0=fs0, frame_size1=fs1, clock=self.clock,
                    max_reproj_px=self._drag_max_reproj_px(), frames=selected_frames,
                )
            if target is None:
                self._clear_editing_drag_selection()
                return {"ok": False, "error": err}
            try:
                target.grasp_point_m = self._grasp_point_for(target)
            except Exception:
                target.grasp_point_m = tuple(float(v) for v in target.xyz_m)
            if ticket != self._drag_pending:
                return {"ok": False, "error": "superseded"}
            self._reset_drag_state(clear_consumed_stamps=False, bump_generation=False)
            self._selection_id += 1
            self._drag_calibration_version = self._calibration_version
            if stamps is not None and selected_frames is not None:
                captured_at = min(at for _, at in stamps)
                target = replace(target, confirmed_source=target.source, confirmed_capture_t_mono=captured_at,
                                 confirmed_reproj_err_px=target.reproj_err_px,
                                 stereo_confirmed_t_mono=captured_at, object_confirmed_t_mono=captured_at,
                                 frame_sequences=tuple(seq for seq, _ in stamps),
                                 selection_generation=self._drag_generation, calibration_version=self._calibration_version)
            self.operator_drag_target = target
            self._drag_authorized = target
            self._drag_outlines = None
            self._drag_boxes = {"cam0": list(cam0_box), "cam1": list(cam1_box)}
            app0 = sample_dark_box_appearance(selected_frames[0], cam0_box) if selected_frames is not None else None
            app1 = sample_dark_box_appearance(selected_frames[1], cam1_box) if selected_frames is not None else None
            self._drag_ref_sizes = {
                "cam0": app0 or {"w": float(cam0_box[2]) - float(cam0_box[0]), "h": float(cam0_box[3]) - float(cam0_box[1])},
                "cam1": app1 or {"w": float(cam1_box[2]) - float(cam1_box[0]), "h": float(cam1_box[3]) - float(cam1_box[1])},
            }
            self._drag_desk_ref_info = {slot: app for slot, app in (("cam0", app0), ("cam1", app1)) if app is not None}
            if selected_frames is not None and app0 is not None and app1 is not None:
                outlines = tuple(dark_box_silhouette(frame, box)
                                 for frame, box in zip(selected_frames, (cam0_box, cam1_box)))
                if all(outline is not None for outline in outlines):
                    ratios = tuple(app["gray"] / (app["gray"] + app["contrast"]) for app in (app0, app1))
                    self._drag_outlines = (target.xyz_m, outlines, ratios)
            self._live_track_boxes = {"cam0": list(cam0_box), "cam1": list(cam1_box)}
            self._live_track_misses = {"cam0": 0, "cam1": 0}
            self._live_track_target = target
            self._live_track_base_z_m = float(target.xyz_m[2])
            if self.p_cam0 is not None and self.p_cam1 is not None:
                uv0, uv1 = [(0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])) for b in (cam0_box, cam1_box)]
                center, _ = triangulate_dlt(self.p_cam0, uv0, self.p_cam1, uv1)
                if center is not None:
                    self._live_shape_offset = np.asarray(target.xyz_m) - center
            self._live_track_lift_mm = 0.0
            self._drag_created_t_mono = min(v[1] for v in stamps) if stamps else float(target.t_mono)
            self._drag_frame_seq = stamps
            self._tracked_pair = ("preview", stamps) if stamps and selected_frames is not None else None
            self._initial_object_z_m = float(target.xyz_m[2])
            self._target_radius = target.radius_m
            return {"ok": True, "target": target.to_dict(), "drag_boxes": dict(self._drag_boxes),
                    "selection_id": self._selection_id, "calibration_version": self._calibration_version,
                    "frame_stamps": dict(zip(("cam0", "cam1"), stamps)) if stamps else {}}

    def clear_drag_target(self, *, ticket=None, invalidate_preview=True):
        with self._motion_lock, self._observe_lock, self.lock:
            if ticket != self._drag_pending:
                return {"ok": False, "error": "superseded"}
            if self._drag_locked():
                return {"ok": False, "error": "grasp_active_drag_locked"}
            if self.rig.telemetry().state == "TRACKING":
                return {"ok": False, "error": "motion_active_drag_locked"}
            if invalidate_preview:
                self._reset_drag_state(clear_consumed_stamps=False, bump_generation=True)
            else:
                self._clear_editing_drag_selection()
            return {"ok": True}

    def effective_target(self, obs=None):
        if self.target_override is not None and self.operator_drag_target is None:
            return self.target_override
        if self.operator_drag_target is not None and not self._drag_consumed and not self._drag_fresh():
            self._expire_drag_state()
        obs = obs or self._last_obs
        if obs is not None and obs.target is not None:
            if obs.target.source == "gui_drag_2cam" and not self._drag_evidence_matches(obs.target):
                return None
            return obs.target
        drag = self.operator_drag_target
        if (drag is not None and self._drag_calibration_version is None and self._drag_fresh()
                and not any(self._live_track_misses.values()) and self._target_geometry_valid(drag)
                and (obs is None or obs.cameras.get("live_pair") is not True)):
            return drag
        return None

    def _drag_evidence_matches(self, target):
        approved = self._drag_authorized
        if (self._drag_calibration_version is None and not any(self._live_track_misses.values())
                and target is self.operator_drag_target):
            return self._drag_fresh()
        return bool(self._drag_fresh() and approved is not None and self._drag_calibration_version == self._calibration_version
                    and target is not None and math.dist(approved.xyz_m, target.xyz_m) <= 0.005
                    and abs((approved.yaw_deg - target.yaw_deg + 90.0) % 180.0 - 90.0) <= 8.0)

    def _is_new_drag_pair(self, pair, capture_domain):
        previous = self._tracked_pair
        return previous is None or all(
            at > before and (self.mode != "real" and capture_domain != previous[0] or seq > old_seq)
            for (seq, at), (old_seq, before) in zip(pair, previous[1])
        )

    def _update_live_drag_track(self, f0, f1, *, pair=None, capture_domain="preview"):
        if self._drag_pending is not None or f0 is None or f1 is None:
            return
        with self.lock:
            if "cam0" not in self._live_track_boxes or "cam1" not in self._live_track_boxes:
                return
            if pair and not self._is_new_drag_pair(pair, capture_domain):
                return
            prev0 = tuple(self._live_track_boxes["cam0"])
            prev1 = tuple(self._live_track_boxes["cam1"])
            ref0 = self._drag_ref_sizes.get("cam0")
            ref1 = self._drag_ref_sizes.get("cam1")
            miss0 = int(self._live_track_misses.get("cam0", 0))
            miss1 = int(self._live_track_misses.get("cam1", 0))
            miss_n = max(miss0, miss1)
            prev_xyz = None if self._live_track_target is None else self._live_track_target.xyz_m
            shape_offset = self._live_shape_offset
            if prev_xyz is not None:
                prev_xyz = np.asarray(prev_xyz) - shape_offset
            use_label = (
                self._live_track_target.label if self._live_track_target is not None
                else (self.target_spec.label or self.target_spec.kind)
            )
            base_z = self._live_track_base_z_m
            selection_id = self._selection_id
            calibration_version = self._calibration_version
            projection0, projection1 = self.p_cam0, self.p_cam1
            pose = self.rig.pose_snapshot if self.rig.mode == "real" else self._pose_snapshot
            approved = self._drag_authorized
            stereo_reference = self._drag_stereo_reference
            last_confirmed = self._drag_confirmed_at
            templates = self._drag_outlines
            held_closed = bool(self.flags.closed)
            held_offset = self._held_offset
        if projection0 is None or projection1 is None:
            if self.mode != "dry_run":
                return
            b0 = track_dark_box(f0, prev0, ref0, miss_count=miss0)
            b1 = track_dark_box(f1, prev1, ref1, miss_count=miss1)
            with self.lock:
                if selection_id != self._selection_id or self._drag_pending is not None:
                    return
                if b0 is not None:
                    self._live_track_boxes["cam0"] = list(b0)
                    self._live_track_misses["cam0"] = 0
                else:
                    self._live_track_misses["cam0"] = min(6, miss0 + 1)
                if b1 is not None:
                    self._live_track_boxes["cam1"] = list(b1)
                    self._live_track_misses["cam1"] = 0
                else:
                    self._live_track_misses["cam1"] = min(6, miss1 + 1)
            return
        floor_z = (
            None if self.mode == "dry_run"
            else (
                self.floor_guard.floor.z_m
                if (self.floor_guard is not None and self.floor_guard.floor is not None)
                else None
            )
        )
        exclude_3d = []
        if self.mode == "real" and pose is not None and 0 <= self.clock() - pose[0] <= self._obs_max_age_s():
            try:
                mk = self.robot_model.fk_markers(pose[1])
                for k in ("marker_shoulder", "marker_elbow", "marker_wrist", "marker_roll"):
                    if k in mk:
                        exclude_3d.append(mk[k])
            except Exception:
                pass
        approach = None
        occluded_views = set()
        pose_current = (pose is not None and pair
                        and abs(min(at for _, at in pair) - pose[0]) <= self._obs_max_age_s())
        if (stereo_reference is not None and templates is not None and pose_current
                and not self.flags.closed and not self.flags.picked and not self._drag_consumed):
            xyz, outlines, ratios = templates
            views = []
            for cid, image, projection, outline, ratio in zip(
                ("side_cam", "top_cam"), (f0, f1), (projection0, projection1), outlines, ratios,
            ):
                anchor_uv = project_point(projection, xyz)
                approved_uv = project_point(projection, stereo_reference.xyz_m)
                if anchor_uv is None or approved_uv is None:
                    break
                outline = outline + np.subtract(approved_uv, anchor_uv)
                views.append((cid, image, projection, outline, ratio))
            if len(views) == 2:
                approach = verify_approach_views(
                    self.robot_model, pose[1], np.asarray(stereo_reference.xyz_m), views,
                    occluded_views=occluded_views,
                )
        predicted_held = None
        if (held_closed and held_offset is not None and pose is not None
                and 0 <= self.clock() - pose[0] <= self._obs_max_age_s()):
            try:
                predicted_held = self.robot_model.fk_pinch_center(pose[1]) + np.asarray(held_offset, dtype=float)
                uv0 = project_point(projection0, predicted_held)
                uv1 = project_point(projection1, predicted_held)
                if uv0 is not None and uv1 is not None:
                    hw0 = max(6.0, 0.5 * (prev0[2] - prev0[0]))
                    hh0 = max(10.0, 0.5 * (prev0[3] - prev0[1]))
                    hw1 = max(6.0, 0.5 * (prev1[2] - prev1[0]))
                    hh1 = max(10.0, 0.5 * (prev1[3] - prev1[1]))
                    prev0 = (float(uv0[0]) - hw0, float(uv0[1]) - hh0, float(uv0[0]) + hw0, float(uv0[1]) + hh0)
                    prev1 = (float(uv1[0]) - hw1, float(uv1[1]) - hh1, float(uv1[0]) + hw1, float(uv1[1]) + hh1)
                    prev_xyz = predicted_held - shape_offset
            except Exception:
                predicted_held = None
        live_reference = b0 = b1 = tracked = None
        held_side_box = None
        if not occluded_views or (self.mode == "real" and approach is None):
            b0, b1, tracked = track_dark_stereo_pair(
                f0, f1, prev0, prev1, projection0, projection1,
                ref0=ref0, ref1=ref1, prev_xyz_m=prev_xyz, miss_count=miss_n,
                floor_z_m=floor_z, max_reproj_px=max(24.0, self._drag_max_reproj_px()),
                label=use_label, clock=self.clock, exclude_points_3d=exclude_3d,
            )
            if (capture_domain == "observe" and templates is None and approved is not None and tracked is not None
                    and not self._drag_consumed and not self.flags.closed and not self.flags.picked):
                resolved, _ = triangulate_drag_boxes(
                    b0, b1, projection0, projection1, label=use_label, floor_z_m=floor_z,
                    clock=self.clock, max_reproj_px=self._drag_max_reproj_px(), frames=(f0, f1),
                )
                outlines = tuple(dark_box_silhouette(frame, box) for frame, box in ((f0, b0), (f1, b1)))
                references = tuple(sample_dark_box_appearance(frame, box) for frame, box in ((f0, b0), (f1, b1)))
                if resolved is not None and all(app is not None for app in references) and all(outline is not None for outline in outlines):
                    ratios = tuple(app["gray"] / (app["gray"] + app["contrast"]) for app in references)
                    live_reference = resolved, outlines, references, ratios
        if tracked is None and held_closed and predicted_held is not None:
            held_side_box = track_dark_box(f1, prev1, ref1, miss_count=0)
        with self.lock:
            if (selection_id != self._selection_id or calibration_version != self._calibration_version
                    or "cam0" not in self._live_track_boxes or self._drag_pending is not None
                    or pair is None or len(pair) != 2):
                return
            if not self._is_new_drag_pair(pair, capture_domain):
                return
            if capture_domain != "observe":
                if tracked is not None and b0 is not None and b1 is not None:
                    self._live_track_boxes["cam0"] = list(b0)
                    self._live_track_boxes["cam1"] = list(b1)
                    self._live_track_target = replace(tracked, xyz_m=tuple(np.asarray(tracked.xyz_m) + shape_offset))
                    if base_z is not None:
                        self._live_track_lift_mm = round((float(self._live_track_target.xyz_m[2]) - float(base_z)) * 1000.0, 1)
                elif held_closed and predicted_held is not None:
                    self._live_track_boxes["cam0"] = list(prev0)
                    self._live_track_boxes["cam1"] = list(held_side_box if held_side_box is not None else prev1)
                    if base_z is not None:
                        self._live_track_lift_mm = round((float(predicted_held[2]) - float(base_z)) * 1000.0, 1)
                return
            self._tracked_pair = (capture_domain, pair)
            captured_at = min(at for _, at in pair)
            synced = (abs(pair[0][1] - pair[1][1]) <= getattr(self.camera, "max_pair_skew_s", 0.1)
                      and 0 <= self.clock() - captured_at <= OCCLUDED_CLOSE_MAX_AGE_S)
            if not synced:
                self._drag_authorized = None
                return
            evidence = dict(frame_sequences=tuple(seq for seq, _ in pair), selection_generation=self._drag_generation,
                            calibration_version=calibration_version, confirmed_capture_t_mono=captured_at)
            stereo_at = stereo_reference.stereo_confirmed_t_mono if stereo_reference is not None else None
            if (approach is not None and self._drag_fresh()
                    and approach[1] is not None and stereo_at is not None
                    and 0 <= captured_at - stereo_at < STEREO_CONTINUITY_MAX_AGE_S
                    and last_confirmed is not None and 0 <= captured_at - last_confirmed <= APPROACH_CONFIRM_MAX_GAP_S
                    and self._drag_stereo_reference is stereo_reference
                    and self._drag_calibration_version == calibration_version):
                visible, occluded, residual = approach
                updated = replace(stereo_reference, visible_cams=visible, self_occluded_cam=occluded,
                                  confirmed_source="approach_self_occluded",
                                  object_confirmed_t_mono=captured_at, mono_confirmed_t_mono=captured_at,
                                  confirmed_reproj_err_px=residual, **evidence)
                for cid in ("cam0", "cam1"):
                    self._live_track_misses[cid] = 0
                self._drag_confirmed_at = captured_at
                self._drag_authorized = self.operator_drag_target = self._live_track_target = updated
                return
            if (occluded_views and self.mode != "real") or b0 is None or b1 is None or tracked is None:
                if (approach is not None and approach[1] is None and self._drag_fresh()
                        and stereo_at is not None
                        and 0 <= captured_at - stereo_at < STEREO_CONTINUITY_MAX_AGE_S
                        and last_confirmed is not None and 0 <= captured_at - last_confirmed <= APPROACH_CONFIRM_MAX_GAP_S
                        and self._drag_stereo_reference is stereo_reference
                        and self._drag_calibration_version == calibration_version
                        and approach[2] <= self._drag_max_reproj_px()):
                    visible, _, residual = approach
                    updated = replace(stereo_reference, visible_cams=visible, self_occluded_cam=None,
                                      confirmed_source="gui_drag_2cam",
                                      object_confirmed_t_mono=captured_at,
                                      stereo_confirmed_t_mono=captured_at,
                                      mono_confirmed_t_mono=None,
                                      confirmed_reproj_err_px=residual, **evidence)
                    for cid in ("cam0", "cam1"):
                        self._live_track_misses[cid] = 0
                    self._drag_confirmed_at = captured_at
                    self._drag_authorized = self._drag_stereo_reference = self.operator_drag_target = self._live_track_target = updated
                    return
                self._live_track_misses["cam0"] = min(6, miss_n + 1)
                self._live_track_misses["cam1"] = min(6, miss_n + 1)
                if held_closed and predicted_held is not None:
                    self._live_track_boxes["cam0"] = list(prev0)
                    self._live_track_boxes["cam1"] = list(held_side_box if held_side_box is not None else prev1)
                    if base_z is not None:
                        self._live_track_lift_mm = round((float(predicted_held[2]) - float(base_z)) * 1000.0, 1)
                self._drag_authorized = None
                return
            self._live_track_boxes["cam0"] = list(b0)
            self._live_track_boxes["cam1"] = list(b1)
            self._live_track_misses["cam0"] = 0
            self._live_track_misses["cam1"] = 0
            tracked = replace(
                tracked,
                xyz_m=tuple(np.asarray(tracked.xyz_m) + shape_offset),
                frame_sequences=tuple(seq for seq, _ in pair),
            )
            self._live_track_target = tracked
            if base_z is not None:
                self._live_track_lift_mm = round((float(tracked.xyz_m[2]) - float(base_z)) * 1000.0, 1)
            if (not self._drag_consumed and self.operator_drag_target is not None
                    and self._drag_calibration_version == calibration_version and self._drag_fresh()
                    and tracked.reproj_err_px <= self._drag_max_reproj_px()):
                geometry = self.operator_drag_target
                if live_reference is not None and self._drag_outlines is None:
                    geometry, outlines, references, ratios = live_reference
                    self._drag_outlines = (geometry.xyz_m, outlines, ratios)
                    self._drag_desk_ref_info = dict(zip(("cam0", "cam1"), references))
                    self._live_shape_offset += np.asarray(geometry.xyz_m) - np.asarray(tracked.xyz_m)
                    tracked = replace(tracked, xyz_m=geometry.xyz_m)
                updated = replace(tracked, yaw_deg=geometry.yaw_deg, radius_m=geometry.radius_m,
                                  height_m=geometry.height_m, length_m=geometry.length_m,
                                  t_mono=self.operator_drag_target.t_mono,
                                  object_confirmed_t_mono=captured_at,
                                  stereo_confirmed_t_mono=captured_at,
                                  confirmed_source="gui_drag_2cam",
                                  confirmed_reproj_err_px=tracked.reproj_err_px, **evidence)
                try:
                    updated.grasp_point_m = self._grasp_point_for(updated, seed=pose[1] if pose else {})
                except Exception:
                    updated.grasp_point_m = tuple(float(v) for v in updated.xyz_m)
                self._drag_confirmed_at = captured_at
                self._drag_authorized = updated
                self._drag_stereo_reference = updated
                self.operator_drag_target = updated
                self._drag_boxes = {"cam0": list(b0), "cam1": list(b1)}
            elif not self._drag_consumed:
                self._drag_authorized = None

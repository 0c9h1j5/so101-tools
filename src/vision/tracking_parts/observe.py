import math
import time

import cv2
import numpy as np

from vision.geometry import project_point, ray_point_at_z, triangulate_dlt
from vision.tracking_parts.candidates import (
    APPROACH_CONFIRM_MAX_GAP_S,
    DESK_CONFIRM_MAX_AGE_S,
    DESK_RELOCATION_M,
    STEREO_CONTINUITY_MAX_AGE_S,
    STEREO_FALLBACK_MAX_AGE_S,
    DualCamObservation,
    _axis_residual_px,
    _camera_elevation_score,
    _camera_px_per_m,
    _contour_world_segment_at_z,
    _detect_gripper_uv,
    _estimate_world_width,
    _estimate_world_yaw_and_len,
    _extract_pen_candidates,
    _full_pen_axis_center,
    _local_darkness_map,
    _refine_pen_axis_from_contrast,
    _scaled_cam_params,
    _workspace_mask_for_camera,
    build_arm_mask,
    verify_approach_views,
)


class ObserveTrackerMixin:
    def _observe_approach_precheck(
        self, model, joint_deg, side_img, top_img, projections, scene_live, drift_detected,
        desk_recent, now, jm_side, jm_top, joint_reproj_err,
    ):
        if not scene_live or drift_detected:
            self._approach_stereo_error = None
            return DualCamObservation(camera_drift_detected=drift_detected), None
        occluded_views = set()
        desk_evidence = None
        if self._box_pose_confirmed and self._approach_outlines is not None:
            evidence = verify_approach_views(model, joint_deg, self._desk_anchor, (
                (name, image, projection, outline, self._box_ink_ratio.get(id(projection)))
                for name, image, projection, outline in zip(
                    ("side_cam", "top_cam"), (side_img, top_img), projections, self._approach_outlines
                )
            ), occluded_views=occluded_views)
            stereo_at = self._approach_stereo_t
            latest = self._last_mono_t if self._last_mono_t is not None else stereo_at
            if (evidence is not None and self._approach_stereo_error is not None and stereo_at is not None
                    and 0 <= now - stereo_at < STEREO_CONTINUITY_MAX_AGE_S
                    and 0 <= now - latest <= APPROACH_CONFIRM_MAX_GAP_S
                    and (evidence[1] is not None or desk_recent)):
                visible, occluded, residual = evidence
                if occluded:
                    self._last_mono_t = now
                    return DualCamObservation(
                        pen_visible_cams=list(visible), self_occluded_cam=occluded,
                        pen_lock_source="approach_self_occluded",
                        pen_3d_m=self._desk_anchor.tolist(), pen_yaw_deg=self.locked_pen_yaw_deg,
                        pen_width_m=self.locked_pen_width_m, pen_height_m=self._box_dims_m[2],
                        pen_length_m=self._box_dims_m[1],
                        object_confirmed_t_mono=now, reproj_err_px=max(residual, self._approach_stereo_error),
                        stereo_confirmed_t_mono=stereo_at,
                        mono_confirmed_t_mono=now,
                        pen_box_side=self._desk_outline(self.p_side, self._desk_anchor, self.locked_pen_yaw_deg),
                        pen_box_top=self._desk_outline(self.p_top, self._desk_anchor, self.locked_pen_yaw_deg),
                        joint_markers_side=jm_side, joint_markers_top=jm_top,
                        joint_reproj_err_px=joint_reproj_err,
                    ), None
                desk_evidence = (visible, residual, stereo_at)
            if occluded_views:
                self._approach_stereo_error = None
                return DualCamObservation(joint_markers_side=jm_side, joint_markers_top=jm_top,
                                          joint_reproj_err_px=joint_reproj_err), None
        return None, desk_evidence

    def _observe_approach_desk_fit(
        self, side_img, top_img, am_side, am_top, projections, floor_z_m,
        near_prior, desk_evidence, now, jm_side, jm_top, joint_reproj_err,
    ):
        from vision.target_geometry import find_desk_eraser

        reference_boxes = None
        if self._box_pose_confirmed:
            outlines = [self._desk_outline(p, self._desk_anchor, self.locked_pen_yaw_deg) for p in projections]
            if all(outlines):
                points = [np.asarray(outline) for outline in outlines]
                reference_boxes = tuple((*verts.min(axis=0), *verts.max(axis=0)) for verts in points)
        result = find_desk_eraser(
            (side_img, top_img), (am_side, am_top), projections, floor_z_m,
            anchor=self._desk_anchor, reference_boxes=reference_boxes,
            prior=(self.locked_pen_yaw_deg, self._box_dims_m) if reference_boxes is not None else None,
        )
        if result is not None:
            (xyz, yaw, dims, error), contours = result
            if near_prior and self._box_pose_confirmed and any(
                abs(old - new) > max(0.003, 0.25 * old) for old, new in zip(self._box_dims_m, dims)
            ):
                result = None
        if result is not None:
            if self._accept_desk_candidate(np.asarray(xyz), now):
                self._approach_stereo_error = error
                self._approach_outlines = contours
                self._approach_stereo_t = now
                self._last_mono_t = None
                self._desk_anchor = np.asarray(xyz)
                self._box_pose_confirmed = True
                self._box_dims_m = dims
                self.locked_pen_width_m, self.locked_pen_length_m = dims[:2]
                self.locked_pen_yaw_deg = yaw
                self.locked_pen_3d_m = np.asarray(xyz)
                self._search_prior_3d_m = self._desk_anchor.copy()
                self._last_stereo_t = now
                if self.initial_pen_z_m is None:
                    self.initial_pen_z_m = float(xyz[2])
                for frame, projection, contour in zip((side_img, top_img), projections, contours):
                    if id(projection) in self._box_ink_ratio:
                        continue
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    component = np.zeros_like(gray)
                    cv2.fillPoly(component, [np.rint(contour).astype(np.int32)], 1)
                    ring = (cv2.dilate(component, np.ones((17, 17), dtype=np.uint8)) != 0) & (component == 0)
                    if np.any(ring):
                        paper = float(np.median(gray[ring]))
                        ink = float(np.median(gray[component != 0]))
                        if paper - ink >= 22:
                            self._box_ink_ratio[id(projection)] = ink / paper
                return DualCamObservation(
                    pen_visible_cams=["side_cam", "top_cam"], pen_lock_source="triangulated_2cam",
                    pen_3d_m=list(xyz), pen_3d_mm=dict(zip(("x", "y", "z"), [round(v * 1000.0, 1) for v in xyz])),
                    pen_yaw_deg=yaw, pen_width_m=dims[0], pen_height_m=dims[2],
                    pen_length_m=dims[1],
                    object_confirmed_t_mono=self._object_confirmed_t,
                    stereo_confirmed_t_mono=now,
                    reproj_err_px=error, pen_box_side=contours[0].tolist(), pen_box_top=contours[1].tolist(),
                    joint_markers_side=jm_side, joint_markers_top=jm_top,
                    joint_reproj_err_px=joint_reproj_err,
                )
        if near_prior and self._box_pose_confirmed:
            self._approach_stereo_error = None
            return DualCamObservation(joint_markers_side=jm_side, joint_markers_top=jm_top,
                                      joint_reproj_err_px=joint_reproj_err)
        if desk_evidence is not None:
            visible, residual, stereo_at = desk_evidence
            return DualCamObservation(
                pen_visible_cams=list(visible), self_occluded_cam=None,
                pen_lock_source="desk_plane_confirmed",
                pen_3d_m=self._desk_anchor.tolist(), pen_yaw_deg=self.locked_pen_yaw_deg,
                pen_width_m=self.locked_pen_width_m, pen_height_m=self._box_dims_m[2],
                pen_length_m=self._box_dims_m[1],
                object_confirmed_t_mono=now, reproj_err_px=max(residual, self._approach_stereo_error),
                stereo_confirmed_t_mono=stereo_at,
                mono_confirmed_t_mono=None,
                pen_box_side=self._desk_outline(self.p_side, self._desk_anchor, self.locked_pen_yaw_deg),
                pen_box_top=self._desk_outline(self.p_top, self._desk_anchor, self.locked_pen_yaw_deg),
                joint_markers_side=jm_side, joint_markers_top=jm_top,
                joint_reproj_err_px=joint_reproj_err,
            )
        if not self._box_pose_confirmed:
            return DualCamObservation(joint_markers_side=jm_side, joint_markers_top=jm_top,
                                      joint_reproj_err_px=joint_reproj_err)
        return None

    def _match_stereo_candidates(
        self, side_img, top_img, am_side, am_top, roi_side, roi_top,
        prm_side, prm_top, diff_side, diff_top, cands_top,
        expect_lift, allow_approach_occlusion, desk_recent, floor_z_m,
        model, joint_deg, pinch, yel_side, pnk_side, yel_top, pnk_top,
        grip_uv_top, grip_vis_3d_mm,
    ):
        h_s, w_s = side_img.shape[:2]
        h_t, w_t = top_img.shape[:2]
        best_pair = None
        local_side, local_top = [], []
        desk_side, desk_top = am_side, am_top
        if not expect_lift and self._desk_anchor is not None and (desk_recent or not allow_approach_occlusion or self._box_pose_confirmed):
            if allow_approach_occlusion and self._box_pose_confirmed and pinch is not None:
                desk_side = self._held_tool_mask(model, joint_deg, self.p_side, yel_side | pnk_side)
                desk_top = self._held_tool_mask(model, joint_deg, self.p_top, yel_top | pnk_top)
            local_side = self._local_desk_candidates(side_img, desk_side, self.p_side, prm_side)
            local_top = self._local_desk_candidates(top_img, desk_top, self.p_top, prm_top)
            for cs in local_side:
                for ct in local_top:
                    stereo_ridges = (
                        self.locked_pen_length_m >= 0.100 and not self._box_pose_confirmed
                        and cs.get("local_core") and ct.get("local_core")
                        and not cs.get("core_patch") and not ct.get("core_patch")
                    )
                    if (cs.get("local_core") or ct.get("local_core")) and not stereo_ridges:
                        continue
                    xyz, reproj = triangulate_dlt(self.p_side, cs["uv"], self.p_top, ct["uv"])
                    if (xyz is None or reproj > self.max_reproj_px or (stereo_ridges and reproj > 3.0)
                            or not floor_z_m - 0.005 <= xyz[2] <= floor_z_m + 0.030
                            or np.linalg.norm(xyz[:2] - self._desk_anchor[:2]) > 0.006
                            or abs(float(xyz[2] - self._desk_anchor[2])) > 0.007):
                        continue
                    score = reproj + 500.0 * np.linalg.norm(xyz - self._desk_anchor)
                    if best_pair is None or score < best_pair[0]:
                        best_pair = (score, reproj, xyz, cs, ct)
        if best_pair is None and cands_top:
            for ct in cands_top[:18]:
                p0_xyz = ray_point_at_z(self.p_top, ct["uv"], floor_z_m - 0.01)
                p1_xyz = ray_point_at_z(self.p_top, ct["uv"], floor_z_m + 0.20)
                if p0_xyz is None or p1_xyz is None:
                    continue
                ep0 = project_point(self.p_side, p0_xyz)
                ep1 = project_point(self.p_side, p1_xyz)
                if ep0 is None or ep1 is None:
                    continue
                ep_mask = np.zeros((h_s, w_s), dtype=np.uint8)
                cv2.line(
                    ep_mask,
                    (int(round(ep0[0])), int(round(ep0[1]))),
                    (int(round(ep1[0])), int(round(ep1[1]))),
                    255,
                    prm_side["ep_band_px"],
                )
                ep_roi = cv2.bitwise_and(roi_side, ep_mask)
                cands_side = _extract_pen_candidates(
                    side_img, am_side, ep_roi,
                    min_area=prm_side["min_area_loose"], max_area=prm_side["max_area"],
                    min_aspect=1.0, max_short=prm_side["max_short"],
                    scale=prm_side["scale"], diff=diff_side,
                )
                for cs in cands_side[:8]:
                    xyz, reproj = triangulate_dlt(self.p_side, cs["uv"], self.p_top, ct["uv"])
                    if xyz is None or reproj > self.max_reproj_px:
                        continue
                    z_max = floor_z_m + (0.22 if expect_lift else 0.030)
                    if expect_lift and grip_vis_3d_mm:
                        z_max = min(z_max, float(grip_vis_3d_mm["z"]) / 1000.0 + 0.032)
                    if not (0.11 <= xyz[0] <= 0.36 and -0.18 <= xyz[1] <= 0.18 and floor_z_m - 0.005 <= xyz[2] <= z_max):
                        continue
                    _, world_len = _estimate_world_yaw_and_len(cs, ct, self.p_side, self.p_top, float(xyz[2]))
                    _, wlen_s = _contour_world_segment_at_z(cs["contour"], self.p_side, float(xyz[2]))
                    _, wlen_t = _contour_world_segment_at_z(ct["contour"], self.p_top, float(xyz[2]))
                    if max(wlen_s, wlen_t) < 0.018 or min(wlen_s, wlen_t) < 0.012:
                        continue
                    if not expect_lift and desk_recent and self._search_prior_3d_m is not None:
                        if float(np.linalg.norm(xyz[:2] - self._search_prior_3d_m[:2])) > 0.040:
                            continue
                        if self.locked_pen_length_m > 0.0 and world_len < 0.70 * self.locked_pen_length_m:
                            continue
                        if self.locked_pen_width_m > 0.0:
                            w_m = _estimate_world_width(cs, ct, self.p_side, self.p_top, xyz)
                            if abs(w_m - self.locked_pen_width_m) > 0.30 * self.locked_pen_width_m:
                                continue
                    near_grip = True
                    if expect_lift and xyz[2] >= floor_z_m + 0.035:
                        if grip_vis_3d_mm:
                            dist_3d = math.sqrt(
                                (xyz[0] * 1000.0 - float(grip_vis_3d_mm["x"])) ** 2
                                + (xyz[1] * 1000.0 - float(grip_vis_3d_mm["y"])) ** 2
                                + (xyz[2] * 1000.0 - float(grip_vis_3d_mm["z"])) ** 2
                            )
                            near_grip = dist_3d <= 45.0
                        elif grip_uv_top is not None:
                            near_grip = (
                                math.hypot(ct["uv"][0] - grip_uv_top[0], ct["uv"][1] - grip_uv_top[1])
                                <= 45.0 * prm_top["scale"]
                            )
                        else:
                            near_grip = False
                    if expect_lift and xyz[2] >= floor_z_m + 0.035 and not near_grip:
                        continue
                    score = (
                        reproj
                        - 0.25 * min(float(ct["aspect"]), 6.0)
                        - 0.20 * min(float(cs["aspect"]), 6.0)
                        - 0.4 * min(float(ct["area"]) / max(1.0, float(prm_top["min_area"])), 5.0)
                        - 0.03 * min(float(ct.get("contrast", 0.0)) + float(cs.get("contrast", 0.0)), 220.0)
                        + 300.0 * max(0.0, float(xyz[2]) - floor_z_m - 0.012)
                    )
                    if expect_lift and xyz[2] >= floor_z_m + 0.035 and grip_vis_3d_mm and near_grip:
                        score -= 10.0
                    if best_pair is None or score < best_pair[0]:
                        best_pair = (score, reproj, xyz, cs, ct)
        if best_pair is None:
            cands_side_all = _extract_pen_candidates(
                side_img, am_side, roi_side,
                min_area=prm_side["min_area_loose"], max_area=prm_side["max_area"],
                min_aspect=1.0, max_short=prm_side["max_short"],
                scale=prm_side["scale"], diff=diff_side,
            )
            for cs in cands_side_all[:18]:
                p0_xyz = ray_point_at_z(self.p_side, cs["uv"], floor_z_m - 0.01)
                p1_xyz = ray_point_at_z(self.p_side, cs["uv"], floor_z_m + 0.20)
                if p0_xyz is None or p1_xyz is None:
                    continue
                ep0 = project_point(self.p_top, p0_xyz)
                ep1 = project_point(self.p_top, p1_xyz)
                if ep0 is None or ep1 is None:
                    continue
                ep_mask = np.zeros((h_t, w_t), dtype=np.uint8)
                cv2.line(
                    ep_mask,
                    (int(round(ep0[0])), int(round(ep0[1]))),
                    (int(round(ep1[0])), int(round(ep1[1]))),
                    255,
                    prm_top["ep_band_px"],
                )
                ep_roi = cv2.bitwise_and(roi_top, ep_mask)
                cands_top_ep = _extract_pen_candidates(
                    top_img, am_top, ep_roi,
                    min_area=prm_top["min_area_loose"], max_area=prm_top["max_area"],
                    min_aspect=1.0, max_short=prm_top["max_short"],
                    scale=prm_top["scale"], diff=diff_top,
                )
                for ct in cands_top_ep[:8]:
                    xyz, reproj = triangulate_dlt(self.p_side, cs["uv"], self.p_top, ct["uv"])
                    if xyz is None or reproj > self.max_reproj_px:
                        continue
                    z_max = floor_z_m + (0.22 if expect_lift else 0.030)
                    if not (0.11 <= xyz[0] <= 0.36 and -0.18 <= xyz[1] <= 0.18 and floor_z_m - 0.005 <= xyz[2] <= z_max):
                        continue
                    _, world_len = _estimate_world_yaw_and_len(cs, ct, self.p_side, self.p_top, float(xyz[2]))
                    _, wlen_s = _contour_world_segment_at_z(cs["contour"], self.p_side, float(xyz[2]))
                    _, wlen_t = _contour_world_segment_at_z(ct["contour"], self.p_top, float(xyz[2]))
                    if max(wlen_s, wlen_t) < 0.018 or min(wlen_s, wlen_t) < 0.012:
                        continue
                    if not expect_lift and desk_recent and self._search_prior_3d_m is not None:
                        if float(np.linalg.norm(xyz[:2] - self._search_prior_3d_m[:2])) > 0.040:
                            continue
                        if self.locked_pen_length_m > 0.0 and world_len < 0.70 * self.locked_pen_length_m:
                            continue
                        if self.locked_pen_width_m > 0.0:
                            w_m = _estimate_world_width(cs, ct, self.p_side, self.p_top, xyz)
                            if abs(w_m - self.locked_pen_width_m) > 0.30 * self.locked_pen_width_m:
                                continue
                    if expect_lift and xyz[2] >= floor_z_m + 0.035:
                        if grip_vis_3d_mm:
                            dist_3d = math.sqrt(
                                (xyz[0] * 1000.0 - float(grip_vis_3d_mm["x"])) ** 2
                                + (xyz[1] * 1000.0 - float(grip_vis_3d_mm["y"])) ** 2
                                + (xyz[2] * 1000.0 - float(grip_vis_3d_mm["z"])) ** 2
                            )
                            if dist_3d > 45.0:
                                continue
                        elif grip_uv_top is not None:
                            if math.hypot(ct["uv"][0] - grip_uv_top[0], ct["uv"][1] - grip_uv_top[1]) > 45.0 * prm_top["scale"]:
                                continue
                        else:
                            continue
                    score = (
                        reproj
                        - 0.25 * min(float(ct["aspect"]), 6.0)
                        - 0.20 * min(float(cs["aspect"]), 6.0)
                        - 0.4 * min(float(ct["area"]) / max(1.0, float(prm_top["min_area"])), 5.0)
                        - 0.03 * min(float(ct.get("contrast", 0.0)) + float(cs.get("contrast", 0.0)), 220.0)
                        + 300.0 * max(0.0, float(xyz[2]) - floor_z_m - 0.012)
                        + 2000.0 * max(0.0, floor_z_m - 0.004 - float(xyz[2]))
                    )
                    if best_pair is None or score < best_pair[0]:
                        best_pair = (score, reproj, xyz, cs, ct)
        return best_pair, local_side, local_top, desk_side, desk_top

    def _refine_and_confirm_pair(
        self, best_pair, local_side, local_top, desk_side, desk_top,
        side_img, top_img, am_side, am_top, roi_side, prm_side, cands_top,
        expect_lift, allow_approach_occlusion, scene_live, drift_detected,
        desk_recent, near_prior, near_anchor, arm_raised, covered, floor_z_m, now,
        grip_uv_side, grip_uv_top, grip_vis_3d_mm, jm_side, jm_top, joint_reproj_err,
    ):
        if best_pair is None:
            self._relocation = None
        if best_pair is not None and self._desk_anchor is not None:
            _, _, candidate, cs, ct = best_pair
            if not (cs.get("local_core") or ct.get("local_core")):
                yaw, _ = _estimate_world_yaw_and_len(cs, ct, self.p_side, self.p_top, float(candidate[2]))
                yaw_change = abs((yaw - self.locked_pen_yaw_deg + 90.0) % 180.0 - 90.0)
                if yaw_change > 25.0:
                    best_pair = None
        if best_pair is not None and desk_recent and self._desk_anchor is not None and not local_side and not local_top:
            shift = np.linalg.norm(best_pair[2][:2] - self._desk_anchor[:2])
            if 0.010 < shift <= DESK_RELOCATION_M:
                best_pair = None
        box_visible = {}
        if not expect_lift and allow_approach_occlusion and self._box_pose_confirmed and scene_live and near_anchor:
            box_visible = {
                "cam0": self._desk_box_ink(side_img, desk_side, self.p_side),
                "cam1": self._desk_box_ink(top_img, desk_top, self.p_top),
            }
            if best_pair is not None and np.linalg.norm(best_pair[2][:2] - self._desk_anchor[:2]) < DESK_RELOCATION_M:
                if not any(box_visible.values()):
                    best_pair = None
                elif not all(box_visible.values()):
                    best_pair = None
                else:
                    score, reproj, _, cs, ct = best_pair
                    best_pair = score, reproj, self._desk_anchor.copy(), cs, ct
        fitted_yaw = None
        fit_residual = None
        if (not expect_lift and allow_approach_occlusion and self._box_pose_confirmed and scene_live
                and not drift_detected and self._desk_anchor is not None):
            full_views = ((side_img, desk_side, self.p_side), (top_img, desk_top, self.p_top))
            full_fitted = self._fit_desk_shape(
                self._desk_anchor, self.locked_pen_yaw_deg, full_views, floor_z_m, partial=False,
            )
            use_partial = False
            fitted = None
            if full_fitted is not None:
                f_pos, f_yaw, _, f_err = full_fitted
                if (math.isfinite(f_err) and 0.0 <= f_err <= self.max_reproj_px
                        and np.linalg.norm(f_pos - self._desk_anchor) <= 0.006
                        and abs((f_yaw - self.locked_pen_yaw_deg + 90.0) % 180.0 - 90.0) <= 12.0):
                    fitted = full_fitted
            if fitted is None and near_prior:
                if arm_raised:
                    raised = self._raised_hover_confirmed(side_img, am_side, top_img, desk_top, floor_z_m)
                    if raised is not None:
                        r_pos, r_yaw, r_err = raised
                        fitted = (r_pos, r_yaw, self._box_dims_m, r_err)
                if fitted is None:
                    use_partial = True
                    fitted = self._fit_desk_shape(
                        self._desk_anchor, self.locked_pen_yaw_deg,
                        ((side_img, desk_side, self.p_side), (top_img, desk_top, self.p_top)), floor_z_m,
                        partial=True, clear_masks=(am_side, am_top),
                    )
            if fitted is not None:
                position, yaw, _, fit_error = fitted
                if (math.isfinite(fit_error) and 0.0 <= fit_error <= self.max_reproj_px
                        and np.linalg.norm(position - self._desk_anchor) <= 0.006
                        and abs((yaw - self.locked_pen_yaw_deg + 90.0) % 180.0 - 90.0) <= 12.0):
                    affirm_partial = use_partial and all(
                        self._desk_box_ink(image, mask, projection)
                        for image, mask, projection in full_views
                    )
                    if not use_partial or affirm_partial:
                        self._desk_anchor_t = now
                        self._object_confirmed_t = now
                    if (not use_partial or affirm_partial or desk_recent) and (
                        best_pair is None or use_partial or not near_prior
                    ):
                        self._last_stereo_t = now
                        return DualCamObservation(
                            pen_visible_cams=["side_cam", "top_cam"],
                            reproj_err_px=round(fit_error, 3),
                            pen_lock_source="desk_plane_confirmed" if use_partial else "triangulated_2cam",
                            object_confirmed_t_mono=self._object_confirmed_t, pen_3d_m=position.tolist(),
                            pen_3d_mm=dict(zip(("x", "y", "z"), (round(float(v) * 1000.0, 1) for v in position))),
                            pen_yaw_deg=self.locked_pen_yaw_deg, pen_width_m=self.locked_pen_width_m,
                            pen_height_m=self._box_dims_m[2],
                            pen_box_side=self._desk_outline(self.p_side, position, yaw),
                            pen_box_top=self._desk_outline(self.p_top, position, yaw),
                            joint_markers_side=jm_side, joint_markers_top=jm_top,
                        ), box_visible
                    fit_residual = float(fit_error)
            elif near_prior:
                residuals = [self._desk_box_residual(image, mask, projection) for image, mask, projection in full_views]
                if all(error is not None and error <= self.max_reproj_px for error in residuals):
                    position = self._desk_anchor
                    yaw = self.locked_pen_yaw_deg
                    self._desk_anchor_t = self._object_confirmed_t = self._last_stereo_t = now
                    return DualCamObservation(
                        pen_visible_cams=["side_cam", "top_cam"], pen_lock_source="desk_plane_confirmed",
                        reproj_err_px=max(residuals), object_confirmed_t_mono=now,
                        pen_3d_m=position.tolist(), pen_yaw_deg=yaw, pen_width_m=self.locked_pen_width_m,
                        pen_height_m=self._box_dims_m[2], pen_box_side=self._desk_outline(self.p_side, position, yaw),
                        pen_box_top=self._desk_outline(self.p_top, position, yaw),
                        joint_markers_side=jm_side, joint_markers_top=jm_top,
                    ), box_visible
            elif not desk_recent and best_pair is not None:
                score, reproj, cand_pos, cs, ct = best_pair
                cand_yaw, _ = _estimate_world_yaw_and_len(cs, ct, self.p_side, self.p_top, float(cand_pos[2]))
                fitted = self._fit_desk_shape(
                    cand_pos, cand_yaw,
                    ((side_img, am_side, self.p_side), (top_img, am_top, self.p_top)), floor_z_m,
                    partial=False,
                )
                if fitted is None:
                    best_pair = None
                else:
                    fitted_pos, fitted_cand_yaw, _, cand_residual = fitted
                    if (not math.isfinite(cand_residual) or not 0.0 <= cand_residual <= self.max_reproj_px
                            or np.linalg.norm(fitted_pos[:2] - cand_pos[:2]) > 0.012):
                        best_pair = None
                    else:
                        fit_residual = float(cand_residual)
                        fitted_yaw = fitted_cand_yaw
                        best_pair = score, reproj, fitted_pos, cs, ct
        if best_pair is not None and allow_approach_occlusion and self._desk_anchor is None:
            score, reproj, position, cs, ct = best_pair
            yaw, _ = _estimate_world_yaw_and_len(cs, ct, self.p_side, self.p_top, float(position[2]))
            fitted = self._fit_desk_shape(
                position, yaw, ((side_img, am_side, self.p_side), (top_img, am_top, self.p_top)), floor_z_m,
                dimensions=self._measure_box(position, ((cs, self.p_side, side_img), (ct, self.p_top, top_img)), floor_z_m),
            )
            if fitted is not None:
                fitted_pos, cand_yaw, cand_dims, cand_residual = fitted
                if not math.isfinite(cand_residual) or not 0.0 <= cand_residual <= self.max_reproj_px:
                    return DualCamObservation(), box_visible
                if np.linalg.norm(fitted_pos[:2] - position[:2]) <= 0.012:
                    position, fitted_yaw, self._box_dims_m = fitted_pos, cand_yaw, cand_dims
                    fit_residual = float(cand_residual)
                    self._box_pose_confirmed = True
                    for image, projection, candidate in ((side_img, self.p_side, cs), (top_img, self.p_top, ct)):
                        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                        area = np.zeros_like(gray)
                        cv2.fillPoly(area, [candidate["contour"].astype(np.int32)], 1)
                        ring = (cv2.dilate(area, np.ones((17, 17), dtype=np.uint8)) != 0) & (area == 0)
                        if np.any(ring):
                            ink = float(np.percentile(gray[area != 0], 35))
                            paper = float(np.median(gray[ring]))
                            if paper - ink >= 22:
                                self._box_ink_ratio[id(projection)] = ink / paper
                    best_pair = score, reproj, position, cs, ct
        refined_axis = False
        if best_pair is not None and not allow_approach_occlusion and (self._desk_anchor is None or not desk_recent) and scene_live:
            score, reproj, position, cs, ct = best_pair
            yaw, length = _estimate_world_yaw_and_len(cs, ct, self.p_side, self.p_top, float(position[2]))
            if length >= 0.100:
                full_side = _extract_pen_candidates(
                    side_img, am_side, roi_side, min_area=prm_side["min_area_loose"],
                    max_area=prm_side["max_area"], min_aspect=1.8, max_short=prm_side["max_short"],
                    scale=prm_side["scale"],
                )
                center = _full_pen_axis_center(position, yaw, floor_z_m, (
                    (self.p_side, full_side), (self.p_top, cands_top),
                ))
                if center is None:
                    center = _refine_pen_axis_from_contrast(position, yaw, floor_z_m, (
                        (side_img, am_side, self.p_side), (top_img, am_top, self.p_top),
                    ))
                if center is not None:
                    best_pair = score, reproj, center, cs, ct
                    refined_axis = True
        if best_pair is not None:
            score, _, xyz, cs, ct = best_pair
            errors = []
            for projection, candidate in ((self.p_side, cs), (self.p_top, ct)):
                point = project_point(projection, xyz)
                if point is None:
                    return DualCamObservation(), box_visible
                err_px = _axis_residual_px(point, candidate["box"]) if refined_axis else math.dist(point, candidate["uv"])
                if not math.isfinite(err_px) or not 0.0 <= err_px <= self.max_reproj_px:
                    return DualCamObservation(), box_visible
                errors.append(err_px)
            reproj = max(errors)
            if fit_residual is not None:
                if not math.isfinite(fit_residual) or not 0.0 <= fit_residual <= self.max_reproj_px:
                    return DualCamObservation(), box_visible
                reproj = max(reproj, fit_residual)
            if not math.isfinite(reproj) or reproj > self.max_reproj_px:
                return DualCamObservation(), box_visible
            best_pair = score, reproj, xyz, cs, ct
        partial_best = False
        if best_pair is not None:
            _, _, _, cs_chk, ct_chk = best_pair
            partial_best = bool(
                (near_anchor and allow_approach_occlusion and (
                    covered or any(self._mask_borders_anchor(projection, mask)
                                   for projection, mask in ((self.p_side, am_side), (self.p_top, am_top)))
                ))
                or cs_chk.get("local_core")
                or ct_chk.get("local_core")
            )
        if best_pair is not None and not self._accept_desk_candidate(best_pair[2], now, extend_confirm=not partial_best):
            best_pair = None
        if best_pair is None:
            return None, box_visible
        _, reproj, xyz, cs, ct = best_pair
        partial = near_anchor and allow_approach_occlusion and (
            covered or any(self._mask_borders_anchor(projection, mask)
                           for projection, mask in ((self.p_side, am_side), (self.p_top, am_top)))
        )
        steady = (fitted_yaw is None and self._box_pose_confirmed and desk_recent
                  and np.linalg.norm(xyz[:2] - self._desk_anchor[:2]) <= 0.010)
        if partial or steady or cs.get("local_core") or ct.get("local_core"):
            yaw_deg, len_m, width_m = self.locked_pen_yaw_deg, self.locked_pen_length_m, self.locked_pen_width_m
        else:
            yaw_deg, len_m = _estimate_world_yaw_and_len(cs, ct, self.p_side, self.p_top, float(xyz[2]))
            if self.locked_pen_width_m > 0:
                width_m = self.locked_pen_width_m
            else:
                width_m = _estimate_world_width(cs, ct, self.p_side, self.p_top, xyz, (side_img, top_img), floor_z_m)
        if fitted_yaw is not None:
            if self._box_pose_confirmed:
                width_m, len_m, _ = self._box_dims_m
            yaw_deg = fitted_yaw
        if self.initial_pen_z_m is None:
            self.initial_pen_z_m = float(xyz[2])
        self.locked_pen_3d_m = xyz.copy()
        self._last_stereo_t = now
        if not expect_lift:
            self._search_prior_3d_m = self._desk_anchor.copy()
        self.locked_pen_yaw_deg = float(yaw_deg)
        self.locked_pen_width_m = float(width_m)
        if len_m > 0.0 and self.locked_pen_length_m <= 0.0:
            self.locked_pen_length_m = float(len_m)
        lift_mm = max(0.0, (float(xyz[2]) - self.initial_pen_z_m) * 1000.0)
        return DualCamObservation(
            pen_visible_cams=["side_cam", "top_cam"],
            pen_lock_source="desk_plane_confirmed" if partial else "triangulated_2cam",
            object_confirmed_t_mono=self._object_confirmed_t,
            pen_3d_m=[float(xyz[0]), float(xyz[1]), float(xyz[2])],
            pen_3d_mm={
                "x": round(float(xyz[0]) * 1000.0, 1),
                "y": round(float(xyz[1]) * 1000.0, 1),
                "z": round(float(xyz[2]) * 1000.0, 1),
            },
            pen_yaw_deg=round(float(yaw_deg), 1),
            pen_width_m=round(float(width_m), 4),
            pen_height_m=self._box_dims_m[2] if self._box_pose_confirmed else None,
            pen_length_m=self._box_dims_m[1] if self._box_pose_confirmed else None,
            stereo_confirmed_t_mono=None if partial_best else now,
            pen_lift_visual_mm=round(lift_mm, 1),
            reproj_err_px=round(float(reproj), 2),
            pen_uv_side=[round(cs["uv"][0], 1), round(cs["uv"][1], 1)],
            pen_uv_top=[round(ct["uv"][0], 1), round(ct["uv"][1], 1)],
            pen_box_side=cs["box"].round(1).tolist(),
            pen_box_top=ct["box"].round(1).tolist(),
            gripper_uv_side=[round(grip_uv_side[0], 1), round(grip_uv_side[1], 1)] if grip_uv_side else [],
            gripper_uv_top=[round(grip_uv_top[0], 1), round(grip_uv_top[1], 1)] if grip_uv_top else [],
            gripper_visual_3d_mm=grip_vis_3d_mm,
            joint_markers_side=jm_side,
            joint_markers_top=jm_top,
            joint_reproj_err_px=joint_reproj_err,
            camera_drift_detected=drift_detected,
        ), box_visible

    def _observe_fallback(
        self, expect_lift, desk_recent, scene_live, allow_approach_occlusion,
        box_visible, local_top, local_side, top_img, side_img, desk_top, desk_side,
        covered, near_anchor, cands_top, grip_uv_side, grip_uv_top, grip_vis_3d_mm,
        jm_side, jm_top, joint_reproj_err, drift_detected,
    ):
        if not expect_lift and desk_recent and scene_live and self.locked_pen_length_m > 0:
            for name, projection, candidates, image, mask in (
                ("cam1", self.p_top, local_top, top_img, desk_top),
                ("cam0", self.p_side, local_side, side_img, desk_side),
            ):
                if allow_approach_occlusion and self._box_pose_confirmed:
                    seen = box_visible[name] if name in box_visible else self._desk_box_ink(image, mask, projection)
                    if not seen:
                        continue
                    return DualCamObservation(
                        pen_visible_cams=[name], pen_lock_source="desk_plane_confirmed",
                        object_confirmed_t_mono=self._object_confirmed_t, pen_3d_m=self._desk_anchor.tolist(),
                        pen_3d_mm=dict(zip(("x", "y", "z"), (round(float(v) * 1000.0, 1) for v in self._desk_anchor))),
                        pen_yaw_deg=self.locked_pen_yaw_deg, pen_width_m=self.locked_pen_width_m,
                        camera_drift_detected=drift_detected,
                    )
                for item in candidates:
                    if item.get("core_patch") and not covered:
                        continue
                    z = float(self._desk_anchor[2])
                    candidate = ray_point_at_z(projection, item["uv"], z)
                    yaw, _ = _contour_world_segment_at_z(item["contour"], projection, z)
                    if candidate is None or (yaw is None and not item.get("local_core")):
                        continue
                    shift = np.linalg.norm(candidate[:2] - self._desk_anchor[:2])
                    if shift > 0.015:
                        continue
                    if covered or near_anchor:
                        candidate = self._desk_anchor.copy()
                    elif shift > 0.003:
                        candidate = self._desk_anchor + (candidate - self._desk_anchor) * (0.003 / shift)
                    yaw = self.locked_pen_yaw_deg
                    return DualCamObservation(
                        pen_visible_cams=[name], pen_lock_source="desk_plane_confirmed",
                        object_confirmed_t_mono=self._object_confirmed_t,
                        pen_3d_m=[float(v) for v in candidate],
                        pen_3d_mm=dict(zip(("x", "y", "z"), (round(float(v) * 1000.0, 1) for v in candidate))),
                        pen_yaw_deg=round(float(yaw), 1), pen_width_m=self.locked_pen_width_m,
                        gripper_visual_3d_mm=grip_vis_3d_mm, camera_drift_detected=drift_detected,
                    )

        if self.locked_pen_3d_m is not None and self._last_stereo_t is not None:
            lx, ly, lz = self.locked_pen_3d_m
            return DualCamObservation(
                pen_visible_cams=["top_cam"] if cands_top else [],
                pen_lock_source="last_locked_2cam",
                pen_3d_m=[float(lx), float(ly), float(lz)],
                pen_3d_mm={
                    "x": round(float(lx) * 1000.0, 1),
                    "y": round(float(ly) * 1000.0, 1),
                    "z": round(float(lz) * 1000.0, 1),
                },
                pen_yaw_deg=round(self.locked_pen_yaw_deg, 1),
                pen_width_m=round(float(self.locked_pen_width_m), 4),
                pen_lift_visual_mm=0.0,
                reproj_err_px=None,
                gripper_uv_side=[round(grip_uv_side[0], 1), round(grip_uv_side[1], 1)] if grip_uv_side else [],
                gripper_uv_top=[round(grip_uv_top[0], 1), round(grip_uv_top[1], 1)] if grip_uv_top else [],
                gripper_visual_3d_mm=grip_vis_3d_mm,
                joint_markers_side=jm_side,
                joint_markers_top=jm_top,
                joint_reproj_err_px=joint_reproj_err,
                camera_drift_detected=drift_detected,
            )

        return DualCamObservation(
            pen_visible_cams=[],
            pen_lock_source="none",
            gripper_uv_side=[round(grip_uv_side[0], 1), round(grip_uv_side[1], 1)] if grip_uv_side else [],
            gripper_uv_top=[round(grip_uv_top[0], 1), round(grip_uv_top[1], 1)] if grip_uv_top else [],
            gripper_visual_3d_mm=grip_vis_3d_mm,
            joint_markers_side=jm_side,
            joint_markers_top=jm_top,
            joint_reproj_err_px=joint_reproj_err,
            camera_drift_detected=drift_detected,
        )

    def observe(
        self,
        side_bgr,
        top_bgr,
        expect_lift=False,
        joint_deg=None,
        marker_mode="auto",
        max_joint_drift_px=15.0,
        object_radius_m=None,
        held_offset_m=None,
        robot_model=None,
        floor_z_m=0.0,
        captured_monotonic=None,
        allow_approach_occlusion=False,
    ):
        from vision.calibration_types import SO101Kinematics
        from vision.joint_markers import detect_joint_markers, evaluate_joint_reprojection

        model = robot_model or SO101Kinematics.model
        floor_z_m = float(floor_z_m)
        now = time.monotonic() if captured_monotonic is None else float(captured_monotonic)
        if not math.isfinite(now) or (self._last_capture_t is not None and now <= self._last_capture_t):
            return DualCamObservation()
        self._last_capture_t = now
        if self._last_stereo_t is not None and now - self._last_stereo_t > STEREO_FALLBACK_MAX_AGE_S:
            self.locked_pen_3d_m = None
        side_img = np.asarray(side_bgr)
        top_img = np.asarray(top_bgr)
        h_s, w_s = side_img.shape[:2]
        h_t, w_t = top_img.shape[:2]

        fk_3d = model.fk_markers(joint_deg) if joint_deg is not None else None
        if fk_3d is not None:
            fk_3d["yellow_tip"] = model.fk_yellow_tip(joint_deg)
        jm_side = detect_joint_markers(side_img, mode=marker_mode)
        jm_top = detect_joint_markers(top_img, mode=marker_mode)
        joint_reproj_err = 0.0
        drift_detected = False
        if fk_3d is not None:
            ev_s = evaluate_joint_reprojection(jm_side, fk_3d, self.p_side, drift_thresh_px=max_joint_drift_px)
            ev_t = evaluate_joint_reprojection(jm_top, fk_3d, self.p_top, drift_thresh_px=max_joint_drift_px)
            errs = []
            if ev_s["mean_err_px"] is not None:
                errs.append(ev_s["mean_err_px"])
            if ev_t["mean_err_px"] is not None:
                errs.append(ev_t["mean_err_px"])
            joint_reproj_err = round(float(max(errs)), 2) if errs else 0.0
            drift_detected = bool(ev_s["drift_detected"] or ev_t["drift_detected"])

        pinch = model.fk_pinch_center(joint_deg) if joint_deg is not None else None
        desk_recent = (
            self._desk_anchor is not None and self._desk_anchor_t is not None
            and 0 <= now - self._desk_anchor_t <= DESK_CONFIRM_MAX_AGE_S
        )
        near_prior = self._desk_anchor is not None and pinch is not None and np.linalg.norm(pinch - self._desk_anchor) <= 0.050
        near_anchor = desk_recent and near_prior
        scene_live = all(img.size and float(cv2.meanStdDev(img)[1].max()) >= 8.0 for img in (side_img, top_img))
        use_desk_fit = allow_approach_occlusion and not expect_lift
        projections = (self.p_side, self.p_top)
        desk_evidence = None
        if use_desk_fit:
            early_obs, desk_evidence = self._observe_approach_precheck(
                model, joint_deg, side_img, top_img, projections, scene_live, drift_detected,
                desk_recent, now, jm_side, jm_top, joint_reproj_err,
            )
            if early_obs is not None:
                return early_obs

        target_uv_s = target_uv_t = None
        arm_raised = pinch is None or float(pinch[2]) > floor_z_m + 0.045
        if not expect_lift and pinch is not None and self._desk_anchor is not None and pinch[2] > self._desk_anchor[2]:
            target_uv_s = project_point(self.p_side, self._desk_anchor)
            target_uv_t = project_point(self.p_top, self._desk_anchor)
        mask_servos = not expect_lift and arm_raised
        radius = self.locked_pen_width_m * 0.5
        am_side, yel_side, pnk_side = build_arm_mask(
            side_img, mask_servos=mask_servos, fk_markers_3d=fk_3d, proj_matrix=self.p_side,
            target_uv=target_uv_s, target_radius_px=max(6, round(radius * _camera_px_per_m(self.p_side))),
        )
        am_top, yel_top, pnk_top = build_arm_mask(
            top_img, mask_servos=mask_servos, fk_markers_3d=fk_3d, proj_matrix=self.p_top,
            target_uv=target_uv_t, target_radius_px=max(6, round(radius * _camera_px_per_m(self.p_top))),
        )
        if use_desk_fit:
            desk_obs = self._observe_approach_desk_fit(
                side_img, top_img, am_side, am_top, projections, floor_z_m,
                near_prior, desk_evidence, now, jm_side, jm_top, joint_reproj_err,
            )
            if desk_obs is not None:
                return desk_obs

        covered = bool(near_anchor and any(
            self._jaw_covers_anchor(model, joint_deg, projection, image, colored)
            for projection, image, colored in ((self.p_side, side_img, yel_side | pnk_side),
                                               (self.p_top, top_img, yel_top | pnk_top))
        ))
        roi_side = _workspace_mask_for_camera((h_s, w_s), self.p_side, floor_z_m)
        roi_top = _workspace_mask_for_camera((h_t, w_t), self.p_top, floor_z_m)
        prm_side = _scaled_cam_params(_camera_px_per_m(self.p_side))
        prm_top = _scaled_cam_params(_camera_px_per_m(self.p_top))

        grip_uv_side = _detect_gripper_uv(yel_side, pnk_side, roi_side, is_side=True)
        grip_uv_top = _detect_gripper_uv(yel_top, pnk_top, roi_top, is_side=False)
        grip_vis_3d_mm = {}
        if grip_uv_side is not None and grip_uv_top is not None:
            g_xyz, g_err = triangulate_dlt(self.p_side, grip_uv_side, self.p_top, grip_uv_top)
            if g_xyz is not None and g_err <= 25.0:
                grip_vis_3d_mm = {
                    "x": round(float(g_xyz[0]) * 1000.0, 1),
                    "y": round(float(g_xyz[1]) * 1000.0, 1),
                    "z": round(float(g_xyz[2]) * 1000.0, 1),
                }

        elev_top = _camera_elevation_score(self.p_top)
        diff_side = _local_darkness_map(side_img, scale=prm_side["scale"])
        diff_top = _local_darkness_map(top_img, scale=prm_top["scale"])
        cands_top = _extract_pen_candidates(
            top_img, am_top, roi_top,
            min_area=prm_top["min_area_loose"], max_area=prm_top["max_area"],
            min_aspect=1.0, max_short=prm_top["max_short"],
            scale=prm_top["scale"], diff=diff_top,
        )

        if expect_lift and joint_deg is not None and held_offset_m is not None and self.locked_pen_length_m > 0.0:
            held_obs = self._observe_held_lift(
                side_img, top_img, model, joint_deg, held_offset_m, object_radius_m,
                allow_approach_occlusion, scene_live, drift_detected, floor_z_m,
                yel_side, pnk_side, yel_top, pnk_top, fk_3d, prm_side, prm_top, now,
                grip_uv_side, grip_uv_top, grip_vis_3d_mm, jm_side, jm_top, joint_reproj_err,
            )
            if held_obs is not None:
                return held_obs

        if expect_lift and not (allow_approach_occlusion and self._box_pose_confirmed):
            desk_lift_obs = self._observe_desk_during_lift(
                side_img, top_img, h_s, w_s, roi_side, roi_top, prm_side, prm_top,
                elev_top, fk_3d, floor_z_m, now, grip_uv_side, grip_uv_top, grip_vis_3d_mm,
                jm_side, jm_top, joint_reproj_err, drift_detected,
            )
            if desk_lift_obs is not None:
                return desk_lift_obs

        best_pair, local_side, local_top, desk_side, desk_top = self._match_stereo_candidates(
            side_img, top_img, am_side, am_top, roi_side, roi_top,
            prm_side, prm_top, diff_side, diff_top, cands_top,
            expect_lift, allow_approach_occlusion, desk_recent, floor_z_m,
            model, joint_deg, pinch, yel_side, pnk_side, yel_top, pnk_top,
            grip_uv_top, grip_vis_3d_mm,
        )
        pair_obs, box_visible = self._refine_and_confirm_pair(
            best_pair, local_side, local_top, desk_side, desk_top,
            side_img, top_img, am_side, am_top, roi_side, prm_side, cands_top,
            expect_lift, allow_approach_occlusion, scene_live, drift_detected,
            desk_recent, near_prior, near_anchor, arm_raised, covered, floor_z_m, now,
            grip_uv_side, grip_uv_top, grip_vis_3d_mm, jm_side, jm_top, joint_reproj_err,
        )
        if pair_obs is not None:
            return pair_obs

        if (expect_lift and cands_top and self.initial_pen_z_m is not None
                and not (allow_approach_occlusion and self._box_pose_confirmed)):
            top_fb = self._observe_lift_top_fallback(
                cands_top, grip_uv_side, grip_uv_top, grip_vis_3d_mm,
                jm_side, jm_top, joint_reproj_err, drift_detected,
            )
            if top_fb is not None:
                return top_fb

        return self._observe_fallback(
            expect_lift, desk_recent, scene_live, allow_approach_occlusion,
            box_visible, local_top, local_side, top_img, side_img, desk_top, desk_side,
            covered, near_anchor, cands_top, grip_uv_side, grip_uv_top, grip_vis_3d_mm,
            jm_side, jm_top, joint_reproj_err, drift_detected,
        )

import math

import cv2
import numpy as np

from vision.geometry import project_point, ray_point_at_z, triangulate_dlt
from vision.tracking_parts.candidates import (
    DualCamObservation,
    _adaptive_dark_threshold,
    _camera_px_per_m,
    _contour_world_segment_at_z,
    _estimate_world_width,
    _estimate_world_yaw_and_len,
    _extract_pen_candidates,
    _local_darkness_map,
    build_arm_mask,
)


class LiftTrackerMixin:
    def _observe_held_lift(
        self, side_img, top_img, model, joint_deg, held_offset_m, object_radius_m,
        allow_approach_occlusion, scene_live, drift_detected, floor_z_m,
        yel_side, pnk_side, yel_top, pnk_top, fk_3d, prm_side, prm_top, now,
        grip_uv_side, grip_uv_top, grip_vis_3d_mm, jm_side, jm_top, joint_reproj_err,
    ):
        radius = float(object_radius_m or 0.0)
        pred = np.asarray(model.fk_pinch_center(joint_deg), dtype=float) + np.asarray(held_offset_m, dtype=float)
        axis = model.fk_gripper_axis(joint_deg)
        half_len = 0.5 * float(self.locked_pen_length_m)
        inner = min(0.4 * half_len, 0.012)
        if (self._box_pose_confirmed and allow_approach_occlusion and scene_live and not drift_detected
                and pred[2] >= floor_z_m + 0.025):
            held_side = self._held_tool_mask(model, joint_deg, self.p_side, yel_side | pnk_side)
            held_top = self._held_tool_mask(model, joint_deg, self.p_top, yel_top | pnk_top)
            fitted = self._fit_desk_shape(
                pred, self.locked_pen_yaw_deg,
                ((side_img, held_side, self.p_side), (top_img, held_top, self.p_top)),
                floor_z_m, held=True,
            )
            if fitted is not None:
                xyz_obs, yaw, _, residual = fitted
                if float(np.linalg.norm(xyz_obs - pred)) <= 0.012:
                    return DualCamObservation(
                        pen_visible_cams=["side_cam", "top_cam"], pen_lock_source="held_shape_fit_2cam",
                        reproj_err_px=round(residual, 3),
                        pen_3d_m=xyz_obs.tolist(),
                        pen_3d_mm=dict(zip(("x", "y", "z"), (round(float(v) * 1000.0, 1) for v in xyz_obs))),
                        pen_yaw_deg=yaw, pen_width_m=self.locked_pen_width_m,
                        pen_lift_visual_mm=max(0.0, (float(xyz_obs[2]) - self.initial_pen_z_m) * 1000.0),
                        joint_markers_side=jm_side, joint_markers_top=jm_top,
                    )

        if self._box_pose_confirmed and allow_approach_occlusion:
            return DualCamObservation(joint_markers_side=jm_side, joint_markers_top=jm_top,
                                      camera_drift_detected=drift_detected)
        am_held_s, _, _ = build_arm_mask(side_img, mask_servos=True, fk_markers_3d=fk_3d, proj_matrix=self.p_side)
        am_held_t, _, _ = build_arm_mask(top_img, mask_servos=True, fk_markers_3d=fk_3d, proj_matrix=self.p_top)

        def _ridge_center(img, p_mat, am, scale):
            hh, ww = img.shape[:2]
            diff = _local_darkness_map(img, scale=scale)
            thresh = _adaptive_dark_threshold(diff, am)
            a = project_point(p_mat, pred - axis * half_len)
            b = project_point(p_mat, pred + axis * half_len)
            if a is None or b is None:
                return 0.0, None
            seg = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
            seg_len = float(np.hypot(seg[0], seg[1]))
            if seg_len < 1e-6:
                return 0.0, None
            nrm = np.array([-seg[1], seg[0]]) / seg_len
            search_px = max(3, int(round(radius * _camera_px_per_m(p_mat) + 4.0)))
            hits = []
            total = 0
            for k in range(25):
                t = -1.0 + 2.0 * k / 24.0
                if abs(t) * half_len < inner:
                    continue
                uv = project_point(p_mat, pred + axis * (t * half_len))
                if uv is None:
                    continue
                uv = np.asarray(uv, dtype=float)
                total += 1
                best = None
                for o in range(-search_px, search_px + 1):
                    q = uv + nrm * o
                    u, v = int(round(q[0])), int(round(q[1]))
                    if not (0 <= u < ww and 0 <= v < hh):
                        continue
                    if am[v, u] > 0:
                        continue
                    val = float(diff[v, u])
                    if best is None or val > best[0]:
                        best = (val, q)
                if best is not None and best[0] > max(12.0, thresh * 0.8):
                    hits.append(best[1])
            coverage = (len(hits) / total) if total else 0.0
            if not hits:
                return coverage, None
            return coverage, np.mean(np.asarray(hits, dtype=float), axis=0)

        cov_s, uv_s_obs = _ridge_center(side_img, self.p_side, am_held_s, prm_side["scale"])
        cov_t, uv_t_obs = _ridge_center(top_img, self.p_top, am_held_t, prm_top["scale"])
        if cov_s >= 0.25 and cov_t >= 0.25 and uv_s_obs is not None and uv_t_obs is not None:
            xyz_obs, reproj = triangulate_dlt(self.p_side, uv_s_obs, self.p_top, uv_t_obs)
            tol = 2.0 * radius + 0.004
            if (xyz_obs is not None and reproj <= self.max_reproj_px
                    and xyz_obs[2] >= floor_z_m + 0.002
                    and float(np.linalg.norm(xyz_obs - pred)) <= tol):
                if self.initial_pen_z_m is None:
                    self.initial_pen_z_m = float(xyz_obs[2])
                self.locked_pen_3d_m = xyz_obs.copy()
                self._last_stereo_t = now
                lift_mm = max(0.0, (float(xyz_obs[2]) - float(self.initial_pen_z_m)) * 1000.0)
                return DualCamObservation(
                    pen_visible_cams=["side_cam", "top_cam"],
                    pen_lock_source="triangulated_2cam",
                    pen_3d_m=[float(xyz_obs[0]), float(xyz_obs[1]), float(xyz_obs[2])],
                    pen_3d_mm={"x": round(float(xyz_obs[0]) * 1000.0, 1),
                               "y": round(float(xyz_obs[1]) * 1000.0, 1),
                               "z": round(float(xyz_obs[2]) * 1000.0, 1)},
                    pen_yaw_deg=round(float(self.locked_pen_yaw_deg), 1),
                    pen_width_m=round(float(self.locked_pen_width_m), 4),
                    pen_lift_visual_mm=round(lift_mm, 1),
                    reproj_err_px=round(float(reproj), 2),
                    pen_uv_side=[round(float(uv_s_obs[0]), 1), round(float(uv_s_obs[1]), 1)],
                    pen_uv_top=[round(float(uv_t_obs[0]), 1), round(float(uv_t_obs[1]), 1)],
                    gripper_uv_side=[round(grip_uv_side[0], 1), round(grip_uv_side[1], 1)] if grip_uv_side else [],
                    gripper_uv_top=[round(grip_uv_top[0], 1), round(grip_uv_top[1], 1)] if grip_uv_top else [],
                    gripper_visual_3d_mm=grip_vis_3d_mm,
                    joint_markers_side=jm_side,
                    joint_markers_top=jm_top,
                    joint_reproj_err_px=joint_reproj_err,
                    camera_drift_detected=drift_detected,
                )
        return None

    def _observe_desk_during_lift(
        self, side_img, top_img, h_s, w_s, roi_side, roi_top, prm_side, prm_top,
        elev_top, fk_3d, floor_z_m, now, grip_uv_side, grip_uv_top, grip_vis_3d_mm,
        jm_side, jm_top, joint_reproj_err, drift_detected,
    ):
        am_side_desk, _, _ = build_arm_mask(side_img, mask_servos=True, fk_markers_3d=fk_3d, proj_matrix=self.p_side)
        am_top_desk, _, _ = build_arm_mask(top_img, mask_servos=True, fk_markers_3d=fk_3d, proj_matrix=self.p_top)
        cands_top_desk = _extract_pen_candidates(
            top_img,
            am_top_desk,
            roi_top,
            min_area=max(350, int(round(prm_top["min_area"] * 3.4))) if elev_top >= 0.65 else prm_top["min_area"],
            max_area=prm_top["max_area"],
            min_aspect=max(1.0, 0.55 * self.locked_pen_length_m / max(self.locked_pen_width_m, 0.001)) if self.locked_pen_width_m > 0 else 1.0,
            max_short=prm_top["max_short"],
            scale=prm_top["scale"],
        )
        best_desk = None
        for ct in cands_top_desk[:3]:
            _, desk_wlen = _contour_world_segment_at_z(ct["contour"], self.p_top, floor_z_m + 0.006)
            if self.locked_pen_length_m > 0.0 and not 0.55 * self.locked_pen_length_m <= desk_wlen <= 1.45 * self.locked_pen_length_m:
                continue
            p0_xyz = ray_point_at_z(self.p_top, ct["uv"], floor_z_m - 0.01)
            p1_xyz = ray_point_at_z(self.p_top, ct["uv"], floor_z_m + 0.020)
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
            cands_side_desk = _extract_pen_candidates(
                side_img,
                am_side_desk,
                ep_roi,
                min_area=max(20, int(round(40 * (prm_side["scale"] ** 2)))),
                max_area=prm_side["max_area"],
                min_aspect=1.0,
                max_short=prm_side["max_short"],
                scale=prm_side["scale"],
            )
            for cs in cands_side_desk[:3]:
                xyz, reproj = triangulate_dlt(self.p_side, cs["uv"], self.p_top, ct["uv"])
                if xyz is None or reproj > self.max_reproj_px:
                    continue
                if 0.11 <= xyz[0] <= 0.36 and -0.18 <= xyz[1] <= 0.18 and floor_z_m - 0.005 <= xyz[2] <= floor_z_m + 0.015:
                    if self.locked_pen_3d_m is not None and float(np.linalg.norm(xyz[:2] - self.locked_pen_3d_m[:2])) > 0.045:
                        continue
                    if best_desk is None or reproj < best_desk[0]:
                        best_desk = (reproj, xyz, cs, ct)
        if best_desk is None:
            return None
        reproj, xyz, cs, ct = best_desk
        yaw_deg, len_m = _estimate_world_yaw_and_len(cs, ct, self.p_side, self.p_top, float(xyz[2]))
        width_m = _estimate_world_width(cs, ct, self.p_side, self.p_top, xyz)
        self.locked_pen_3d_m = xyz.copy()
        self._last_stereo_t = now
        self.locked_pen_yaw_deg = float(yaw_deg)
        self.locked_pen_width_m = float(width_m)
        if len_m > 0.0 and self.locked_pen_length_m <= 0.0:
            self.locked_pen_length_m = float(len_m)
        return DualCamObservation(
            pen_visible_cams=["side_cam", "top_cam"],
            pen_lock_source="triangulated_2cam",
            pen_3d_m=[float(xyz[0]), float(xyz[1]), float(xyz[2])],
            pen_3d_mm={
                "x": round(float(xyz[0]) * 1000.0, 1),
                "y": round(float(xyz[1]) * 1000.0, 1),
                "z": round(float(xyz[2]) * 1000.0, 1),
            },
            pen_yaw_deg=round(float(yaw_deg), 1),
            pen_width_m=round(float(width_m), 4),
            pen_lift_visual_mm=0.0,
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
        )

    def _observe_lift_top_fallback(
        self, cands_top, grip_uv_side, grip_uv_top, grip_vis_3d_mm,
        jm_side, jm_top, joint_reproj_err, drift_detected,
    ):
        ct = cands_top[0]
        yaw_fb, wlen_fb = _contour_world_segment_at_z(ct["contour"], self.p_top, self.initial_pen_z_m)
        if not (
            yaw_fb is not None
            and self.locked_pen_length_m > 0.0
            and 0.55 * self.locked_pen_length_m <= wlen_fb <= 1.45 * self.locked_pen_length_m
            and (grip_uv_top is None or math.hypot(ct["uv"][0] - grip_uv_top[0], ct["uv"][1] - grip_uv_top[1]) > 45.0)
        ):
            return None
        xyz = ray_point_at_z(self.p_top, ct["uv"], self.initial_pen_z_m)
        if not (
            xyz is not None
            and 0.11 <= xyz[0] <= 0.36
            and -0.18 <= xyz[1] <= 0.18
            and (self.locked_pen_3d_m is None or float(np.linalg.norm(xyz[:2] - self.locked_pen_3d_m[:2])) <= 0.045)
        ):
            return None
        self.locked_pen_3d_m = xyz.copy()
        self.locked_pen_yaw_deg = float(yaw_fb)
        return DualCamObservation(
            pen_visible_cams=["top_cam"],
            pen_lock_source="top_cam_desk_plane",
            pen_3d_m=[float(xyz[0]), float(xyz[1]), float(xyz[2])],
            pen_3d_mm={
                "x": round(float(xyz[0]) * 1000.0, 1),
                "y": round(float(xyz[1]) * 1000.0, 1),
                "z": round(float(xyz[2]) * 1000.0, 1),
            },
            pen_yaw_deg=round(float(yaw_fb), 1),
            pen_width_m=round(float(self.locked_pen_width_m), 4),
            pen_lift_visual_mm=0.0,
            reproj_err_px=None,
            pen_uv_top=[round(ct["uv"][0], 1), round(ct["uv"][1], 1)],
            pen_box_top=ct["box"].round(1).tolist(),
            gripper_uv_side=[round(grip_uv_side[0], 1), round(grip_uv_side[1], 1)] if grip_uv_side else [],
            gripper_uv_top=[round(grip_uv_top[0], 1), round(grip_uv_top[1], 1)] if grip_uv_top else [],
            gripper_visual_3d_mm=grip_vis_3d_mm,
            joint_markers_side=jm_side,
            joint_markers_top=jm_top,
            joint_reproj_err_px=joint_reproj_err,
            camera_drift_detected=drift_detected,
        )

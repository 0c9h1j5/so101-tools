from __future__ import annotations

import base64
import os

import cv2
import numpy as np

from vision.joint_markers import draw_joint_skeleton_overlay
from vision.overlays import draw_normalized_grid
from vision.markerless_obs import draw_markerless_overlay
from vision.geometry import project_point


class SessionViewsMixin:
    @staticmethod
    def _render_views(frames, pair, tobs, ir_frame, grid=True):
        out = {}
        if frames is not None:
            f0, f1 = frames
            for cid, frame in (("cam0", f0), ("cam1", f1)):
                view = pair.views.get(cid) if pair is not None else None
                img = draw_markerless_overlay(frame, view) if view is not None else np.asarray(frame).copy()
                markers = None
                if tobs is not None:
                    markers = tobs.joint_markers_side if cid == "cam0" else tobs.joint_markers_top
                if markers:
                    img = draw_joint_skeleton_overlay(img, markers)
                out[cid] = draw_normalized_grid(img) if grid else img
        if ir_frame is not None:
            ir_bgr = cv2.cvtColor(ir_frame, cv2.COLOR_GRAY2BGR) if ir_frame.ndim == 2 else ir_frame
            out["ir"] = draw_normalized_grid(ir_bgr) if grid else ir_bgr.copy()
        return out

    def view_frames(self, grid=True):
        return self._render_views(
            self._last_frames,
            self._last_markerless_pair,
            self._last_tracker_obs,
            self._last_ir_frame,
            grid=grid,
        )

    def preview_cameras(self):
        stamps = {}
        if self.mode == "mujoco" and self.mujoco_env is not None:
            images = tuple(self.mujoco_env.render_multicam(self.mujoco_cams).values())
            now_preview = self.clock()
            self._preview_seq += 1
            stamps = {cid: (self._preview_seq, now_preview) for cid in ("cam0", "cam1")}
        elif hasattr(self.camera, "latest_captured_pair"):
            samples = self.camera.latest_captured_pair()
            images = tuple(sample.image for sample in samples)
            stamps = {cid: (sample.sequence, sample.captured_monotonic)
                      for cid, sample in zip(("cam0", "cam1"), samples)}
        elif self.camera is not None and hasattr(self.camera, "latest_frames"):
            images = self.camera.latest_frames()
        else:
            images = self._last_frames or ()
        if len(images) == 2 and images[0] is not None and images[1] is not None:
            pair = tuple(stamps.values())
            if pair:
                with self.lock:
                    self._preview_pair_cache[pair] = (self._calibration_version, images)
                    if len(self._preview_pair_cache) > 8:
                        del self._preview_pair_cache[next(iter(self._preview_pair_cache))]
            self._update_live_drag_track(images[0], images[1], pair=pair)
        obs = self._last_obs
        tracker = self._last_tracker_obs
        views = {}
        for cid, frame, box in zip(("cam0", "cam1"), images, (
            getattr(tracker, "pen_box_side", None) or (),
            getattr(tracker, "pen_box_top", None) or (),
        )):
            if frame is None:
                continue
            image = self._annotate(frame.copy(), cid, obs)
            tag = "cam0 FRONT" if cid == "cam0" else "cam1 SIDE" if cid == "cam1" else cid
            cv2.rectangle(image, (6, 5), (168, 36), (28, 33, 39), -1)
            cv2.putText(image, tag, (13, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (245, 245, 245), 2, cv2.LINE_AA)
            if len(box) == 4:
                cv2.polylines(image, [np.rint(box).astype(np.int32)], True, (0, 255, 255), 2, cv2.LINE_AA)
            views[cid] = image
        return views, dict(
            self.status(),
            preview_stamps=stamps,
            drag_selection_active=self.operator_drag_target is not None,
            drag_selection_id=self._selection_id,
            calibration_version=self._calibration_version,
            approved_drag_target=None if self._drag_authorized is None else self._drag_authorized.to_dict(),
            approved_drag_at=self._drag_confirmed_at,
            drag_boxes=dict(self._live_track_boxes),
            live_track_lift_mm=float(self._live_track_lift_mm),
            live_track_target=None if self._live_track_target is None else self._live_track_target.to_dict(),
        )

    def _policy_images_for_id(self, obs_id):
        if not self.allow_image_upload or not obs_id:
            return None
        with self._observe_lock:
            cached = self._obs_view_cache.get(obs_id)
            if cached is not None:
                views = self._render_views(*cached, grid=True)
            elif self._last_obs is not None and self._last_obs.observation_id == obs_id:
                views = self.view_frames(grid=True)
            else:
                return None
        out = []
        for cid in ("cam0", "cam1", "ir"):
            frame = views.get(cid)
            if frame is None:
                continue
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok:
                out.append({"camera": cid, "jpeg_base64": base64.b64encode(buf.tobytes()).decode("ascii")})
        return out or None

    def _policy_images(self, obs):
        if obs is None:
            return None
        return self._policy_images_for_id(obs.observation_id)

    def save_views(self, directory=None, grid=True):
        out_dir = os.fspath(directory or os.path.join(self.out_dir, "views"))
        os.makedirs(out_dir, exist_ok=True)
        paths = {}
        for cid, frame in self.view_frames(grid=grid).items():
            path = os.path.join(out_dir, f"{cid}.png")
            if cv2.imwrite(path, frame):
                paths[cid] = path
        return paths

    def _annotate(self, img, cid, obs):
        draw_target = self._live_track_target if self._live_track_target is not None else (
            obs.target if obs is not None else None
        )
        if draw_target is not None:
            p = {"cam0": self.p_cam0, "cam1": self.p_cam1, "ir": self.p_ir}.get(cid)
            if p is not None:
                uv = project_point(p, draw_target.xyz_m)
                if uv is not None:
                    cv2.drawMarker(img, (int(uv[0]), int(uv[1])), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
        if obs is not None:
            status = self.rig.telemetry().state
            lines = [
                f"{cid} {self.mode} state={status} target={self.target_spec.describe()}",
                f"target={'none' if draw_target is None else draw_target.xyz_mm} valid={obs.valid}",
                "reasons=" + (",".join(obs.reasons) if obs.reasons else "none"),
            ]
            for i, text in enumerate(lines):
                y = 16 + i * 15
                cv2.putText(img, text[:72], (176, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (10, 10, 10), 3, cv2.LINE_AA)
                cv2.putText(img, text[:72], (176, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (235, 245, 255), 1, cv2.LINE_AA)
        return img

    def _ir_tile(self, width, height):
        frame = None
        if self.ir_source is not None and hasattr(self.ir_source, "latest_frame"):
            try:
                frame = self.ir_source.latest_frame()
            except Exception:
                frame = None
        if frame is None or frame.get("gray") is None:
            return None
        gray = np.asarray(frame["gray"])
        if gray.ndim == 3:
            gray = gray.mean(axis=2).astype(np.uint8)
        tile = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        return cv2.resize(tile, (int(width), int(height)))

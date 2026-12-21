from __future__ import annotations

import json
import math
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from control.cartesian import MAX_IK_POSITION_ERROR_M, effective_joint_limits_deg
from control.gripper import gripper_limits_deg
from control.rig import g
from vision.joint_markers import detect_joint_markers
from vision.marker_filters import (
    marker_observation_counts,
    prune_sparse_markers,
    reject_static_markers,
    stable_detections,
)
from domain.types import FloorEstimate, JOINTS, REST_JOINT_DEG
from safety.clearance import build_clearance_config, check_path
from vision.overlays import normalize_for_vision
from vision.calibration_fit import calibrate_dual_cameras_multijoint
from vision.calibration_site import placement_diagnostics, render_placement_diagnostic_overlay
from vision.calibration_types import kinematic_model_from_calibration, validate_calibration

FLOOR_PROBE_IK_TOL_M = 0.003
PROBE_STEP_DEG = 0.5
PROBE_TORQUE_LIMIT = 450
UNMEASURED_DESK_CEILING_M = 0.025
_PROBE_JOINTS = ("shoulder_lift", "elbow_flex", "wrist_flex")


AUTO_SWEEP_WAYPOINTS_M = [
    (0.16, -0.06, 0.06),
    (0.22, -0.07, 0.06),
    (0.25, 0.00, 0.06),
    (0.21, 0.07, 0.06),
    (0.16, 0.06, 0.09),
    (0.19, -0.04, 0.11),
    (0.24, -0.04, 0.10),
    (0.24, 0.05, 0.11),
    (0.18, 0.05, 0.11),
    (0.20, 0.00, 0.12),
    (0.24, 0.02, 0.07),
    (0.17, -0.02, 0.13),
]

def _sweep_pose(pan, lift, elbow, roll, wrist=95.0, gripper=40.0):
    return {"shoulder_pan": pan, "shoulder_lift": lift, "elbow_flex": elbow, "wrist_flex": wrist,
            "wrist_roll": roll, "gripper": gripper}


REAL_SWEEP_JOINT_POSES_DEG = [
    _sweep_pose(-24.0, 30.0, -34.0, -90.0, wrist=144.0, gripper=30.0),
    _sweep_pose(-14.0, 34.0, -36.0, -50.0, wrist=142.0, gripper=30.0),
    _sweep_pose(0.0, 28.0, -32.0, -90.0, wrist=144.0, gripper=30.0),
    _sweep_pose(0.0, 32.0, -36.0, -45.0, wrist=144.0, gripper=30.0),
    _sweep_pose(0.0, 32.0, -36.0, 0.0, wrist=144.0, gripper=30.0),
    _sweep_pose(0.0, 32.0, -36.0, 45.0, wrist=144.0, gripper=30.0),
    _sweep_pose(14.0, 28.0, -32.0, -85.0, wrist=144.0, gripper=30.0),
    _sweep_pose(24.0, 34.0, -36.0, -50.0, wrist=142.0, gripper=30.0),
    _sweep_pose(-18.0, 46.0, -40.0, -88.0, wrist=140.0, gripper=30.0),
    _sweep_pose(18.0, 46.0, -40.0, -82.0, wrist=140.0, gripper=30.0),
    _sweep_pose(42.0, 28.0, -30.0, -35.0, wrist=134.0, gripper=30.0),
    _sweep_pose(56.0, 30.0, -32.0, -8.0, wrist=136.0, gripper=30.0),
    _sweep_pose(72.0, 26.0, -28.0, 10.0, wrist=132.0, gripper=30.0),
    _sweep_pose(64.0, 38.0, -36.0, -12.0, wrist=138.0, gripper=30.0),
    _sweep_pose(54.0, 16.0, -10.0, 12.0, wrist=104.0, gripper=30.0),
    _sweep_pose(74.0, 18.0, -12.0, -12.0, wrist=106.0, gripper=30.0),
]

def _mirror_pan_pose(wp):
    if not isinstance(wp, dict):
        return wp
    out = dict(wp)
    if "shoulder_pan" in out:
        out["shoulder_pan"] = -float(out["shoulder_pan"])
    if "wrist_roll" in out:
        out["wrist_roll"] = -float(out["wrist_roll"])
    return out

def merge_yellow_blobs(*blob_lists, radius_px=8.0):
    out = []
    for blobs in blob_lists:
        for b in blobs or []:
            dup = False
            for i, o in enumerate(out):
                if math.hypot(b["uv"][0] - o["uv"][0], b["uv"][1] - o["uv"][1]) <= radius_px:
                    if b["area"] > o["area"]:
                        out[i] = b
                    dup = True
                    break
            if not dup:
                out.append(b)
    out.sort(key=lambda b: -b["area"])
    return out

def detect_yellow_blobs(frame_bgr, min_area=12):
    img = np.asarray(frame_bgr)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (16, 70, 90), (42, 255, 255))
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _labels, stats, centroids = cv2.connectedComponentsWithStats(yellow, 8)
    max_area = int(0.08 * h * w)
    blobs = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        blobs.append({"uv": (float(centroids[i][0]), float(centroids[i][1])), "area": area})
    blobs.sort(key=lambda b: -b["area"])
    return blobs

def select_moving_tip_blobs(blobs_per_frame, static_tol_px=5.0, static_frac=0.7):
    n = len(blobs_per_frame)
    if n == 0:
        return []
    if n < 3:
        return [blobs[0]["uv"] if blobs else None for blobs in blobs_per_frame]

    def support(blob):
        count = 0
        for blobs in blobs_per_frame:
            if any(math.hypot(blob["uv"][0] - o["uv"][0], blob["uv"][1] - o["uv"][1]) <= static_tol_px
                   for o in blobs):
                count += 1
        return count

    limit = max(2, int(static_frac * n))
    moving = []
    for blobs in blobs_per_frame:
        mov = [b for b in blobs if support(b) < limit]
        moving.append(mov)
    picks = [None] * n
    for i, mov in enumerate(moving):
        if mov:
            picks[i] = max(mov, key=lambda b: b["area"])["uv"]
    if all(p is None for p in picks):
        return [blobs[0]["uv"] if blobs else None for blobs in blobs_per_frame]
    return picks

def arm_proximate_yellow_blobs(frame_bgr, blobs, radius_px=24):
    if not blobs:
        return []
    from vision.tracking_parts import build_arm_mask

    _mask, _yellow, pink = build_arm_mask(frame_bgr, mask_servos=False)
    if pink is None or int((pink > 0).sum()) == 0:
        return blobs
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(radius_px) + 1, 2 * int(radius_px) + 1))
    near = cv2.dilate(pink, k)
    out = []
    h, w = near.shape[:2]
    for b in blobs:
        u, v = int(round(b["uv"][0])), int(round(b["uv"][1]))
        if 0 <= u < w and 0 <= v < h and near[v, u] > 0:
            out.append(b)
    return out

def moving_blobs_per_frame(blobs_per_frame, static_tol_px=5.0, static_frac=0.7):
    n = len(blobs_per_frame)
    if n == 0:
        return []

    def support(blob):
        count = 0
        for blobs in blobs_per_frame:
            if any(math.hypot(blob["uv"][0] - o["uv"][0], blob["uv"][1] - o["uv"][1]) <= static_tol_px
                   for o in blobs):
                count += 1
        return count

    limit = max(2, int(static_frac * n))
    out = []
    for blobs in blobs_per_frame:
        out.append([[float(b["uv"][0]), float(b["uv"][1])] for b in blobs if support(b) < limit])
    return out

def _passive_samples(samples, cam_ids=("cam0", "cam1")):
    out = []
    for wp_idx, item in enumerate(samples):
        fk = item.get("markers_3d_m") or {}
        for cam in cam_ids:
            key = "markers_cam0" if cam == "cam0" else "markers_cam1"
            for name, xyz in fk.items():
                marker = (item.get(key) or {}).get(name)
                if not isinstance(marker, dict) or not marker.get("uv"):
                    continue
                out.append({
                    "sample_id": f"{wp_idx}:{name}:{cam}",
                    "camera_id": cam,
                    "pose_id": wp_idx,
                    "marker_id": name,
                    "xyz_m": [float(x) for x in xyz],
                    "uv_px": [float(marker["uv"][0]), float(marker["uv"][1])],
                    "source": "measured",
                    "independent": True,
                })
    return out

def _capture_stable_markers(capture, check_cancelled, count, interval_s, tolerance_px, marker_mode="auto"):
    dets0, dets1 = [], []
    for k in range(count):
        if k:
            time.sleep(interval_s)
        for attempt in range(3):
            check_cancelled()
            try:
                f0, f1 = capture()
                break
            except RuntimeError:
                if attempt == 2:
                    raise
        dets0.append(detect_joint_markers(f0, mode=marker_mode) or {})
        dets1.append(detect_joint_markers(f1, mode=marker_mode) or {})
    need = min(2, count)
    return (f0, f1, stable_detections(dets0, tol_px=tolerance_px, min_frames=need),
            stable_detections(dets1, tol_px=tolerance_px, min_frames=need))

def check_camera_observability(capture, check_cancelled, marker_mode="auto"):
    f0, f1, m0, m1 = _capture_stable_markers(capture, check_cancelled, 3, 0.12, 2.0, marker_mode=marker_mode)
    for cid, frame, markers in (("cam0", f0, m0), ("cam1", f1, m1)):
        if len(markers) < 3 and not detect_yellow_blobs(frame):
            raise RuntimeError(f"{cid}: calibration markers are not observable before motion")

class CameraSweepMixin:
    @staticmethod
    def _candidate_points(item, name, model=None):
        from vision.calibration_types import MARKER_FRAME_CANDIDATES, marker_candidate_points

        if name not in MARKER_FRAME_CANDIDATES:
            return [item["markers_3d_m"][name]]
        return marker_candidate_points(item["joint_deg"], name, robot_model=model)

    def _waypoint_goal(self, wp):
        if isinstance(wp, dict):
            bounds = effective_joint_limits_deg(self.rig.arm, self.rig, self.robot_model)
            close, opening = gripper_limits_deg(self.rig.arm, self.rig, self.robot_model)
            margin_deg = g.MARGIN / g.TPD
            q_goal = dict(REST_JOINT_DEG)
            q_goal.update({k: float(v) for k, v in wp.items()})
            for j in JOINTS:
                lo, hi = (close, opening) if j == "gripper" else bounds[j]
                if hi - lo > 2.0 * margin_deg:
                    lo, hi = lo + margin_deg, hi - margin_deg
                q_goal[j] = float(np.clip(q_goal[j], lo, hi))
            return q_goal
        bounds = effective_joint_limits_deg(self.rig.arm, self.rig, self.robot_model)
        ik_model = replace(
            self.robot_model,
            joint_limits_deg={
                joint: self.robot_model.physical_limits_for(joint, *pair)
                for joint, pair in bounds.items()
            },
        )
        q_goal = ik_model.solve_ik_6dof(wp, yaw_deg=None, pitch_deg=180.0)
        achieved = self.robot_model.fk_pinch_center(q_goal)
        pos_err = float(np.linalg.norm(achieved - np.asarray(wp, dtype=float)))
        if pos_err > MAX_IK_POSITION_ERROR_M:
            raise RuntimeError(f"calibration waypoint unreachable: {wp} (IK error {pos_err * 1000:.1f} mm)")
        q_goal["gripper"] = bounds["gripper"][1]
        return q_goal

    def _capture_stable_markers(self):
        count = self.marker_frames if self.mode == "real" else 1
        return _capture_stable_markers(self.capture_frames, self._check_estop, count,
                                       self.marker_frame_interval_s, self.marker_stable_px,
                                       marker_mode=self.marker_mode)

    def _record_capture_shapes(self, f0, f1):
        self.capture_shapes = {
            "cam0": [int(f0.shape[1]), int(f0.shape[0])],
            "cam1": [int(f1.shape[1]), int(f1.shape[0])],
        }
        self.logger("raw capture sizes (w,h): " + ", ".join(f"{k}={v[0]}x{v[1]}" for k, v in self.capture_shapes.items()))

    def _rest_goal(self):
        limits = effective_joint_limits_deg(self.rig.arm, self.rig, self.robot_model)
        close, opening = gripper_limits_deg(self.rig.arm, self.rig, self.robot_model)
        margin_deg = g.MARGIN / g.TPD
        goal = {}
        for j in JOINTS:
            lo, hi = (close, opening) if j == "gripper" else limits[j]
            if hi - lo > 2.0 * margin_deg:
                lo, hi = lo + margin_deg, hi - margin_deg
            goal[j] = float(np.clip(REST_JOINT_DEG[j], lo, hi))
        return goal

    def _clearance_guard(self, *path):
        limits = effective_joint_limits_deg(self.rig.arm, self.rig, self.robot_model)
        half_tick = 0.5 / g.TPD
        limits = {j: (lo - half_tick, hi + half_tick) for j, (lo, hi) in limits.items()}
        if path:
            p0, p1 = path[0], path[-1]
            for j, (lo, hi) in list(limits.items()):
                vals = [float(s[j]) for s in path if j in s]
                v0, v1 = p0.get(j), p1.get(j)
                if vals and v0 is not None and v1 is not None:
                    vmin, vmax = min(vals), max(vals)
                    if lo - 2.0 <= vmin < lo and v1 >= v0 - half_tick:
                        limits[j] = (vmin - half_tick, hi)
                    elif hi < vmax <= hi + 2.0 and v1 <= v0 + half_tick:
                        limits[j] = (lo, vmax + half_tick)
        config = build_clearance_config(FloorEstimate(self.desk_ceiling_m, 0.0005, source="calibration_desk_ceiling"),
                                        joint_limits_deg=limits)
        return check_path(path, config, robot_model=self.robot_model).ok

    def _require_clearance(self, goal, label, *, start=None, synchronized=False):
        path = self.rig.simulate_path(targets_deg=goal, start_deg=start, synchronized=synchronized)
        if path is None or not self._clearance_guard(*path):
            raise RuntimeError(f"calibration clearance refused: {label} (desk ceiling {self.desk_ceiling_m * 1000:g} mm)")

    def preflight_sweep(self):
        self._check_estop()
        start = self.rig.present_deg()
        for idx, wp in enumerate(self.waypoints, start=1):
            goal = self._waypoint_goal(wp)
            self._require_clearance(goal, f"sweep waypoint {idx}", start=start)
            start = goal
        self._require_clearance(self._rest_goal(), "park", start=start, synchronized=True)

    def _guarded_move(self, goal, label, *, synchronized=False):
        self._check_estop()
        self._require_clearance(goal, label, synchronized=synchronized)
        return self.rig.move_smooth_deg(goal, tick_guard=self._clearance_guard, synchronized=synchronized)

    def _sample_pose(self, label, q_list, blobs0, blobs1, marker_dets0, marker_dets1, ir_frames):
        f0, f1, det0, det1 = self._capture_stable_markers()
        if self.capture_shapes is None:
            self._record_capture_shapes(f0, f1)
        if self.mode == "real":
            f0v, _ = normalize_for_vision(f0)
            f1v, _ = normalize_for_vision(f1)
        else:
            f0v, f1v = f0, f1
        b0 = detect_yellow_blobs(f0v)
        b1 = detect_yellow_blobs(f1v)
        if self.last_frames is None:
            self.last_frames = (f0, f1)
        if not b0 and not b1 and not det0 and not det1:
            self.logger(f"sweep pose {label} skipped (no marker / yellow jaw visible)")
            return False
        if self.mode == "real":
            try:
                import tempfile as _tempfile

                fdir = Path(_tempfile.gettempdir()) / "so101_cal_frames"
                fdir.mkdir(parents=True, exist_ok=True)
                for name, frame in (("cam0", f0), ("cam1", f1)):
                    path = fdir / f"{label}_{name}.png"
                    if not cv2.imwrite(str(path), frame):
                        raise RuntimeError(f"could not write calibration image: {path}")
            except Exception:
                pass
        q_list.append(self.rig.present_deg())
        blobs0.append(b0)
        blobs1.append(b1)
        marker_dets0.append(det0)
        marker_dets1.append(det1)
        if self.ir_capture is not None:
            try:
                ir_gray = self.ir_capture()
            except Exception:
                ir_gray = None
            if ir_gray is not None:
                frame = np.asarray(ir_gray)
                ir_frames[len(q_list) - 1] = frame
                self.capture_shapes["ir"] = [int(frame.shape[1]), int(frame.shape[0])]
        self.logger(f"sweep pose {label}: cam0 markers={sorted(k.replace('marker_', '') for k in det0)} "
                    f"cam1 markers={sorted(k.replace('marker_', '') for k in det1)}")
        return True

    def sweep_camera_calibration(self, cam0_index=0, cam0_name="cam0", cam1_index=1, cam1_name="cam1",
                                 backend="DSHOW", cam0_stable_id="", cam1_stable_id=""):
        self._check_estop()
        if self.mode == "dry_run":
            raise RuntimeError("dry-run uses virtual joints and cannot calibrate real cameras")
        self.preflight_sweep()
        q_list, blobs0, blobs1, ir_frames = [], [], [], {}
        marker_dets0, marker_dets1 = [], []
        reached = 0
        if self.include_start_pose:
            self._sample_pose("start", q_list, blobs0, blobs1, marker_dets0, marker_dets1, ir_frames)
        active_waypoints = list(self.waypoints)
        if self.mode == "real" and active_waypoints and isinstance(active_waypoints[0], dict):
            probe_goal = self._waypoint_goal(active_waypoints[0])
            if self._guarded_move(probe_goal, "sweep waypoint 1"):
                reached += 1
                self._sample_pose("wp01", q_list, blobs0, blobs1, marker_dets0, marker_dets1, ir_frames)
                d0 = len(marker_dets0[-1]) if marker_dets0 else 0
                d1 = len(marker_dets1[-1]) if marker_dets1 else 0
                if min(d0, d1) < 2:
                    mirror_wps = [_mirror_pan_pose(wp) for wp in active_waypoints]
                    mirror_probe = self._waypoint_goal(mirror_wps[0])
                    if self._guarded_move(mirror_probe, "sweep mirror probe"):
                        reached += 1
                        self._sample_pose("wp01m", q_list, blobs0, blobs1, marker_dets0, marker_dets1, ir_frames)
                        m0 = len(marker_dets0[-1]) if marker_dets0 else 0
                        m1 = len(marker_dets1[-1]) if marker_dets1 else 0
                        if min(m0, m1) > min(d0, d1) or (min(m0, m1) == min(d0, d1) and m0 + m1 > d0 + d1):
                            active_waypoints = mirror_wps
            start_idx = 2
            remaining = active_waypoints[1:]
        else:
            start_idx = 1
            remaining = active_waypoints
        for idx, wp in enumerate(remaining, start=start_idx):
            self._check_estop()
            q_goal = self._waypoint_goal(wp)
            ok = self._guarded_move(q_goal, f"sweep waypoint {idx}")
            self._check_estop()
            if not ok:
                failure = getattr(self.rig, "last_move_failure", None)
                self.logger(f"sweep waypoint {idx}/{len(active_waypoints)} skipped (not reached): {failure}")
                self.skipped_waypoints.append({"waypoint": idx, "failure": failure})
                if self.rig.governor.state == "HOLD":
                    raise RuntimeError(f"calibration paused: {self.rig.governor.hold_reason}")
                continue
            reached += 1
            self._sample_pose(f"wp{idx:02d}", q_list, blobs0, blobs1, marker_dets0, marker_dets1, ir_frames)
        self.reached_waypoints = reached
        if len(q_list) < 6:
            raise RuntimeError(f"sweep collected only {len(q_list)} poses (reached {reached}/{len(self.waypoints)} waypoints); need at least 6")
        uv0 = select_moving_tip_blobs(blobs0)
        uv1 = select_moving_tip_blobs(blobs1)
        cand0 = moving_blobs_per_frame(blobs0)
        cand1 = moving_blobs_per_frame(blobs1)
        samples = []
        for i, (q_deg, u0, u1) in enumerate(zip(q_list, uv0, uv1)):
            det0 = marker_dets0[i] if i < len(marker_dets0) else {}
            det1 = marker_dets1[i] if i < len(marker_dets1) else {}
            if u0 is None and u1 is None and not det0 and not det1:
                continue
            tip3d = self.robot_model.fk_yellow_jaw_center(q_deg)
            fk_map = {name: [float(v) for v in xyz] for name, xyz in self.robot_model.fk_markers(q_deg).items()}
            use_markers = bool(det0) or bool(det1)
            if use_markers:
                fk_map["yellow_tip"] = [float(v) for v in tip3d]
            item = {
                "joint_deg": q_deg,
                "pose_index": i,
                "markers_3d_m": fk_map if use_markers else {"yellow_tip": [float(v) for v in tip3d]},
                "markers_cam0": {},
                "markers_cam1": {},
                "candidates_cam0": cand0[i] if i < len(cand0) else [],
                "candidates_cam1": cand1[i] if i < len(cand1) else [],
            }
            for name, det in det0.items():
                if isinstance(det, dict) and det.get("uv") is not None:
                    entry = {"uv": [float(det["uv"][0]), float(det["uv"][1])]}
                    for key in ("corners", "side_px", "area_px", "source"):
                        if key in det and det[key] is not None:
                            entry[key] = det[key]
                    item["markers_cam0"][name] = entry
            for name, det in det1.items():
                if isinstance(det, dict) and det.get("uv") is not None:
                    entry = {"uv": [float(det["uv"][0]), float(det["uv"][1])]}
                    for key in ("corners", "side_px", "area_px", "source"):
                        if key in det and det[key] is not None:
                            entry[key] = det[key]
                    item["markers_cam1"][name] = entry
            if not use_markers:
                if u0 is not None:
                    item["markers_cam0"]["yellow_tip"] = {"uv": [float(u0[0]), float(u0[1])]}
                if u1 is not None:
                    item["markers_cam1"]["yellow_tip"] = {"uv": [float(u1[0]), float(u1[1])]}
            samples.append(item)
        self.marker_filter_report = {
            "static": reject_static_markers(
                samples, candidate_points=lambda item, name: self._candidate_points(item, name, self.robot_model)
            ) if self._has_seed else {"cam0": {}, "cam1": {}},
            "sparse": prune_sparse_markers(samples),
            "observations": marker_observation_counts(samples),
        }
        self.logger("marker filter report: " + json.dumps(self.marker_filter_report, default=str))
        try:
            import tempfile as _tempfile

            dump_path = Path(_tempfile.gettempdir()) / "so101_cal_samples.json"
            dump_path.write_text(json.dumps(samples, ensure_ascii=False, default=str), encoding="utf-8")
            self.logger(f"samples saved: {dump_path} ({len(samples)})")
        except Exception:
            pass
        self.last_samples = samples
        cal = None
        try:
            if not self._holdout_check(deepcopy(samples))["valid"]:
                raise ValueError("independent pose holdout verification failed")
            cal = calibrate_dual_cameras_multijoint(
                samples,
                cam0_index=cam0_index,
                cam0_name=cam0_name,
                cam1_index=cam1_index,
                cam1_name=cam1_name,
                backend=backend,
                reproj_outlier_thresh_px=max(4.0, self.max_reproj_px),
                robot_model=self.robot_model,
                camera_sizes=self.capture_shapes if self.mode == "real" else None,
            )
            cal.cam0_size = list(self.capture_shapes["cam0"])
            cal.cam1_size = list(self.capture_shapes["cam1"])
            cal.cam0_stable_id = str(cam0_stable_id or "")
            cal.cam1_stable_id = str(cam1_stable_id or "")
            cal.holdout_verified = True
            validate_calibration(cal, max_reproj_px=self.max_reproj_px, max_triang_mm=self.max_triang_mm)
        except Exception as exc:
            self._fail_with_placement(exc, samples, cal=cal)
        self.placement_report = placement_diagnostics(cal=cal, samples=samples, camera_sizes=self.capture_shapes)
        for line in self.placement_report["guidance"]:
            self.logger("placement guidance: " + line)
        if not self.placement_report["ok"]:
            path = self._save_diagnostic_overlay(cal, self.placement_report)
            if path:
                self.logger(f"diagnostic overlay saved: {path}")
        self.logger("fitted joint zero offsets (deg): " + json.dumps({k: round(v, 2) for k, v in (cal.joint_offset_deg or {}).items()}))
        if getattr(cal, "joint_sign", None):
            self.logger("fitted joint signs: " + json.dumps(cal.joint_sign))
        self.logger("marker frames: " + json.dumps(cal.marker_frames))
        self.logger("marker offsets (m): " + json.dumps({k: [round(x, 4) for x in v] for k, v in (cal.marker_offsets_m or {}).items()}))
        self.logger(f"observations per camera {cal.observation_counts}, inliers {cal.inlier_counts}, shared {cal.shared_observations}")
        self.last_samples = samples
        self.ir_calibration = None
        paired_ir = [(item["joint_deg"], ir_frames[item["pose_index"]])
                     for item in samples if item["pose_index"] in ir_frames]
        if self.ir_capture is not None and len(paired_ir) >= 4:
            try:
                from vision.calibration_dlt import estimate_ir_projection

                self.ir_calibration = estimate_ir_projection(
                    cal.p_cam1, [pair[0] for pair in paired_ir], [pair[1] for pair in paired_ir],
                    rgb_size=tuple(self.capture_shapes["cam1"]),
                    robot_model=kinematic_model_from_calibration(cal, base=self.robot_model),
                )
                self.logger(f"IR calibration: {self.ir_calibration.get('source')} match={self.ir_calibration.get('match')}")
            except Exception as exc:
                self.ir_calibration = {"p_ir": None, "source": f"error:{type(exc).__name__}", "accepted": False}
        return cal

    def _holdout_check(self, samples):
        from vision.calibration_dlt import compute_reprojection_errors
        from vision.geometry import ensure_projection_matrix, triangulate_dlt

        distinct = {}
        for item in samples:
            distinct.setdefault(tuple(item["joint_deg"][joint] for joint in JOINTS), item)
        poses = list(distinct.values())
        joint_tags = any(
            name != "yellow_tip" for item in poses
            for side in ("markers_cam0", "markers_cam1") for name in item[side]
        )
        min_train = 4 if joint_tags else 6
        holdout_count = min(len(poses) // 2, len(poses) - min_train)
        min_held = 3 if joint_tags else 4
        self.holdout_report = {"valid": False}
        if holdout_count < min_held:
            self.holdout_report["reason"] = "insufficient independent holdout poses"
            return self.holdout_report
        holdout_indices = set(np.linspace(1, len(poses) - 1, holdout_count, dtype=int))
        if joint_tags:
            for cam in ("markers_cam0", "markers_cam1"):
                count = sum(name != "yellow_tip" and entry is not None
                            for item in poses for name, entry in item[cam].items())
                if count < 16:
                    self.holdout_report["reason"] = f"{cam}: insufficient training and holdout tags ({count})"
                    return self.holdout_report
        train = [pose for i, pose in enumerate(poses) if i not in holdout_indices]
        held = [pose for i, pose in enumerate(poses) if i in holdout_indices]
        try:
            fit = calibrate_dual_cameras_multijoint(
                train, reproj_outlier_thresh_px=max(4.0, self.max_reproj_px), robot_model=self.robot_model,
                camera_sizes=self.capture_shapes if self.mode == "real" else None,
            )
        except ValueError as exc:
            self.holdout_report = {"valid": False, "reason": f"holdout_fit_unavailable: {exc}"}
            return self.holdout_report
        model = kinematic_model_from_calibration(fit, base=self.robot_model)
        p0, p1 = (ensure_projection_matrix(p) for p in (fit.p_cam0, fit.p_cam1))
        reports = {}
        for cam, projection in (("cam0", p0), ("cam1", p1)):
            pts3, pts2 = [], []
            pose_count = 0
            without_observations = []
            for item in held:
                q = item["joint_deg"]
                fk = model.fk_markers(q) if fit.marker_offsets_m else item["markers_3d_m"]
                key = f"markers_{cam}"
                pairs = [(fk[name], marker["uv"]) for name, marker in item[key].items()
                         if name in fk and marker is not None and marker.get("uv") is not None]
                if pairs:
                    pose_count += 1
                    for xyz, uv in pairs:
                        pts3.append(xyz)
                        pts2.append(uv)
                else:
                    without_observations.append(item["pose_index"])
            if pose_count < 3 or len(pts3) < 4:
                self.holdout_report = {"valid": False, "reason": f"{cam}: insufficient independent holdout observations"}
                return self.holdout_report
            err = compute_reprojection_errors(projection, pts3, pts2)
            median = float(np.median(err))
            fraction = float(np.mean(err <= self.max_reproj_px))
            p90, maximum = float(np.percentile(err, 90)), float(np.max(err))
            valid = bool(np.all(np.isfinite(err)) and median <= self.max_reproj_px and fraction >= 0.8
                         and p90 <= 2.0 * self.max_reproj_px and maximum <= 3.0 * self.max_reproj_px)
            reports[cam] = {"valid": valid, "median_reprojection_error_px": median,
                            "p90_reprojection_error_px": p90, "max_reprojection_error_px": maximum,
                            "inlier_fraction": fraction, "holdout_poses": pose_count, "holdout_count": len(err),
                            "poses_without_observations": without_observations}
        triang_errors = []
        shared_poses = 0
        for item in held:
            fk = model.fk_markers(item["joint_deg"]) if fit.marker_offsets_m else item["markers_3d_m"]
            left, right = item["markers_cam0"], item["markers_cam1"]
            errors = []
            for name in fk.keys() & left.keys() & right.keys():
                u0, u1 = (left[name] or {}).get("uv"), (right[name] or {}).get("uv")
                if u0 is None or u1 is None:
                    continue
                xyz, _ = triangulate_dlt(p0, u0, p1, u1)
                errors.append(math.inf if xyz is None else float(np.linalg.norm(xyz - fk[name]) * 1000.0))
            shared_poses += bool(errors)
            triang_errors.extend(errors)
        stereo = {"valid": False, "poses": shared_poses, "points": len(triang_errors)}
        if shared_poses >= 3 and len(triang_errors) >= 4 and np.all(np.isfinite(triang_errors)):
            mean, p90, maximum = (float(np.mean(triang_errors)), float(np.percentile(triang_errors, 90)),
                                  float(np.max(triang_errors)))
            stereo.update(mean_mm=mean, p90_mm=p90, max_mm=maximum,
                          valid=mean <= self.max_triang_mm and p90 <= 2.0 * self.max_triang_mm
                          and maximum <= 3.0 * self.max_triang_mm)
        self.holdout_report = {"valid": stereo["valid"] and all(item["valid"] for item in reports.values()),
                               "cameras": reports, "stereo": stereo}
        self.logger("independent pose holdout: " + json.dumps(self.holdout_report))
        return self.holdout_report

    def _save_diagnostic_overlay(self, cal, report, name="so101_cal_diagnostic.png"):
        if self.last_frames is None:
            return None
        try:
            import tempfile

            f0, f1 = self.last_frames
            img = render_placement_diagnostic_overlay(f0, f1, diagnostics=report, cal=cal,
                                                      waypoint_samples=self.last_samples)
            path = Path(tempfile.gettempdir()) / name
            if not cv2.imwrite(str(path), img):
                raise RuntimeError(f"could not write calibration overlay: {path}")
            self.diagnostic_overlay_path = str(path)
            return str(path)
        except Exception:
            return None

    def _fail_with_placement(self, exc, samples, cal=None):
        report = placement_diagnostics(cal=cal, samples=samples, camera_sizes=self.capture_shapes)
        self.placement_report = report
        for line in report["guidance"]:
            self.logger("placement guidance: " + line)
        path = self._save_diagnostic_overlay(cal, report)
        if path:
            self.logger(f"diagnostic overlay saved: {path}")
        detail = " | ".join(report["guidance"])
        message = f"{exc} | placement guidance: {detail}" if detail else str(exc)
        if path:
            message += f" | diagnostic overlay: {path}"
        raise ValueError(message) from exc

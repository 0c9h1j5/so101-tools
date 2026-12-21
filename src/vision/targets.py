from __future__ import annotations

import math
import time

import cv2
import numpy as np

from domain.robot_model import DEFAULT_ROBOT_MODEL
from domain.types import TargetObservation, TargetSpec, finite_float, finite_vec3
from vision.geometry import project_point, triangulate_dlt
from vision.target_geometry import eraser_dimensions_match
from vision.tracking_parts import (
    _camera_elevation_score,
    _camera_px_per_m,
    _extract_pen_candidates,
    _scaled_cam_params,
    _workspace_mask_for_camera,
    build_arm_mask,
)

MAX_OBJECT_REPROJ_PX = 15.0
MIN_OBJECT_CONFIDENCE = 0.25
MAX_IR_FUSION_REPROJ_PX = 18.0
IR_CONSISTENCY_PX = 30.0


def object_target_from_detections(dets0, dets1, frame_size0, frame_size1, p0, p1, label,
                                   max_reproj_px=MAX_OBJECT_REPROJ_PX, min_confidence=MIN_OBJECT_CONFIDENCE,
                                   now=None, *, robot_model=None, floor_z_m=0.0):
    want = str(label or "").strip().casefold()
    w0, h0 = frame_size0
    w1, h1 = frame_size1
    c0 = [d for d in (dets0 or []) if str(d.cls_name).strip().casefold() == want and d.confidence >= min_confidence][:3]
    c1 = [d for d in (dets1 or []) if str(d.cls_name).strip().casefold() == want and d.confidence >= min_confidence][:3]
    best = None
    for d0 in c0:
        for d1 in c1:
            uv0 = (float(d0.center_norm[0]) * w0, float(d0.center_norm[1]) * h0)
            uv1 = (float(d1.center_norm[0]) * w1, float(d1.center_norm[1]) * h1)
            xyz, err = triangulate_dlt(p0, uv0, p1, uv1)
            if xyz is None or not math.isfinite(err) or err > max_reproj_px:
                continue
            if not (-0.05 <= xyz[0] <= 0.60 and -0.40 <= xyz[1] <= 0.40 and floor_z_m - 0.005 <= xyz[2] <= floor_z_m + 0.45):
                continue
            conf = min(float(d0.confidence), float(d1.confidence))
            score = err - 20.0 * conf
            if best is None or score < best[0]:
                best = (score, xyz, err, conf, d0, d1)
    if best is None:
        return None
    _, xyz, err, conf, d0, d1 = best
    widths = []
    for det, p_mat in sorted(((d0, p0), (d1, p1)),
                             key=lambda item: _camera_elevation_score(item[1], xyz), reverse=True):
        bw = float(det.bbox_xyxy[2] - det.bbox_xyxy[0]) if hasattr(det, "bbox_xyxy") else 0.0
        bh = float(det.bbox_xyxy[3] - det.bbox_xyxy[1]) if hasattr(det, "bbox_xyxy") else 0.0
        if min(bw, bh) > 0:
            widths.append(min(bw, bh) / max(1.0, _camera_px_per_m(p_mat, xyz)))
    radius = widths[0] / 2.0 if widths else None
    return TargetObservation(
        kind="object",
        label=str(label),
        xyz_m=(float(xyz[0]), float(xyz[1]), float(xyz[2])),
        yaw_deg=0.0,
        confidence=float(conf),
        reproj_err_px=float(err),
        source="yolo_2cam",
        visible_cams=("cam0", "cam1"),
        t_mono=time.monotonic() if now is None else float(now),
        radius_m=None if radius is None or radius <= 0 else float(radius),
    )


def detect_ir_pen_candidate(ir_gray, p_ir, q_deg=None, *, robot_model=None, floor_z_m=0.0):
    if ir_gray is None or p_ir is None:
        return None
    arr = np.asarray(ir_gray)
    if arr.ndim == 2:
        img = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    else:
        img = arr
    fk = None
    if q_deg is not None:
        try:
            fk = (robot_model or DEFAULT_ROBOT_MODEL).fk_markers(q_deg)
        except Exception:
            fk = None
    try:
        arm_mask, _, _ = build_arm_mask(img, mask_servos=False, fk_markers_3d=fk, proj_matrix=p_ir)
    except Exception:
        arm_mask = np.zeros(img.shape[:2], dtype=np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    near = cv2.dilate(arm_mask, np.ones((15, 15), np.uint8))
    servos = ((gray < 100) & (near > 0)).astype(np.uint8) * 255
    arm_mask = cv2.bitwise_or(arm_mask, servos)
    roi = _workspace_mask_for_camera(img.shape, p_ir, floor_z_m)
    prm = _scaled_cam_params(_camera_px_per_m(p_ir))
    cands = _extract_pen_candidates(
        img, arm_mask, roi,
        min_area=max(20, prm["min_area"]),
        max_area=prm["max_area"],
        min_aspect=1.4,
        max_short=prm["max_short"],
        scale=prm["scale"],
    )
    if not cands:
        return None
    c = cands[0]
    return {"uv": [float(c["uv"][0]), float(c["uv"][1])], "area": float(c["area"]), "aspect": float(c["aspect"])}


def _ir_fuse_pen(tracker_obs, ir_frame, p_ir, p_cam0, p_cam1, q_deg, captured_at, robot_model, floor_z_m):
    info = {"ir_pen": False}
    cand = detect_ir_pen_candidate(ir_frame, p_ir, q_deg, robot_model=robot_model, floor_z_m=floor_z_m)
    if cand is None:
        return None, info
    info["ir_pen"] = True
    info["ir_uv"] = cand["uv"]
    best = None
    for uv, p_mat, name in (
        (getattr(tracker_obs, "pen_uv_side", None), p_cam0, "cam0"),
        (getattr(tracker_obs, "pen_uv_top", None), p_cam1, "cam1"),
    ):
        if uv is None or len(uv) != 2:
            continue
        xyz, err = triangulate_dlt(p_mat, uv, p_ir, cand["uv"])
        if xyz is None or not math.isfinite(err) or err > MAX_IR_FUSION_REPROJ_PX:
            continue
        if not (-0.05 <= xyz[0] <= 0.60 and -0.40 <= xyz[1] <= 0.40 and floor_z_m - 0.005 <= xyz[2] <= floor_z_m + 0.45):
            continue
        if best is None or err < best[0]:
            best = (err, xyz, name)
    if best is None:
        return None, info
    err, xyz, name = best
    target = TargetObservation(
        kind="pen",
        label="pen",
        xyz_m=(float(xyz[0]), float(xyz[1]), float(xyz[2])),
        yaw_deg=float(getattr(tracker_obs, "pen_yaw_deg", 0.0) or 0.0),
        confidence=0.8,
        reproj_err_px=float(err),
        source=f"{name}+ir",
        visible_cams=(name, "ir"),
        t_mono=captured_at,
        radius_m=(float(getattr(tracker_obs, "pen_width_m", 0.0) or 0.0) / 2.0) or None,
    )
    return target, info


def resolve_target(spec: TargetSpec, tracker_obs, frames, p_cam0, p_cam1, detector=None, clock=time.monotonic,
                   ir_frame=None, p_ir=None, q_deg=None, *, ir_capture_t=None, robot_model=None, floor_z_m=0.0,
                   allow_approach_occlusion=False, captured_monotonic=None, frame_sequences=(), expect_lift=False):
    now = clock()
    target_t = finite_float(captured_monotonic)
    if target_t is None:
        target_t = float(now)
    if spec.kind == "xyz" and spec.xyz_m is not None:
        xyz = finite_vec3(spec.xyz_m)
        yaw = finite_float(spec.yaw_deg)
        if xyz is None or yaw is None:
            return None, {"source": "fixed_xyz", "reason": "invalid_target_geometry"}
        target = TargetObservation(
            kind="xyz",
            label="xyz",
            xyz_m=xyz,
            yaw_deg=yaw,
            confidence=1.0,
            reproj_err_px=0.0,
            source="fixed_xyz",
            visible_cams=(),
            t_mono=target_t,
        )
        return target, {"source": "fixed_xyz"}
    geometric_eraser = spec.kind == "object" and str(spec.label).casefold() == "eraser" and detector is None
    if spec.kind == "pen" or geometric_eraser:
        info = {"source": "shape_tracker" if geometric_eraser else "pen_tracker"}
        target = None
        raw_pen = None if tracker_obs is None else getattr(tracker_obs, "pen_3d_m", None)
        has_pen = (
            raw_pen is not None
            and (
                (hasattr(raw_pen, "ndim") and getattr(raw_pen, "ndim", None) == 1 and len(raw_pen) == 3)
                or (not hasattr(raw_pen, "ndim") and isinstance(raw_pen, (list, tuple)) and len(raw_pen) == 3)
            )
        )
        if (tracker_obs is not None and has_pen
                and tracker_obs.pen_lock_source != "last_locked_2cam"
                and (tracker_obs.pen_lock_source != "approach_self_occluded"
                     or geometric_eraser and allow_approach_occlusion and tracker_obs.self_occluded_cam is not None)):
            xyz = finite_vec3(raw_pen)
            yaw = finite_float(getattr(tracker_obs, "pen_yaw_deg", 0.0))
            raw_width = getattr(tracker_obs, "pen_width_m", 0.0)
            pen_width = 0.0 if raw_width is None else finite_float(raw_width)
            if xyz is None or yaw is None or pen_width is None or pen_width < 0.0:
                info["reason"] = "invalid_target_geometry"
            else:
                raw_reproj = getattr(tracker_obs, "reproj_err_px", None)
                reproj_val = finite_float(raw_reproj)
                confirmed_t = finite_float(getattr(tracker_obs, "object_confirmed_t_mono", None))
                lift_val = finite_float(getattr(tracker_obs, "pen_lift_visual_mm", 0.0) or 0.0)
                source = str(getattr(tracker_obs, "pen_lock_source", "") or "pen_tracker")
                height = finite_float(getattr(tracker_obs, "pen_height_m", None))
                length = finite_float(getattr(tracker_obs, "pen_length_m", None))
                if geometric_eraser and not expect_lift and source == "triangulated_2cam" and (
                    height is None or length is None
                    or not eraser_dimensions_match((pen_width, length, height))
                ):
                    return None, {"source": source, "reason": "eraser_shape_unverified"}
                stereo_at = finite_float(getattr(tracker_obs, "stereo_confirmed_t_mono", None))
                if source == "triangulated_2cam":
                    stereo_at = target_t
                target = TargetObservation(
                    kind=spec.kind,
                    label=spec.label if geometric_eraser else "pen",
                    xyz_m=xyz,
                    yaw_deg=yaw,
                    confidence=1.0 if getattr(tracker_obs, "pen_lock_source", "") == "triangulated_2cam" else 0.6,
                    reproj_err_px=reproj_val,
                    source=source,
                    visible_cams=tuple(getattr(tracker_obs, "pen_visible_cams", ()) or ()),
                    t_mono=target_t,
                    radius_m=(pen_width / 2.0) if pen_width > 0 else None,
                    height_m=height,
                    length_m=length,
                    object_confirmed_t_mono=confirmed_t,
                    confirmed_source=source,
                    confirmed_capture_t_mono=finite_float(captured_monotonic),
                    confirmed_reproj_err_px=reproj_val,
                    stereo_confirmed_t_mono=stereo_at,
                    mono_confirmed_t_mono=finite_float(getattr(tracker_obs, "mono_confirmed_t_mono", None)),
                    frame_sequences=frame_sequences,
                    self_occluded_cam=getattr(tracker_obs, "self_occluded_cam", None),
                )
                info["source"] = target.source
                if target.self_occluded_cam is not None:
                    info["self_occluded_cam"] = target.self_occluded_cam
                info["lift_visual_mm"] = 0.0 if lift_val is None else lift_val
        if (not geometric_eraser and p_ir is not None and ir_frame is not None
                and ir_capture_t is not None and tracker_obs is not None
                and 0 <= now - ir_capture_t <= 1.0):
            fused, ir_info = _ir_fuse_pen(tracker_obs, ir_frame, p_ir, p_cam0, p_cam1, q_deg, ir_capture_t,
                                         robot_model, floor_z_m)
            info.update(ir_info)
            if target is None and fused is not None:
                target = fused
                info["source"] = fused.source
            elif target is not None and fused is not None:
                proj = project_point(p_ir, target.xyz_m)
                if proj is not None and ir_info.get("ir_uv") is not None:
                    err = math.hypot(proj[0] - ir_info["ir_uv"][0], proj[1] - ir_info["ir_uv"][1])
                    info["ir_consistency_px"] = round(float(err), 1)
                    info["ir_consistent"] = bool(err <= IR_CONSISTENCY_PX)
        if target is None:
            return None, {"source": "pen_tracker", "reason": info.get("reason", "pen_not_detected"), **info}
        return target, info
    if spec.kind == "object":
        if detector is None:
            return None, {"source": "yolo_2cam", "reason": "detector_unavailable"}
        if frames is None or p_cam0 is None or p_cam1 is None:
            return None, {"source": "yolo_2cam", "reason": "no_calibration_or_frames"}
        frame0, frame1 = frames
        try:
            dets0 = detector.detect(frame0, target_classes=[spec.label])
            dets1 = detector.detect(frame1, target_classes=[spec.label])
        except Exception as exc:
            return None, {"source": "yolo_2cam", "reason": f"detect_error:{type(exc).__name__}"}
        h0, w0 = frame0.shape[:2]
        h1, w1 = frame1.shape[:2]
        target = object_target_from_detections(dets0, dets1, (w0, h0), (w1, h1), p_cam0, p_cam1, spec.label, now=target_t,
                                               robot_model=robot_model, floor_z_m=floor_z_m)
        if target is None:
            return None, {"source": "yolo_2cam", "reason": "no_triangulated_pair", "dets0": len(dets0), "dets1": len(dets1)}
        target.confirmed_source = target.source
        target.confirmed_capture_t_mono = finite_float(captured_monotonic)
        target.confirmed_reproj_err_px = target.reproj_err_px
        target.stereo_confirmed_t_mono = target.confirmed_capture_t_mono
        target.frame_sequences = frame_sequences
        return target, {"source": "yolo_2cam", "dets0": len(dets0), "dets1": len(dets1)}
    return None, {"source": spec.kind, "reason": "unknown_target_kind"}

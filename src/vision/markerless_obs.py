import json
import math
from pathlib import Path

import cv2
import numpy as np

from domain.types import JOINTS as JOINT_NAMES
from vision.calibration_types import DualCamCalibration, validate_calibration
from vision.geometry import ensure_projection_matrix, triangulate_dlt
from vision.kinematics_math import is_finite

FIXED_TIP_ID = "fixed_tip"
MOVING_TIP_ID = "moving_tip"
LANDMARK_IDS = tuple(JOINT_NAMES) + (FIXED_TIP_ID, MOVING_TIP_ID)
MAX_SYNC_NS = 50_000_000
MAX_REPROJECTION_PX = 8.0
MIN_CONFIDENCE = 0.5


def ensure_p(p):
    arr = np.asarray(p, dtype=float)
    if arr.shape == (3, 4):
        return arr
    raise ValueError("projection matrix must be 3x4")


def _fundamental_from_p(p0, p1):
    c0 = np.linalg.svd(p0)[2][-1]
    if abs(c0[3]) < 1e-12:
        c0 = np.array([0.0, 0.0, 0.0, 1.0])
    else:
        c0 = c0 / c0[3]
    e1 = p1 @ c0
    e1x = np.array([[0, -e1[2], e1[1]], [e1[2], 0, -e1[0]], [-e1[1], e1[0], 0]], dtype=float)
    f = e1x @ p1 @ np.linalg.pinv(p0)
    return f


def _draw_label(img, text, org, color, scale=0.45):
    cv2.putText(img, text, (int(org[0]) + 2, int(org[1]) - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (10, 10, 10), 3, cv2.LINE_AA)
    cv2.putText(img, text, (int(org[0]) + 2, int(org[1]) - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_markerless_overlay(bgr, view, show_rejected=False):
    img = np.asarray(bgr).copy()
    if view is None:
        return img
    if show_rejected:
        for c in view.rejected:
            u, v = int(round(c.uv[0])), int(round(c.uv[1]))
            cv2.drawMarker(img, (u, v), (0, 140, 255), cv2.MARKER_TILTED_CROSS, 9, 1)
    colors = {
        "confirmed": (60, 230, 90),
        "candidate": (0, 220, 255),
        "estimated": (255, 220, 60),
        "unconfirmed": (170, 170, 170),
    }
    for j in view.joints:
        u, v = int(round(j.uv[0])), int(round(j.uv[1]))
        color = colors.get(j.state, (200, 200, 200))
        if j.state == "confirmed":
            cv2.circle(img, (u, v), 11, color, 2, cv2.LINE_AA)
            cv2.circle(img, (u, v), 3, color, -1, cv2.LINE_AA)
            tag = f"{j.label} OK {j.score:.2f}" + (" 2V" if j.two_view_ok else "")
        elif j.state == "candidate":
            cv2.circle(img, (u, v), 10, color, 1, cv2.LINE_AA)
            cv2.line(img, (u - 7, v), (u + 7, v), color, 1, cv2.LINE_AA)
            tag = f"{j.label} cand {j.score:.2f}"
        elif j.state == "estimated":
            cv2.drawMarker(img, (u, v), color, cv2.MARKER_CROSS, 14, 2)
            tag = f"{j.label} est"
        else:
            cv2.circle(img, (u, v), 9, color, 1, cv2.LINE_AA)
            tag = f"{j.label} ?"
        _draw_label(img, tag, (u + 12, v - 8), color)
    tip_colors = {"observed": (80, 255, 120), "estimated": (255, 220, 60), "missing": (170, 170, 170)}
    for tip, label in ((view.fixed_tip, "F"), (view.moving_tip, "M")):
        if tip is None:
            continue
        color = tip_colors.get(tip.status, (200, 200, 200))
        if tip.status == "missing" or tip.uv is None or tip.uv[0] is None:
            cv2.putText(img, f"{label} missing", (10, img.shape[0] - 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
            continue
        u, v = int(round(tip.uv[0])), int(round(tip.uv[1]))
        if tip.status == "observed":
            cv2.circle(img, (u, v), 9, color, 2, cv2.LINE_AA)
            cv2.drawMarker(img, (u, v), color, cv2.MARKER_DIAMOND, 10, 1)
        else:
            cv2.drawMarker(img, (u, v), color, cv2.MARKER_CROSS, 12, 2)
        _draw_label(img, f"{label} {tip.status[:3]} {tip.confidence:.2f}", (u + 10, v + 14), color)
    if view.fixed_tip is not None and view.moving_tip is not None and view.tip_midpoint is not None:
        fu, fv = view.fixed_tip.uv
        mu, mv = view.moving_tip.uv
        cv2.line(img, (int(round(fu)), int(round(fv))), (int(round(mu)), int(round(mv))), (255, 255, 0), 1, cv2.LINE_AA)
        mid = (int(round(view.tip_midpoint[0])), int(round(view.tip_midpoint[1])))
        cv2.drawMarker(img, mid, (255, 255, 0), cv2.MARKER_CROSS, 10, 2)
        _draw_label(img, f"mid {view.tip_midpoint[0]:.0f},{view.tip_midpoint[1]:.0f} gap={view.tip_distance_px:.1f}px", (mid[0] + 8, mid[1] - 6), (255, 255, 0))
    f = view.fixed_tip
    m = view.moving_tip
    tip_txt = f"F={f.status if f else 'none'}({f.confidence if f else 0:.2f}) M={m.status if m else 'none'}({m.confidence if m else 0:.2f}) gap={view.tip_distance_px if view.tip_distance_px is not None else '-'}px"
    line1 = f"Markerless[{view.camera}] {view.status} conf={view.confirmed_count} cand={view.candidate_count} est={view.estimated_count} rej={len(view.rejected)} 2v={view.two_view}"
    line2 = "missing: " + (",".join(view.missing_labels) if view.missing_labels else "none") + f" | {view.reason}"
    line3 = tip_txt
    for idx, txt in enumerate((line1, line2, line3)):
        y = 22 + idx * 17
        cv2.putText(img, txt[:120], (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (10, 10, 10), 3, cv2.LINE_AA)
        cv2.putText(img, txt[:120], (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (235, 245, 255), 1, cv2.LINE_AA)
    return img


def markerless_summary(pair):
    if pair is None:
        return "Markerless: idle"
    parts = []
    for cam, view in pair.views.items():
        f = view.fixed_tip
        m = view.moving_tip
        gap = "-" if view.tip_distance_px is None else f"{view.tip_distance_px:.1f}px"
        parts.append(
            f"{cam}:{view.status} OK={view.confirmed_count} cand={view.candidate_count} "
            f"est={view.estimated_count} rej={len(view.rejected)} F={f.status if f else 'none'} M={m.status if m else 'none'} gap={gap} "
            f"miss={','.join(view.missing_labels) or 'none'}"
        )
    return " | ".join(parts)


def build_observation(views, calibration=None):
    reasons = []
    if not isinstance(views, list) or len(views) != 2:
        return {"valid": False, "reasons": ["expected_exactly_two_views"], "landmarks": {}, "pixel_metrics": {}, "triangulated": {}}
    normalized = []
    for view in views:
        if not isinstance(view, dict):
            reasons.append("invalid_view")
            continue
        normalized.append(view)
    if len(normalized) != 2:
        return {"valid": False, "reasons": reasons, "landmarks": {}, "pixel_metrics": {}, "triangulated": {}}
    ids = [v.get("camera_id") for v in normalized]
    if not all(isinstance(x, str) and x for x in ids) or len(set(ids)) != 2:
        reasons.append("invalid_or_duplicate_camera_id")
    stamps = [v.get("timestamp_ns") for v in normalized]
    sync_delta = None
    if all(isinstance(x, int) and x >= 0 for x in stamps):
        sync_delta = abs(stamps[0] - stamps[1])
        if sync_delta > MAX_SYNC_NS:
            reasons.append("unsynchronized_views")
    else:
        reasons.append("invalid_timestamp")
    points_out = {}
    valid_uv = [{}, {}]
    for vi, view in enumerate(normalized):
        w, h = view.get("width"), view.get("height")
        if not isinstance(w, int) or not isinstance(h, int) or w <= 0 or h <= 0:
            reasons.append("invalid_frame_size")
        points = view.get("points")
        if not isinstance(points, dict):
            reasons.append("invalid_points")
            points = {}
        for name, point in points.items():
            if name not in LANDMARK_IDS:
                reasons.append("unknown_landmark_id:" + str(name))
                continue
            entry = {"uv_px": None, "confidence": None, "status": "missing", "valid": False, "reason": "missing"}
            if isinstance(point, dict):
                status, conf, uv = point.get("status"), point.get("confidence"), point.get("uv")
                entry.update({"status": status, "confidence": conf})
                if status not in ("observed", "estimated", "missing"):
                    entry["reason"] = "invalid_status"
                elif not is_finite(conf) or conf < 0 or conf > 1:
                    entry["reason"] = "invalid_confidence"
                elif status == "missing" or uv is None:
                    entry["reason"] = "missing_or_occluded"
                elif not isinstance(uv, (list, tuple)) or len(uv) != 2 or not all(is_finite(x) for x in uv):
                    entry["reason"] = "invalid_uv"
                elif w and h and not (0 <= uv[0] < w and 0 <= uv[1] < h):
                    entry["reason"] = "out_of_frame"
                elif status != "observed" or conf < MIN_CONFIDENCE:
                    entry["reason"] = "estimated_or_low_confidence"
                else:
                    entry.update({"uv_px": [float(uv[0]), float(uv[1])], "valid": True, "reason": None})
                    valid_uv[vi][name] = uv
            points_out.setdefault(name, [None, None])[vi] = entry
    pixel = {}
    for tip in (FIXED_TIP_ID, MOVING_TIP_ID):
        a, b = valid_uv[0].get(tip), valid_uv[1].get(tip)
        if a is not None and b is not None:
            pixel[tip] = {"valid": True, "mean_uv_px": [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], "view_distance_px": math.hypot(a[0] - b[0], a[1] - b[1])}
        else:
            pixel[tip] = {"valid": False, "reason": "missing_or_invalid_endpoint"}
    tri = {}
    calibration_ok = False
    projections = None
    if calibration is not None:
        try:
            if isinstance(calibration, DualCamCalibration):
                validate_calibration(calibration)
                cams = {"cam0": calibration.p_cam0, "cam1": calibration.p_cam1}
            else:
                cams = calibration.get("cameras", calibration)
            projections = [ensure_projection_matrix(cams[cid]) for cid in ids]
            if not all(np.isfinite(p).all() for p in projections):
                raise ValueError("nonfinite_projection")
            calibration_ok = True
        except Exception:
            reasons.append("invalid_or_unmatched_calibration")
    if calibration_ok and sync_delta is not None and sync_delta <= MAX_SYNC_NS and not any("camera" in r for r in reasons):
        for name in LANDMARK_IDS:
            uv0, uv1 = valid_uv[0].get(name), valid_uv[1].get(name)
            item = {"valid": False, "reason": "missing_or_invalid_correspondence", "xyz": None, "unit": "m"}
            if uv0 is not None and uv1 is not None:
                try:
                    xyz, err = triangulate_dlt(projections[0], uv0, projections[1], uv1)
                    depths = [float((p @ np.r_[xyz, 1.0])[2]) for p in projections] if xyz is not None else []
                    if xyz is None or not np.isfinite(xyz).all():
                        item["reason"] = "degenerate_or_parallel_rays"
                    elif any(d <= 0 for d in depths):
                        item["reason"] = "negative_depth"
                    elif err > MAX_REPROJECTION_PX:
                        item["reason"] = "reprojection_error"
                    else:
                        item.update({"valid": True, "reason": None, "xyz": [float(x) for x in xyz], "reprojection_error_px": float(err)})
                except Exception:
                    item["reason"] = "triangulation_error"
            tri[name] = item
    else:
        tri = {name: {"valid": False, "reason": "calibration_or_sync_unavailable", "xyz": None, "unit": "m"} for name in LANDMARK_IDS}
    pair = {"valid": False, "reason": "invalid_3d_endpoints", "distance_m": None, "midpoint_m": None, "unit": "m"}
    f, m = tri.get(FIXED_TIP_ID, {}), tri.get(MOVING_TIP_ID, {})
    if f.get("valid") and m.get("valid"):
        a, b = np.asarray(f["xyz"]), np.asarray(m["xyz"])
        pair = {"valid": True, "reason": None, "distance_m": float(np.linalg.norm(a - b)), "midpoint_m": ((a + b) / 2).tolist(), "unit": "m"}
    return {"valid": not reasons, "reasons": reasons, "camera_ids": ids, "timestamp_delta_ns": sync_delta, "landmarks": points_out, "pixel_metrics": pixel, "triangulated": tri, "endpoints_3d": pair}


def append_jsonl(path, observation):
    record = dict(observation)
    record.pop("images", None)
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

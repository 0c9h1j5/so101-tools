import math
from pathlib import Path

import cv2
import numpy as np

from vision.geometry import ensure_projection_matrix, project_point
from vision.kinematics_math import ray_angle_between_centers_deg, resolve_roi_mask as _resolve_roi_mask

JOINT_MARKER_ORDER = (
    "marker_shoulder",
    "marker_elbow",
    "marker_wrist",
    "marker_roll",
    "marker_fixed_jaw",
    "marker_moving_jaw",
)

MARKER_SHORT_LABELS = {
    "marker_shoulder": "S",
    "marker_elbow": "E",
    "marker_wrist": "W",
    "marker_roll": "R",
    "marker_fixed_jaw": "F",
    "marker_moving_jaw": "M",
}

MARKER_ARUCO_IDS = {
    "marker_shoulder": 1,
    "marker_elbow": 2,
    "marker_wrist": 3,
    "marker_roll": 4,
    "marker_fixed_jaw": 5,
    "marker_moving_jaw": 6,
}

ARUCO_ID_TO_MARKER = {v: k for k, v in MARKER_ARUCO_IDS.items()}

MARKER_SKELETON_EDGES = (
    ("marker_shoulder", "marker_elbow"),
    ("marker_elbow", "marker_wrist"),
    ("marker_wrist", "marker_roll"),
    ("marker_roll", "marker_fixed_jaw"),
    ("marker_roll", "marker_moving_jaw"),
)

MARKER_COLOR_SPECS = {
    "marker_shoulder": ((48, 150, 90), (78, 255, 255), (20, 242, 36)),
    "marker_elbow": ((82, 150, 90), (105, 255, 255), (245, 230, 10)),
    "marker_wrist": ((145, 140, 80), (166, 255, 255), (220, 20, 245)),
    "marker_roll": ((5, 175, 110), (20, 255, 255), (10, 115, 250)),
    "marker_fixed_jaw": ((128, 140, 80), (143, 255, 255), (245, 26, 143)),
    "marker_moving_jaw": ((23, 205, 110), (39, 255, 255), (15, 235, 250)),
}


def build_joint_marker_color_mask(bgr):
    hsv = cv2.cvtColor(np.asarray(bgr), cv2.COLOR_BGR2HSV)
    combined = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi, _ in MARKER_COLOR_SPECS.values():
        combined = cv2.bitwise_or(combined, cv2.inRange(hsv, lo, hi))
    return combined


def detect_color_joint_markers(bgr, roi=None, min_area=10, max_area=1200):
    img = np.asarray(bgr)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    roi_mask = _resolve_roi_mask(img.shape, roi)
    detected = {}
    for name in JOINT_MARKER_ORDER:
        lo, hi, _ = MARKER_COLOR_SPECS[name]
        mask = cv2.inRange(hsv, lo, hi)
        if roi_mask is not None:
            mask = cv2.bitwise_and(mask, roi_mask)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        best = None
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < int(min_area) or area > int(max_area):
                continue
            comp = (labels == i).astype(np.uint8)
            contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            perim = float(cv2.arcLength(contours[0], True))
            circ = min(1.0, (4.0 * math.pi * area) / max(perim * perim, 1e-6))
            if circ < 0.30:
                continue
            sat_vals = hsv[:, :, 1][labels == i]
            mean_sat = float(np.mean(sat_vals)) / 255.0
            area_score = min(1.0, area / 45.0)
            score = circ * 0.45 + mean_sat * 0.40 + area_score * 0.15
            if area > 450:
                score *= 0.5
            if best is None or score > best[0]:
                ys, xs = np.where(labels == i)
                weights = sat_vals.astype(float) + 1.0
                cx = float(np.sum(xs * weights) / np.sum(weights))
                cy = float(np.sum(ys * weights) / np.sum(weights))
                best = (
                    score,
                    {
                        "uv": [cx, cy],
                        "confidence": round(float(min(1.0, score)), 3),
                        "area_px": area,
                        "circularity": round(float(circ), 3),
                        "source": "color",
                    },
                )
        if best is not None:
            detected[name] = best[1]
    return detected


def detect_aruco_candidates(bgr):
    if not hasattr(cv2, "aruco"):
        return []
    aruco = cv2.aruco
    if not hasattr(aruco, "DICT_4X4_50"):
        return []
    img = np.asarray(bgr)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    if hasattr(aruco, "ArucoDetector"):
        params = aruco.DetectorParameters()
        params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
        detector = aruco.ArucoDetector(dictionary, params)
        corners, ids, _ = detector.detectMarkers(gray)
    else:
        params = aruco.DetectorParameters_create()
        params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
        corners, ids, _ = aruco.detectMarkers(gray, dictionary, parameters=params)
    if ids is None or len(ids) == 0:
        return []
    out = []
    for c, mid_val in zip(corners, np.asarray(ids).reshape(-1)):
        mid = int(mid_val)
        name = ARUCO_ID_TO_MARKER.get(mid)
        if name is None:
            continue
        pts = np.asarray(c, dtype=float).reshape(-1, 2)
        cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
        area = float(cv2.contourArea(pts.astype(np.float32)))
        side = float(np.mean([np.linalg.norm(pts[k] - pts[(k + 1) % 4]) for k in range(4)]))
        out.append({
            "name": name,
            "uv": [cx, cy],
            "corners": pts.round(2).tolist(),
            "id": mid,
            "confidence": 1.0,
            "area_px": int(round(area)),
            "side_px": round(side, 2),
            "source": "aruco",
        })
    return out


def detect_aruco_joint_markers(bgr):
    by_name = {}
    for cand in detect_aruco_candidates(bgr):
        by_name.setdefault(cand["name"], []).append(cand)
    return {name: hits[0] for name, hits in by_name.items() if len(hits) == 1}


def detect_joint_markers(bgr, mode="auto", roi=None):
    m = str(mode or "auto").strip().lower()
    if m == "markerless":
        return {}
    if m == "aruco":
        return detect_aruco_joint_markers(bgr)
    if m == "color":
        return detect_color_joint_markers(bgr, roi=roi)
    if m == "auto":
        aruco_hits = detect_aruco_joint_markers(bgr)
        if len(aruco_hits) == len(JOINT_MARKER_ORDER):
            return aruco_hits
        color_hits = detect_color_joint_markers(bgr, roi=roi)
        merged = dict(color_hits)
        merged.update(aruco_hits)
        return merged
    raise ValueError(f"unsupported marker detection mode: {mode!r}")


def generate_joint_marker_sheet(out_path, marker_size_px=180, compact=False):
    if not hasattr(cv2, "aruco") or not hasattr(cv2.aruco, "DICT_4X4_50"):
        raise RuntimeError("cv2.aruco with DICT_4X4_50 is required to generate marker sheet")
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)

    cols, rows = 3, 2
    if compact:
        cell_w, cell_h = 170, 190
        pad_x, pad_top, pad_bot = 16, 46, 30
    else:
        cell_w, cell_h = 440, 360
        pad_x, pad_top, pad_bot = 40, 90, 90
    w = pad_x * 2 + cols * cell_w
    h = pad_top + rows * cell_h + pad_bot
    sheet = np.full((h, w, 3), 255, dtype=np.uint8)

    if compact:
        cv2.putText(sheet, "SO-101 joint ArUco markers (IDs 1..6) - print at 100%", (pad_x, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.putText(sheet, "cut each tag, stick on the matching joint hub / jaw", (pad_x, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (80, 80, 80), 1, cv2.LINE_AA)
    else:
        cv2.putText(
            sheet,
            "SO-101 6-Joint Markers (ArUco DICT_4X4_50 ID 1..6 + 6-Color Stickers)",
            (pad_x, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            sheet,
            "Print at 100% scale, cut along dashed borders, attach to matching joint hub / jaw",
            (pad_x, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (80, 80, 80),
            1,
            cv2.LINE_AA,
        )

    ms = int(marker_size_px)
    for idx, name in enumerate(JOINT_MARKER_ORDER):
        r = idx // cols
        c = idx % cols
        x0 = pad_x + c * cell_w
        y0 = pad_top + r * cell_h
        cv2.rectangle(sheet, (x0 + 8, y0 + 8), (x0 + cell_w - 8, y0 + cell_h - 8), (190, 190, 190), 1)

        mid = MARKER_ARUCO_IDS[name]
        short = MARKER_SHORT_LABELS[name]
        _, _, bgr_color = MARKER_COLOR_SPECS[name]

        if hasattr(aruco, "generateImageMarker"):
            tag = aruco.generateImageMarker(dictionary, mid, ms)
        else:
            tag = aruco.drawMarker(dictionary, mid, ms)
        tag_bgr = cv2.cvtColor(tag, cv2.COLOR_GRAY2BGR)

        if compact:
            tx = x0 + 40
            ty = y0 + 16
            sheet[ty : ty + ms, tx : tx + ms] = tag_bgr
            cv2.rectangle(sheet, (tx - 6, ty - 6), (tx + ms + 6, ty + ms + 6), (190, 190, 190), 1)
            cv2.putText(sheet, f"[{short}] ID{mid}", (x0 + 40, y0 + cell_h - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 1, cv2.LINE_AA)
        else:
            tx = x0 + 36
            ty = y0 + 52
            sheet[ty : ty + ms, tx : tx + ms] = tag_bgr
            cv2.rectangle(sheet, (tx - 10, ty - 10), (tx + ms + 10, ty + ms + 10), (225, 225, 225), 1)

            cx = x0 + 300
            cy = y0 + 140
            cv2.circle(sheet, (cx, cy), 42, bgr_color, -1)
            cv2.circle(sheet, (cx, cy), 42, (40, 40, 40), 2)
            cv2.putText(sheet, "Color", (cx - 24, cy + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (60, 60, 60), 1, cv2.LINE_AA)

            cv2.putText(
                sheet,
                f"[{short}] {name} (ID={mid})",
                (x0 + 24, y0 + cell_h - 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (20, 20, 20),
                2,
                cv2.LINE_AA,
            )

    ry = h - 42
    rx0 = pad_x + 20
    rx1 = rx0 + ms
    cv2.line(sheet, (rx0, ry), (rx1, ry), (20, 20, 20), 3)
    cv2.line(sheet, (rx0, ry - 8), (rx0, ry + 8), (20, 20, 20), 2)
    cv2.line(sheet, (rx1, ry - 8), (rx1, ry + 8), (20, 20, 20), 2)
    cv2.putText(
        sheet,
        f"20 mm reference ({ms} px tag)",
        (rx1 + 16, ry + 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (30, 30, 30),
        1,
        cv2.LINE_AA,
    )

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(target), sheet):
        raise RuntimeError(f"could not write marker sheet: {target}")
    return target


MAX_JOINT_DRIFT_PX = 50.0


def validate_joint_drift_px(value):
    drift = float(value)
    if not math.isfinite(drift) or not 0.0 < drift <= MAX_JOINT_DRIFT_PX:
        raise ValueError(f"max joint drift must be in (0, {MAX_JOINT_DRIFT_PX:g}] px")
    return drift


def evaluate_joint_reprojection(
    detected_markers,
    fk_markers_3d,
    proj_matrix,
    drift_thresh_px=15.0,
    min_matched=3,
):
    drift_thresh_px = validate_joint_drift_px(drift_thresh_px)
    p_mat = ensure_projection_matrix(proj_matrix)
    per_joint_err = {}
    projected_uv = {}
    errs = []
    for name, xyz in (fk_markers_3d or {}).items():
        uv_proj = project_point(p_mat, xyz)
        if uv_proj is not None:
            projected_uv[name] = [float(uv_proj[0]), float(uv_proj[1])]
        det = (detected_markers or {}).get(name)
        if det is not None and det.get("uv") is not None and uv_proj is not None:
            uv = det["uv"]
            if isinstance(uv, (list, tuple)) and len(uv) == 2:
                try:
                    du, dv = float(uv[0]), float(uv[1])
                except (TypeError, ValueError):
                    du = dv = math.nan
                err = float(math.hypot(du - uv_proj[0], dv - uv_proj[1]))
                if math.isfinite(err) and err >= 0.0:
                    per_joint_err[name] = round(err, 2)
                    errs.append(err)

    rigid_errs = [err for name, err in per_joint_err.items() if name != "marker_moving_jaw"]
    use_errs = rigid_errs if len(rigid_errs) >= int(min_matched) else errs
    matched = len(use_errs)
    verified = matched >= int(min_matched)
    mean_err = float(np.mean(use_errs)) if verified else None
    max_err = float(np.max(use_errs)) if verified else None
    if mean_err is not None and (not math.isfinite(mean_err) or mean_err < 0.0):
        verified = False
        mean_err = None
        max_err = None
    drift = verified and mean_err > float(drift_thresh_px)
    return {
        "matched_count": matched,
        "status": "insufficient_reference_points" if not verified else ("drift" if drift else "match"),
        "mean_err_px": None if mean_err is None else round(mean_err, 2),
        "max_err_px": None if max_err is None else round(max_err, 2),
        "per_joint_err_px": per_joint_err,
        "projected_uv": projected_uv,
        "drift_detected": bool(drift),
    }


def evaluate_markerless_reprojection(view, q_deg, proj_matrix, robot_model, drift_thresh_px):
    observed = {} if view is None else {
        joint: point for joint, point in view.joint_points.items() if point["status"] == "observed"
    }
    frames = robot_model.link_frames(q_deg)
    reference = {j: frames[f][0] for j, f in (
        ("shoulder_lift", "ua"), ("elbow_flex", "fa"), ("wrist_flex", "wr"), ("wrist_roll", "roll")
    )}
    result = _verify_reference_geometry(
        evaluate_joint_reprojection(observed, reference, proj_matrix, drift_thresh_px),
    )
    result["source"] = "servo_housings"
    return result


def _verify_reference_geometry(result):
    names = list(result["per_joint_err_px"])
    if len(names) >= 3:
        projected = np.asarray([result["projected_uv"][j] for j in names])
        span = np.linalg.svd(projected - projected.mean(axis=0), compute_uv=False)[0]
        if span < 20.0:
            result.update(status="insufficient_reference_points", mean_err_px=None,
                          max_err_px=None, drift_detected=False)
    return result


def evaluate_camera_reference(bgr, view, q_deg, proj_matrix, robot_model, drift_thresh_px):
    tags = detect_aruco_joint_markers(bgr)
    aruco = _verify_reference_geometry(
        evaluate_joint_reprojection(tags, robot_model.fk_markers(q_deg), proj_matrix, drift_thresh_px),
    )
    aruco["source"] = "aruco"
    if aruco["status"] != "insufficient_reference_points":
        return aruco
    fallback = evaluate_markerless_reprojection(view, q_deg, proj_matrix, robot_model, drift_thresh_px)
    return fallback if fallback["status"] != "insufficient_reference_points" else max(
        (aruco, fallback), key=lambda verdict: verdict["matched_count"]
    )


def draw_joint_skeleton_overlay(bgr, detected_markers, projected_markers=None):
    img = np.asarray(bgr).copy()
    det = detected_markers or {}
    for a, b in MARKER_SKELETON_EDGES:
        if a in det and b in det:
            pa = (int(round(det[a]["uv"][0])), int(round(det[a]["uv"][1])))
            pb = (int(round(det[b]["uv"][0])), int(round(det[b]["uv"][1])))
            cv2.line(img, pa, pb, (255, 220, 80), 2, cv2.LINE_AA)

    for name in JOINT_MARKER_ORDER:
        info = det.get(name)
        if info is not None:
            u, v = int(round(info["uv"][0])), int(round(info["uv"][1]))
            cv2.circle(img, (u, v), 5, (0, 220, 0), 2)
            label = MARKER_SHORT_LABELS.get(name, "?")
            cv2.putText(img, label, (u + 6, v - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 255, 160), 1, cv2.LINE_AA)

        if projected_markers and name in projected_markers:
            pu, pv = int(round(projected_markers[name][0])), int(round(projected_markers[name][1]))
            cv2.drawMarker(img, (pu, pv), (0, 0, 255), cv2.MARKER_CROSS, 10, 1)
            if info is not None:
                u, v = int(round(info["uv"][0])), int(round(info["uv"][1]))
                cv2.line(img, (u, v), (pu, pv), (0, 190, 255), 1, cv2.LINE_AA)

    return img


def _decompose_k_and_center(projection):
    p_mat = ensure_projection_matrix(projection)
    k_raw, r_raw, t_hom, _, _, _, _ = cv2.decomposeProjectionMatrix(p_mat)
    if abs(float(k_raw[2, 2])) < 1e-12 or abs(float(t_hom[3, 0])) < 1e-12:
        return None, None, None
    k = np.asarray(k_raw, dtype=float) / float(k_raw[2, 2])
    r = np.asarray(r_raw, dtype=float)
    signs = np.array([1.0 if k[0, 0] >= 0.0 else -1.0, 1.0 if k[1, 1] >= 0.0 else -1.0, 1.0], dtype=float)
    k = k @ np.diag(signs)
    r = np.diag(signs) @ r
    if np.linalg.det(r) < 0.0:
        r = -r
    center = (t_hom[:3, 0] / t_hom[3, 0]).astype(float)
    if not (np.all(np.isfinite(k)) and np.all(np.isfinite(center)) and k[0, 0] > 50.0 and k[1, 1] > 50.0):
        return None, None, None
    return k, r, center


def _camera_ray_angle_deg(c0, c1, target_xyz=(0.20, 0.0, 0.02)):
    return ray_angle_between_centers_deg(c0, c1, target_xyz=target_xyz)


class OnlineExtrinsicRefiner:
    def __init__(self, p_cam0=None, p_cam1=None, max_poses=8, min_pose_sep_deg=4.0,
                 max_mean_err_px=9.0, max_single_err_px=18.0):
        self._intrinsics = {}
        self._samples = {"cam0": [], "cam1": []}
        self.max_poses = int(max_poses)
        self.min_pose_sep_deg = float(min_pose_sep_deg)
        self.max_mean_err_px = float(max_mean_err_px)
        self.max_single_err_px = float(max_single_err_px)
        for cid, proj in (("cam0", p_cam0), ("cam1", p_cam1)):
            if proj is not None:
                k, _, _ = _decompose_k_and_center(proj)
                if k is not None:
                    self._intrinsics[cid] = k

    def _pose_vector(self, q_deg):
        return np.array([float(q_deg.get(j, 0.0)) for j in (
            "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"
        )], dtype=float)

    def _record_sample(self, cid, q_vec, pts3, pts2):
        buf = self._samples.setdefault(cid, [])
        for idx, (old_q, _, _) in enumerate(buf):
            if float(np.max(np.abs(q_vec - old_q))) < self.min_pose_sep_deg:
                buf[idx] = (q_vec, pts3, pts2)
                return
        buf.append((q_vec, pts3, pts2))
        if len(buf) > self.max_poses:
            del buf[:-self.max_poses]

    def update(self, cid, bgr, q_deg, robot_model, current_proj, other_proj=None, drift_thresh_px=18.0):
        if bgr is None or current_proj is None or robot_model is None:
            return None
        k = self._intrinsics.get(cid)
        if k is None:
            k, _, _ = _decompose_k_and_center(current_proj)
            if k is None:
                return None
            self._intrinsics[cid] = k
        tags = detect_aruco_joint_markers(bgr)
        rigid_tags = {n: info for n, info in tags.items() if n != "marker_moving_jaw"}
        if len(rigid_tags) >= 4:
            tags = rigid_tags
        if len(tags) < 4:
            return None
        fk = robot_model.fk_markers(q_deg)
        pts3_list = []
        pts2_list = []
        for name, info in tags.items():
            if name in fk and isinstance(info, dict) and info.get("uv") is not None:
                pts3_list.append(fk[name])
                pts2_list.append(info["uv"])
        if len(pts3_list) < 4:
            return None
        cur3 = np.asarray(pts3_list, dtype=float)
        cur2 = np.asarray(pts2_list, dtype=float)
        p_cur = ensure_projection_matrix(current_proj)
        cur_errs = []
        for p3, p2 in zip(cur3, cur2):
            uv = project_point(p_cur, p3)
            if uv is not None:
                cur_errs.append(float(math.hypot(uv[0] - p2[0], uv[1] - p2[1])))
        cur_mean = float(np.mean(cur_errs)) if len(cur_errs) == len(cur3) else None
        q_vec = self._pose_vector(q_deg)
        self._record_sample(cid, q_vec, cur3, cur2)
        buf = self._samples[cid]
        training = [item for item in buf if float(np.max(np.abs(q_vec - item[0]))) >= self.min_pose_sep_deg]
        non_coplanar = False
        if len(training) >= 2:
            all3 = np.vstack([item[1] for item in training])
            all2 = np.vstack([item[2] for item in training])
            sv = np.linalg.svd(all3 - all3.mean(axis=0), compute_uv=False)
            non_coplanar = len(all3) >= 8 and len(sv) >= 3 and float(sv[2]) >= 0.012
        severe_drift = cur_mean is None or cur_mean > float(drift_thresh_px)
        if not non_coplanar and not severe_drift:
            return None
        fit3 = all3 if non_coplanar else cur3
        fit2 = all2 if non_coplanar else cur2
        eval3, eval2, eval_old_mean = cur3, cur2, cur_mean
        candidates = []
        for flag in (cv2.SOLVEPNP_EPNP, cv2.SOLVEPNP_ITERATIVE):
            try:
                ok, rvec, tvec = cv2.solvePnP(fit3, fit2, k, None, flags=flag)
                if ok:
                    ok2, rvec2, tvec2 = cv2.solvePnP(
                        fit3, fit2, k, None, rvec=rvec, tvec=tvec,
                        useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
                    )
                    if ok2:
                        rvec, tvec = rvec2, tvec2
                    candidates.append((rvec, tvec))
            except cv2.error:
                continue
        _, r_cur, c_cur = _decompose_k_and_center(p_cur)
        if r_cur is not None and c_cur is not None:
            try:
                rvec_init, _ = cv2.Rodrigues(r_cur)
                tvec_init = (-r_cur @ c_cur).reshape(3, 1)
                ok3, rvec3, tvec3 = cv2.solvePnP(
                    fit3, fit2, k, None, rvec=rvec_init, tvec=tvec_init,
                    useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
                )
                if ok3:
                    candidates.append((rvec3, tvec3))
            except cv2.error:
                pass
        best = None
        other_center = _decompose_k_and_center(other_proj)[2] if other_proj is not None else None
        for rvec, tvec in candidates:
            r_mat, _ = cv2.Rodrigues(rvec)
            t_col = np.asarray(tvec, dtype=float).reshape(3, 1)
            if not (np.all(np.isfinite(r_mat)) and np.all(np.isfinite(t_col))):
                continue
            z_cam = (r_mat @ cur3.T + t_col)[2]
            if not np.all(z_cam > 0.05):
                continue
            c_new = (-r_mat.T @ t_col).ravel()
            dist = float(np.linalg.norm(c_new))
            if not 0.15 <= dist <= 2.5:
                continue
            if other_center is not None:
                if float(np.linalg.norm(c_new - other_center)) < 0.15:
                    continue
                angle = _camera_ray_angle_deg(c_new, other_center)
                if not 20.0 <= angle <= 160.0:
                    continue
            p_new = k @ np.hstack([r_mat, t_col])
            errs_cur = []
            for p3, p2 in zip(eval3, eval2):
                uv = project_point(p_new, p3)
                if uv is None:
                    errs_cur = []
                    break
                errs_cur.append(float(math.hypot(uv[0] - p2[0], uv[1] - p2[1])))
            if len(errs_cur) != len(eval3):
                continue
            mean_cur = float(np.mean(errs_cur))
            max_cur = float(np.max(errs_cur))
            if mean_cur > self.max_mean_err_px or max_cur > self.max_single_err_px:
                continue
            if best is None or mean_cur < best["mean_err_px"]:
                best = {
                    "projection": p_new,
                    "mean_err_px": round(mean_cur, 2),
                    "max_err_px": round(max_cur, 2),
                    "poses": len(buf),
                    "points": int(len(fit3)),
                    "mode": "multi_pose" if non_coplanar else "single_frame_recovery",
                }
        if best is None:
            return None
        if eval_old_mean is not None and not severe_drift and best["mean_err_px"] >= eval_old_mean - 0.25:
            return None
        return best

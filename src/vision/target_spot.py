from __future__ import annotations

import math
import time

import cv2
import numpy as np

from domain.types import finite_float
from vision.target_geometry import (
    _is_solid_dark_contour,
    _long_image_axis,
    _valid_box,
    dark_box_silhouette,
    triangulate_drag_boxes,
)

_ARUCO_DETECTOR = None


def _get_aruco_detector():
    global _ARUCO_DETECTOR
    if _ARUCO_DETECTOR is not None:
        return _ARUCO_DETECTOR
    if not hasattr(cv2, "aruco") or not hasattr(cv2.aruco, "DICT_4X4_50"):
        return None
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    if hasattr(aruco, "ArucoDetector"):
        _ARUCO_DETECTOR = ("new", aruco.ArucoDetector(dictionary, aruco.DetectorParameters()))
    else:
        _ARUCO_DETECTOR = ("old", (dictionary, aruco.DetectorParameters_create()))
    return _ARUCO_DETECTOR


def _mask_out_aruco(roi_gray, mask):
    det = _get_aruco_detector()
    if det is None or roi_gray.shape[0] < 16 or roi_gray.shape[1] < 16:
        return mask
    try:
        kind, obj = det
        if kind == "new":
            corners, ids, _ = obj.detectMarkers(roi_gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(roi_gray, obj[0], parameters=obj[1])
    except Exception:
        return mask
    if ids is None or not corners:
        return mask
    out = mask.copy()
    for corner in corners:
        pts = np.asarray(corner, dtype=np.float32).reshape(-1, 2)
        if pts.shape[0] < 4:
            continue
        center = pts.mean(axis=0, keepdims=True)
        expanded = np.rint(center + (pts - center) * 1.45).astype(np.int32)
        cv2.fillConvexPoly(out, expanded, 0)
    return out


_TEMPLATE_SIZE = 16


def _interior_shading_stats(gray, mask):
    eroded = cv2.erode(mask, np.ones((3, 3), np.uint8))
    pts = gray[eroded > 0].astype(np.float32)
    if pts.size < 16:
        return None
    mean = max(1.0, float(pts.mean()))
    rel_std = float(pts.std()) / mean
    rel_spread = float(np.percentile(pts, 95) - np.percentile(pts, 5)) / mean
    return {"rel_std": rel_std, "rel_spread": rel_spread}


def _extract_interior_template(gray, mask, size=_TEMPLATE_SIZE):
    eroded = cv2.erode(mask, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(eroded > 0)
    if ys.size < 16:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    patch = gray[y0:y1, x0:x1].astype(np.float32)
    mp = eroded[y0:y1, x0:x1] > 0
    vals = patch[mp]
    if vals.size < 16:
        return None
    filled = np.where(mp, patch, float(vals.mean()))
    p_grid = cv2.resize(filled, (size, size), interpolation=cv2.INTER_AREA)
    m_grid = cv2.resize(mp.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA) >= 0.5
    if int(np.count_nonzero(m_grid)) < 16:
        return None
    v = p_grid[m_grid]
    std = float(v.std())
    if std < 1e-3:
        return None
    norm = np.zeros((size, size), dtype=np.float32)
    norm[m_grid] = (v - float(v.mean())) / std
    return tuple(round(float(x), 4) for x in norm.ravel()), tuple(int(b) for b in m_grid.ravel())


def _match_interior_template(ref_tpl, ref_mask, cand_tpl, cand_mask, size=_TEMPLATE_SIZE):
    r_arr = np.asarray(ref_tpl, dtype=np.float32).reshape(size, size)
    r_msk = np.asarray(ref_mask, dtype=bool).reshape(size, size)
    c_arr = np.asarray(cand_tpl, dtype=np.float32).reshape(size, size)
    c_msk = np.asarray(cand_mask, dtype=bool).reshape(size, size)
    ov = r_msk & c_msk
    ov_count = int(np.count_nonzero(ov))
    if ov_count < max(12, int(0.5 * int(np.count_nonzero(r_msk)))):
        return 0.0, 0.0
    r = r_arr[ov] - float(r_arr[ov].mean())
    c = c_arr[ov] - float(c_arr[ov].mean())
    nr = float(np.linalg.norm(r))
    nc = float(np.linalg.norm(c))
    if nr < 1e-6 or nc < 1e-6:
        return 0.0, 0.0
    ncc = float(np.dot(r, c) / (nr * nc))
    yy, xx = np.nonzero(ov)
    design = np.column_stack((xx.astype(np.float32), yy.astype(np.float32), np.ones(ov_count, dtype=np.float32)))
    r_res = r - design @ np.linalg.lstsq(design, r, rcond=None)[0]
    c_res = c - design @ np.linalg.lstsq(design, c, rcond=None)[0]
    nrr = float(np.linalg.norm(r_res))
    ncc_res = float(np.linalg.norm(c_res))
    if nrr < 1e-6 or ncc_res < 1e-6:
        return ncc, 0.0
    detrended_ncc = float(np.dot(r_res, c_res) / (nrr * ncc_res))
    return ncc, detrended_ncc


def sample_dark_box_appearance(frame, box):
    if frame is None:
        return None
    arr = np.asarray(frame)
    if arr.ndim < 2 or arr.shape[0] < 8 or arr.shape[1] < 8:
        return None
    h, w = int(arr.shape[0]), int(arr.shape[1])
    valid = _valid_box(box, (w, h))
    if valid is None:
        return None
    ix0 = max(0, min(w - 1, int(math.floor(valid[0]))))
    iy0 = max(0, min(h - 1, int(math.floor(valid[1]))))
    ix1 = max(ix0 + 1, min(w, int(math.ceil(valid[2]))))
    iy1 = max(iy0 + 1, min(h, int(math.ceil(valid[3]))))
    roi = arr[iy0:iy1, ix0:ix1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    bw = float(valid[2] - valid[0])
    bh = float(valid[3] - valid[1])
    pad = max(5, round(0.25 * max(bw, bh)))
    context = arr[max(0, iy0 - pad):iy1 + pad, max(0, ix0 - pad):ix1 + pad]
    if context.ndim == 3:
        context = cv2.cvtColor(context, cv2.COLOR_BGR2GRAY)
    paper = float(np.percentile(context, 80))
    ink = gray[gray <= paper - 22.0]
    if not ink.size:
        return None
    ref_gray = float(np.median(ink))
    result = {"w": bw, "h": bh, "gray": ref_gray, "contrast": paper - ref_gray}
    contour = dark_box_silhouette(arr, valid)
    if contour is not None:
        result["outline_px"] = tuple(map(tuple, cv2.convexHull(contour.astype(np.float32)).reshape(-1, 2).tolist()))
        full_gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY) if arr.ndim == 3 else arr
        sil_mask = np.zeros(full_gray.shape[:2], dtype=np.uint8)
        cv2.drawContours(sil_mask, [contour.astype(np.int32)], -1, 255, thickness=-1)
        shading = _interior_shading_stats(full_gray, sil_mask)
        if shading is not None:
            result["interior_rel_std"] = round(shading["rel_std"], 4)
            result["interior_rel_spread"] = round(shading["rel_spread"], 4)
        template = _extract_interior_template(full_gray, sil_mask)
        if template is not None:
            result["interior_template"] = template[0]
            result["interior_template_mask"] = template[1]
        orientation = _long_image_axis(contour)
        if orientation is not None:
            result["orientation_deg"] = orientation
            sides = cv2.minAreaRect(contour.astype(np.float32))[1]
            result["short_side_px"], result["long_side_px"] = sorted(map(float, sides))
    return result


def snap_drag_box_to_dark_object(frame, box):
    if frame is None:
        return box
    arr = np.asarray(frame)
    if arr.ndim < 2 or arr.shape[0] < 8 or arr.shape[1] < 8:
        return box
    h, w = int(arr.shape[0]), int(arr.shape[1])
    valid = _valid_box(box, (w, h))
    if valid is None:
        return box
    ix0 = max(0, min(w - 1, int(math.floor(valid[0]))))
    iy0 = max(0, min(h - 1, int(math.floor(valid[1]))))
    ix1 = max(ix0 + 1, min(w, int(math.ceil(valid[2]))))
    iy1 = max(iy0 + 1, min(h, int(math.ceil(valid[3]))))
    roi = arr[iy0:iy1, ix0:ix1]
    if roi.shape[0] < 6 or roi.shape[1] < 6:
        return box
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    sat = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1] if roi.ndim == 3 and roi.shape[2] >= 3 else None
    bg = float(np.percentile(gray, 82))
    dark = float(np.percentile(gray, 8))
    if bg - dark < 22.0:
        return box
    thresh = bg - max(24.0, 0.58 * (bg - dark))
    cond = (gray <= thresh) & (gray <= bg - 24.0)
    if sat is not None:
        chroma = roi[:, :, :3].max(axis=2).astype(np.int16) - roi[:, :, :3].min(axis=2).astype(np.int16)
        cond = cond & ((sat <= 120) | (chroma <= 45))
    mask = cond.astype(np.uint8) * 255
    mask = _mask_out_aruco(gray, mask)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return box
    roi_area = float(roi.shape[0] * roi.shape[1])
    max_dark_area = max(float(cv2.contourArea(c)) for c in contours)
    min_keep_area = max(16.0, 0.015 * roi_area, 0.35 * max_dark_area)
    cx_roi = 0.5 * float(roi.shape[1])
    cy_roi = 0.5 * float(roi.shape[0])
    best = None
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_keep_area or area > 0.96 * roi_area:
            continue
        if not _is_solid_dark_contour(gray, cnt, thresh):
            continue
        rx, ry, rw, rh = cv2.boundingRect(cnt)
        if rw < 4 or rh < 4:
            continue
        dist = math.hypot((rx + 0.5 * rw) - cx_roi, (ry + 0.5 * rh) - cy_roi)
        score = area / (1.0 + 0.02 * dist)
        if best is None or score > best[0]:
            best = (score, (round(float(ix0 + rx), 1), round(float(iy0 + ry), 1),
                            round(float(ix0 + rx + rw), 1), round(float(iy0 + ry + rh), 1)))
    return best[1] if best is not None else box


def find_dark_candidates(frame, prev_box, ref_info=None, *, miss_count=0, top_k=6):
    if frame is None:
        return []
    arr = np.asarray(frame)
    if arr.ndim < 2 or arr.shape[0] < 8 or arr.shape[1] < 8:
        return []
    h, w = int(arr.shape[0]), int(arr.shape[1])
    valid = _valid_box(prev_box, (w, h))
    if valid is None:
        return []
    bw = valid[2] - valid[0]
    bh = valid[3] - valid[1]
    if isinstance(ref_info, dict):
        rw = float(ref_info.get("w", bw))
        rh = float(ref_info.get("h", bh))
        ref_gray = ref_info.get("gray")
        contrast = ref_info.get("contrast")
    elif isinstance(ref_info, (tuple, list)) and len(ref_info) == 2:
        rw, rh = float(ref_info[0]), float(ref_info[1])
        ref_gray = None
        contrast = None
    else:
        rw, rh = bw, bh
        ref_gray = None
        contrast = None
    ref_area = max(16.0, rw * rh)
    orientation = finite_float(ref_info.get("orientation_deg")) if isinstance(ref_info, dict) else None
    ref_aspect = max(0.15, rw / max(1.0, rh))
    expand = min(1.7, 1.0 + 0.25 * max(0, int(miss_count)))
    margin = max(0.10 * float(w), 1.6 * max(bw, bh, rw, rh)) * expand
    sx0 = max(0, int(math.floor(valid[0] - margin)))
    sy0 = max(0, int(math.floor(valid[1] - margin)))
    sx1 = min(w, int(math.ceil(valid[2] + margin)))
    sy1 = min(h, int(math.ceil(valid[3] + margin)))
    roi = arr[sy0:sy1, sx0:sx1]
    if roi.shape[0] < 8 or roi.shape[1] < 8:
        return []
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    sat = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1] if roi.ndim == 3 and roi.shape[2] >= 3 else None
    bg = float(np.percentile(gray, 85))
    dark = float(np.percentile(gray, 5))
    if contrast is not None:
        thresh = bg - max(22.0, 0.55 * float(contrast))
        cond = gray <= thresh
    elif ref_gray is not None:
        thresh = min(132.0, max(45.0, float(ref_gray) + 36.0))
        if bg - dark < 18.0 and dark > thresh:
            return []
        cond = gray <= thresh
        if bg > thresh + 18.0:
            cond = cond & (gray <= bg - 18.0)
    else:
        thresh = min(125.0, max(42.0, bg * 0.62, dark + 0.35 * (bg - dark)))
        cond = (gray <= thresh) & (gray <= bg - 24.0)
    if sat is not None:
        chroma = roi[:, :, :3].max(axis=2).astype(np.int16) - roi[:, :, :3].min(axis=2).astype(np.int16)
        cond = cond & ((sat <= 110) | (chroma <= 45))
    mask = cond.astype(np.uint8) * 255
    mask = _mask_out_aruco(gray, mask)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    roi_area = float(roi.shape[0] * roi.shape[1])
    prev_cx = 0.5 * (valid[0] + valid[2]) - sx0
    prev_cy = 0.5 * (valid[1] + valid[3]) - sy0
    scored = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < max(24.0, 0.32 * ref_area) or area > min(0.65 * roi_area, 2.3 * ref_area):
            continue
        if not _is_solid_dark_contour(gray, cnt, thresh):
            continue
        if orientation is not None:
            candidate_axis = _long_image_axis(cnt)
            if candidate_axis is not None and abs((candidate_axis - orientation + 90.0) % 180.0 - 90.0) > 16.0:
                continue
        rx, ry, cw, ch = cv2.boundingRect(cnt)
        if cw < 5 or ch < 5:
            continue
        box_area = float(cw * ch)
        if box_area < 0.40 * ref_area or box_area > 2.3 * ref_area:
            continue
        max_dim = max(rw, rh, 24.0)
        if cw > 1.75 * max_dim or ch > 1.75 * max_dim:
            continue
        cand_aspect = max(0.15, float(cw) / max(1.0, float(ch)))
        aspect_err = min(
            abs(math.log(cand_aspect / ref_aspect)),
            abs(math.log((1.0 / cand_aspect) / ref_aspect)),
        )
        if aspect_err > 0.85:
            continue
        ccx = rx + 0.5 * cw
        ccy = ry + 0.5 * ch
        dist = math.hypot(ccx - prev_cx, ccy - prev_cy)
        norm_dist = dist / max(24.0, max_dim)
        size_err = abs(math.log(max(1e-3, (cw * ch) / ref_area)))
        patch = gray[ry:ry + ch, rx:rx + cw]
        cand_gray = float(np.percentile(patch, 35))
        gray_pen = 0.0 if contrast is None else abs(bg - cand_gray - float(contrast)) / 45.0
        score = 1.0 / (1.0 + 0.45 * norm_dist + 0.9 * size_err + 0.5 * aspect_err + 0.4 * gray_pen)
        box = (round(float(sx0 + rx), 1), round(float(sy0 + ry), 1),
               round(float(sx0 + rx + cw), 1), round(float(sy0 + ry + ch), 1))
        if gray_pen <= 1.25:
            scored.append((score, box))
    near_valid = any(
        math.hypot(0.5 * (b[0] + b[2]) - 0.5 * (valid[0] + valid[2]),
                   0.5 * (b[1] + b[3]) - 0.5 * (valid[1] + valid[3])) <= max(12.0, 0.5 * max(bw, bh))
        for _, b in scored
    )
    if not near_valid and isinstance(ref_info, dict) and contrast is not None:
        lx0 = max(0, int(math.floor(valid[0])) - sx0)
        ly0 = max(0, int(math.floor(valid[1])) - sy0)
        lx1 = min(mask.shape[1], int(math.ceil(valid[2])) - sx0)
        ly1 = min(mask.shape[0], int(math.ceil(valid[3])) - sy0)
        if lx1 - lx0 >= 5 and ly1 - ly0 >= 5:
            dark_in = mask[ly0:ly1, lx0:lx1] > 0
            mid = max(1, dark_in.shape[0] // 2)
            fill = float(dark_in.mean())
            top_fill = float(dark_in[:mid].mean())
            bot_fill = float(dark_in[mid:].mean())
            if fill >= 0.40 and top_fill >= 0.25 and bot_fill >= 0.25:
                patch = gray[ly0:ly1, lx0:lx1]
                cand_gray = float(np.percentile(patch, 35))
                gray_pen = abs(bg - cand_gray - float(contrast)) / 45.0
                if (bg - cand_gray) >= 24.0 and gray_pen <= 1.25:
                    scored.append((
                        round(0.65 * fill, 4),
                        (round(float(valid[0]), 1), round(float(valid[1]), 1),
                         round(float(valid[2]), 1), round(float(valid[3]), 1)),
                    ))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:int(top_k)]


def track_dark_box(frame, prev_box, ref_info=None, *, miss_count=0):
    cands = find_dark_candidates(frame, prev_box, ref_info, miss_count=miss_count, top_k=1)
    return cands[0][1] if cands else None


def track_dark_stereo_pair(
    f0, f1, prev0, prev1, p_cam0, p_cam1, *,
    ref0=None, ref1=None, prev_xyz_m=None, miss_count=0,
    floor_z_m=None, max_reproj_px=24.0, label="target",
    clock=time.monotonic, exclude_points_3d=(),
):
    cands0 = find_dark_candidates(f0, prev0, ref0, miss_count=miss_count, top_k=6)
    cands1 = find_dark_candidates(f1, prev1, ref1, miss_count=miss_count, top_k=6)
    if not cands0 or not cands1:
        return None, None, None
    fs0 = (f0.shape[1], f0.shape[0])
    fs1 = (f1.shape[1], f1.shape[0])
    max_jump = 0.022
    best = None
    for s0, b0 in cands0:
        for s1, b1 in cands1:
            tgt, _ = triangulate_drag_boxes(
                b0, b1, p_cam0, p_cam1,
                label=label, floor_z_m=floor_z_m,
                frame_size0=fs0, frame_size1=fs1,
                clock=clock, max_reproj_px=min(12.0, max_reproj_px),
            )
            if tgt is None:
                continue
            xyz = np.asarray(tgt.xyz_m, dtype=float)
            if any(float(np.linalg.norm(xyz - np.asarray(ep, dtype=float))) < 0.035 for ep in exclude_points_3d):
                continue
            jump = 0.0 if prev_xyz_m is None else float(np.linalg.norm(xyz - np.asarray(prev_xyz_m, dtype=float)))
            if prev_xyz_m is not None and jump > max_jump:
                continue
            pair_score = (float(s0) * float(s1)) / (1.0 + 0.08 * float(tgt.reproj_err_px) + 12.0 * jump)
            if best is None or pair_score > best[0]:
                best = (pair_score, b0, b1, tgt)
    if best is None:
        return None, None, None
    return best[1], best[2], best[3]


def inspect_desk_spot(frame, orig_box, ref_info=None):
    unknown = {"status": "unknown", "occupied": False, "inner_occupied": False, "upright": False,
               "dark_fill": 0.0, "height_ratio": 0.0}
    if frame is None:
        return unknown
    arr = np.asarray(frame)
    if (arr.ndim not in (2, 3) or arr.shape[0] < 8 or arr.shape[1] < 8
            or (arr.ndim == 3 and arr.shape[2] not in (3, 4))):
        return unknown
    h, w = int(arr.shape[0]), int(arr.shape[1])
    valid = _valid_box(orig_box, (w, h))
    if valid is None:
        return unknown
    bw = valid[2] - valid[0]
    bh = valid[3] - valid[1]
    ref_w = float(ref_info.get("w", bw)) if isinstance(ref_info, dict) else float(bw)
    ref_h = float(ref_info.get("h", bh)) if isinstance(ref_info, dict) else float(bh)
    contrast = finite_float(ref_info.get("contrast")) if isinstance(ref_info, dict) else None
    reference_ink = finite_float(ref_info.get("gray")) if isinstance(ref_info, dict) else None
    reference_axis = finite_float(ref_info.get("orientation_deg")) if isinstance(ref_info, dict) else None
    reference_short = finite_float(ref_info.get("short_side_px")) if isinstance(ref_info, dict) else None
    reference_long = finite_float(ref_info.get("long_side_px")) if isinstance(ref_info, dict) else None
    ref_rel_std = finite_float(ref_info.get("interior_rel_std")) if isinstance(ref_info, dict) else None
    ref_rel_spread = finite_float(ref_info.get("interior_rel_spread")) if isinstance(ref_info, dict) else None
    ref_tpl = ref_info.get("interior_template") if isinstance(ref_info, dict) else None
    ref_tpl_mask = ref_info.get("interior_template_mask") if isinstance(ref_info, dict) else None
    if (ref_rel_std is None or ref_rel_spread is None
            or ref_rel_std < 0.10 or ref_rel_spread < 0.30
            or not isinstance(ref_tpl, (tuple, list)) or len(ref_tpl) != _TEMPLATE_SIZE * _TEMPLATE_SIZE
            or not isinstance(ref_tpl_mask, (tuple, list)) or len(ref_tpl_mask) != _TEMPLATE_SIZE * _TEMPLATE_SIZE):
        return unknown
    pad = max(16.0, 0.6 * max(bw, bh))
    sx0 = max(0, int(math.floor(valid[0] - pad)))
    sy0 = max(0, int(math.floor(valid[1] - pad)))
    sx1 = min(w, int(math.ceil(valid[2] + pad)))
    sy1 = min(h, int(math.ceil(valid[3] + pad)))
    roi = arr[sy0:sy1, sx0:sx1]
    if roi.shape[0] < 6 or roi.shape[1] < 6:
        return unknown
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV) if roi.ndim == 3 and roi.shape[2] >= 3 else None
    colored = (hsv[:, :, 1] > 115) & (hsv[:, :, 2] >= 48) if hsv is not None else None
    ix0 = max(0, int(math.floor(valid[0])) - sx0)
    iy0 = max(0, int(math.floor(valid[1])) - sy0)
    ix1 = max(ix0 + 1, min(gray.shape[1], int(math.ceil(valid[2])) - sx0))
    iy1 = max(iy0 + 1, min(gray.shape[0], int(math.ceil(valid[3])) - sy0))
    ring_mask = np.ones(gray.shape[:2], dtype=bool)
    ring_mask[iy0:iy1, ix0:ix1] = False
    ring_gray = gray[ring_mask]
    bg = float(np.percentile(ring_gray, 88)) if ring_gray.size >= 16 else float(np.percentile(gray, 88))
    if reference_ink is not None and contrast is not None:
        reference_desk = max(1.0, reference_ink + contrast)
        illum_scale = max(0.15, min(2.0, bg / reference_desk))
        expected_ink = reference_ink * illum_scale
        local_contrast = contrast * illum_scale
        if bg >= 245.0:
            thresh = bg - max(24.0, 0.48 * local_contrast)
        else:
            thresh = min(
                bg - max(24.0, 0.55 * local_contrast),
                expected_ink + max(18.0, 32.0 * illum_scale),
            )
    elif reference_ink is not None:
        thresh = min(bg - 24.0, reference_ink + 32.0)
    else:
        thresh = bg - max(24.0, 0.55 * contrast if contrast is not None else 24.0)
    cond = gray <= thresh
    if colored is not None:
        cond = cond & (~colored)
    mask = cond.astype(np.uint8) * 255
    mask = _mask_out_aruco(gray, mask)
    inner_dark = mask[iy0:iy1, ix0:ix1] > 0
    dark_fill = float(np.mean(inner_dark))
    occluded = colored is not None and dark_fill < 0.35 and float(np.mean(colored[iy0:iy1, ix0:ix1])) >= 0.10
    if occluded or bg < 42.0 or (contrast is None and np.ptp(gray) < 24):
        return unknown
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    def _scan_contours(binary):
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        b_w = b_h = b_area = b_ov = 0.0
        b_out = b_ctr = None
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if not max(16.0, 0.20 * bw * bh) <= area <= 1.8 * bw * bh:
                continue
            if not _is_solid_dark_contour(gray, cnt, thresh):
                continue
            component = np.zeros_like(binary)
            cv2.drawContours(component, [cnt], -1, 255, thickness=-1)
            edge_in = (component != 0) & (cv2.erode(component, kernel) == 0)
            edge_out = (component == 0) & (cv2.dilate(component, kernel) != 0)
            if not edge_in.any() or not edge_out.any() or np.median(gray[edge_out]) - float(np.median(gray[edge_in])) < 16.0:
                continue
            cand_shading = _interior_shading_stats(gray, component)
            if (cand_shading is None
                    or cand_shading["rel_std"] < 0.30 * ref_rel_std
                    or cand_shading["rel_spread"] < 0.30 * ref_rel_spread):
                continue
            cand_tpl = _extract_interior_template(gray, component)
            if cand_tpl is None:
                continue
            ncc, detrended_ncc = _match_interior_template(ref_tpl, ref_tpl_mask, cand_tpl[0], cand_tpl[1])
            if ncc < 0.55 or detrended_ncc < 0.40:
                continue
            rx, ry, cw, ch = cv2.boundingRect(cnt)
            overlap_w = max(0, min(ix1, rx + cw) - max(ix0, rx))
            overlap_h = max(0, min(iy1, ry + ch) - max(iy0, ry))
            overlap = overlap_w * overlap_h / (bw * bh)
            if overlap < 0.20:
                continue
            hull_area = cv2.contourArea(cv2.convexHull(cnt))
            if hull_area <= 0 or area < 0.78 * hull_area:
                continue
            if area > b_area:
                b_area = area
                b_w = float(cw)
                b_h = float(ch)
                b_ov = overlap
                b_out = cnt
                b_ctr = (sx0 + rx + 0.5 * cw, sy0 + ry + 0.5 * ch)
        return b_w, b_h, b_area, b_ov, b_out, b_ctr

    best_w, best_h, best_area, best_overlap, best_outline, center = _scan_contours(mask)
    if best_area <= 0.0 and dark_fill >= 0.40:
        clipped = np.zeros_like(mask)
        clipped[iy0:iy1, ix0:ix1] = mask[iy0:iy1, ix0:ix1]
        best_w, best_h, best_area, best_overlap, best_outline, center = _scan_contours(clipped)
    occupied = best_area > 0.0
    height_ratio = best_h / max(1.0, ref_h)
    orientation_ok = ref_h <= ref_w * 1.15 or (best_h > best_w * 1.10 and best_w <= ref_w * 1.35)
    if occupied and reference_axis is not None and reference_short and reference_long:
        current_axis = _long_image_axis(best_outline)
        short, long = sorted(map(float, cv2.minAreaRect(best_outline)[1]))
        orientation_ok = (current_axis is not None
                          and abs((current_axis - reference_axis + 90.0) % 180.0 - 90.0) <= 10.0
                          and 0.72 <= short / reference_short <= 1.30 and 0.78 <= long / reference_long <= 1.24)
    upright = (occupied and best_overlap >= 0.30 and 0.72 <= height_ratio <= 1.4
               and orientation_ok and best_area >= 0.35 * bw * bh)
    dark_edge = (mask != 0) & (cv2.erode(mask, kernel) == 0)
    edge_contrast = cv2.dilate(gray, kernel).astype(np.int16) - cv2.erode(gray, kernel)
    ambiguous = dark_fill >= 0.22 and np.any(dark_edge & (edge_contrast >= 24))
    return {
        "status": "upright_present" if upright else "tipped_or_partial" if occupied else "unknown" if ambiguous else "cleared",
        "occupied": occupied,
        "inner_occupied": occupied,
        "upright": upright,
        "dark_fill": round(dark_fill, 3),
        "height_ratio": round(height_ratio, 2),
        "center_px": center,
    }

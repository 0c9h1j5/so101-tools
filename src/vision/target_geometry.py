from __future__ import annotations

import math
import time
from itertools import product

import cv2
import numpy as np

from domain.types import STANDING_ERASER_SIZE_M, TargetObservation
from vision.geometry import ensure_projection_matrix, ray_point_at_z, triangulate_dlt
from vision.kinematics_math import camera_center_from_p
from vision.tracking_parts import (
    BOX_MAX_M,
    BOX_MIN_M,
    _camera_px_per_m,
    _workspace_mask_for_camera,
)


def _valid_box(box, frame_size=None):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        u0, v0, u1, v1 = (float(x) for x in box)
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(v) for v in (u0, v0, u1, v1)):
        return None
    lo_u, hi_u = min(u0, u1), max(u0, u1)
    lo_v, hi_v = min(v0, v1), max(v0, v1)
    if frame_size is not None:
        fw, fh = float(frame_size[0]), float(frame_size[1])
        if lo_u < 0.0 or lo_v < 0.0 or hi_u > fw or hi_v > fh:
            return None
    if hi_u - lo_u < 4.0 or hi_v - lo_v < 4.0:
        return None
    return (lo_u, lo_v, hi_u, hi_v)


def _is_solid_dark_contour(roi_gray, cnt, thresh):
    rx, ry, cw, ch = cv2.boundingRect(cnt)
    if cw < 4 or ch < 4:
        return False
    area = float(cv2.contourArea(cnt))
    rect = cv2.minAreaRect(cnt)
    box_area = float(rect[1][0] * rect[1][1])
    if area / max(1.0, box_area) < 0.48:
        return False
    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull))
    if hull_area <= 0.0 or area / hull_area < 0.78:
        return False
    patch = roi_gray[ry:ry + ch, rx:rx + cw]
    if patch.size < 16:
        return False
    box_mask = np.zeros((ch, cw), dtype=np.uint8)
    vertices = np.rint(cv2.boxPoints(rect) - (rx, ry)).astype(np.int32)
    cv2.fillConvexPoly(box_mask, vertices, 1)
    inside_box = patch[box_mask != 0]
    if inside_box.size < 16:
        return False
    dark_box_fill = float(np.mean(inside_box <= thresh + 12.0))
    if dark_box_fill < 0.50:
        return False
    bright_box_ratio = float(np.mean(inside_box > thresh + 35.0))
    if bright_box_ratio > 0.24:
        return False
    c_mask = np.zeros((ch, cw), dtype=np.uint8)
    shifted = cnt - np.array([[[rx, ry]]], dtype=cnt.dtype)
    cv2.drawContours(c_mask, [shifted], -1, 255, thickness=-1)
    vals = patch[c_mask > 0]
    if vals.size < 16:
        return False
    if float(np.mean(vals > thresh + 35.0)) > 0.14:
        return False
    if float(np.std(vals)) > 34.0 and float(np.percentile(vals, 90) - np.percentile(vals, 10)) > 80.0:
        return False
    return True


def _long_image_axis(points):
    _, (width, height), angle = cv2.minAreaRect(points.astype(np.float32))
    if max(width, height) < 1.2 * min(width, height):
        return None
    return (angle + (90.0 if height > width else 0.0)) % 180.0


def dark_box_silhouette(frame, box):
    x0, y0, x1, y1 = np.rint(box).astype(int)
    h, w = frame.shape[:2]
    pad = max(5, round(0.2 * max(x1 - x0, y1 - y0)))
    left, top = max(0, x0 - pad), max(0, y0 - pad)
    pixels = frame[top:min(h, y1 + pad), left:min(w, x1 + pad)]
    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY) if pixels.ndim == 3 else pixels
    paper = float(np.percentile(gray, 85))
    ink = float(np.percentile(gray, 12))
    if paper - ink < 28:
        return None
    threshold = paper - 0.58 * (paper - ink)
    mask = (gray <= threshold).astype(np.uint8)
    if pixels.ndim == 3:
        sat = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV)[:, :, 1]
        chroma = pixels[:, :, :3].max(axis=2).astype(np.int16) - pixels[:, :, :3].min(axis=2).astype(np.int16)
        mask[(sat > 120) & (chroma > 45)] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    def _find_plausible(binary):
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        found = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 24 or not _is_solid_dark_contour(gray, contour, threshold):
                continue
            points = contour.reshape(-1, 2).astype(float) + (left, top)
            low, high = points.min(axis=0), points.max(axis=0)
            box_area = (x1 - x0) * (y1 - y0)
            overlap = np.maximum(0, np.minimum(high, (x1, y1)) - np.maximum(low, (x0, y0))).prod()
            if overlap < 0.30 * box_area or area > 1.5 * box_area:
                continue
            found.append((float(overlap) / (box_area + np.prod(high - low) - overlap), points))
        return found

    plausible = _find_plausible(mask)
    if not plausible:
        clipped = np.zeros_like(mask)
        clipped[max(0, y0 - top):max(0, y1 - top), max(0, x0 - left):max(0, x1 - left)] = mask[
            max(0, y0 - top):max(0, y1 - top), max(0, x0 - left):max(0, x1 - left)
        ]
        plausible = _find_plausible(clipped)
    return max(plausible, key=lambda item: item[0])[1] if plausible else None


def fit_desk_silhouettes(silhouettes, projections, center, floor_z_m, *, prior=None):
    if any(points is None for points in silhouettes):
        return None
    try:
        from scipy.optimize import least_squares
    except ImportError:
        return None
    angles = np.arange(16) * (math.pi / 8)
    normals = np.stack((np.cos(angles), np.sin(angles)), axis=0)
    supports = tuple((points @ normals).max(axis=0) for points in silhouettes)
    signs = np.asarray(tuple(product((-0.5, 0.5), repeat=3)))
    x, y, z = center
    height = float(np.clip(2.0 * (z - floor_z_m), BOX_MIN_M[2], BOX_MAX_M[2]))
    widths = []
    for points, projection in zip(silhouettes, projections):
        rect = cv2.minAreaRect(points.astype(np.float32))
        scale = max(1.0, _camera_px_per_m(projection, center))
        widths.append((min(rect[1]) / scale, max(rect[1]) / scale))
    width, length = np.median(widths, axis=0)
    dims = np.clip((width, length, height), BOX_MIN_M, BOX_MAX_M)
    lower = np.r_[x - 0.023, y - 0.023, BOX_MIN_M, -math.pi]
    upper = np.r_[x + 0.023, y + 0.023, BOX_MAX_M, math.pi]

    def residual(params):
        px, py, w, length, h, yaw = params
        c, s = math.cos(yaw), math.sin(yaw)
        axes = np.array(((c, s, 0.0), (-s, c, 0.0), (0.0, 0.0, 1.0)))
        corners = (signs * (w, length, h)) @ axes + (px, py, floor_z_m + h / 2.0)
        homogeneous = np.column_stack((corners, np.ones(8)))
        differences = []
        for p, reference in zip(projections, supports):
            image = homogeneous @ p.T
            pixels = image[:, :2] / image[:, 2:]
            differences.extend((pixels @ normals).max(axis=0) - reference)
        return differences

    if prior is None:
        seeds = [np.r_[x, y, dims, yaw] for yaw in (0.0, math.pi / 4, -math.pi / 4, math.pi / 2)]
    else:
        prior_yaw, prior_size = prior
        radians = math.radians(prior_yaw)
        seeds = [np.r_[x, y, np.clip(prior_size, BOX_MIN_M, BOX_MAX_M), radians]]
        lower[-1], upper[-1] = radians - math.radians(12), radians + math.radians(12)
    fits = (least_squares(residual, seed, bounds=(lower, upper),
                          x_scale=(0.020, 0.020, 0.020, 0.040, 0.020, 1.0), max_nfev=30)
            for seed in seeds)
    best = min(fits, key=lambda fit: fit.cost)
    error = float(np.sqrt(np.mean(best.fun ** 2)))
    if error > 3.0:
        return None
    px, py, width, length, height, angle = best.x
    if width > length:
        width, length = length, width
        angle += math.pi / 2
    yaw = (math.degrees(angle) + 90.0) % 180.0 - 90.0
    return (px, py, floor_z_m + height / 2.0), yaw, (width, length, height), error


def fit_returned_eraser(silhouettes, baselines, projections, center, floor_z, shape):
    try:
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation
    except ImportError:
        return None

    angles = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    normals = np.column_stack((np.cos(angles), np.sin(angles)))
    yaw, dimensions = shape
    dims = np.asarray(dimensions)
    origin = np.array((*center[:2], floor_z + dims[2] / 2))
    corners = np.asarray(tuple(product((-0.5, 0.5), repeat=3))) * dims
    baseline_rotation = Rotation.from_euler("z", yaw, degrees=True)

    def project(cube, matrix):
        image = cube @ matrix[:, :3].T + matrix[:, 3]
        return image[:, :2] / image[:, 2:]

    reference_corners = baseline_rotation.apply(corners) + origin
    observed_displacements = [
        (observed @ normals.T).max(axis=0) - (np.asarray(original) @ normals.T).max(axis=0)
        for observed, original in zip(silhouettes, baselines, strict=True)
    ]

    def transformed(params):
        rotation = baseline_rotation * Rotation.from_euler("xyz", params[3:])
        return rotation.apply(corners) + origin + params[:3], rotation

    def residual(params):
        cube, _ = transformed(params)
        return np.concatenate([
            (project(cube, matrix) @ normals.T).max(axis=0)
            - (project(reference_corners, matrix) @ normals.T).max(axis=0) - delta
            for matrix, delta in zip(projections, observed_displacements, strict=True)
        ])

    limit = np.array((0.009, 0.009, 0.020, math.pi / 3, math.pi / 3, math.pi / 6))
    seeds = [np.zeros(6)]
    for axis, direction in product((3, 4), (-1, 1)):
        seed = np.zeros(6)
        seed[axis] = direction * math.radians(15.0)
        seeds.append(seed)
    fits = (least_squares(residual, seed, bounds=(-limit, limit),
                          x_scale=(0.003, 0.003, 0.003, 0.17, 0.17, 0.17), max_nfev=50)
            for seed in seeds)
    fit = min(fits, key=lambda candidate: candidate.cost if candidate.success else math.inf)
    if not fit.success or np.linalg.matrix_rank(fit.jac) < 6:
        return None
    cube, rotation = transformed(fit.x)
    upright_axis = rotation.apply((0.0, 0.0, 1.0))
    tilt_deg = math.degrees(math.acos(float(np.clip(upright_axis[2], -1.0, 1.0))))
    view_errors = np.sqrt(np.mean(fit.fun.reshape(2, -1) ** 2, axis=1))
    pixel_uncertainty = max(0.5, float(max(view_errors)))
    pose_uncertainty = pixel_uncertainty * np.linalg.norm(np.linalg.pinv(fit.jac), axis=1)
    tilt_uncertainty = math.degrees(math.hypot(*pose_uncertainty[3:5]))
    vertical_uncertainty = float(pose_uncertainty[2] + np.linalg.norm(dims) * math.radians(tilt_uncertainty) / 2)
    return float(fit.x[2]), float(cube[:, 2].min() - floor_z), tilt_deg + tilt_uncertainty, vertical_uncertainty, view_errors


def eraser_dimensions_match(dimensions):
    values = np.asarray(dimensions)
    if not np.all(values > 0):
        return False
    width, length, height = STANDING_ERASER_SIZE_M
    return min(np.linalg.norm(np.log(values / shape)) for shape in ((width, length, height), (height, length, width))) <= 0.55


def find_desk_eraser(images, masks, projections, floor_z_m, *, anchor=None, reference_boxes=None, prior=None):
    if reference_boxes is not None:
        contours = tuple(dark_box_silhouette(frame, box) for frame, box in zip(images, reference_boxes))
        fitted = fit_desk_silhouettes(contours, projections, anchor, floor_z_m, prior=prior)
        if fitted is not None and eraser_dimensions_match(fitted[2]) and math.dist(fitted[0], anchor) <= 0.007:
            return fitted, contours
        return None
    views = []
    for frame, excluded, projection in zip(images, masks, projections):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sat = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 1]
        free = (excluded == 0) & (_workspace_mask_for_camera(gray.shape, projection, floor_z_m) != 0)
        if np.count_nonzero(free) < 50:
            return None
        desk, dark = np.percentile(gray[free], (80, 1))
        if desk - dark < 28:
            return None
        threshold = desk - 0.58 * (desk - dark)
        ink = (free & (sat <= 120) & (gray < threshold)).astype(np.uint8)
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
        contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if not 40 <= area <= 0.025 * gray.size or not _is_solid_dark_contour(gray, contour, threshold):
                continue
            center, _, _ = cv2.minAreaRect(contour)
            candidates.append((center, contour.reshape(-1, 2).astype(float)))
        views.append(candidates)
    pairs = []
    for center0, contour0 in views[0]:
        for center1, contour1 in views[1]:
            center, error = triangulate_dlt(projections[0], center0, projections[1], center1)
            if (center is not None and error <= 7.0 and 0.10 <= center[0] <= 0.36
                    and abs(center[1]) <= 0.18 and floor_z_m - 0.004 <= center[2] <= floor_z_m + 0.036):
                pairs.append((error, center, (contour0, contour1)))
    best = None
    expected = np.asarray(STANDING_ERASER_SIZE_M)
    for _, center, contours in sorted(pairs, key=lambda item: item[0])[:6]:
        fitted = fit_desk_silhouettes(contours, projections, center, floor_z_m)
        if fitted is None:
            continue
        _, _, dims, error = fitted
        if not eraser_dimensions_match(dims):
            continue
        shape_error = float(np.linalg.norm(np.log(np.asarray(dims) / expected)))
        score = error + 2.0 * shape_error
        if best is None or score < best[0]:
            best = (score, fitted, contours)
    return (best[1], best[2]) if best is not None else None


def _ray_on_fronto_plane(p_mat, uv, center_xyz):
    try:
        center = np.asarray(center_xyz, dtype=float)
        cam = camera_center_from_p(p_mat)
        direction = np.linalg.solve(p_mat[:, :3], np.array([float(uv[0]), float(uv[1]), 1.0], dtype=float))
    except (ValueError, np.linalg.LinAlgError):
        return None
    to_center = center - cam
    dist = float(np.linalg.norm(to_center))
    if not math.isfinite(dist) or dist < 1e-6:
        return None
    if float(np.dot(direction, to_center)) < 0.0:
        direction = -direction
    normal = to_center / dist
    denom = float(np.dot(direction, normal))
    if not math.isfinite(denom) or abs(denom) < 1e-6:
        return None
    point = cam + (dist / denom) * direction
    return point if np.all(np.isfinite(point)) else None


def triangulate_drag_boxes(box0, box1, p_cam0, p_cam1, *, label="target", floor_z_m=None,
                           max_reproj_px=18.0, frame_size0=None, frame_size1=None, clock=time.monotonic,
                           frames=None):
    b0 = _valid_box(box0, frame_size0)
    b1 = _valid_box(box1, frame_size1)
    if b0 is None or b1 is None:
        return None, "invalid_drag_box"
    if p_cam0 is None or p_cam1 is None:
        return None, "calibration_missing"
    p0 = ensure_projection_matrix(p_cam0)
    p1 = ensure_projection_matrix(p_cam1)
    c0 = (0.5 * (b0[0] + b0[2]), 0.5 * (b0[1] + b0[3]))
    c1 = (0.5 * (b1[0] + b1[2]), 0.5 * (b1[1] + b1[3]))
    xyz, reproj = triangulate_dlt(p0, c0, p1, c1)
    if xyz is None or not all(math.isfinite(float(v)) for v in xyz):
        return None, "triangulation_failed"
    if not math.isfinite(float(reproj)) or float(reproj) < 0.0 or float(reproj) > float(max_reproj_px):
        return None, f"reproj_error:{round(float(reproj), 1)}px"
    x, y, z = (float(v) for v in xyz)
    if not (0.06 <= x <= 0.38) or abs(y) > 0.22:
        return None, f"out_of_workspace:({round(x*1000,1)},{round(y*1000,1)})mm"
    if floor_z_m is not None and (z < float(floor_z_m) - 0.015 or z > float(floor_z_m) + 0.45):
        return None, f"below_floor:{round(z*1000,1)}mm"
    widths = []
    center_xyz = np.array([x, y, z], dtype=float)
    for p_mat, box in ((p0, b0), (p1, b1)):
        mid_v = 0.5 * (box[1] + box[3])
        pl = _ray_on_fronto_plane(p_mat, (box[0], mid_v), center_xyz)
        pr = _ray_on_fronto_plane(p_mat, (box[2], mid_v), center_xyz)
        if pl is None or pr is None:
            pl = ray_point_at_z(p_mat, (box[0], mid_v), z)
            pr = ray_point_at_z(p_mat, (box[2], mid_v), z)
        if pl is not None and pr is not None:
            dxy = pr[:2] - pl[:2]
            w_m = float(math.hypot(float(dxy[0]), float(dxy[1])))
            if 0.004 <= w_m <= 0.14:
                widths.append((w_m, dxy))
    yaw_deg = 0.0
    radius_m = 0.008
    height_m = None
    length_m = None
    if widths:
        w_min, axis = min(widths, key=lambda item: item[0])
        radius_m = max(0.004, min(0.035, 0.45 * w_min))
        yaw_deg = math.degrees(math.atan2(float(axis[1]), float(axis[0])))
        yaw_deg = (yaw_deg + 90.0) % 180.0 - 90.0
    if frames is not None and floor_z_m is not None:
        silhouettes = tuple(dark_box_silhouette(frame, box) for frame, box in zip(frames, (b0, b1)))
        fitted = fit_desk_silhouettes(silhouettes, (p0, p1), (x, y, z), floor_z_m)
        if fitted is not None and all(dim > lower + 0.0001 and dim < upper - 0.0001
                                      for dim, lower, upper in zip(fitted[2], BOX_MIN_M, BOX_MAX_M)):
            (x, y, z), oriented_yaw, (width, length, height_m), reproj = fitted
            radius_m = width / 2.0
            length_m = float(length)
            if length > 1.15 * width:
                yaw_deg = oriented_yaw
    now = clock()
    conf = round(max(0.2, 1.0 - float(reproj) / max(1.0, float(max_reproj_px))), 2)
    target = TargetObservation(
        kind="object",
        label=str(label or "target"),
        xyz_m=(x, y, z),
        yaw_deg=round(float(yaw_deg), 1),
        confidence=conf,
        reproj_err_px=round(float(reproj), 2),
        source="gui_drag_2cam",
        visible_cams=("side_cam", "top_cam"),
        t_mono=now,
        radius_m=round(float(radius_m), 4),
        height_m=height_m,
        length_m=length_m,
        object_confirmed_t_mono=now,
    )
    return target, ""

import math
from dataclasses import dataclass, field
from itertools import product

import cv2
import numpy as np

from vision.geometry import (
    ensure_projection_matrix,
    project_point,
    ray_point_at_z,
    ray_point_distance,
)

STEREO_FALLBACK_MAX_AGE_S = 0.75
DESK_CONFIRM_MAX_AGE_S = 2.5
APPROACH_CONFIRM_MAX_GAP_S = 20.0
APPROACH_SHIFT_MAX_M = 0.004
STEREO_CONTINUITY_MAX_AGE_S = 2 * APPROACH_CONFIRM_MAX_GAP_S
DESK_RELOCATION_M = 0.020
OCCLUDED_CLOSE_MAX_AGE_S = 5.0
BOX_MIN_M = np.array((0.008, 0.022, 0.008))
BOX_MAX_M = np.array((0.038, 0.095, 0.050))
_APPROACH_PIXEL_SHIFTS = np.array(tuple(product(range(-6, 7), repeat=2)))


@dataclass
class DualCamObservation:
    pen_visible_cams: list = field(default_factory=list)
    pen_lock_source: str = "none"
    pen_3d_m: list = field(default_factory=list)
    pen_3d_mm: dict = field(default_factory=dict)
    pen_yaw_deg: float = 0.0
    pen_width_m: float = 0.0
    pen_lift_visual_mm: float = 0.0
    reproj_err_px: float | None = None
    pen_uv_side: list = field(default_factory=list)
    pen_uv_top: list = field(default_factory=list)
    pen_box_side: list = field(default_factory=list)
    pen_box_top: list = field(default_factory=list)
    gripper_uv_side: list = field(default_factory=list)
    gripper_uv_top: list = field(default_factory=list)
    gripper_visual_3d_mm: dict = field(default_factory=dict)
    joint_markers_side: dict = field(default_factory=dict)
    joint_markers_top: dict = field(default_factory=dict)
    joint_reproj_err_px: float = 0.0
    camera_drift_detected: bool = False
    object_confirmed_t_mono: float | None = None
    stereo_confirmed_t_mono: float | None = None
    mono_confirmed_t_mono: float | None = None
    pen_height_m: float | None = None
    pen_length_m: float | None = None
    self_occluded_cam: str | None = None


def _tool_geometry(model, joints):
    frames = model.link_frames(joints)
    markers = model.fk_markers(joints)
    tool = tuple(model.tool_points(joints))
    fixed = [point for name, point in tool if name in ("fixed_pad", "fixed_tip", "gripper_tip", "yellow_tip")]
    moving = [point for name, point in tool if name in ("moving_pad", "moving_tip")]
    groups = [fixed, moving]
    for link, half, center in (
        ("wr", (0.016, 0.019, 0.018), (0.0, 0.0, 0.015)),
        ("roll", (0.018, 0.018, 0.011), (0.0, 0.0, 0.005)),
        ("jaw", (0.011, 0.013, 0.010), (0.0, 0.0, 0.0)),
    ):
        origin, rotation = frames[link]
        local = np.asarray(list(product((-1, 1), repeat=3))) * half + center
        points = local @ rotation.T + origin
        if link == "roll":
            points = np.vstack((points, markers["marker_roll"]))
        groups.append(points)
    return groups


def _foreground_tool_mask(groups, projection, xyz, shape, origin):
    mask = np.zeros(shape, dtype=np.uint8)
    depth = abs(float(projection[2] @ (*xyz, 1.0)))
    for group in groups:
        front = [point for point in group if abs(float(projection[2] @ (*point, 1.0))) < depth]
        projected = [uv for point in front if (uv := project_point(projection, point)) is not None]
        if len(projected) >= 3:
            cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(np.asarray(projected) - origin).astype(np.int32)), 1)
    return mask


def tool_occludes_box(model, joints, projection, xyz, box, *, image=None, min_overlap=0.10):
    x0, y0, x1, y1 = np.rint(box).astype(int)
    if not (0 < x1 - x0 <= 512 and 0 < y1 - y0 <= 512):
        return False
    groups = _tool_geometry(model, joints)
    mask = _foreground_tool_mask(groups, projection, xyz, (y1 - y0, x1 - x0), (x0, y0))
    if np.mean(mask) >= float(min_overlap):
        return True
    if image is None or not (0 <= x0 < x1 <= image.shape[1] and 0 <= y0 < y1 <= image.shape[0]):
        return False
    pad = 12
    left, top = max(0, x0 - pad), max(0, y0 - pad)
    patch = image[top:y1 + pad, left:x1 + pad]
    tool = _foreground_tool_mask(groups, projection, xyz, patch.shape[:2], (left, top))
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    colored = (hsv[:, :, 1] > 115).astype(np.uint8)
    _, components = cv2.connectedComponents(colored)
    projected = cv2.dilate(tool, np.ones((7, 7), dtype=np.uint8)) != 0
    connected_to_tool = np.unique(components[projected & (components != 0)])
    sightline = components[y0 - top:y1 - top, x0 - left:x1 - left]
    return np.count_nonzero(np.isin(sightline, connected_to_tool)) >= max(16, 0.03 * sightline.size)


def _connected_colored_tool_mask(groups, projection, xyz, image, x0, y0, x1, y1):
    h_img, w_img = image.shape[:2]
    px0 = max(0, x0 - 20)
    py0 = max(0, y0 - 56)
    px1 = min(w_img, x1 + 20)
    py1 = min(h_img, y1 + 20)
    pad_shape = (py1 - py0, px1 - px0)
    arm_3d = _foreground_tool_mask(groups, projection, xyz, pad_shape, (px0, py0))
    crop_y0, crop_y1 = y0 - py0, y1 - py0
    crop_x0, crop_x1 = x0 - px0, x1 - px0
    if not arm_3d.any() or image.ndim != 3 or image.shape[2] < 3:
        return arm_3d[crop_y0:crop_y1, crop_x0:crop_x1]
    patch_bgr = image[py0:py1, px0:px1]
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    colored = ((hsv[:, :, 1] >= 40) & (hsv[:, :, 2] >= 60)).astype(np.uint8)
    if not colored.any():
        return arm_3d[crop_y0:crop_y1, crop_x0:crop_x1]
    _, labels = cv2.connectedComponents(colored, 8)
    seed = cv2.dilate(arm_3d, np.ones((9, 9), dtype=np.uint8)) != 0
    touched = np.unique(labels[seed & (labels != 0)])
    if len(touched) == 0:
        return arm_3d[crop_y0:crop_y1, crop_x0:crop_x1]
    connected = np.isin(labels, touched).astype(np.uint8)
    merged = (arm_3d | connected).astype(np.uint8)
    return merged[crop_y0:crop_y1, crop_x0:crop_x1]


def verify_approach_views(model, joints, xyz, views, *, occluded_views=None):
    if joints is None:
        return None
    groups = _tool_geometry(model, joints)
    confirmed = {}
    occluded = set() if occluded_views is None else occluded_views
    occlusion_ratios = {}
    kernel = np.ones((3, 3), np.uint8)
    for camera, image, projection, outline, ink_ratio in views:
        if outline is None or len(outline) < 3 or ink_ratio is None:
            continue
        hull = cv2.convexHull(np.rint(outline).astype(np.int32))
        x, y, w, h = cv2.boundingRect(hull)
        x0, y0 = max(0, x - 9), max(0, y - 9)
        x1, y1 = min(image.shape[1], x + w + 9), min(image.shape[0], y + h + 9)
        if x1 <= x0 or y1 <= y0:
            continue
        patch = image[y0:y1, x0:x1]
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        saturation = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[:, :, 1]
        target = np.zeros_like(gray)
        origin = (x0, y0)
        cv2.fillConvexPoly(target, hull - origin, 1)
        arm = _connected_colored_tool_mask(groups, projection, xyz, image, x0, y0, x1, y1)
        size = np.count_nonzero(target)
        if size < 24:
            continue
        hidden = np.count_nonzero(target & arm) / size
        occlusion_ratios[camera] = hidden
        free = cv2.dilate(arm, kernel) == 0
        exposed = (target != 0) & free
        context = (target == 0) & free
        if hidden >= 0.45:
            occluded.add(camera)
        if np.count_nonzero(exposed) < max(24, 0.22 * size) or np.count_nonzero(context) < 30:
            continue
        desk = float(np.percentile(gray[context], 75))
        threshold = min(desk - 22.0, desk * min(0.80, ink_ratio + 0.18))
        chroma = patch[:, :, :3].max(axis=2).astype(np.int16) - patch[:, :, :3].min(axis=2).astype(np.int16)
        dark = cv2.morphologyEx(((gray <= threshold) & ((saturation <= 115) | (chroma <= 45))).astype(np.uint8), cv2.MORPH_OPEN, kernel)
        if np.mean(dark[exposed]) < 0.65:
            continue
        expected_edge = (target != 0) & (cv2.erode(target, kernel) == 0) & free
        actual_edge = (dark != 0) & (cv2.erode(dark, kernel) == 0) & free
        if np.count_nonzero(expected_edge) < 12 or not actual_edge.any():
            continue
        distances_px = cv2.distanceTransform((~actual_edge).astype(np.uint8), cv2.DIST_L2, 5)
        ey, ex = np.nonzero(expected_edge)
        dy, dx = _APPROACH_PIXEL_SHIFTS.T
        yy, xx = ey + dy[:, None], ex + dx[:, None]
        valid = (yy >= 0) & (yy < gray.shape[0]) & (xx >= 0) & (xx < gray.shape[1])
        yy = yy.clip(0, gray.shape[0] - 1)
        xx = xx.clip(0, gray.shape[1] - 1)
        visible = valid & free[yy, xx]
        counts = visible.sum(axis=1)
        usable = counts >= 0.85 * len(ey)
        if not usable.any():
            continue
        errors = np.minimum(distances_px[yy[usable], xx[usable]], 5.0) ** 2
        scores = (errors * visible[usable]).sum(axis=1) / counts[usable]
        score = scores.min()
        center_uv = project_point(projection, xyz)
        if center_uv is None:
            continue
        for sy, sx in _APPROACH_PIXEL_SHIFTS[usable][scores <= score + 0.35]:
            shift_dist = ray_point_distance(projection, (center_uv[0] + sx, center_uv[1] + sy), xyz)
            if shift_dist is None or shift_dist > APPROACH_SHIFT_MAX_M:
                break
        else:
            distances = distances_px[expected_edge]
            if np.median(distances) <= 2.5 and np.mean(distances <= 4.0) >= 0.65:
                confirmed[camera] = float(np.sqrt(score))
    if len(confirmed) == 2 and not occluded:
        return tuple(confirmed), None, max(confirmed.values())
    if len(occlusion_ratios) == 2:
        visible, hidden_cam = sorted(occlusion_ratios, key=occlusion_ratios.get)
        if hidden_cam not in confirmed and occlusion_ratios[hidden_cam] >= 0.25:
            occluded.add(hidden_cam)
        if occluded and visible in confirmed and hidden_cam in occluded:
            return (visible,), hidden_cam, confirmed[visible]
    return None


def project_box_outline(projection, xyz, dimensions, yaw):
    theta = math.radians(yaw)
    c, s = math.cos(theta), math.sin(theta)
    axes = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    corners = np.asarray(list(product((-1, 1), repeat=3))) * np.asarray(dimensions) / 2
    points = [project_point(projection, np.asarray(xyz) + offset) for offset in corners @ axes.T]
    return [] if any(point is None for point in points) else cv2.convexHull(
        np.asarray(points, dtype=np.float32)).reshape(-1, 2).tolist()


def build_arm_mask(bgr, mask_servos=True, fk_markers_3d=None, proj_matrix=None, target_uv=None, target_radius_px=6):
    from vision.joint_markers import build_joint_marker_color_mask

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    pink = cv2.inRange(hsv, (145, 35, 90), (179, 255, 255)) | cv2.inRange(hsv, (0, 35, 90), (12, 255, 255))
    blue = cv2.inRange(hsv, (95, 55, 80), (128, 255, 255))
    yellow = cv2.inRange(hsv, (16, 70, 90), (40, 255, 255))
    beige = cv2.inRange(hsv, (18, 30, 120), (36, 95, 255))
    markers = build_joint_marker_color_mask(bgr)
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    skeleton = np.zeros_like(yellow)
    neighborhood = None
    if fk_markers_3d and proj_matrix is not None:
        p_arr = ensure_projection_matrix(proj_matrix)
        base_uv = project_point(p_arr, (0.0, 0.0, 0.045))
        sh_uv = project_point(p_arr, fk_markers_3d["marker_shoulder"]) if "marker_shoulder" in fk_markers_3d else None
        if base_uv is not None and sh_uv is not None:
            cv2.line(
                skeleton,
                (int(round(base_uv[0])), int(round(base_uv[1]))),
                (int(round(sh_uv[0])), int(round(sh_uv[1]))),
                255,
                40,
            )
        tube_edges = (
            ("marker_shoulder", "marker_elbow", 28),
            ("marker_elbow", "marker_wrist", 24),
            ("marker_wrist", "marker_roll", 16),
            ("marker_roll", "marker_fixed_jaw", 16),
            ("marker_roll", "marker_moving_jaw", 16),
            ("marker_fixed_jaw", "yellow_tip", 16),
        )
        for a, b, thickness in tube_edges:
            if a in fk_markers_3d and b in fk_markers_3d:
                pa = project_point(p_arr, fk_markers_3d[a])
                pb = project_point(p_arr, fk_markers_3d[b])
                if pa is not None and pb is not None:
                    cv2.line(
                        skeleton,
                        (int(round(pa[0])), int(round(pa[1]))),
                        (int(round(pb[0])), int(round(pb[1]))),
                        255,
                        thickness,
                    )
        neighborhood = cv2.dilate(skeleton, k7, iterations=2)
        pink, blue, yellow, markers = (component & neighborhood for component in (pink, blue, yellow, markers))
    colored = pink | blue | yellow | markers
    n, labels, stats, _ = cv2.connectedComponentsWithStats(colored, 8)
    keep = np.zeros_like(colored)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 120:
            keep[labels == i] = 255
    mask = cv2.dilate(keep, k7) | markers
    if neighborhood is not None:
        mask = (mask & neighborhood) | skeleton | (beige & neighborhood)
        if mask_servos:
            dark = (cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) < 100).astype(np.uint8) * 255
            mask |= dark & neighborhood
        if target_uv is not None:
            disk = np.zeros_like(mask)
            cv2.circle(disk, tuple(round(v) for v in target_uv), target_radius_px, 255, -1)
            mask[(disk != 0) & (colored == 0)] = 0
    return mask, yellow, pink


def _workspace_mask_for_camera(shape, p_mat, floor_z_m=0.0):
    h, w = shape[:2]
    xs = (0.08, 0.36)
    ys = (-0.18, 0.18)
    zs = (floor_z_m - 0.01, floor_z_m + 0.22)
    pts = []
    for x in xs:
        for y in ys:
            for z in zs:
                uv = project_point(p_mat, (x, y, z))
                if uv is not None:
                    pts.append(uv)
    if len(pts) < 4:
        return np.full((h, w), 255, dtype=np.uint8)
    arr = np.asarray(pts, dtype=np.float32)
    hull = cv2.convexHull(arr).reshape(-1, 2)
    poly = np.round(hull).astype(np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, poly, 255)
    k31 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    return cv2.dilate(mask, k31)


def _contour_world_segment_at_z(contour, p_mat, z_m):
    pts = contour.reshape(-1, 2).astype(float)
    if len(pts) < 5:
        return None, 0.0
    mean = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - mean, full_matrices=False)
    axis = vt[0]
    proj = (pts - mean) @ axis
    uv_a = mean + float(proj.min()) * axis
    uv_b = mean + float(proj.max()) * axis
    pa = ray_point_at_z(p_mat, uv_a, z_m)
    pb = ray_point_at_z(p_mat, uv_b, z_m)
    if pa is None or pb is None:
        return None, 0.0
    dxy = pb[:2] - pa[:2]
    world_len = float(np.hypot(dxy[0], dxy[1]))
    if world_len < 1e-6:
        return None, 0.0
    if float(dxy[1]) < 0.0:
        dxy = -dxy
    yaw_deg = math.degrees(math.atan2(-float(dxy[0]), float(dxy[1])))
    return yaw_deg, world_len


def _camera_center_from_p(p_mat):
    p = ensure_projection_matrix(p_mat)
    _, _, vt = np.linalg.svd(p)
    c_hom = vt[-1]
    if abs(float(c_hom[3])) < 1e-12:
        return np.zeros(3, dtype=float)
    return np.asarray(c_hom[:3] / c_hom[3], dtype=float)


def _camera_px_per_m(p_mat, target_xyz=(0.215, 0.0, 0.04)):
    p = ensure_projection_matrix(p_mat)
    base = np.asarray(target_xyz, dtype=float)
    uv0 = project_point(p, base)
    if uv0 is None:
        return 1100.0
    step = 0.05
    best = 0.0
    for d in ((step, 0.0, 0.0), (0.0, step, 0.0), (0.0, 0.0, step)):
        uv1 = project_point(p, base + np.asarray(d, dtype=float))
        if uv1 is not None:
            best = max(best, math.hypot(uv1[0] - uv0[0], uv1[1] - uv0[1]) / step)
    return max(200.0, min(4000.0, best if best > 1.0 else 1100.0))


def _camera_elevation_score(p_mat, target_xyz=(0.215, 0.0, 0.04)):
    c = _camera_center_from_p(p_mat)
    tgt = np.asarray(target_xyz, dtype=float)
    dist = float(np.linalg.norm(c - tgt))
    if dist < 1e-6:
        return 0.0
    return abs(float(c[2] - tgt[2])) / dist


def _scaled_cam_params(px_per_m):
    scale = max(0.35, min(2.5, float(px_per_m) / 1100.0))
    area_scale = scale * scale
    return {
        "scale": scale,
        "min_area": max(20, int(round(100 * area_scale))),
        "min_area_loose": max(15, int(round(65 * area_scale))),
        "max_area": max(800, int(round(4200 * area_scale))),
        "max_short": max(16.0, 42.0 * scale),
        "ep_band_px": max(35, int(round(110 * scale))),
    }


def _estimate_world_yaw_and_len(cs, ct, p_side, p_top, z_m):
    elev_s = _camera_elevation_score(p_side)
    elev_t = _camera_elevation_score(p_top)
    cand_views = []
    for cand, p_mat, elev in ((ct, p_top, elev_t), (cs, p_side, elev_s)):
        if cand is None:
            continue
        yaw, wlen = _contour_world_segment_at_z(cand["contour"], p_mat, z_m)
        if yaw is not None and 0.018 <= wlen <= 0.230:
            elev_bucket = 0 if elev >= 0.65 else (1 if elev >= 0.25 else 2)
            cand_views.append((elev_bucket, -cand["aspect"], -elev, yaw, wlen))
    if cand_views:
        cand_views.sort()
        _, _, _, yaw, wlen = cand_views[0]
        return yaw, wlen
    for cand, p_mat in sorted(((ct, p_top), (cs, p_side)), key=lambda x: -_camera_elevation_score(x[1])):
        if cand is None:
            continue
        yaw, wlen = _contour_world_segment_at_z(cand["contour"], p_mat, z_m)
        if yaw is not None:
            return yaw, wlen
    return 0.0, 0.0


def _axis_residual_px(uv, box):
    corners = np.asarray(box, dtype=float)
    edges = np.roll(corners, -1, axis=0) - corners
    short = int(np.argmin(np.linalg.norm(edges, axis=1)))
    midpoints = corners + edges / 2
    start = midpoints[short]
    span = midpoints[(short + 2) % 4] - start
    along = np.clip(np.dot(uv - start, span) / max(1e-12, np.dot(span, span)), 0.0, 1.0)
    return float(np.linalg.norm(uv - start - along * span))


def _full_pen_axis_center(estimate, yaw_deg, floor_z_m, views):
    expected_length_m = 0.140
    z = floor_z_m + 0.0055
    radians = math.radians(yaw_deg)
    longitudinal = np.array([-math.sin(radians), math.cos(radians)])
    choices = []
    for projection, candidates in views:
        for cand in candidates:
            yaw, span = _contour_world_segment_at_z(cand["contour"], projection, z)
            if yaw is None or not 0.86 * expected_length_m <= span <= 1.12 * expected_length_m:
                continue
            if abs((yaw - yaw_deg + 90.0) % 180.0 - 90.0) > 12.0:
                continue
            points = [ray_point_at_z(projection, uv, z) for uv in cand["box"]]
            if any(point is None for point in points):
                continue
            xy = np.asarray(points)[:, :2]
            coords = xy @ longitudinal
            center_along = (coords.min() + coords.max()) / 2.0
            delta = center_along - estimate[:2] @ longitudinal
            transverse = np.array([longitudinal[1], -longitudinal[0]])
            offset = abs(float((xy.mean(axis=0) - estimate[:2]) @ transverse))
            if abs(delta) <= 0.03 and offset <= 0.010:
                quality = abs(span - expected_length_m) + offset
                center = np.asarray(estimate).copy()
                center[:2] += delta * longitudinal
                center[2] = z
                choices.append((quality, center))
    return min(choices, key=lambda item: item[0])[1] if choices else None


def _refine_pen_axis_from_contrast(estimate, yaw_deg, floor_z_m, views):
    angle = math.radians(yaw_deg)
    direction = np.array([-math.sin(angle), math.cos(angle), 0.0])
    center = np.asarray(estimate).copy()
    center[2] = floor_z_m + 0.0055
    samples = np.arange(-110, 111, dtype=float) / 1000.0
    world = center + samples[:, None] * direction
    homogeneous = np.column_stack((world, np.ones(len(world))))
    choices = []
    for frame, arm_mask, projection in views:
        xyz = homogeneous @ projection.T
        if np.any(np.abs(xyz[:, 2]) < 1e-8):
            continue
        uv = xyz[:, :2] / xyz[:, 2, None]
        segment = uv[-1] - uv[0]
        length = float(np.linalg.norm(segment))
        if length < 40.0:
            continue
        normal = np.array([-segment[1], segment[0]]) / length
        width_px = max(3.0, 0.011 * _camera_px_per_m(projection, center))
        offsets = width_px * np.array([-1.2, -0.85, -0.32, 0.0, 0.32, 0.85, 1.2])
        points = uv[:, None, :] + offsets[None, :, None] * normal
        xx, yy = points[:, :, 0].astype(np.float32), points[:, :, 1].astype(np.float32)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        levels = cv2.remap(gray, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        obstructed = cv2.remap(arm_mask, xx, yy, cv2.INTER_NEAREST)[:, 2:5].max(axis=1) != 0
        contrast = np.maximum(0.0, np.median(levels[:, [0, 1, 5, 6]], axis=1)
                              - np.median(levels[:, 2:5], axis=1))
        contrast[obstructed] = 0.0
        scores = []
        for shift in np.arange(-0.024, 0.0241, 0.002):
            longitudinal = np.abs(samples - shift)
            inside = longitudinal < 0.069
            outside = (longitudinal >= 0.073) & (longitudinal <= 0.085)
            support = float(np.mean(contrast[inside] >= 12))
            if support < 0.56:
                scores.append((-math.inf, float(shift)))
                continue
            score = float(np.minimum(contrast[inside], 85.0).mean() - 0.8 * contrast[outside].mean())
            scores.append((score, float(shift)))
        best_score, shift = max(scores)
        neutral = scores[len(scores) // 2][0]
        if math.isfinite(best_score) and best_score >= 17.0 and best_score - neutral >= 1.0:
            choices.append((best_score, shift))
    if not choices:
        return None
    shift = max(choices)[1]
    return center + shift * direction


def _match_candidate_near(cands, uv, gate_px):
    best = None
    for c in cands or []:
        d = math.hypot(float(c["uv"][0]) - float(uv[0]), float(c["uv"][1]) - float(uv[1]))
        if d <= gate_px and (best is None or d < best[0]):
            best = (d, c)
    return best[1] if best is not None else None


def _dark_cross_section(image, center, a, b, length_px):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cross = np.asarray(b) - a
    short = float(np.linalg.norm(cross))
    if short < 3:
        return None
    direction = cross / short
    forward = np.array([-direction[1], direction[0]])
    offsets = np.arange(-math.ceil(short * 0.85), math.ceil(short * 0.85) + 1)
    edges = []
    for station in np.linspace(-0.24, 0.24, 7):
        origin = center + station * length_px * forward
        coords = np.rint(origin + offsets[:, None] * direction).astype(int)
        if np.any(coords < 0) or np.any(coords[:, 0] >= gray.shape[1]) or np.any(coords[:, 1] >= gray.shape[0]):
            continue
        values = gray[coords[:, 1], coords[:, 0]]
        dark, light = np.percentile(values, [25, 80])
        if light - dark < 22:
            continue
        within = offsets[values <= dark + 0.25 * (light - dark)]
        if within.size >= 3 and within[-1] - within[0] <= short:
            edges.append((within[0] - 0.5, within[-1] + 0.5))
    if len(edges) < 3:
        return None
    lo, hi = np.median(edges, axis=0)
    return center + lo * direction, center + hi * direction


def _estimate_world_width(cs, ct, p_side, p_top, xyz, images=None, floor_z_m=0.0):
    views = ((ct, p_top, None), (cs, p_side, None)) if images is None else (
        (ct, p_top, images[1]), (cs, p_side, images[0])
    )
    for cand, projection, image in sorted(views, key=lambda view: _camera_elevation_score(view[1], xyz), reverse=True):
        if cand is None or float(cand.get("short", 0.0)) <= 0.0:
            continue
        box = cand.get("box")
        if box is not None and _camera_elevation_score(projection, xyz) >= 0.90:
            first, second, third, fourth = np.asarray(box)
            if np.linalg.norm(first - second) < np.linalg.norm(second - third):
                a, b = (first + fourth) / 2, (second + third) / 2
            else:
                a, b = (first + second) / 2, (third + fourth) / 2
            if image is not None:
                center = np.asarray(cand["uv"], dtype=float)
                pixels = _dark_cross_section(image, center, a, b, cand["long"])
                if pixels is not None:
                    a, b = pixels
            world_a, world_b = (ray_point_at_z(projection, uv, xyz[2]) for uv in (a, b))
            if world_a is not None and world_b is not None:
                delta = world_b[:2] - world_a[:2]
                width = float(np.linalg.norm(delta))
                if image is not None and width > 0.0:
                    bottom = project_point(projection, (xyz[0], xyz[1], floor_z_m))
                    upper = project_point(projection, (xyz[0], xyz[1], 2.0 * xyz[2] - floor_z_m))
                    if bottom is not None and upper is not None:
                        mapped = [ray_point_at_z(projection, uv, xyz[2]) for uv in (bottom, upper)]
                        if all(point is not None for point in mapped):
                            projected = mapped[1] - mapped[0]
                            width -= abs(float(projected[:2] @ (delta / width)))
                    return max(0.0, width)
                return width * min(1.0, float(cand.get("eff_short", cand["short"])) / float(cand["short"]))
        return float(cand.get("eff_short", cand["short"])) / max(1.0, _camera_px_per_m(projection, xyz))
    return 0.0


def _local_darkness_map(bgr, scale=1.0, light=False):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(cv2.medianBlur(gray, 3), (5, 5), 0)
    k_bg = max(25, min(95, int(round(35.0 * float(scale))) | 1))
    h, w = blur.shape[:2]
    op = cv2.MORPH_OPEN if light else cv2.MORPH_CLOSE
    if max(h, w) > 900 and k_bg >= 35:
        small = cv2.resize(blur, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        k_half = max(13, (k_bg // 2) | 1)
        se_half = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_half, k_half))
        bg = cv2.resize(cv2.morphologyEx(small, op, se_half), (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        se_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bg, k_bg))
        bg = cv2.morphologyEx(blur, op, se_bg)
    return cv2.subtract(blur, bg) if light else cv2.subtract(bg, blur)


def _adaptive_dark_threshold(diff, arm_mask, roi_mask=None):
    free = arm_mask == 0
    valid = (free & (roi_mask > 0)) if roi_mask is not None else free
    if int(np.count_nonzero(valid)) < 5000:
        valid = free
    vals = diff[valid]
    if vals.size == 0:
        return 14.0
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals.astype(np.float32) - med)))
    sigma = max(mad * 1.4826, 2.0)
    return max(12.0, med + 4.5 * sigma)


def _refine_pen_center(diff, box, center, min_contrast=14.0):
    pts = [np.asarray(q, dtype=float) for q in box]
    e01 = pts[1] - pts[0]
    e12 = pts[2] - pts[1]
    if float(np.hypot(*e01)) >= float(np.hypot(*e12)):
        long_v, short_v = e01, e12
    else:
        long_v, short_v = e12, e01
    L = float(np.hypot(*long_v))
    S = float(np.hypot(*short_v))
    if L < 1e-6 or S < 1e-6:
        return center
    u_long = long_v / L
    u_short = short_v / S
    c = np.asarray(center, dtype=float)
    h, w = diff.shape[:2]
    n = max(3, int(math.ceil(S * 0.6)))
    mids = []
    for t in np.linspace(-0.35, 0.35, 11):
        base = c + u_long * (t * L)
        vals = []
        for k in range(-n, n + 1):
            q = base + u_short * k
            u, v = int(round(q[0])), int(round(q[1]))
            vals.append(float(diff[v, u]) if (0 <= u < w and 0 <= v < h) else 0.0)
        dark = np.asarray(vals) > float(min_contrast)
        if not dark.any() or dark[n]:
            continue
        left = np.where(dark[:n])[0]
        right = np.where(dark[n + 1:])[0] + n + 1
        if len(left) == 0 or len(right) == 0:
            continue
        li = int(left.min())
        lj = li
        while lj + 1 < n and dark[lj + 1]:
            lj += 1
        ri = int(right.max())
        rj = ri
        while rj - 1 > n and dark[rj - 1]:
            rj -= 1
        mids.append(0.5 * (0.5 * (li + lj) + 0.5 * (ri + rj)) - n)
    if len(mids) < 3:
        return center
    offset = float(np.median(mids))
    return (float(c[0] + u_short[0] * offset), float(c[1] + u_short[1] * offset))


def _extract_pen_candidates(
    bgr, arm_mask, roi_mask=None, min_area=150, max_area=3200, min_aspect=2.0, max_short=42.0, scale=1.0,
    light=False, dark_core=False, diff=None,
):
    diff = _local_darkness_map(bgr, scale=scale, light=light) if diff is None else diff
    thresh = _adaptive_dark_threshold(diff, arm_mask, roi_mask)
    if dark_core:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        free = (roi_mask != 0) & (arm_mask == 0)
        if np.count_nonzero(free) < min_area:
            return []
        low, high = np.percentile(gray[free], [12, 75])
        if high - low < 14:
            return []
        fg = ((gray < low + 0.35 * (high - low)) & free).astype(np.uint8) * 255
    else:
        fg = ((diff > thresh) & (arm_mask == 0)).astype(np.uint8) * 255
    if roi_mask is not None:
        fg = cv2.bitwise_and(fg, roi_mask)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k3)
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closed = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k9)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < min_area or area > max_area:
            continue
        rect = cv2.minAreaRect(c)
        (cx, cy), (rw, rh), _ = rect
        long_s = max(float(rw), float(rh))
        short_s = min(float(rw), float(rh))
        aspect = long_s / max(1.0, short_s)
        if aspect < min_aspect or short_s > float(max_short):
            continue
        box = cv2.boxPoints(rect)
        uv = _refine_pen_center(diff, box, (float(cx), float(cy)), thresh) if aspect >= 2.5 else (float(cx), float(cy))
        x, y, bw, bh = cv2.boundingRect(c)
        patch = diff[y : y + bh, x : x + bw]
        fg_patch = np.zeros((bh, bw), dtype=np.uint8)
        cv2.drawContours(fg_patch, [c - (x, y)], -1, 1, -1)
        vals_c = patch[fg_patch != 0]
        contrast = float(np.percentile(vals_c, 75)) if vals_c.size else 0.0
        out.append(
            {
                "uv": (float(uv[0]), float(uv[1])),
                "area": area,
                "long": long_s,
                "short": short_s,
                "eff_short": float(area / max(1.0, long_s)),
                "aspect": aspect,
                "contrast": contrast,
                "box": box,
                "contour": c,
            }
        )
    out.sort(key=lambda d: d["area"], reverse=True)
    if not out and not light and not dark_core:
        return _extract_pen_candidates(bgr, arm_mask, roi_mask, min_area, max_area, min_aspect, max_short, scale, light=True)
    return out


def _detect_gripper_uv(yellow_mask, pink_mask, roi_mask=None, is_side=False):
    mask = yellow_mask
    if roi_mask is not None:
        mask = cv2.bitwise_and(mask, roi_mask)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    best_i = None
    best_area = 0
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= 25 and area > best_area:
            best_area = area
            best_i = i
    if best_i is None:
        return None
    ys, xs = np.where(labels == best_i)
    if len(xs) == 0:
        return None
    if is_side:
        order = np.argsort(ys)[::-1][: max(1, min(6, len(xs)))]
        return (float(np.mean(xs[order])), float(np.mean(ys[order])))
    return (float(np.mean(xs)), float(np.mean(ys)))

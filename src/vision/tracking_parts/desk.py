import math
from itertools import product

import cv2
import numpy as np

from vision.geometry import project_point, ray_point_at_z
from vision.tracking_parts.candidates import (
    BOX_MAX_M,
    BOX_MIN_M,
    DESK_CONFIRM_MAX_AGE_S,
    DESK_RELOCATION_M,
    _camera_elevation_score,
    _camera_px_per_m,
    _contour_world_segment_at_z,
    _estimate_world_width,
    _extract_pen_candidates,
    _local_darkness_map,
    _tool_geometry,
    project_box_outline,
)


class DeskTrackerMixin:
    def _local_desk_candidates(self, image, arm_mask, projection, params):
        if self._desk_anchor is None or self.locked_pen_length_m <= 0:
            return []
        uv = project_point(projection, self._desk_anchor)
        if uv is None:
            return []
        rho = (self.locked_pen_length_m / 2.0 + 0.012) * _camera_px_per_m(projection, self._desk_anchor)
        local = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.circle(local, tuple(round(v) for v in uv), max(1, round(rho)), 255, -1)
        ratio = self._box_ink_ratio.get(id(projection))
        options = dict(min_area=params["min_area_loose"], max_area=params["max_area"],
                       min_aspect=1.1, max_short=params["max_short"], scale=params["scale"])
        candidates = _extract_pen_candidates(image, arm_mask, local, dark_core=True, **options)
        if not candidates:
            candidates = _extract_pen_candidates(image, arm_mask, local, **options)
        hits = []
        for cand in candidates:
            cand = self._desk_center_from_extent(cand, projection)
            z = float(self._desk_anchor[2])
            pos = ray_point_at_z(projection, cand["uv"], z)
            _, length = _contour_world_segment_at_z(cand["contour"], projection, z)
            if (pos is not None and np.linalg.norm(pos[:2] - self._desk_anchor[:2]) <= 0.010
                    and 0.45 * self.locked_pen_length_m <= length <= 1.35 * self.locked_pen_length_m):
                if self._desk_contrast(image, arm_mask, cand["contour"], ratio):
                    hits.append(cand)
        if hits:
            return hits
        ridge = self._visible_desk_ridge(image, arm_mask, projection, uv, params)
        if ridge is not None and self._desk_contrast(image, arm_mask, ridge["contour"], ratio):
            return [ridge]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        ux, uy = (int(round(v)) for v in uv)
        width_px = max(5, round(self.locked_pen_width_m * _camera_px_per_m(projection, self._desk_anchor)))
        if not (0 <= ux < gray.shape[1] and 0 <= uy < gray.shape[0]):
            return []
        x0, x1 = max(0, ux - width_px), min(gray.shape[1], ux + width_px + 1)
        y0, y1 = max(0, uy - width_px), min(gray.shape[0], uy + width_px + 1)
        patch = gray[y0:y1, x0:x1]
        free = arm_mask[y0:y1, x0:x1] == 0
        ring = (local != 0) & (arm_mask == 0)
        ring[y0:y1, x0:x1] = False
        background = gray[ring]
        if len(background) < width_px * width_px or not np.any(free):
            return []
        level = float(np.median(background))
        mad = float(np.median(np.abs(background - level)))
        threshold = level - max(22.0, 2.5 * mad)
        if ratio is not None:
            threshold = min(threshold, level * min(0.80, ratio + 0.16))
        foreground = (free & (patch <= threshold)).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground)
        if count < 2:
            return []
        label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        _, _, w, h, area = stats[label]
        if area < max(width_px * width_px / 4, 0.45 * np.count_nonzero(foreground), 0.35 * w * h):
            return []
        yy, xx = np.where(labels == label)
        coords = np.column_stack((xx + x0, yy + y0)).astype(np.float32)
        box = cv2.boxPoints(cv2.minAreaRect(coords))
        center = tuple(float(v) for v in np.mean(coords, axis=0))
        radius = self.locked_pen_width_m / 2.0
        point = ray_point_at_z(projection, center, float(self._desk_anchor[2]))
        if point is None or np.linalg.norm(point[:2] - self._desk_anchor[:2]) > radius:
            return []
        return [{"uv": center, "box": box, "contour": coords.reshape(-1, 1, 2), "short": width_px,
                 "eff_short": width_px, "local_core": True, "core_patch": True}]

    @staticmethod
    def _desk_contrast(image, arm_mask, contour, ratio):
        poly = np.rint(contour).astype(np.int32)
        x, y, width, height = cv2.boundingRect(poly)
        pad = max(5, min(18, round(min(width, height) * 0.6)))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(image.shape[1], x + width + pad), min(image.shape[0], y + height + pad)
        gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        shape = np.zeros_like(gray)
        cv2.fillPoly(shape, [poly - (x0, y0)], 1)
        free = arm_mask[y0:y1, x0:x1] == 0
        core = (shape != 0) & free
        border = cv2.dilate(shape, np.ones((2 * pad + 1, 2 * pad + 1), dtype=np.uint8))
        ring = gray[(border != 0) & (shape == 0) & free]
        if len(ring) < 25 or np.count_nonzero(core) < 16:
            return False
        center = float(np.median(ring))
        mad = float(np.median(np.abs(ring - center)))
        threshold = center - max(22.0, 2.5 * mad)
        if ratio is not None:
            threshold = min(threshold, center * min(0.80, ratio + 0.16))
        return float(np.median(gray[core])) <= threshold

    def _desk_center_from_extent(self, candidate, projection):
        yaw = math.radians(self.locked_pen_yaw_deg)
        axis = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        half_extent = 0.5 * self.locked_pen_length_m
        ends = [project_point(projection, self._desk_anchor + sign * half_extent * axis) for sign in (-1, 1)]
        if any(end is None for end in ends):
            return candidate
        segment = np.asarray(ends[1]) - ends[0]
        length = float(np.linalg.norm(segment))
        if length < 18.0:
            return candidate
        long = segment / length
        observed = candidate["contour"].reshape(-1, 2) @ long
        low, high = float(observed.min()), float(observed.max())
        if not 0.40 * length <= high - low <= 0.88 * length:
            return candidate
        low_err = abs(low - np.dot(ends[0], long))
        high_err = abs(high - np.dot(ends[1], long))
        if min(low_err, high_err) > 0.16 * length:
            return candidate
        normal = np.array([-long[1], long[0]])
        center_along = low + length / 2.0 if low_err <= high_err else high - length / 2.0
        center = center_along * long + np.dot(candidate["uv"], normal) * normal
        return dict(candidate, uv=tuple(center), local_core=True)

    def _visible_desk_ridge(self, image, arm_mask, projection, uv, params):
        angle = math.radians(self.locked_pen_yaw_deg)
        long_axis = np.asarray((-math.sin(angle), math.cos(angle), 0.0))
        half = self.locked_pen_length_m / 2.0
        start = project_point(projection, self._desk_anchor - half * long_axis)
        end = project_point(projection, self._desk_anchor + half * long_axis)
        if start is None or end is None:
            return None
        direction = np.asarray(end) - start
        length = np.linalg.norm(direction)
        if length < 12.0:
            return None
        normal = np.asarray((-direction[1], direction[0])) / length
        half_width = max(3, round(0.5 * self.locked_pen_width_m * _camera_px_per_m(projection, self._desk_anchor)))
        contrast = _local_darkness_map(image, scale=params["scale"])
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        offsets = []
        stations = []
        for station in np.linspace(-0.48, 0.48, 25):
            if abs(station) < 0.15:
                continue
            center = np.asarray(uv) + station * direction
            scores = []
            for shift in range(-half_width, half_width + 1):
                x, y = np.rint(center + shift * normal).astype(int)
                if 0 <= y < gray.shape[0] and 0 <= x < gray.shape[1] and arm_mask[y, x] == 0:
                    scores.append((int(contrast[y, x]), -int(gray[y, x]), shift))
            if scores and max(scores)[0] >= 25:
                offsets.append(max(scores)[2])
                stations.append(float(station))
        if len(stations) < 6 or min(stations) >= 0 or max(stations) <= 0:
            return None
        center = np.asarray(uv) + float(np.median(offsets)) * normal
        center += 0.5 * (min(stations) + max(stations)) * direction
        quad = np.array([np.asarray(edge) + sign * half_width * normal
                         for edge, sign in ((start, -1), (end, -1), (end, 1), (start, 1))], dtype=np.float32)
        return {"uv": tuple(center), "box": quad, "contour": quad.reshape(-1, 1, 2),
                "short": 2 * half_width, "eff_short": 2 * half_width, "local_core": True}

    def _measure_box(self, xyz, views, floor_z_m):
        side, elevated = sorted(views, key=lambda view: _camera_elevation_score(view[1], xyz))
        cand, projection, image = elevated
        width = _estimate_world_width(None, cand, projection, projection, xyz, (image, image), floor_z_m)
        _, length = _contour_world_segment_at_z(cand["contour"], projection, float(xyz[2]))
        side_contour, side_p, _ = side
        top = float(np.percentile(side_contour["contour"].reshape(-1, 2)[:, 1], 15))
        py = side_p[1] - top * side_p[2]
        height = -(py[0] * xyz[0] + py[1] * xyz[1] + py[3]) / py[2] - floor_z_m if abs(py[2]) > 1e-8 else 0.0
        if not math.isfinite(height) or height <= 0:
            height = 2.0 * (xyz[2] - floor_z_m)
        return np.clip((width, length, height), BOX_MIN_M, BOX_MAX_M)

    def _fit_desk_shape(self, xyz, yaw, views, floor_z_m, *, held=False, partial=False, dimensions=None, clear_masks=None):
        reference = np.asarray(xyz, dtype=float)
        size = np.asarray(self._box_dims_m if dimensions is None else dimensions, dtype=float)
        if size.shape != (3,) or not np.all(np.isfinite(size)):
            return None
        length = size[1]
        center_z = float(reference[2]) if held else floor_z_m + size[2] / 2.0
        patch_data = []
        for idx, (image, arm_mask, projection) in enumerate(views):
            uv = project_point(projection, reference)
            if uv is None:
                return None
            u, v = (int(round(p)) for p in uv)
            margin = max(22, math.ceil((length / 2.0 + 0.026) * _camera_px_per_m(projection, reference)))
            h, w = image.shape[:2]
            x0, y0 = max(0, u - margin), max(0, v - margin)
            x1, y1 = min(w, u + margin + 1), min(h, v + margin + 1)
            if x1 <= x0 or y1 <= y0:
                return None
            gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
            visible = arm_mask[y0:y1, x0:x1] == 0
            if np.count_nonzero(visible) < 50:
                return None
            dark, desk = np.percentile(gray[visible], [3, 80])
            if desk - dark < 22:
                return None
            threshold = dark + (desk - dark) * 0.32
            ratio = self._box_ink_ratio.get(id(projection))
            if not held and ratio is not None:
                threshold = min(threshold, desk * min(0.80, ratio + 0.16))
            ink = visible & (gray <= threshold)
            if np.count_nonzero(ink) < 25:
                return None
            clear_vis = visible
            if clear_masks is not None and idx < len(clear_masks) and clear_masks[idx] is not None:
                clear_vis = visible & (clear_masks[idx][y0:y1, x0:x1] == 0)
            clear_ink = clear_vis & (gray <= threshold)
            elevated = _camera_elevation_score(projection, reference) > 0.70
            patch_data.append((projection, visible, ink, np.array((x0, y0)), elevated, clear_vis, clear_ink))
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) / 2
        kernel = np.ones((9, 9), dtype=np.uint8)
        if partial:
            c_ref, s_ref = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
            axes_ref = np.array([[c_ref, -s_ref, 0.0], [s_ref, c_ref, 0.0], [0.0, 0.0, 1.0]])
            ref_corners = (signs * size) @ axes_ref.T + (reference[0], reference[1], center_z)
            ref_hom = np.column_stack((ref_corners, np.ones(ref_corners.shape[0])))
            for projection, _, _, origin, _, clear_vis, clear_ink in patch_data:
                ref_px = ref_hom @ projection.T
                if np.any(np.abs(ref_px[:, 2]) < 1e-8):
                    return None
                ref_uv = ref_px[:, :2] / ref_px[:, 2, None] - origin
                ref_axis = ref_uv[[2, 3, 6, 7]].mean(axis=0) - ref_uv[[0, 1, 4, 5]].mean(axis=0)
                ref_norm = float(np.linalg.norm(ref_axis))
                if ref_norm > 15.0:
                    row, col = np.ogrid[:clear_vis.shape[0], :clear_vis.shape[1]]
                    ref_center = ref_uv.mean(axis=0)
                    ref_lon = ((col - ref_center[0]) * ref_axis[0] + (row - ref_center[1]) * ref_axis[1]) / ref_norm
                    ref_lat = (-(col - ref_center[0]) * ref_axis[1] + (row - ref_center[1]) * ref_axis[0]) / ref_norm
                    lat_span = float(np.max(np.abs(
                        ((ref_uv[:, 0] - ref_center[0]) * (-ref_axis[1]) + (ref_uv[:, 1] - ref_center[1]) * ref_axis[0])
                        / ref_norm
                    )))
                    lat_half = max(6.0, min(12.0, lat_span))
                    for sign in (-1, 1):
                        beyond = (
                            (sign * ref_lon > 0.58 * ref_norm)
                            & (sign * ref_lon < 1.35 * ref_norm)
                            & (np.abs(ref_lat) <= lat_half)
                            & clear_vis
                        )
                        beyond_vis = np.count_nonzero(beyond)
                        if beyond_vis >= 40 and np.count_nonzero(beyond & clear_ink) >= 0.62 * beyond_vis:
                            return None

        def score(x, y, z, angle, dims, residuals=None):
            c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
            axes = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            if not held:
                z = floor_z_m + dims[2] / 2
            corners = (signs * dims) @ axes.T + (x, y, z)
            homogeneous = np.column_stack((corners, np.ones(corners.shape[0])))
            quality = []
            for projection, visible, ink, origin, elevated, clear_vis, clear_ink in patch_data:
                pixels = homogeneous @ projection.T
                if np.any(np.abs(pixels[:, 2]) < 1e-8):
                    return 0.0
                uv = pixels[:, :2] / pixels[:, 2, None] - origin
                box = cv2.convexHull(np.rint(uv).astype(np.int32))
                mask = np.zeros(ink.shape, dtype=np.uint8)
                cv2.fillConvexPoly(mask, box, 1)
                model = (mask > 0) & visible
                sample = visible
                if held or partial:
                    if partial:
                        exposed_all = np.count_nonzero(model)
                        if exposed_all >= 24 and np.count_nonzero(model & ink) < 0.60 * exposed_all:
                            return 0.0
                    sample = visible & (cv2.dilate(mask, kernel) != 0)
                    axis = uv[[2, 3, 6, 7]].mean(axis=0) - uv[[0, 1, 4, 5]].mean(axis=0)
                    axis_norm = float(np.linalg.norm(axis))
                    if axis_norm > 15.0:
                        row, col = np.ogrid[:mask.shape[0], :mask.shape[1]]
                        center = uv.mean(axis=0)
                        longitudinal = ((col - center[0]) * axis[0] + (row - center[1]) * axis[1]) / axis_norm
                        ends = np.abs(longitudinal) >= 0.27 * axis_norm
                        cap_min_fill = 0.45 if partial else 0.24
                        if elevated or partial:
                            for sign in (-1, 1):
                                cap = ends & (sign * longitudinal > 0)
                                exposed = np.count_nonzero(model & cap)
                                full = np.count_nonzero((mask != 0) & cap)
                                if exposed >= max(10, 0.35 * full) and np.count_nonzero(ink & model & cap) < cap_min_fill * exposed:
                                    return 0.0
                        if elevated:
                            sample &= ends
                    model &= sample
                hits = np.count_nonzero(model & ink)
                union = np.count_nonzero(model | (ink & sample))
                quality.append(hits / union if union and hits >= 12 else 0.0)
                if residuals is not None:
                    observed = ink & sample
                    component_ids = cv2.connectedComponents(observed.astype(np.uint8))[1]
                    labels = component_ids[model & observed]
                    if not len(labels):
                        residuals.append(math.inf)
                    else:
                        edge_kernel = np.ones((3, 3), dtype=np.uint8)
                        ink_edge = ink & (cv2.erode(ink.astype(np.uint8), edge_kernel) == 0)
                        feature = ink_edge & np.isin(component_ids, np.unique(labels))
                        if not held:
                            feature &= sample & (cv2.dilate(mask, kernel) != 0)
                        if not np.any(feature):
                            residuals.append(math.inf)
                        else:
                            if partial:
                                base = math.radians(yaw)
                                direction = np.array([[math.cos(base), -math.sin(base), 0.0],
                                                      [math.sin(base), math.cos(base), 0.0], [0.0, 0.0, 1.0]])
                                points = (signs * dims) @ direction.T + reference
                                projected = np.column_stack((points, np.ones(len(points)))) @ projection.T
                                if np.any(np.abs(projected[:, 2]) < 1e-8):
                                    return 0.0
                                base_uv = projected[:, :2] / projected[:, 2, None] - origin
                                mask.fill(0)
                                cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(base_uv).astype(np.int32)), 1)
                            projected_edge = (mask != 0) & (cv2.erode(mask, edge_kernel) == 0)
                            distance = cv2.distanceTransform((~projected_edge).astype(np.uint8), cv2.DIST_L2, 5)
                            residual = float(np.sqrt(np.mean(distance[feature] ** 2)))
                            if not held and not partial:
                                observed_distance = cv2.distanceTransform((~feature).astype(np.uint8), cv2.DIST_L2, 5)
                                exposed_edge = projected_edge & sample
                                if not np.any(exposed_edge):
                                    return 0.0
                                residual = max(residual, float(np.sqrt(np.mean(observed_distance[exposed_edge] ** 2))))
                            residuals.append(residual)
            return min(quality) + 0.5 * float(np.mean(quality))

        x0, y0 = reference[:2]
        best_score, best = -1.0, (x0, y0, center_z, yaw)
        if partial:
            values = []
            quality = score(*best, size, residuals=values)
            if quality >= 0.64 and len(values) == 2 and max(values) <= self.max_reproj_px:
                return reference.copy(), yaw, tuple(float(v) for v in size), max(values)
        if dimensions is not None:
            for scale in (0.75, 1.0, 1.25):
                dims = np.clip(size * (1.0, 1.0, scale), BOX_MIN_M, BOX_MAX_M)
                quality = score(*best, dims)
                if quality > best_score:
                    best_score, best_size = quality, dims
            size = best_size
        candidates = ((0.012, 8.0), (0.004, 4.0), (0.001, 1.5)) if length >= 0.10 else (
            (0.004, 12.0), (0.0015, 4.0), (0.0005, 1.5)
        )
        for distance, rotation in candidates:
            x, y, z, angle = best
            z_steps = (-distance, 0.0, distance) if held else (0.0,)
            for dx in (-distance, 0.0, distance):
                for dy in (-distance, 0.0, distance):
                    for dz in z_steps:
                        for da in (-rotation, 0.0, rotation):
                            candidate = (x + dx, y + dy, z + dz, angle + da)
                            if partial and math.hypot(candidate[0] - x0, candidate[1] - y0) > 0.006:
                                continue
                            quality = score(*candidate, size)
                            if quality > best_score:
                                best_score, best = quality, candidate
            if dimensions is not None:
                for index in range(3):
                    seed = size.copy()
                    for sign in (-1, 1):
                        dims = seed.copy()
                        dims[index] = np.clip(dims[index] + sign * 2.0 * distance, BOX_MIN_M[index], BOX_MAX_M[index])
                        quality = score(*best, dims)
                        if quality > best_score:
                            best_score, size = quality, dims
        if best_score < (0.64 if held or partial else 0.85):
            return None
        position = np.asarray(best[:3])
        if not held:
            position[2] = floor_z_m + size[2] / 2.0
        values = []
        score(*best, size, residuals=values)
        if len(values) != 2 or not all(math.isfinite(value) for value in values):
            return None
        residual = max(values)
        if partial:
            position = np.array(reference, dtype=float)
        return position, best[3], tuple(float(v) for v in size), residual

    def _raised_hover_confirmed(self, side_img, am_side, top_img, desk_top, floor_z_m):
        if self._desk_anchor is None or self._box_dims_m is None:
            return None
        fitted = self._fit_desk_shape(
            self._desk_anchor, self.locked_pen_yaw_deg,
            ((side_img, am_side, self.p_side), (top_img, desk_top, self.p_top)), floor_z_m,
            partial=True,
        )
        if fitted is None:
            return None
        position, yaw, _, fit_error = fitted
        if (not math.isfinite(fit_error) or not 0.0 <= fit_error <= self.max_reproj_px
                or np.linalg.norm(position - self._desk_anchor) > 0.006
                or abs((yaw - self.locked_pen_yaw_deg + 90.0) % 180.0 - 90.0) > 12.0):
            return None
        ref = np.asarray(self._desk_anchor, dtype=float)
        dims = np.asarray(self._box_dims_m, dtype=float)
        uv = project_point(self.p_side, ref)
        if uv is None:
            return None
        u, v = (int(round(p)) for p in uv)
        margin = max(22, math.ceil((dims[1] / 2.0 + 0.026) * _camera_px_per_m(self.p_side, ref)))
        h, w = side_img.shape[:2]
        x0, y0 = max(0, u - margin), max(0, v - margin)
        x1, y1 = min(w, u + margin + 1), min(h, v + margin + 1)
        if x1 <= x0 or y1 <= y0:
            return None
        gray = cv2.cvtColor(side_img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        visible = am_side[y0:y1, x0:x1] == 0
        if np.count_nonzero(visible) < 50:
            return None
        dark, desk = np.percentile(gray[visible], [3, 80])
        if desk - dark < 22:
            return None
        threshold = dark + (desk - dark) * 0.32
        ratio = self._box_ink_ratio.get(id(self.p_side))
        if ratio is not None:
            threshold = min(threshold, desk * min(0.80, ratio + 0.16))
        ink = visible & (gray <= threshold)
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) / 2
        c, s = math.cos(math.radians(self.locked_pen_yaw_deg)), math.sin(math.radians(self.locked_pen_yaw_deg))
        axes = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        corners = (signs * dims) @ axes.T + ref
        pixels = np.column_stack((corners, np.ones(8))) @ self.p_side.T
        if np.any(np.abs(pixels[:, 2]) < 1e-8):
            return None
        puv = pixels[:, :2] / pixels[:, 2, None] - np.array((x0, y0))
        box = cv2.convexHull(np.rint(puv).astype(np.int32))
        mask = np.zeros(ink.shape, dtype=np.uint8)
        cv2.fillConvexPoly(mask, box, 1)
        full_area = np.count_nonzero(mask > 0)
        if full_area < 24:
            return None
        local_vis = visible & (cv2.dilate(mask, np.ones((9, 9), dtype=np.uint8)) != 0)
        model_vis = (mask > 0) & local_vis
        vis_frac = np.count_nonzero(model_vis) / full_area
        if vis_frac < 0.85:
            return None
        hits = np.count_nonzero(model_vis & ink)
        union = np.count_nonzero(model_vis | (ink & local_vis))
        if union == 0 or hits / union < 0.72:
            return None
        return position, yaw, fit_error

    def _desk_outline(self, projection, position, yaw):
        return project_box_outline(projection, position, self._box_dims_m, yaw)

    def _desk_box_ink(self, image, arm_mask, projection):
        return self._desk_box_residual(image, arm_mask, projection) is not None

    def _desk_box_residual(self, image, arm_mask, projection):
        ratio = self._box_ink_ratio.get(id(projection))
        if self._box_dims_m is None or ratio is None:
            return None
        points = self._desk_outline(projection, self._desk_anchor, self.locked_pen_yaw_deg)
        if not points:
            return None
        hull = cv2.convexHull(np.rint(points).astype(np.int32))
        x, y, w, h = cv2.boundingRect(hull)
        pad = 8
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(image.shape[1], x + w + pad), min(image.shape[0], y + h + pad)
        if x1 <= x0 or y1 <= y0:
            return None
        gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        mask = np.zeros_like(gray)
        cv2.fillConvexPoly(mask, hull - (x0, y0), 1)
        free = arm_mask[y0:y1, x0:x1] == 0
        exposed = (mask != 0) & free
        background = gray[(mask == 0) & free]
        if len(background) < 30 or np.count_nonzero(exposed) < 24:
            return None
        desk = float(np.median(background))
        mad = float(np.median(np.abs(background - desk)))
        threshold = min(desk - max(22.0, 2.5 * mad), desk * min(0.80, ratio + 0.16))
        kernel = np.ones((3, 3), dtype=np.uint8)
        dark = cv2.morphologyEx((gray <= threshold).astype(np.uint8), cv2.MORPH_OPEN, kernel)
        if np.count_nonzero(exposed & (dark != 0)) < 0.58 * np.count_nonzero(exposed):
            return None
        secure = cv2.erode(free.astype(np.uint8), kernel) != 0
        expected_edge = (mask != 0) & (cv2.erode(mask, kernel) == 0)
        exposed_edge = expected_edge & secure
        if np.count_nonzero(exposed_edge) < max(12, 0.20 * np.count_nonzero(expected_edge)):
            return None
        observed_edge = (dark != 0) & (cv2.erode(dark, kernel) == 0) & secure
        if not observed_edge.any():
            return None
        delta = cv2.distanceTransform((~observed_edge).astype(np.uint8), cv2.DIST_L2, 5)[exposed_edge]
        if float(np.median(delta)) > 3.0 or np.mean(delta <= 4.0) < 0.60:
            return None
        return float(np.sqrt(np.mean(np.minimum(delta, 8.0) ** 2)))

    def _mask_borders_anchor(self, projection, mask):
        uv = project_point(projection, self._desk_anchor)
        if uv is None:
            return False
        x, y = (int(round(v)) for v in uv)
        h, w = mask.shape
        if not (0 <= x < w and 0 <= y < h):
            return False
        radius = max(8, round(self.locked_pen_width_m * _camera_px_per_m(projection, self._desk_anchor)))
        patch = mask[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1]
        return bool(np.count_nonzero(patch) >= patch.size // 10)

    def _held_tool_mask(self, model, joint_deg, projection, colored):
        mask = np.zeros_like(colored)
        for points in _tool_geometry(model, joint_deg):
            pixels = [project_point(projection, p) for p in points]
            pixels = [uv for uv in pixels if uv is not None]
            if len(pixels) >= 3:
                cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(pixels).astype(np.int32)), 255)
        return cv2.dilate(mask, np.ones((5, 5), dtype=np.uint8)) | colored

    def _jaw_covers_anchor(self, model, joint_deg, projection, image, colored):
        uv = project_point(projection, self._desk_anchor)
        if uv is None:
            return False
        x, y = (int(round(v)) for v in uv)
        h, w = colored.shape
        if not (0 <= x < w and 0 <= y < h):
            return False
        tool = [point for _, point in model.tool_points(joint_deg)]
        frames = model.link_frames(joint_deg)
        for link in ("wr", "roll"):
            origin, axes = frames[link]
            for dx, dy in product((-0.016, 0.016), repeat=2):
                tool.append(origin + axes @ (dx, dy, 0.010))
        tool_uv = [project_point(projection, point) for point in tool]
        tool_uv = [point for point in tool_uv if point is not None]
        if len(tool_uv) < 3:
            return False
        hull = cv2.convexHull(np.asarray(tool_uv, dtype=np.float32))
        if cv2.pointPolygonTest(hull, (float(x), float(y)), True) < -7.0:
            return False
        yy, xx = max(0, y - 16), max(0, x - 16)
        patch = image[yy:y + 17, xx:x + 17]
        footprint = np.zeros(patch.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(footprint, np.rint(hull - (xx, yy)).astype(np.int32), 1)
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        background = gray[footprint == 0]
        if len(background) < 20:
            return False
        level = float(np.median(background))
        mad = float(np.median(np.abs(background - level)))
        actual = (colored[yy:y + 17, xx:x + 17] != 0) | (gray < level - max(25.0, 2.5 * mad))
        coherent = cv2.morphologyEx((actual & (footprint != 0)).astype(np.uint8),
                                    cv2.MORPH_OPEN, np.ones((4, 4), dtype=np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(coherent)
        return n > 1 and int(stats[1:, cv2.CC_STAT_AREA].max()) >= 22

    def _accept_desk_candidate(self, xyz, now, *, extend_confirm=True):
        if self._desk_anchor is not None and np.linalg.norm(xyz - self._desk_anchor) > DESK_RELOCATION_M:
            prev, count, timestamp = self._relocation or (xyz, 0, -math.inf)
            together = timestamp < now <= timestamp + DESK_CONFIRM_MAX_AGE_S and np.linalg.norm(xyz - prev) <= 0.006
            count = count + 1 if together else 1
            self._relocation = (xyz.copy(), count, now)
            if count < 3:
                return False
            self._desk_anchor = xyz.copy()
        elif self._desk_anchor is None:
            self._desk_anchor = xyz.copy()
        self._relocation = None
        if extend_confirm:
            self._desk_anchor_t = now
            self._object_confirmed_t = now
        return True

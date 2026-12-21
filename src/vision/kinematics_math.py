import math

import numpy as np

from domain.robot_model import _ry, _rz
from vision.geometry import ensure_projection_matrix

rot_y = _ry
rot_z = _rz


def is_finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def all_finite(*values):
    return all(is_finite(v) for v in values)


def require_finite(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a finite number, got {value!r}")
    try:
        val = float(value)
    except OverflowError as exc:
        raise ValueError(f"{what} must be finite, got {value!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"{what} must be finite, got {val}")
    return val


def resolve_roi_mask(shape, roi):
    if roi is None:
        return None
    h, w = shape[:2]
    arr = np.asarray(roi)
    if arr.ndim == 2 and arr.shape == (h, w):
        return (arr > 0).astype(np.uint8) * 255
    if arr.ndim == 1 and len(arr) == 4:
        x0, y0, x1, y1 = [int(v) for v in arr]
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)] = 255
        return mask
    raise ValueError(f"unsupported roi format: {roi!r}")


def camera_center_from_p(p_mat):
    p = ensure_projection_matrix(p_mat)
    if not np.all(np.isfinite(p)) or np.linalg.matrix_rank(p) < 3:
        raise ValueError("invalid projection matrix")
    _, _, vt = np.linalg.svd(p)
    c_hom = vt[-1]
    if abs(float(c_hom[3])) < 1e-12:
        raise ValueError("projection has no finite camera center")
    return np.asarray(c_hom[:3] / c_hom[3], dtype=float)


def ray_angle_between_centers_deg(c0, c1, target_xyz=(0.215, 0.0, 0.04)):
    tgt = np.asarray(target_xyz, dtype=float)
    v0 = tgt - np.asarray(c0, dtype=float)
    v1 = tgt - np.asarray(c1, dtype=float)
    n0 = float(np.linalg.norm(v0))
    n1 = float(np.linalg.norm(v1))
    if n0 < 1e-9 or n1 < 1e-9:
        return 0.0
    return float(math.degrees(math.atan2(float(np.linalg.norm(np.cross(v0, v1))), float(np.dot(v0, v1)))))


def compute_ray_angle_deg(p_cam0, p_cam1, target_xyz=(0.215, 0.0, 0.04)):
    c0 = camera_center_from_p(p_cam0)
    c1 = camera_center_from_p(p_cam1)
    return ray_angle_between_centers_deg(c0, c1, target_xyz=target_xyz)

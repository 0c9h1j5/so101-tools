import math

import numpy as np


def ensure_projection_matrix(proj):
    if isinstance(proj, dict):
        k = np.asarray(proj["K"], dtype=float)
        r = np.asarray(proj["R"], dtype=float)
        pos = np.asarray(proj["pos"], dtype=float).reshape(3)
        s = np.diag([1.0, -1.0, -1.0])
        r_cv = s @ r
        t_cv = -r_cv @ pos
        return k @ np.hstack([r_cv, t_cv[:, None]])
    arr = np.asarray(proj, dtype=float)
    if arr.shape != (3, 4):
        raise ValueError(f"expected (3, 4) projection matrix, got {arr.shape}")
    return arr


def project_point(p_mat, xyz):
    p = p_mat @ np.array([float(xyz[0]), float(xyz[1]), float(xyz[2]), 1.0], dtype=float)
    if abs(p[2]) < 1e-9:
        return None
    return (float(p[0] / p[2]), float(p[1] / p[2]))


def triangulate_dlt(p_side, uv_side, p_top, uv_top):
    u1, v1 = float(uv_side[0]), float(uv_side[1])
    u2, v2 = float(uv_top[0]), float(uv_top[1])
    a = np.array(
        [
            u1 * p_side[2] - p_side[0],
            v1 * p_side[2] - p_side[1],
            u2 * p_top[2] - p_top[0],
            v2 * p_top[2] - p_top[1],
        ],
        dtype=float,
    )
    _, _, vt = np.linalg.svd(a)
    x = vt[-1]
    if abs(x[3]) < 1e-12:
        return None, float("inf")
    xyz = x[:3] / x[3]
    err = 0.0
    for p_mat, uv in ((p_side, (u1, v1)), (p_top, (u2, v2))):
        proj = project_point(p_mat, xyz)
        if proj is None:
            return None, float("inf")
        err += math.hypot(proj[0] - uv[0], proj[1] - uv[1])
    return xyz, err / 2.0


def ray_point_at_z(p_mat, uv, z_m):
    u, v = float(uv[0]), float(uv[1])
    z = float(z_m)
    a = np.array(
        [
            [u * p_mat[2, 0] - p_mat[0, 0], u * p_mat[2, 1] - p_mat[0, 1]],
            [v * p_mat[2, 0] - p_mat[1, 0], v * p_mat[2, 1] - p_mat[1, 1]],
        ],
        dtype=float,
    )
    b = np.array(
        [
            -(u * p_mat[2, 2] - p_mat[0, 2]) * z - (u * p_mat[2, 3] - p_mat[0, 3]),
            -(v * p_mat[2, 2] - p_mat[1, 2]) * z - (v * p_mat[2, 3] - p_mat[1, 3]),
        ],
        dtype=float,
    )
    if abs(np.linalg.det(a)) < 1e-12:
        return None
    xy = np.linalg.solve(a, b)
    return np.array([float(xy[0]), float(xy[1]), z], dtype=float)


def ray_point_distance(p_mat, uv, xyz):
    p = np.asarray(p_mat, dtype=float)
    m = p[:, :3]
    if abs(float(np.linalg.det(m))) < 1e-12:
        return None
    origin = -np.linalg.solve(m, p[:, 3])
    direction = np.linalg.solve(m, np.array([float(uv[0]), float(uv[1]), 1.0], dtype=float))
    norm = float(np.linalg.norm(direction))
    if norm < 1e-12:
        return None
    unit = direction / norm
    rel = np.asarray(xyz, dtype=float) - origin
    perp = rel - float(np.dot(rel, unit)) * unit
    return float(np.linalg.norm(perp))


def solve_z_from_xy_and_side_uv(p_side, x_m, y_m, uv_side):
    u, v = float(uv_side[0]), float(uv_side[1])
    base = np.array([float(x_m), float(y_m), 0.0, 1.0], dtype=float)
    c = p_side @ base
    dz = p_side[:, 2]
    num = (u * dz[2] - dz[0]) * (c[0] - u * c[2]) + (v * dz[2] - dz[1]) * (c[1] - v * c[2])
    den = (u * dz[2] - dz[0]) ** 2 + (v * dz[2] - dz[1]) ** 2
    if den < 1e-12:
        return None
    z = float(num / den)
    return z

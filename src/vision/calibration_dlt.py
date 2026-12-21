import math

import cv2
import numpy as np

from vision.calibration_types import SO101Kinematics
from vision.geometry import ensure_projection_matrix, project_point


def _hartley_normalize_2d(pts):
    arr = np.asarray(pts, dtype=float)
    mean = arr.mean(axis=0)
    shifted = arr - mean
    dist = np.hypot(shifted[:, 0], shifted[:, 1]).mean()
    scale = math.sqrt(2.0) / max(float(dist), 1e-9)
    t = np.array(
        [
            [scale, 0.0, -scale * mean[0]],
            [0.0, scale, -scale * mean[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    hom = np.column_stack([arr, np.ones(len(arr), dtype=float)])
    norm = (t @ hom.T).T
    return norm[:, :2], t


def _hartley_normalize_3d(pts):
    arr = np.asarray(pts, dtype=float)
    mean = arr.mean(axis=0)
    shifted = arr - mean
    dist = np.linalg.norm(shifted, axis=1).mean()
    scale = math.sqrt(3.0) / max(float(dist), 1e-9)
    t = np.array(
        [
            [scale, 0.0, 0.0, -scale * mean[0]],
            [0.0, scale, 0.0, -scale * mean[1]],
            [0.0, 0.0, scale, -scale * mean[2]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    hom = np.column_stack([arr, np.ones(len(arr), dtype=float)])
    norm = (t @ hom.T).T
    return norm[:, :3], t


def _dlt_linear(pts_3d, pts_2d):
    n2, t2 = _hartley_normalize_2d(pts_2d)
    n3, t3 = _hartley_normalize_3d(pts_3d)
    rows = []
    for (x, y, z), (u, v) in zip(n3, n2):
        x_hom = np.array([x, y, z, 1.0], dtype=float)
        rows.append(np.concatenate([np.zeros(4), -x_hom, v * x_hom]))
        rows.append(np.concatenate([x_hom, np.zeros(4), -u * x_hom]))
    a = np.asarray(rows, dtype=float)
    _, _, vt = np.linalg.svd(a)
    p_norm = vt[-1].reshape(3, 4)
    p_mat = np.linalg.inv(t2) @ p_norm @ t3
    norm = np.linalg.norm(p_mat)
    if norm > 1e-12:
        p_mat = p_mat / norm
    return p_mat


def _reproj_residuals(p_vec, pts_3d, pts_2d):
    p_mat = p_vec.reshape(3, 4)
    hom = np.column_stack([pts_3d, np.ones(len(pts_3d), dtype=float)])
    proj = (p_mat @ hom.T).T
    denom = np.where(np.abs(proj[:, 2]) < 1e-9, 1e-9, proj[:, 2])
    uv = proj[:, :2] / denom[:, None]
    return (uv - pts_2d).reshape(-1)


def _refine_lm(p_init, pts_3d, pts_2d, max_iters=40):
    p = p_init.reshape(-1).copy()
    p = p / max(float(np.linalg.norm(p)), 1e-12)
    r = _reproj_residuals(p, pts_3d, pts_2d)
    cost = 0.5 * float(np.dot(r, r))
    lam = 1e-3
    eps = 1e-6
    for _ in range(max_iters):
        jac = np.zeros((len(r), 12), dtype=float)
        for k in range(12):
            dp = np.zeros(12, dtype=float)
            dp[k] = eps
            r_plus = _reproj_residuals(p + dp, pts_3d, pts_2d)
            jac[:, k] = (r_plus - r) / eps
        jtj = jac.T @ jac
        jtr = jac.T @ r
        diag = np.maximum(np.diag(jtj), 1e-8)
        step = -np.linalg.solve(jtj + lam * np.diag(diag), jtr)
        if float(np.linalg.norm(step)) < 1e-9:
            break
        p_new = p + step
        p_new = p_new / max(float(np.linalg.norm(p_new)), 1e-12)
        r_new = _reproj_residuals(p_new, pts_3d, pts_2d)
        cost_new = 0.5 * float(np.dot(r_new, r_new))
        if cost_new < cost:
            rel = abs(cost - cost_new) / max(cost, 1e-12)
            p, r, cost = p_new, r_new, cost_new
            lam = max(lam * 0.3, 1e-9)
            if rel < 1e-9:
                break
        else:
            lam = min(lam * 5.0, 1e6)
    return p.reshape(3, 4)


def compute_reprojection_errors(p_mat, points_3d, points_2d):
    p_arr = ensure_projection_matrix(p_mat)
    pts3 = np.asarray(points_3d, dtype=float)
    pts2 = np.asarray(points_2d, dtype=float)
    errs = []
    for xyz, uv in zip(pts3, pts2):
        proj = project_point(p_arr, xyz)
        if proj is None:
            errs.append(float("inf"))
        else:
            errs.append(float(math.hypot(proj[0] - float(uv[0]), proj[1] - float(uv[1]))))
    return np.asarray(errs, dtype=float)


def normalize_and_solve_dlt(
    points_3d,
    points_2d,
    max_outlier_frac=0.25,
    reproj_outlier_thresh_px=12.0,
):
    pts3 = np.asarray(points_3d, dtype=float)
    pts2 = np.asarray(points_2d, dtype=float)
    if pts3.ndim != 2 or pts3.shape[1] != 3:
        raise ValueError(f"points_3d must have shape (N, 3), got {pts3.shape}")
    if pts2.ndim != 2 or pts2.shape[1] != 2:
        raise ValueError(f"points_2d must have shape (N, 2), got {pts2.shape}")
    if len(pts3) != len(pts2):
        raise ValueError("points_3d and points_2d must have equal length")
    n = len(pts3)
    if n < 6:
        raise ValueError(f"need at least 6 3D-2D correspondences for DLT, got {n}")

    min_keep = max(6, int(math.ceil(n * (1.0 - float(max_outlier_frac)))))
    rng = np.random.default_rng(0)
    best_score = float("inf")
    best_p = None
    n_trials = 1 if n == 6 else 60
    for trial in range(n_trials):
        if trial == 0:
            sub = np.arange(n)
        else:
            sub = rng.choice(n, size=6, replace=False)
        try:
            p_cand = _dlt_linear(pts3[sub], pts2[sub])
            if trial == 0:
                p_cand = _refine_lm(p_cand, pts3, pts2)
        except np.linalg.LinAlgError:
            continue
        errs_cand = compute_reprojection_errors(p_cand, pts3, pts2)
        sorted_errs = np.sort(errs_cand)
        score = float(np.sum(sorted_errs[:min_keep] ** 2))
        if score < best_score:
            best_score = score
            best_p = p_cand

    p_init = best_p if best_p is not None else _dlt_linear(pts3, pts2)
    errs_init = compute_reprojection_errors(p_init, pts3, pts2)
    inlier_mask = errs_init <= float(reproj_outlier_thresh_px)
    if int(inlier_mask.sum()) < min_keep:
        order = np.argsort(errs_init)
        inlier_mask = np.zeros(n, dtype=bool)
        inlier_mask[order[:min_keep]] = True

    p_mat = _refine_lm(_dlt_linear(pts3[inlier_mask], pts2[inlier_mask]), pts3[inlier_mask], pts2[inlier_mask])
    errs = compute_reprojection_errors(p_mat, pts3, pts2)

    while int(inlier_mask.sum()) > min_keep:
        active_idx = np.where(inlier_mask)[0]
        worst_pos = int(np.argmax(errs[active_idx]))
        worst_idx = int(active_idx[worst_pos])
        if errs[worst_idx] <= float(reproj_outlier_thresh_px):
            break
        inlier_mask[worst_idx] = False
        p_mat = _refine_lm(_dlt_linear(pts3[inlier_mask], pts2[inlier_mask]), pts3[inlier_mask], pts2[inlier_mask])
        errs = compute_reprojection_errors(p_mat, pts3, pts2)

    return p_mat, inlier_mask, errs


def select_correspondences_ransac(pts3, candidates, thresh_px=15.0, trials=400, seed=0):
    rng = np.random.default_rng(seed)
    n = len(pts3)
    idxs = [i for i in range(n) if candidates and candidates[i]]
    if len(idxs) < 6:
        return None
    best = None
    for _ in range(int(trials)):
        sample = rng.choice(idxs, size=6, replace=False)
        pick_pts3 = np.asarray([pts3[i] for i in sample], dtype=float)
        pick_uv = np.asarray([candidates[i][int(rng.integers(len(candidates[i])))] for i in sample], dtype=float)
        try:
            p_cand = _dlt_linear(pick_pts3, pick_uv)
        except np.linalg.LinAlgError:
            continue
        picks = [None] * n
        errs = []
        for i in idxs:
            proj = project_point(p_cand, pts3[i])
            if proj is None:
                continue
            best_d = None
            for uv in candidates[i]:
                d = math.hypot(float(uv[0]) - float(proj[0]), float(uv[1]) - float(proj[1]))
                if best_d is None or d < best_d[0]:
                    best_d = (d, uv)
            if best_d is not None and best_d[0] <= float(thresh_px):
                picks[i] = [float(best_d[1][0]), float(best_d[1][1])]
                errs.append(best_d[0])
        inliers = len(errs)
        if inliers < 6:
            continue
        mean_err = float(np.mean(errs))
        if best is None or (inliers, -mean_err) > (best[0], -best[1]):
            best = (inliers, mean_err, picks)
    if best is None:
        return None
    return best[2]


def homography_from_params(params):
    p = [float(v) for v in params]
    return np.array([[p[0], p[1], p[2]], [p[3], p[4], p[5]], [p[6], p[7], 1.0]], dtype=float)


def apply_homography_to_projection(h_mat, p_mat):
    return np.asarray(h_mat, dtype=float) @ np.asarray(p_mat, dtype=float)


def project_arm_mask(p_mat, shape, q_deg, thickness=16, robot_model=None):
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    try:
        markers = (robot_model or SO101Kinematics.model).fk_markers(q_deg)
    except Exception:
        return mask
    chain = ["marker_shoulder", "marker_elbow", "marker_wrist", "marker_roll", "marker_fixed_jaw"]
    pts = [project_point(p_mat, markers[k]) for k in chain if k in markers]
    pts = [p for p in pts if p is not None]
    base = project_point(p_mat, (0.0, 0.0, 0.045))
    if base is not None and pts:
        pts = [base] + pts
    for a, b in zip(pts, pts[1:]):
        cv2.line(mask, (int(round(a[0])), int(round(a[1]))), (int(round(b[0])), int(round(b[1]))), 255,
                 int(thickness), cv2.LINE_AA)
    for p in pts:
        cv2.circle(mask, (int(round(p[0])), int(round(p[1]))), max(4, int(thickness) // 2), 255, -1)
    return mask


def _mask_iou(a, b):
    a = a > 0
    b = b > 0
    union = int(np.logical_or(a, b).sum())
    if union <= 0:
        return 0.0
    return float(np.logical_and(a, b).sum()) / float(union)


def ir_foreground_masks(ir_frames):
    if not ir_frames:
        return []
    stack = np.stack([np.asarray(f, dtype=np.float32) for f in ir_frames], axis=0)
    bg = np.median(stack, axis=0)
    masks = []
    for f in ir_frames:
        diff = np.abs(np.asarray(f, dtype=np.float32) - bg)
        m = (diff > 18.0).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        masks.append(m)
    return masks


def _chain_points(q_deg, robot_model):
    markers = (robot_model or SO101Kinematics.model).fk_markers(q_deg)
    chain = ["marker_shoulder", "marker_elbow", "marker_wrist", "marker_roll", "marker_fixed_jaw"]
    return [np.asarray(markers[k], dtype=float) for k in chain if k in markers]


def estimate_ir_projection(base_p, q_list, ir_frames, rgb_size=(640, 480), init_params=None,
                           max_rounds=30, tolerance_px=28.0, robot_model=None):
    p_base = ensure_projection_matrix(base_p)
    if len(ir_frames) and len(q_list) != len(ir_frames):
        raise ValueError("IR frames and poses must match one-to-one")
    masks = ir_foreground_masks(ir_frames)
    if not masks:
        return {"p_ir": None, "source": "no_ir_frames", "iou": 0.0, "accepted": False}
    h_ir, w_ir = masks[0].shape[:2]
    w_rgb, h_rgb = rgb_size
    if init_params is None:
        sx, sy = float(w_ir) / float(w_rgb), float(h_ir) / float(h_rgb)
        params = [sx, 0.0, 0.0, 0.0, sy, 0.0, 0.0, 0.0]
    else:
        params = [float(v) for v in init_params]
    samples = []
    mask_samples = []
    for q, m in zip(q_list, masks):
        pts = _chain_points(q, robot_model)
        if len(pts) < 2:
            continue
        mask_samples.append((q, m))
        dt_obs = cv2.distanceTransform((m == 0).astype(np.uint8), cv2.DIST_L2, 5)
        ys, xs = np.where(m > 0)
        if len(xs) > 4000:
            idx = np.linspace(0, len(xs) - 1, 4000).astype(int)
            ys, xs = ys[idx], xs[idx]
        samples.append((pts, dt_obs, ys, xs))
    if not samples:
        return {"p_ir": None, "source": "no_arm_samples", "iou": 0.0, "accepted": False}
    tau = float(tolerance_px)

    def score(prm):
        p_ir = apply_homography_to_projection(homography_from_params(prm), p_base)
        vals = []
        for pts, dt_obs, ys, xs in samples:
            uv = [project_point(p_ir, p) for p in pts]
            if any(u is None for u in uv):
                return 0.0
            dense = []
            for a, b in zip(uv, uv[1:]):
                for t in np.linspace(0.0, 1.0, 12):
                    dense.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
            prec = 0.0
            for u, v in dense:
                x = int(round(u))
                y = int(round(v))
                if 0 <= x < w_ir and 0 <= y < h_ir:
                    prec += max(0.0, 1.0 - float(dt_obs[y, x]) / tau)
            prec /= max(1, len(dense))
            proj = np.zeros((h_ir, w_ir), dtype=np.uint8)
            for a, b in zip(uv, uv[1:]):
                cv2.line(proj, (int(round(a[0])), int(round(a[1]))), (int(round(b[0])), int(round(b[1]))), 255,
                         int(tau), cv2.LINE_AA)
            dt_proj = cv2.distanceTransform((proj == 0).astype(np.uint8), cv2.DIST_L2, 5)
            rec = float(np.mean(np.clip(1.0 - dt_proj[ys, xs] / tau, 0.0, 1.0))) if len(xs) else 0.0
            vals.append(0.5 * prec + 0.5 * rec)
        return float(np.mean(vals)) if vals else 0.0

    best = score(params)
    init_score = best
    steps = [0.06, 0.06, 0.04 * w_ir, 0.06, 0.06, 0.04 * h_ir, 0.0005, 0.0005]
    for _ in range(int(max_rounds)):
        improved = False
        for i in range(len(params)):
            for sign in (1.0, -1.0):
                cand = list(params)
                cand[i] += sign * steps[i]
                sc = score(cand)
                if sc > best + 1e-6:
                    best = sc
                    params = cand
                    improved = True
        if not improved:
            steps = [v * 0.5 for v in steps]
            if max(steps) < 1e-6:
                break
    h_mat = homography_from_params(params)
    p_ir = apply_homography_to_projection(h_mat, p_base)
    ious = []
    for q_deg, m in mask_samples:
        proj = project_arm_mask(p_ir, (h_ir, w_ir), q_deg, thickness=max(8, int(w_ir / 40)), robot_model=robot_model)
        ious.append(_mask_iou(proj, m))
    iou = float(np.mean(ious)) if ious else 0.0
    accepted = best >= init_score + 0.05 and best >= 0.45
    return {
        "p_ir": [[float(v) for v in row] for row in p_ir],
        "h_rgb_to_ir": [[float(v) for v in row] for row in h_mat],
        "source": "sweep_silhouette" if accepted else "shared_body_approx",
        "match": round(float(best), 4),
        "init_match": round(float(init_score), 4),
        "iou": round(float(iou), 4),
        "accepted": bool(accepted),
    }

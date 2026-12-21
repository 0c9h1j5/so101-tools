import itertools
import math
from datetime import datetime, timezone

import cv2
import numpy as np

from domain.robot_model import DEFAULT_MARKER_FRAMES, DEFAULT_ROBOT_MODEL
from vision.calibration_dlt import _dlt_linear, normalize_and_solve_dlt, select_correspondences_ransac
from vision.calibration_types import (
    FINAL_FIT_NFEV,
    FRAME_COARSE_NFEV,
    FRAME_REFINE_TOP,
    FRAME_SELECTION_NFEV,
    JOINT_OFFSET_KEYS,
    KINEMATIC_FIT_JOINTS,
    KINEMATIC_OFFSET_BOUND_DEG,
    KINEMATIC_PRIOR_SCALE_DEG,
    MARKER_FRAME_CANDIDATES,
    MARKER_PRIOR_SCALE_M,
    MIN_OBS_PER_CAMERA,
    MIN_POSES_PER_CAMERA,
    MIN_SHARED_OBS,
    NON_DEFAULT_FRAME_PENALTY,
    ROBUST_SCALE_PX,
    DualCamCalibration,
    MarkerBundleResult,
    SO101Kinematics,
    _extract_uv,
    _link_frames_batch,
    _marker_boxes,
    _marker_center_m,
    compute_ray_angle_deg,
    validate_calibration,
)
from vision.geometry import triangulate_dlt


def _marker_observations(waypoint_samples):
    names = []
    obs = {"cam0": [], "cam1": []}
    for i, item in enumerate(waypoint_samples):
        for cam in ("cam0", "cam1"):
            for name, uv in (item.get("markers_" + cam) or {}).items():
                u = _extract_uv(uv)
                if name in MARKER_FRAME_CANDIDATES and u is not None:
                    if name not in names:
                        names.append(name)
                    obs[cam].append((i, name, u))
    order = list(DEFAULT_MARKER_FRAMES)
    names.sort(key=order.index)
    return names, obs


def _check_observation_coverage(obs):
    for cam in ("cam0", "cam1"):
        n = len(obs[cam])
        poses = len({i for i, _n, _u in obs[cam]})
        markers = len({n_ for _i, n_, _u in obs[cam]})
        if n < MIN_OBS_PER_CAMERA or poses < MIN_POSES_PER_CAMERA or markers < 2:
            raise ValueError(
                f"need at least {MIN_OBS_PER_CAMERA} marker observations over {MIN_POSES_PER_CAMERA} poses "
                f"and 2 markers per camera, got {cam}: obs={n} poses={poses} markers={markers}"
            )


def _project_all(P, xyz):
    hom = np.column_stack([xyz, np.ones(len(xyz), dtype=float)])
    pr = hom @ P.T
    w = np.where(np.abs(pr[:, 2]) < 1e-9, np.nan, pr[:, 2])
    return pr[:, :2] / w[:, None]


class _BundleProblem:
    def __init__(self, waypoint_samples, names, obs, model):
        self.model = model
        self.names = names
        self.obs = obs
        self.q_rows = np.asarray(
            [[float(item["joint_deg"].get(k, 0.0)) for k in (*JOINT_OFFSET_KEYS, "gripper")] for item in waypoint_samples],
            dtype=float,
        )
        self.base_offsets = np.asarray([model.joint_offset_deg[k] for k in JOINT_OFFSET_KEYS], dtype=float)
        self.fit_slots = [JOINT_OFFSET_KEYS.index(k) for k in KINEMATIC_FIT_JOINTS]
        self.midx = {cam: np.asarray([names.index(n) for _i, n, _u in obs[cam]], dtype=int) for cam in obs}
        self.pose = {cam: np.asarray([i for i, _n, _u in obs[cam]], dtype=int) for cam in obs}
        self.uv = {cam: np.asarray([u for _i, _n, u in obs[cam]], dtype=float) for cam in obs}
        self.name_of = {cam: [n for _i, n, _u in obs[cam]] for cam in obs}
        self._sel_cache = {}

    def offsets_deg(self, dq):
        off = self.base_offsets.copy()
        off[self.fit_slots] = off[self.fit_slots] + dq
        return off

    def _selection(self, cam, assign):
        key = (cam, tuple(sorted(assign.items())))
        cached = self._sel_cache.get(key)
        if cached is not None:
            return cached
        names = self.name_of[cam]
        out = {}
        for frame in set(assign.values()):
            sel = np.asarray([k for k, n in enumerate(names) if assign[n] == frame], dtype=int)
            if len(sel) > 0:
                out[frame] = sel
        self._sel_cache[key] = out
        return out

    def world_points(self, cam, assign, L, dq, frames_cache=None, sel_cache=None):
        frames = frames_cache or _link_frames_batch(self.q_rows, self.model, self.offsets_deg(dq))
        sel_by_frame = sel_cache if sel_cache is not None else self._selection(cam, assign)
        pts = np.empty((len(self.pose[cam]), 3))
        pose = self.pose[cam]
        midx = self.midx[cam]
        for frame, sel in sel_by_frame.items():
            p, r = frames[frame]
            pose_sel = pose[sel]
            pts[sel] = p[pose_sel] + np.einsum("nij,nj->ni", r[pose_sel], L[midx[sel]])
        return pts

    def fit(self, assign, dq0, keep, max_nfev, x_init=None):
        from scipy.optimize import least_squares

        box_lo, box_hi = _marker_boxes(self.model, self.names, assign)
        centers = np.clip(np.asarray([_marker_center_m(n, assign[n], self.model) for n in self.names], dtype=float), box_lo, box_hi)
        nL = 3 * len(self.names)
        nq = len(KINEMATIC_FIT_JOINTS)
        dq0 = np.asarray(dq0, dtype=float)
        sel = {cam: self._selection(cam, assign) for cam in ("cam0", "cam1")}
        if x_init is None:
            frames0 = _link_frames_batch(self.q_rows, self.model, self.offsets_deg(dq0))
            p_init = {}
            for cam in ("cam0", "cam1"):
                pts = self.world_points(cam, assign, centers, dq0, frames0, sel[cam])
                try:
                    p_init[cam] = _dlt_linear(pts[keep[cam]], self.uv[cam][keep[cam]])
                except (ValueError, np.linalg.LinAlgError):
                    p_init[cam], _, _ = normalize_and_solve_dlt(
                        pts[keep[cam]], self.uv[cam][keep[cam]], max_outlier_frac=0.3, reproj_outlier_thresh_px=60.0,
                    )
            x_init = np.concatenate([centers.ravel(), np.asarray(p_init["cam0"], dtype=float).ravel(),
                                     np.asarray(p_init["cam1"], dtype=float).ravel(), dq0])
        lo = np.concatenate([box_lo.ravel(), np.full(24, -np.inf),
                             np.full(nq, -KINEMATIC_OFFSET_BOUND_DEG)])
        hi = np.concatenate([box_hi.ravel(), np.full(24, np.inf),
                             np.full(nq, KINEMATIC_OFFSET_BOUND_DEG)])
        x_init = np.clip(x_init, lo, hi)
        frame_cache = {"key": None, "frames": None}

        def unpack(x):
            return x[:nL].reshape(-1, 3), x[nL:nL + 12].reshape(3, 4), x[nL + 12:nL + 24].reshape(3, 4), x[nL + 24:]

        def frames_for(dq):
            key = tuple(float(v) for v in dq)
            if frame_cache["key"] != key:
                frame_cache["frames"] = _link_frames_batch(self.q_rows, self.model, self.offsets_deg(dq))
                frame_cache["key"] = key
            return frame_cache["frames"]

        def resid(x):
            L, P0, P1, dq = unpack(x)
            frames = frames_for(dq)
            out = []
            for cam, P in (("cam0", P0), ("cam1", P1)):
                proj = _project_all(P, self.world_points(cam, assign, L, dq, frames, sel[cam]))
                errors = (proj - self.uv[cam])[keep[cam]]
                out.append(np.where(np.isfinite(errors), errors, 1e6).ravel())
            out.append(((L - centers) / MARKER_PRIOR_SCALE_M).ravel())
            out.append(dq / KINEMATIC_PRIOR_SCALE_DEG)
            out.append(np.asarray([100.0 * (np.linalg.norm(P0) - 1.0), 100.0 * (np.linalg.norm(P1) - 1.0)]))
            return np.concatenate(out)

        def jac(x):
            L, P0, P1, dq = unpack(x)
            frames = frames_for(dq)
            n_obs = sum(int(keep[cam].sum()) for cam in ("cam0", "cam1")) * 2
            n_rows = n_obs + nL + nq + 2
            J = np.zeros((n_rows, len(x)), dtype=float)
            row = 0
            for cam, P in (("cam0", P0), ("cam1", P1)):
                pts = self.world_points(cam, assign, L, dq, frames, sel[cam])
                hom = np.column_stack([pts, np.ones(len(pts), dtype=float)])
                pr = hom @ P.T
                valid_depth = np.abs(pr[:, 2]) >= 1e-9
                w = np.where(valid_depth, pr[:, 2], np.inf)
                u = pr[:, 0] / w
                v = pr[:, 1] / w
                keep_idx = np.where(keep[cam])[0]
                nk = len(keep_idx)
                pose_k = self.pose[cam][keep_idx]
                r_obs = np.empty((nk, 3, 3), dtype=float)
                for frame, idxs in sel[cam].items():
                    mask = np.isin(keep_idx, idxs)
                    if np.any(mask):
                        r_obs[mask] = frames[frame][1][pose_k[mask]]
                dproj_dx = np.empty((nk, 2, 3), dtype=float)
                dproj_dx[:, 0, :] = (P[0, :3][None, :] - u[keep_idx, None] * P[2, :3][None, :]) / w[keep_idx, None]
                dproj_dx[:, 1, :] = (P[1, :3][None, :] - v[keep_idx, None] * P[2, :3][None, :]) / w[keep_idx, None]
                j_l = np.einsum("nij,njk->nik", dproj_dx, r_obs)
                rows_u = row + 2 * np.arange(nk)
                rows_v = rows_u + 1
                cols_l = 3 * self.midx[cam][keep_idx]
                J[rows_u[:, None], cols_l[:, None] + np.arange(3)[None, :]] = j_l[:, 0, :]
                J[rows_v[:, None], cols_l[:, None] + np.arange(3)[None, :]] = j_l[:, 1, :]
                hom_k = hom[keep_idx]
                invw = 1.0 / w[keep_idx]
                p_col = nL if cam == "cam0" else nL + 12
                j_up = np.zeros((nk, 12), dtype=float)
                j_vp = np.zeros((nk, 12), dtype=float)
                j_up[:, 0:4] = hom_k * invw[:, None]
                j_up[:, 8:12] = -u[keep_idx, None] * hom_k * invw[:, None]
                j_vp[:, 4:8] = hom_k * invw[:, None]
                j_vp[:, 8:12] = -v[keep_idx, None] * hom_k * invw[:, None]
                J[rows_u[:, None], p_col + np.arange(12)[None, :]] = j_up
                J[rows_v[:, None], p_col + np.arange(12)[None, :]] = j_vp
                eps = 1e-4
                base_col = nL + 24
                proj_k = np.column_stack([u[keep_idx], v[keep_idx]])
                for j in range(nq):
                    dq_plus = dq.copy()
                    dq_plus[j] += eps
                    frames_plus = _link_frames_batch(self.q_rows, self.model, self.offsets_deg(dq_plus))
                    pts_plus = self.world_points(cam, assign, L, dq_plus, frames_plus, sel[cam])
                    proj_plus = _project_all(P, pts_plus)
                    dproj = (proj_plus[keep_idx] - proj_k) / eps
                    dproj = np.where(valid_depth[keep_idx, None] & np.isfinite(dproj), dproj, 0.0)
                    J[rows_u, base_col + j] = dproj[:, 0]
                    J[rows_v, base_col + j] = dproj[:, 1]
                row += 2 * nk
            J[row:row + nL, :nL] = np.eye(nL) / MARKER_PRIOR_SCALE_M
            row += nL
            J[row:row + nq, nL + 24:nL + 24 + nq] = np.eye(nq) / KINEMATIC_PRIOR_SCALE_DEG
            row += nq
            n0 = max(float(np.linalg.norm(P0)), 1e-12)
            n1 = max(float(np.linalg.norm(P1)), 1e-12)
            J[row, nL:nL + 12] = 100.0 * P0.reshape(-1) / n0
            J[row + 1, nL + 12:nL + 24] = 100.0 * P1.reshape(-1) / n1
            return J

        res = least_squares(resid, x_init, jac=jac, bounds=(lo, hi), method="trf", loss="soft_l1",
                            f_scale=ROBUST_SCALE_PX, x_scale="jac", max_nfev=int(max_nfev))
        L, P0, P1, dq = unpack(res.x)
        frames = frames_for(dq)
        errs = {cam: np.hypot(*(_project_all(P, self.world_points(cam, assign, L, dq, frames, sel[cam])) - self.uv[cam]).T)
                for cam, P in (("cam0", P0), ("cam1", P1))}
        return {"x": res.x, "cost": float(res.cost), "L": L, "P0": P0, "P1": P1, "dq": dq, "errs": errs,
                "centers": centers, "frames": frames}

    def fit_pinhole(self, assign, dq0, keep, max_nfev, camera_sizes, signs, x_init=None):
        from scipy.optimize import least_squares

        box_lo, box_hi = _marker_boxes(self.model, self.names, assign)
        centers = np.clip(np.asarray([_marker_center_m(n, assign[n], self.model) for n in self.names], dtype=float), box_lo, box_hi)
        nL = 3 * len(self.names)
        nq = len(KINEMATIC_FIT_JOINTS)
        dq0 = np.asarray(dq0, dtype=float)
        signs_arr = np.asarray(signs, dtype=float)
        sel = {cam: self._selection(cam, assign) for cam in ("cam0", "cam1")}
        w0, h0 = float(camera_sizes["cam0"][0]), float(camera_sizes["cam0"][1])
        w1, h1 = float(camera_sizes["cam1"][0]), float(camera_sizes["cam1"][1])

        def pack_p(c):
            rmat, _ = cv2.Rodrigues(np.asarray(c[3:6], dtype=float))
            kmat = np.array([[c[0], 0.0, c[1]], [0.0, c[0], c[2]], [0.0, 0.0, 1.0]], dtype=float)
            return kmat @ np.hstack([rmat, np.asarray(c[6:9], dtype=float)[:, None]])

        def init_cam(cam, pts, uv, w, h):
            best = None
            for f_init in (0.75 * w, 1.05 * w, 1.50 * w):
                k0 = np.array([[f_init, 0.0, w / 2.0], [0.0, f_init, h / 2.0], [0.0, 0.0, 1.0]], dtype=float)
                for flag in (cv2.SOLVEPNP_EPNP, cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_ITERATIVE):
                    try:
                        ok, rvec, tvec = cv2.solvePnP(
                            pts.astype(np.float64), uv.astype(np.float64), k0, None, flags=flag,
                        )
                    except cv2.error:
                        continue
                    if not ok:
                        continue
                    c = np.concatenate([[f_init, w / 2.0, h / 2.0], rvec.ravel(), tvec.ravel()])
                    p_mat = pack_p(c)
                    hom = np.column_stack([pts, np.ones(len(pts), dtype=float)])
                    pr = hom @ p_mat.T
                    if np.any(pr[:, 2] <= 0.05):
                        continue
                    rmat, _ = cv2.Rodrigues(c[3:6])
                    center = -rmat.T @ c[6:9]
                    if np.linalg.norm(center) > 2.5 or center[2] < -0.25:
                        continue
                    err = float(np.median(np.hypot(*(pr[:, :2] / pr[:, 2:3] - uv).T)))
                    if best is None or err < best[0]:
                        best = (err, c)
            if best is None:
                raise ValueError(f"pinhole initialisation failed for {cam}")
            return best[1]

        if x_init is None:
            frames0 = _link_frames_batch(self.q_rows, self.model, self.offsets_deg(dq0), signs=signs_arr)
            c_init = {}
            for cam, (w, h) in (("cam0", (w0, h0)), ("cam1", (w1, h1))):
                pts = self.world_points(cam, assign, centers, dq0, frames0, sel[cam])
                c_init[cam] = init_cam(cam, pts[keep[cam]], self.uv[cam][keep[cam]], w, h)
            x_init = np.concatenate([centers.ravel(), c_init["cam0"], c_init["cam1"], dq0])
        lo = np.concatenate([
            box_lo.ravel(),
            [0.55 * w0, 0.44 * w0, 0.44 * h0, -10.0, -10.0, -10.0, -2.5, -2.5, 0.12],
            [0.55 * w1, 0.44 * w1, 0.44 * h1, -10.0, -10.0, -10.0, -2.5, -2.5, 0.12],
            np.full(nq, -KINEMATIC_OFFSET_BOUND_DEG),
        ])
        hi = np.concatenate([
            box_hi.ravel(),
            [2.00 * w0, 0.56 * w0, 0.56 * h0, 10.0, 10.0, 10.0, 2.5, 2.5, 2.5],
            [2.00 * w1, 0.56 * w1, 0.56 * h1, 10.0, 10.0, 10.0, 2.5, 2.5, 2.5],
            np.full(nq, KINEMATIC_OFFSET_BOUND_DEG),
        ])
        x_init = np.clip(x_init, lo + 1e-6, hi - 1e-6)

        def unpack(x):
            l_mat = x[:nL].reshape(-1, 3)
            c0 = x[nL:nL + 9]
            c1 = x[nL + 9:nL + 18]
            dq = x[nL + 18:]
            return l_mat, pack_p(c0), pack_p(c1), c0, c1, dq

        def resid(x):
            l_mat, p0, p1, c0, c1, dq = unpack(x)
            frames = _link_frames_batch(self.q_rows, self.model, self.offsets_deg(dq), signs=signs_arr)
            out = []
            for cam, p_mat in (("cam0", p0), ("cam1", p1)):
                pts = self.world_points(cam, assign, l_mat, dq, frames, sel[cam])
                hom = np.column_stack([pts, np.ones(len(pts), dtype=float)])
                pr = hom @ p_mat.T
                z = np.where(pr[:, 2] < 0.05, 0.05, pr[:, 2])
                errors = (pr[:, :2] / z[:, None] - self.uv[cam])[keep[cam]]
                out.append(np.where(np.isfinite(errors), errors, 1e6).ravel())
            out.append(((l_mat - centers) / MARKER_PRIOR_SCALE_M).ravel())
            out.append(dq / KINEMATIC_PRIOR_SCALE_DEG)
            for c, (w, h) in ((c0, (w0, h0)), (c1, (w1, h1))):
                out.append(np.array([(c[1] - w / 2.0) / (0.05 * w), (c[2] - h / 2.0) / (0.05 * h)]))
            return np.concatenate(out)

        res = least_squares(resid, x_init, bounds=(lo, hi), method="trf", loss="soft_l1",
                            f_scale=ROBUST_SCALE_PX, max_nfev=int(max_nfev))
        l_mat, p0, p1, c0, c1, dq = unpack(res.x)
        frames = _link_frames_batch(self.q_rows, self.model, self.offsets_deg(dq), signs=signs_arr)
        errs = {cam: np.hypot(*(_project_all(p_mat, self.world_points(cam, assign, l_mat, dq, frames, sel[cam])) - self.uv[cam]).T)
                for cam, p_mat in (("cam0", p0), ("cam1", p1))}
        return {"x": res.x, "cost": float(res.cost), "L": l_mat, "P0": p0, "P1": p1, "dq": dq, "errs": errs,
                "centers": centers, "frames": frames, "signs": tuple(float(v) for v in signs_arr)}


def _linear_coarse_screen(problem, names, keep, iterations=4):
    model = problem.model
    dq0 = np.zeros(len(KINEMATIC_FIT_JOINTS), dtype=float)
    frames0 = _link_frames_batch(problem.q_rows, model, problem.offsets_deg(dq0))
    combos = list(itertools.product(*[MARKER_FRAME_CANDIDATES[n] for n in names]))
    results = []
    for combo in combos:
        assign = dict(zip(names, combo))
        box_lo, box_hi = _marker_boxes(model, names, assign)
        centers = np.clip(np.asarray([_marker_center_m(n, assign[n], model) for n in names], dtype=float), box_lo, box_hi)
        L = centers.copy()
        sel = {cam: problem._selection(cam, assign) for cam in ("cam0", "cam1")}
        P = None
        ok = True
        for _ in range(int(iterations)):
            new_p = {}
            for cam in ("cam0", "cam1"):
                pts = problem.world_points(cam, assign, L, dq0, frames0, sel[cam])
                try:
                    new_p[cam] = _dlt_linear(pts[keep[cam]], problem.uv[cam][keep[cam]])
                except (ValueError, np.linalg.LinAlgError):
                    ok = False
                    break
            if not ok:
                break
            P = new_p
            new_l = np.zeros_like(L)
            for mi, name in enumerate(names):
                rows = []
                rhs = []
                for cam in ("cam0", "cam1"):
                    pc = P[cam]
                    idx = np.where(problem.midx[cam] == mi)[0]
                    if len(idx) == 0:
                        continue
                    idx = idx[keep[cam][idx]]
                    if len(idx) == 0:
                        continue
                    poses = problem.pose[cam][idx]
                    frame = assign[name]
                    p_frame, r_frame = frames0[frame]
                    p_obs = p_frame[poses]
                    r_obs = r_frame[poses]
                    uv = problem.uv[cam][idx]
                    a_u = uv[:, 0, None] * pc[2][None, :] - pc[0][None, :]
                    a_v = uv[:, 1, None] * pc[2][None, :] - pc[1][None, :]
                    for a_mat in (a_u, a_v):
                        coef3 = a_mat[:, :3]
                        const = a_mat[:, 3]
                        rows.append(np.einsum("ni,nij->nj", coef3, r_obs))
                        rhs.append(-(np.einsum("ni,ni->n", coef3, p_obs) + const))
                if not rows:
                    new_l[mi] = L[mi]
                    continue
                a_all = np.vstack(rows)
                b_all = np.concatenate(rhs)
                sol, *_ = np.linalg.lstsq(a_all, b_all, rcond=None)
                new_l[mi] = np.clip(sol, box_lo[mi], box_hi[mi])
            L = new_l
        if not ok:
            continue
        cost = 0.0
        for cam in ("cam0", "cam1"):
            pts = problem.world_points(cam, assign, L, dq0, frames0, sel[cam])
            errs = np.hypot(*(_project_all(P[cam], pts) - problem.uv[cam]).T)
            cost += float(np.sum(2.0 * ROBUST_SCALE_PX ** 2 * (np.sqrt(1.0 + (errs / ROBUST_SCALE_PX) ** 2) - 1.0)))
        penalty = NON_DEFAULT_FRAME_PENALTY * sum(1 for n in names if assign[n] != model.marker_frames[n])
        results.append({"cost": cost, "assign": assign, "score": cost + penalty})
    results.sort(key=lambda r: r["score"])
    return results


def calibrate_markers_joint(waypoint_samples, max_nfev=FINAL_FIT_NFEV, inlier_px=8.0, robot_model=None, camera_sizes=None):
    model = robot_model or SO101Kinematics.model
    names, obs = _marker_observations(waypoint_samples)
    _check_observation_coverage(obs)
    problem = _BundleProblem(waypoint_samples, names, obs, model)
    keep = {cam: np.ones(len(obs[cam]), dtype=bool) for cam in ("cam0", "cam1")}
    use_pinhole = (
        isinstance(camera_sizes, dict)
        and "cam0" in camera_sizes and "cam1" in camera_sizes
        and all(len(camera_sizes[c]) == 2 and min(camera_sizes[c]) > 0 for c in ("cam0", "cam1"))
    )

    search = []
    if use_pinhole:
        base_assign = {name: model.marker_frames[name] for name in names}
        base_shoulder = dict(base_assign)
        if "marker_shoulder" in base_shoulder:
            base_shoulder["marker_shoulder"] = "base"
        if "marker_elbow" in base_shoulder:
            base_shoulder["marker_elbow"] = "ua"
        if "marker_wrist" in base_shoulder:
            base_shoulder["marker_wrist"] = "fa"
        if "marker_roll" in base_shoulder:
            base_shoulder["marker_roll"] = "wr"
        candidates = [base_shoulder]
        if base_assign != base_shoulder:
            candidates.append(base_assign)
        sign_candidates = [
            (1.0, 1.0, 1.0, 1.0, 1.0),
            (-1.0, 1.0, 1.0, 1.0, -1.0),
        ]
        dq_seeds = (np.zeros(len(KINEMATIC_FIT_JOINTS)), np.array([-80.0, 65.0, -60.0]))
        best = None
        for assign_cand in candidates:
            for s_vec in sign_candidates:
                for dq_seed in dq_seeds:
                    try:
                        fit = problem.fit_pinhole(assign_cand, dq_seed, keep, FRAME_COARSE_NFEV, camera_sizes, s_vec)
                    except (ValueError, np.linalg.LinAlgError):
                        continue
                    penalty = NON_DEFAULT_FRAME_PENALTY * sum(1 for n in names if assign_cand[n] != model.marker_frames[n])
                    fit["score"] = fit["cost"] + penalty
                    fit["assign"] = assign_cand
                    search.append({"frames": dict(assign_cand), "signs": list(s_vec), "cost": round(fit["cost"], 2),
                                   "dq": [round(float(v), 1) for v in fit["dq"]]})
                    if best is None or fit["score"] < best["score"]:
                        best = fit
        if best is None or best["cost"] > 800.0:
            for s_vec in ((-1.0, 1.0, 1.0, 1.0, 1.0), (1.0, 1.0, 1.0, 1.0, -1.0)):
                for dq_seed in dq_seeds:
                    try:
                        fit = problem.fit_pinhole(base_shoulder, dq_seed, keep, FRAME_COARSE_NFEV, camera_sizes, s_vec)
                    except (ValueError, np.linalg.LinAlgError):
                        continue
                    penalty = NON_DEFAULT_FRAME_PENALTY * sum(1 for n in names if base_shoulder[n] != model.marker_frames[n])
                    fit["score"] = fit["cost"] + penalty
                    fit["assign"] = base_shoulder
                    if best is None or fit["score"] < best["score"]:
                        best = fit
        if best is None:
            raise ValueError("pinhole marker bundle adjustment could not refine any assignment")
        assign = best["assign"]
        best_signs = best["signs"]
        fit = problem.fit_pinhole(assign, best["dq"], keep, max_nfev, camera_sizes, best_signs, x_init=best["x"])
        for _round in range(4):
            new_keep = {cam: fit["errs"][cam] <= 2.0 * float(inlier_px) for cam in keep}
            if all(np.array_equal(new_keep[c], keep[c]) for c in keep):
                break
            for cam in keep:
                if int(new_keep[cam].sum()) < MIN_OBS_PER_CAMERA:
                    raise ValueError(
                        f"{cam} has only {int(new_keep[cam].sum())} observations within {2.0 * float(inlier_px):.1f}px "
                        f"of the fitted projection (need {MIN_OBS_PER_CAMERA})"
                    )
            keep = new_keep
            fit = problem.fit_pinhole(assign, fit["dq"], keep, max_nfev, camera_sizes, best_signs, x_init=fit["x"])
        joint_sign_out = {k: float(best_signs[i]) for i, k in enumerate(JOINT_OFFSET_KEYS)}
    else:
        coarse = _linear_coarse_screen(problem, names, keep)
        if not coarse:
            raise ValueError("marker bundle adjustment could not initialise any marker-frame assignment")
        best = None
        finalists = coarse[:FRAME_REFINE_TOP]
        seeded = {name: model.marker_frames[name] for name in names}
        if all(cand["assign"] != seeded for cand in finalists):
            finalists.append({"assign": seeded})
        for cand in finalists:
            assign_cand = cand["assign"]
            try:
                fit = problem.fit(assign_cand, np.zeros(len(KINEMATIC_FIT_JOINTS)), keep, FRAME_SELECTION_NFEV)
            except (ValueError, np.linalg.LinAlgError):
                continue
            penalty = NON_DEFAULT_FRAME_PENALTY * sum(1 for n in names if assign_cand[n] != model.marker_frames[n])
            fit["score"] = fit["cost"] + penalty
            fit["assign"] = assign_cand
            search.append({"frames": dict(assign_cand), "cost": round(fit["cost"], 2), "dq": [round(float(v), 1) for v in fit["dq"]]})
            if best is None or fit["score"] < best["score"]:
                best = fit
        if best is None:
            raise ValueError("marker bundle adjustment could not refine any marker-frame assignment")
        assign = best["assign"]
        fit = problem.fit(assign, best["dq"], keep, max_nfev, x_init=best["x"])
        for _round in range(4):
            new_keep = {cam: fit["errs"][cam] <= 2.0 * float(inlier_px) for cam in keep}
            if all(np.array_equal(new_keep[c], keep[c]) for c in keep):
                break
            for cam in keep:
                if int(new_keep[cam].sum()) < MIN_OBS_PER_CAMERA:
                    raise ValueError(
                        f"{cam} has only {int(new_keep[cam].sum())} observations within {2.0 * float(inlier_px):.1f}px "
                        f"of the fitted projection (need {MIN_OBS_PER_CAMERA})"
                    )
            keep = new_keep
            fit = problem.fit(assign, fit["dq"], keep, max_nfev, x_init=fit["x"])
        joint_sign_out = None

    errs = fit["errs"]
    L, P0, P1 = fit["L"], fit["P0"], fit["P1"]
    errors_px = {cam: [float(v) for v in errs[cam][keep[cam]]] for cam in errs}
    rejected = {cam: [{"pose": int(obs[cam][k][0]), "marker": obs[cam][k][1], "err_px": round(float(errs[cam][k]), 1)}
                      for k in np.where(~keep[cam])[0]] for cam in errs}
    frames = fit["frames"]
    kept_pairs = {cam: {(obs[cam][k][0], obs[cam][k][1]): obs[cam][k][2] for k in np.where(keep[cam])[0]} for cam in errs}
    triang = []
    for (i, n), u0 in kept_pairs["cam0"].items():
        u1 = kept_pairs["cam1"].get((i, n))
        if u1 is None:
            continue
        xyz_est, _ = triangulate_dlt(P0, u0, P1, u1)
        if xyz_est is None:
            raise ValueError("shared inlier could not be triangulated")
        p, r = frames[assign[n]]
        k = names.index(n)
        triang.append(float(np.linalg.norm(xyz_est - (p[i] + r[i] @ L[k])) * 1000.0))
    if len(triang) < MIN_SHARED_OBS:
        raise ValueError(
            f"need at least {MIN_SHARED_OBS} marker observations seen by both cameras at the same pose, got {len(triang)}"
        )
    joint_offsets = {k: float(problem.offsets_deg(fit["dq"])[JOINT_OFFSET_KEYS.index(k)]) for k in JOINT_OFFSET_KEYS}
    return MarkerBundleResult(
        p_cam0=P0,
        p_cam1=P1,
        errors_px=errors_px,
        inlier_counts={cam: int(keep[cam].sum()) for cam in keep},
        observation_counts={cam: len(obs[cam]) for cam in obs},
        rejected=rejected,
        triang_mm=triang,
        offsets_m={n: [float(v) for v in L[names.index(n)]] for n in names},
        model_offsets_m={n: [float(v) for v in fit["centers"][names.index(n)]] for n in names},
        marker_frames={n: assign[n] for n in names},
        joint_offset_deg=joint_offsets,
        frame_search=sorted(search, key=lambda r: r["cost"])[:6],
        joint_sign=joint_sign_out,
    )


def calibrate_dual_cameras_multijoint(
    waypoint_samples,
    cam0_index=0,
    cam0_name="cam0",
    cam1_index=1,
    cam1_name="cam1",
    backend="DSHOW",
    desk_z_m=0.0,
    max_outlier_frac=0.25,
    reproj_outlier_thresh_px=4.0,
    robot_model=None,
    camera_sizes=None,
):
    for cam_key, cand_key in (("markers_cam0", "candidates_cam0"), ("markers_cam1", "candidates_cam1")):
        if any(any(k != "yellow_tip" for k in (item.get(cam_key) or {})) for item in waypoint_samples):
            continue
        pts3_c, cands_c = [], []
        for item in waypoint_samples:
            fk_map = item.get("markers_3d_m") or {}
            xyz = fk_map.get("yellow_tip")
            if xyz is None:
                xyz = (robot_model or SO101Kinematics.model).fk_yellow_tip(item["joint_deg"])
            cand_list = item.get(cand_key) or []
            if xyz is None or not cand_list:
                pts3_c.append(None)
                cands_c.append([])
                continue
            pts3_c.append([float(v) for v in xyz])
            cands_c.append([[float(u[0]), float(u[1])] for u in cand_list])
        valid = [(i, p, c) for i, (p, c) in enumerate(zip(pts3_c, cands_c)) if p is not None and c]
        if sum(1 for _i, _p, c in valid if len(c) > 1) >= 2 and len(valid) >= 6:
            picks = select_correspondences_ransac([p for _i, p, _c in valid], [c for _i, _p, c in valid])
            if picks is not None:
                for (i, _, _), uv in zip(valid, picks, strict=True):
                    markers = waypoint_samples[i].setdefault(cam_key, {})
                    if uv is not None:
                        markers["yellow_tip"] = {"uv": [float(uv[0]), float(uv[1])]}
                    elif "yellow_tip" in markers:
                        markers.pop("yellow_tip", None)

    has_markers = any(
        any(k != "yellow_tip" for k in (item.get("markers_cam0") or {}))
        or any(k != "yellow_tip" for k in (item.get("markers_cam1") or {}))
        for item in waypoint_samples
    )
    if has_markers:
        bundle = calibrate_markers_joint(
            waypoint_samples, inlier_px=max(float(reproj_outlier_thresh_px), 4.0),
            robot_model=robot_model, camera_sizes=camera_sizes,
        )
        e0 = np.asarray(bundle.errors_px["cam0"], dtype=float)
        e1 = np.asarray(bundle.errors_px["cam1"], dtype=float)
        triang_arr = np.asarray(bundle.triang_mm, dtype=float)
        cal = DualCamCalibration(
            cam0_index=int(cam0_index),
            cam0_name=str(cam0_name),
            cam1_index=int(cam1_index),
            cam1_name=str(cam1_name),
            backend=str(backend),
            p_cam0=[[float(v) for v in row] for row in bundle.p_cam0],
            p_cam1=[[float(v) for v in row] for row in bundle.p_cam1],
            mean_reproj_err_px_cam0=round(float(np.mean(e0)), 3),
            max_reproj_err_px_cam0=round(float(np.max(e0)), 3),
            mean_reproj_err_px_cam1=round(float(np.mean(e1)), 3),
            max_reproj_err_px_cam1=round(float(np.max(e1)), 3),
            mean_triang_err_mm=round(float(np.mean(triang_arr)), 3),
            max_triang_err_mm=round(float(np.max(triang_arr)), 3),
            num_samples=int(sum(bundle.observation_counts.values())),
            used_samples=int(sum(bundle.inlier_counts.values())),
            desk_z_m=float(desk_z_m),
            created_at_iso=datetime.now(timezone.utc).isoformat(),
            ray_angle_deg=compute_ray_angle_deg(bundle.p_cam0, bundle.p_cam1),
            marker_offsets_m=bundle.offsets_m,
            model_marker_offsets_m=bundle.model_offsets_m,
            marker_frames=bundle.marker_frames,
            joint_offset_deg=bundle.joint_offset_deg,
            joint_sign=bundle.joint_sign,
            shoulder_x_m=(float(robot_model.shoulder_x_m)
                          if robot_model is not None and abs(float(robot_model.shoulder_x_m) - float(DEFAULT_ROBOT_MODEL.shoulder_x_m)) > 1e-6
                          else None),
            wrist_m=(float(robot_model.wrist_m)
                     if robot_model is not None and abs(float(robot_model.wrist_m) - float(DEFAULT_ROBOT_MODEL.wrist_m)) > 1e-6
                     else None),
            observation_counts=dict(bundle.observation_counts),
            inlier_counts=dict(bundle.inlier_counts),
            shared_observations=len(bundle.triang_mm),
            p90_reproj_err_px_cam0=round(float(np.percentile(e0, 90)), 3),
            p90_reproj_err_px_cam1=round(float(np.percentile(e1, 90)), 3),
            p90_triang_err_mm=round(float(np.percentile(triang_arr, 90)), 3),
        )
        validate_calibration(cal, max_reproj_px=math.inf, max_triang_mm=math.inf)
        return cal

    pts3_0, uv0_list, keys_0 = [], [], []
    pts3_1, uv1_list, keys_1 = [], [], []
    common_map = {}

    for wp_idx, item in enumerate(waypoint_samples):
        q_deg = item["joint_deg"]
        fk_map = item.get("markers_3d_m") or {
            "yellow_tip": (robot_model or SO101Kinematics.model).fk_yellow_tip(q_deg)
        }
        m0 = item.get("markers_cam0") or {}
        m1 = item.get("markers_cam1") or {}
        for name, xyz in fk_map.items():
            xyz_list = [float(xyz[0]), float(xyz[1]), float(xyz[2])]
            u0 = _extract_uv(m0.get(name))
            u1 = _extract_uv(m1.get(name))
            key = (wp_idx, name)
            if u0 is not None:
                pts3_0.append(xyz_list)
                uv0_list.append(u0)
                keys_0.append(key)
            if u1 is not None:
                pts3_1.append(xyz_list)
                uv1_list.append(u1)
                keys_1.append(key)
            if u0 is not None and u1 is not None:
                common_map[key] = (xyz_list, u0, u1)

    if len(pts3_0) < 6 or len(pts3_1) < 6:
        raise ValueError(
            f"need at least 6 3D-2D correspondences per camera, got cam0={len(pts3_0)} cam1={len(pts3_1)}"
        )

    arr3_0 = np.asarray(pts3_0, dtype=float)
    arr2_0 = np.asarray(uv0_list, dtype=float)
    arr3_1 = np.asarray(pts3_1, dtype=float)
    arr2_1 = np.asarray(uv1_list, dtype=float)

    p0, in0, err0 = normalize_and_solve_dlt(
        arr3_0,
        arr2_0,
        max_outlier_frac=max_outlier_frac,
        reproj_outlier_thresh_px=reproj_outlier_thresh_px,
    )
    p1, in1, err1 = normalize_and_solve_dlt(
        arr3_1,
        arr2_1,
        max_outlier_frac=max_outlier_frac,
        reproj_outlier_thresh_px=reproj_outlier_thresh_px,
    )

    inlier_keys_0 = {k for k, ok in zip(keys_0, in0) if ok}
    inlier_keys_1 = {k for k, ok in zip(keys_1, in1) if ok}
    common_inliers = [k for k in common_map if k in inlier_keys_0 and k in inlier_keys_1]
    if not common_inliers:
        raise ValueError("no shared stereo inlier observations")

    triang_errs_mm = []
    for k in common_inliers:
        xyz_list, u0, u1 = common_map[k]
        xyz_est, _ = triangulate_dlt(p0, u0, p1, u1)
        if xyz_est is None:
            triang_errs_mm.append(float("inf"))
        else:
            triang_errs_mm.append(float(np.linalg.norm(xyz_est - np.asarray(xyz_list, dtype=float)) * 1000.0))

    err0_used = err0[in0] if int(in0.sum()) >= 6 else err0
    err1_used = err1[in1] if int(in1.sum()) >= 6 else err1
    triang_arr = np.asarray(triang_errs_mm, dtype=float)
    total_corr = len(pts3_0) + len(pts3_1)
    used_corr = int(in0.sum()) + int(in1.sum())

    cal = DualCamCalibration(
        cam0_index=int(cam0_index),
        cam0_name=str(cam0_name),
        cam1_index=int(cam1_index),
        cam1_name=str(cam1_name),
        backend=str(backend),
        p_cam0=[[float(v) for v in row] for row in p0],
        p_cam1=[[float(v) for v in row] for row in p1],
        mean_reproj_err_px_cam0=round(float(np.mean(err0_used)), 3),
        max_reproj_err_px_cam0=round(float(np.max(err0_used)), 3),
        mean_reproj_err_px_cam1=round(float(np.mean(err1_used)), 3),
        max_reproj_err_px_cam1=round(float(np.max(err1_used)), 3),
        mean_triang_err_mm=round(float(np.mean(triang_arr)), 3),
        max_triang_err_mm=round(float(np.max(triang_arr)), 3),
        num_samples=int(total_corr),
        used_samples=int(used_corr),
        desk_z_m=float(desk_z_m),
        created_at_iso=datetime.now(timezone.utc).isoformat(),
        ray_angle_deg=compute_ray_angle_deg(p0, p1),
        observation_counts={"cam0": len(keys_0), "cam1": len(keys_1)},
        inlier_counts={"cam0": int(in0.sum()), "cam1": int(in1.sum())},
        shared_observations=len(common_inliers),
        p90_reproj_err_px_cam0=round(float(np.percentile(err0_used, 90)), 3),
        p90_reproj_err_px_cam1=round(float(np.percentile(err1_used, 90)), 3),
        p90_triang_err_mm=round(float(np.percentile(triang_arr, 90)), 3),
    )
    validate_calibration(cal, max_reproj_px=math.inf, max_triang_mm=math.inf)
    return cal

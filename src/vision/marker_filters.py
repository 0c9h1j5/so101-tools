import math

import numpy as np

CAMERA_KEYS = (("cam0", "markers_cam0"), ("cam1", "markers_cam1"))


def _uv(entry):
    if isinstance(entry, dict):
        entry = entry.get("uv")
    if entry is None or len(entry) != 2:
        return None
    return float(entry[0]), float(entry[1])


def stable_detections(detections_per_frame, tol_px=2.0, min_frames=2):
    if not detections_per_frame:
        return {}
    names = set()
    for dets in detections_per_frame:
        names.update(dets or {})
    out = {}
    for name in names:
        hits = [d[name] for d in detections_per_frame if d and name in d and _uv(d[name]) is not None]
        if len(hits) < int(min_frames):
            continue
        pts = np.asarray([_uv(h) for h in hits], dtype=float)
        med = np.median(pts, axis=0)
        close = np.hypot(pts[:, 0] - med[0], pts[:, 1] - med[1]) <= float(tol_px)
        if int(close.sum()) < int(min_frames):
            continue
        keep = [h for h, ok in zip(hits, close) if ok]
        centre = np.median(pts[close], axis=0)
        merged = dict(keep[0])
        merged["uv"] = [float(centre[0]), float(centre[1])]
        merged["frames_seen"] = int(close.sum())
        out[name] = merged
    return out


def reject_static_markers(samples, static_px=3.0, min_obs=3, min_fk_spread_m=0.02, static_frac=0.7, candidate_points=None):
    removed = {"cam0": {}, "cam1": {}}
    for cam, key in CAMERA_KEYS:
        names = set()
        for item in samples:
            names.update((item.get(key) or {}).keys())
        for name in sorted(names):
            obs = []
            for idx, item in enumerate(samples):
                uv = _uv((item.get(key) or {}).get(name))
                if uv is None:
                    continue
                if candidate_points is not None:
                    points = candidate_points(item, name)
                    if points is None:
                        continue
                    xyz = np.asarray(points, dtype=float)
                else:
                    raw = (item.get("markers_3d_m") or {}).get(name)
                    if raw is None:
                        continue
                    xyz = np.asarray(raw, dtype=float)[None, :]
                if xyz.ndim == 2 and xyz.shape[1] == 3 and xyz.size and np.all(np.isfinite(xyz)):
                    obs.append((idx, uv, xyz))
            if len(obs) < int(min_obs):
                continue
            uvs = np.asarray([o[1] for o in obs], dtype=float)
            med = np.median(uvs, axis=0)
            near = np.hypot(uvs[:, 0] - med[0], uvs[:, 1] - med[1]) <= float(static_px)
            if float(near.sum()) / len(obs) < float(static_frac) or int(near.sum()) < int(min_obs):
                continue
            pts = np.asarray([o[2] for o, n in zip(obs, near) if n], dtype=float)
            spread = float(min(np.linalg.norm(pts[:, k].max(axis=0) - pts[:, k].min(axis=0)) for k in range(pts.shape[1])))
            if spread < float(min_fk_spread_m):
                continue
            dropped = []
            for (idx, _uv_o, _xyz), n in zip(obs, near):
                if n:
                    samples[idx][key].pop(name, None)
                    dropped.append(idx)
            removed[cam][name] = {"poses": dropped, "uv_px": [float(med[0]), float(med[1])], "fk_spread_m": round(spread, 4)}
    return removed


def prune_sparse_markers(samples, min_obs=3):
    removed = {"cam0": {}, "cam1": {}}
    for cam, key in CAMERA_KEYS:
        counts = {}
        for item in samples:
            for name, entry in (item.get(key) or {}).items():
                if _uv(entry) is not None:
                    counts[name] = counts.get(name, 0) + 1
        for name, n in counts.items():
            if n >= int(min_obs):
                continue
            for item in samples:
                (item.get(key) or {}).pop(name, None)
            removed[cam][name] = int(n)
    return removed


def marker_observation_counts(samples):
    out = {}
    for cam, key in CAMERA_KEYS:
        counts = {}
        for item in samples:
            for name, entry in (item.get(key) or {}).items():
                if _uv(entry) is not None:
                    counts[name] = counts.get(name, 0) + 1
        out[cam] = counts
    return out


def max_offset_norm_m(offsets, model_offsets):
    worst = 0.0
    for name, vec in offsets.items():
        base = model_offsets.get(name)
        if base is None:
            continue
        worst = max(worst, math.dist(vec, base))
    return worst

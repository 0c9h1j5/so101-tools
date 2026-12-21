import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

JOINT_ORDER = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

JOINT_SHORT = {
    "shoulder_pan": "P",
    "shoulder_lift": "S",
    "elbow_flex": "E",
    "wrist_flex": "W",
    "wrist_roll": "R",
    "gripper": "G",
}

@dataclass
class ServoCandidate:
    uv: tuple
    bbox: tuple
    area_px: int
    aspect: float
    rectangularity: float
    solidity: float
    contrast: float
    arm_adjacency: float
    link_components: int
    score: float
    verified: bool = False
    chain_id: int = -1
    order_index: int = -1

@dataclass
class TrackedJoint:
    track_id: int
    uv: tuple
    bbox: tuple
    state: str
    confirmed_frames: int
    missed_frames: int
    score: float
    verified: bool
    two_view_ok: bool = False
    order_index: int = -1
    label: str = ""

@dataclass
class GripperTip:
    name: str
    uv: tuple
    confidence: float
    status: str
    color: str
    area_px: int = 0

@dataclass
class MarkerlessView:
    camera: str
    frame_size: tuple
    candidates: list = field(default_factory=list)
    rejected: list = field(default_factory=list)
    joints: list = field(default_factory=list)
    confirmed_count: int = 0
    candidate_count: int = 0
    estimated_count: int = 0
    unconfirmed_count: int = 0
    missing_labels: list = field(default_factory=list)
    status: str = ""
    reason: str = ""
    arm_pixels: int = 0
    two_view: str = "uncalibrated"
    fixed_tip: object = None
    moving_tip: object = None
    tip_midpoint: tuple = None
    tip_distance_px: float = None
    joint_points: dict = field(default_factory=dict)
    timestamp_ns: int = 0

@dataclass
class MarkerlessPair:
    views: dict = field(default_factory=dict)
    two_view_checked: bool = False
    status: str = ""

def _odd(v, lo=5):
    v = int(v)
    if v % 2 == 0:
        v += 1
    return max(lo, v)

def detect_arm_material_mask(frame_bgr):
    img = np.asarray(frame_bgr)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1].astype(np.int16)
    v = hsv[:, :, 2].astype(np.int16)
    h, w = img.shape[:2]
    med_v = float(np.median(v))
    v_min = max(45.0, med_v * 0.45)
    colored = ((s > 70) & (v > v_min)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    colored = cv2.morphologyEx(colored, cv2.MORPH_OPEN, k)
    colored = cv2.morphologyEx(colored, cv2.MORPH_CLOSE, k)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(colored, 8)
    clean = np.zeros_like(colored)
    min_area = max(30, int(0.0006 * h * w))
    max_area = int(0.06 * h * w)
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if y <= 1 or x <= 1 or x + bw >= w - 1:
            continue
        clean[labels == i] = 255
    return clean

def _ring_mask(shape, bbox, inner_scale=0.15, outer_scale=1.15):
    h, w = shape[:2]
    x, y, bw, bh = bbox
    cx, cy = x + bw / 2.0, y + bh / 2.0
    size = max(bw, bh)
    r_out = max(6.0, size * outer_scale)
    r_in = max(1.0, size * inner_scale)
    yy, xx = np.ogrid[:h, :w]
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    ring = (dist2 <= r_out * r_out) & (dist2 >= r_in * r_in)
    box = np.zeros((h, w), dtype=bool)
    box[max(0, y - 1) : min(h, y + bh + 1), max(0, x - 1) : min(w, x + bw + 1)] = True
    return (ring & ~box).astype(np.uint8) * 255

def _candidate_from_mask(mask, gray, contrast, arm_mask, bbox, stats_area, threshold):
    h, w = mask.shape[:2]
    x, y, bw, bh = bbox
    comp = mask[y : y + bh, x : x + bw]
    ys, xs = np.where(comp > 0)
    if len(xs) == 0:
        return None
    pts = np.column_stack([xs + x, ys + y]).astype(np.float32)
    rect = cv2.minAreaRect(pts)
    rw, rh = rect[1]
    long_s = max(float(rw), float(rh), 1.0)
    short_s = max(min(float(rw), float(rh)), 1.0)
    aspect = long_s / short_s
    rectangularity = float(stats_area) / max(1.0, long_s * short_s)
    hull = cv2.convexHull(pts.astype(np.int32))
    hull_area = float(cv2.contourArea(hull))
    solidity = float(stats_area) / max(1.0, hull_area)
    cvals = contrast[ys + y, xs + x].astype(float)
    mean_contrast = float(np.mean(cvals))
    ring = _ring_mask((h, w), (x, y, bw, bh))
    ring_pixels = int((ring > 0).sum())
    if ring_pixels <= 0:
        arm_adj = 0.0
        n_link = 0
    else:
        arm_hit = (arm_mask > 0) & (ring > 0)
        arm_adj = float(arm_hit.sum()) / float(ring_pixels)
        n, labels, st, _ = cv2.connectedComponentsWithStats(arm_mask, 8)
        touching = set()
        for i in range(1, n):
            comp_mask = labels == i
            if np.any(comp_mask & arm_hit):
                touching.add(i)
        n_link = len(touching)
    aspect_score = max(0.0, 1.0 - max(0.0, aspect - 1.0) / 2.0)
    contrast_score = min(1.0, mean_contrast / max(1.0, 2.5 * threshold))
    adjacency_score = min(1.0, arm_adj / 0.18)
    link_score = min(1.0, n_link / 2.0)
    score = (
        0.25 * rectangularity
        + 0.20 * solidity
        + 0.20 * aspect_score
        + 0.15 * adjacency_score
        + 0.10 * link_score
        + 0.10 * contrast_score
    )
    cu = float(np.mean(xs + x))
    cv = float(np.mean(ys + y))
    verified = bool(arm_adj >= 0.06 and n_link >= 1 and rectangularity >= 0.45 and solidity >= 0.70 and aspect <= 3.0)
    return ServoCandidate(
        uv=(cu, cv),
        bbox=(int(x), int(y), int(bw), int(bh)),
        area_px=int(stats_area),
        aspect=round(aspect, 2),
        rectangularity=round(rectangularity, 3),
        solidity=round(solidity, 3),
        contrast=round(mean_contrast, 1),
        arm_adjacency=round(arm_adj, 3),
        link_components=int(n_link),
        score=round(score, 3),
        verified=verified,
    )

def detect_servo_candidates(frame_bgr, arm_mask=None):
    img = np.asarray(frame_bgr)
    h, w = img.shape[:2]
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if arm_mask is None:
        arm_mask = detect_arm_material_mask(img)
    k = _odd(min(h, w) // 8, 21)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    contrast = bg.astype(np.int16) - gray.astype(np.int16)
    p = float(np.percentile(contrast, 97.5))
    thr = max(8.0, p * 0.30)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    dark = ((contrast > thr) & (sat < 130) & (val < 120)).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    min_area = max(60, int(0.0003 * h * w))
    max_area = int(0.06 * h * w)
    verified, rejected = [], []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if bw <= 0 or bh <= 0:
            continue
        if bw > 0.45 * w or bh > 0.45 * h:
            continue
        comp_mask = np.where(labels == i, 255, 0).astype(np.uint8)
        cand = _candidate_from_mask(comp_mask, gray, contrast, arm_mask, (x, y, bw, bh), area, thr)
        if cand is None:
            continue
        if cand.aspect > 3.2 or cand.rectangularity < 0.40 or cand.solidity < 0.62:
            rejected.append(cand)
            continue
        if cand.verified:
            verified.append(cand)
        else:
            rejected.append(cand)
    verified.sort(key=lambda c: c.score, reverse=True)
    return verified, rejected, arm_mask, float(thr)

def _chain_candidates(cands, arm_mask, frame_shape):
    if not cands:
        return []
    h, w = frame_shape[:2]
    n = len(cands)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    link_frac = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            p0 = np.array(cands[i].uv, dtype=float)
            p1 = np.array(cands[j].uv, dtype=float)
            dist = float(np.linalg.norm(p1 - p0))
            if dist < 8.0 or dist > 0.6 * min(h, w):
                continue
            samples = max(8, int(dist))
            xs = np.clip(np.rint(np.linspace(p0[0], p1[0], samples)).astype(int), 0, w - 1)
            ys = np.clip(np.rint(np.linspace(p0[1], p1[1], samples)).astype(int), 0, h - 1)
            frac = float(np.mean(arm_mask[ys, xs] > 0))
            link_frac[i, j] = link_frac[j, i] = frac
            if frac >= 0.25:
                union(i, j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    best = []
    for g in groups.values():
        if len(g) > len(best):
            best = g
    if len(best) == 1:
        idx = best[0]
        cands[idx].chain_id = 0
        cands[idx].order_index = 0
        return [cands[idx]]
    sub = [cands[i] for i in best]
    edges = []
    for a in range(len(best)):
        for b in range(a + 1, len(best)):
            i, j = best[a], best[b]
            edges.append((link_frac[i, j], a, b))
    edges.sort(reverse=True)
    adj = {a: [] for a in range(len(best))}
    used = set()
    for frac, a, b in edges:
        if (a, b) in used:
            continue
        adj[a].append((b, frac))
        adj[b].append((a, frac))
        used.add((a, b))
    for a in range(len(best)):
        if len(adj[a]) > 2:
            adj[a].sort(key=lambda t: -t[1])
            adj[a] = adj[a][:2]
    def edge_dist_to_border(c):
        x, y, bw, bh = c.bbox
        return float(min(x, y, w - (x + bw), h - (y + bh)))
    ends = [a for a in range(len(best)) if len(adj[a]) <= 1]
    if not ends:
        ends = list(range(len(best)))
    start = min(ends, key=lambda a: edge_dist_to_border(sub[a]))
    order = [start]
    prev = None
    cur = start
    seen = {start}
    while True:
        nxt = [t for t, _ in sorted(adj[cur], key=lambda x: -x[1]) if t not in seen]
        if not nxt:
            break
        prev, cur = cur, nxt[0]
        seen.add(cur)
        order.append(cur)
    for idx, a in enumerate(order):
        sub[a].chain_id = 0
        sub[a].order_index = idx
    return [sub[a] for a in order]

def _color_tip_components(frame_bgr, anchor_uv, search_radius, direction_uv=(1.0, 0.0)):
    img = np.asarray(frame_bgr)
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1].astype(np.int16)
    v = hsv[:, :, 2].astype(np.int16)
    med_v = float(np.median(v))
    v_min = max(45.0, med_v * 0.45)
    pink = cv2.inRange(hsv, (140, 40, int(v_min)), (179, 255, 255)) | cv2.inRange(hsv, (0, 40, int(v_min)), (12, 255, 255))
    yellow = cv2.inRange(hsv, (14, 60, int(v_min)), (44, 255, 255))
    yy, xx = np.ogrid[:h, :w]
    ax, ay = float(anchor_uv[0]), float(anchor_uv[1])
    dx, dy = float(direction_uv[0]), float(direction_uv[1])
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        dx, dy = 1.0, 0.0
    else:
        dx, dy = dx / norm, dy / norm
    disk = (((xx - ax) ** 2 + (yy - ay) ** 2) <= search_radius * search_radius)
    forward = ((xx - ax) * dx + (yy - ay) * dy) > 0.12 * search_radius
    region = (disk & forward).astype(np.uint8) * 255
    min_area = max(16, int(0.00012 * h * w))
    max_area = int(0.05 * h * w)
    out = {}
    for name, mask in (("fixed_tip", pink), ("moving_tip", yellow)):
        m = cv2.bitwise_and(mask, region)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        best = None
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_area or area > max_area:
                continue
            ys, xs = np.where(labels == i)
            fwd = (xs - ax) * dx + (ys - ay) * dy
            k = int(np.argmax(fwd))
            far = float(fwd[k])
            if far < 0.10 * search_radius:
                continue
            if best is None or far > best[0]:
                sat = float(np.mean(s[ys, xs])) / 255.0
                conf = min(1.0, 0.30 + 0.35 * min(1.0, area / max(1.0, min_area * 6.0)) + 0.20 * sat + 0.15 * min(1.0, far / max(1.0, search_radius * 0.6)))
                best = (far, (float(xs[k]), float(ys[k])), round(float(conf), 3), area)
        if best is not None:
            out[name] = {"uv": best[1], "confidence": best[2], "area_px": best[3], "forward_px": round(best[0], 1)}
    return out

class MarkerlessArmTracker:
    def __init__(self, max_missed=8, confirm_frames=3, gate_frac=0.14, epipolar_px=14.0):
        self.max_missed = int(max_missed)
        self.confirm_frames = int(confirm_frames)
        self.gate_frac = float(gate_frac)
        self.epipolar_px = float(epipolar_px)
        self._next_id = 1
        self._tracks = {}
        self._view_size = {}
        self._tip_tracks = {}

    def reset(self, camera=None):
        if camera is None:
            self._tracks = {}
            self._next_id = 1
            self._view_size = {}
            self._tip_tracks = {}
        else:
            self._tracks.pop(camera, None)
            self._view_size.pop(camera, None)
            self._tip_tracks.pop(camera, None)

    def _match(self, camera, cands, frame_shape):
        h, w = frame_shape[:2]
        gate = self.gate_frac * min(h, w)
        tracks = self._tracks.get(camera, [])
        assigned = set()
        matched = {}
        for tr in tracks:
            pred = tr["uv"]
            best = None
            for i, c in enumerate(cands):
                if i in assigned:
                    continue
                d = math.hypot(c.uv[0] - pred[0], c.uv[1] - pred[1])
                if d <= gate and (best is None or d < best[0]):
                    best = (d, i)
            if best is not None:
                assigned.add(best[1])
                matched[best[1]] = tr
        return matched, assigned

    def observe_view(self, camera, frame_bgr, arm_mask=None):
        img = np.asarray(frame_bgr)
        h, w = img.shape[:2]
        verified, rejected, arm_mask, thr = detect_servo_candidates(img, arm_mask=arm_mask)
        verified = _chain_candidates(verified, arm_mask, img.shape)
        matched, assigned = self._match(camera, verified, img.shape)
        tracks = self._tracks.get(camera, [])
        for tr in tracks:
            tr["matched"] = False
        for i, cand in enumerate(verified):
            if i in matched:
                tr = matched[i]
                old_uv = tr["uv"]
                tr["vel"] = (0.5 * (cand.uv[0] - old_uv[0]) + 0.5 * tr.get("vel", (0.0, 0.0))[0],
                             0.5 * (cand.uv[1] - old_uv[1]) + 0.5 * tr.get("vel", (0.0, 0.0))[1])
                tr["uv"] = cand.uv
                tr["bbox"] = cand.bbox
                tr["score"] = cand.score
                tr["verified"] = cand.verified
                tr["confirmed_frames"] = tr["confirmed_frames"] + 1
                tr["missed_frames"] = 0
                tr["matched"] = True
                tr["candidate"] = cand
                tr["order_index"] = cand.order_index
            else:
                tr = {
                    "id": self._next_id,
                    "uv": cand.uv,
                    "bbox": cand.bbox,
                    "vel": (0.0, 0.0),
                    "score": cand.score,
                    "verified": cand.verified,
                    "confirmed_frames": 1,
                    "missed_frames": 0,
                    "matched": True,
                    "two_view_ok": False,
                    "candidate": cand,
                    "order_index": cand.order_index,
                }
                self._next_id += 1
                tracks.append(tr)
        out_tracks = []
        for tr in tracks:
            if not tr["matched"]:
                tr["missed_frames"] += 1
                tr["confirmed_frames"] = 0
                vx, vy = tr.get("vel", (0.0, 0.0))
                tr["uv"] = (tr["uv"][0] + vx, tr["uv"][1] + vy)
            if tr["missed_frames"] > self.max_missed and not tr["matched"]:
                continue
            if tr["missed_frames"] > 0:
                state = "estimated" if tr["missed_frames"] <= self.max_missed else "unconfirmed"
            elif tr["verified"] and tr["confirmed_frames"] >= self.confirm_frames:
                state = "confirmed"
            elif tr["verified"]:
                state = "candidate"
            else:
                state = "unconfirmed"
            out_tracks.append(tr)
        out_tracks.sort(key=lambda t: (t.get("order_index", 999), -t["score"]))
        self._tracks[camera] = out_tracks
        self._view_size[camera] = (h, w)
        view = MarkerlessView(camera=camera, frame_size=(w, h))
        view.arm_pixels = int((arm_mask > 0).sum())
        view.rejected = rejected
        view.candidates = verified
        confirmed = [t for t in out_tracks if t["missed_frames"] == 0 and t["verified"] and t["confirmed_frames"] >= self.confirm_frames]
        cand_only = [t for t in out_tracks if t["missed_frames"] == 0 and t["verified"] and t["confirmed_frames"] < self.confirm_frames]
        estimated = [t for t in out_tracks if t["missed_frames"] > 0]
        view.confirmed_count = len(confirmed)
        view.candidate_count = len(cand_only)
        view.estimated_count = len(estimated)
        view.unconfirmed_count = len(out_tracks) - len(confirmed) - len(cand_only) - len(estimated)
        labels = []
        for idx, tr in enumerate(out_tracks):
            if tr["missed_frames"] == 0 and tr["verified"] and tr["confirmed_frames"] >= self.confirm_frames:
                st = "confirmed"
            elif tr["missed_frames"] > 0:
                st = "estimated"
            elif tr["verified"]:
                st = "candidate"
            else:
                st = "unconfirmed"
            name = JOINT_ORDER[idx] if idx < len(JOINT_ORDER) else f"joint_{idx + 1}"
            label = f"J{idx + 1}"
            tr["label"] = label
            tr["joint_name"] = name
            view.joints.append(
                TrackedJoint(
                    track_id=tr["id"],
                    uv=tuple(round(float(v), 1) for v in tr["uv"]),
                    bbox=tuple(tr["bbox"]),
                    state=st,
                    confirmed_frames=int(tr["confirmed_frames"]),
                    missed_frames=int(tr["missed_frames"]),
                    score=float(tr["score"]),
                    verified=bool(tr["verified"]),
                    two_view_ok=bool(tr.get("two_view_ok", False)),
                    order_index=idx,
                    label=label,
                )
            )
            if st != "confirmed":
                labels.append(label)
        view.missing_labels = labels
        view.timestamp_ns = int(time.monotonic_ns())
        view.joint_points = {}
        for idx, tr in enumerate(out_tracks):
            name = JOINT_ORDER[idx] if idx < len(JOINT_ORDER) else None
            if name is None:
                continue
            if tr["missed_frames"] == 0 and tr["verified"] and tr["confirmed_frames"] >= self.confirm_frames:
                st = "observed"
                conf = round(min(1.0, 0.45 + 0.55 * float(tr["score"])), 3)
            elif tr["missed_frames"] > 0 and tr["missed_frames"] <= self.max_missed:
                st = "estimated"
                conf = round(max(0.1, 0.5 * (1.0 - tr["missed_frames"] / max(1, self.max_missed))), 3)
            else:
                st = "missing"
                conf = 0.0
            view.joint_points[name] = {
                "uv": [round(float(tr["uv"][0]), 1), round(float(tr["uv"][1]), 1)] if st != "missing" else None,
                "confidence": conf,
                "status": st,
            }
        self._observe_tips(camera, img, out_tracks, view)
        if not out_tracks and not verified:
            view.status = "no_arm"
            view.reason = f"no verified servo housing (dark candidates={len(rejected)}, arm_px={view.arm_pixels})"
        elif view.confirmed_count >= 3:
            view.status = "tracking"
            view.reason = f"confirmed={view.confirmed_count} candidate={view.candidate_count} estimated={view.estimated_count}"
        elif out_tracks:
            view.status = "partial"
            view.reason = f"confirmed={view.confirmed_count} candidate={view.candidate_count} estimated={view.estimated_count} rejected={len(rejected)}"
        else:
            view.status = "no_arm"
            view.reason = f"no verified servo housing (dark candidates={len(rejected)})"
        return view

    def _observe_tips(self, camera, img, tracks, view):
        h, w = img.shape[:2]
        tip_tracks = self._tip_tracks.setdefault(camera, {})
        anchor = None
        radius = 0.16 * min(h, w)
        direction = (1.0, 0.0)
        if len(tracks) >= 2:
            prev_uv = tracks[-2]["uv"]
            last_uv = tracks[-1]["uv"]
            anchor = last_uv
            vx = last_uv[0] - prev_uv[0]
            vy = last_uv[1] - prev_uv[1]
            gap = math.hypot(vx, vy)
            if gap > 4.0:
                direction = (vx / gap, vy / gap)
            radius = max(0.07 * min(h, w), min(0.22 * min(h, w), max(gap * 1.6, 0.08 * min(h, w))))
        elif len(tracks) == 1:
            anchor = tracks[-1]["uv"]
        detected = _color_tip_components(img, anchor, radius, direction) if anchor is not None else {}
        result = {}
        for name in ("fixed_tip", "moving_tip"):
            det = detected.get(name)
            tr = tip_tracks.get(name)
            if det is not None:
                if tr is not None and tr.get("status") != "missing":
                    d = math.hypot(det["uv"][0] - tr["uv"][0], det["uv"][1] - tr["uv"][1])
                    if d > 0.45 * min(h, w):
                        det = None
            if det is not None:
                if tr is None:
                    tr = {"uv": det["uv"], "vel": (0.0, 0.0), "missed": 0, "conf": det["confidence"], "area": det["area_px"]}
                    tip_tracks[name] = tr
                else:
                    tr["vel"] = (0.5 * (det["uv"][0] - tr["uv"][0]) + 0.5 * tr["vel"][0],
                                 0.5 * (det["uv"][1] - tr["uv"][1]) + 0.5 * tr["vel"][1])
                    tr["uv"] = det["uv"]
                    tr["missed"] = 0
                    tr["conf"] = det["confidence"]
                    tr["area"] = det["area_px"]
                status = "observed"
                conf = float(det["confidence"])
                uv = det["uv"]
            elif tr is not None and tr.get("missed", 0) < self.max_missed:
                tr["missed"] = tr.get("missed", 0) + 1
                vx, vy = tr.get("vel", (0.0, 0.0))
                tr["uv"] = (tr["uv"][0] + vx, tr["uv"][1] + vy)
                status = "estimated"
                conf = round(max(0.1, float(tr.get("conf", 0.4)) * (1.0 - tr["missed"] / (self.max_missed + 1.0))), 3)
                uv = tr["uv"]
            else:
                if tr is not None:
                    tr["missed"] = tr.get("missed", 0) + 1
                status = "missing"
                conf = 0.0
                uv = None
            color = "pink" if name == "fixed_tip" else "yellow"
            area = int(tr.get("area", 0)) if (tr is not None and status != "missing") else 0
            tip = GripperTip(name=name, uv=(round(float(uv[0]), 1), round(float(uv[1]), 1)) if uv is not None else (None, None),
                             confidence=round(float(conf), 3), status=status, color=color, area_px=area)
            result[name] = tip
        view.fixed_tip = result["fixed_tip"]
        view.moving_tip = result["moving_tip"]
        f, m = view.fixed_tip, view.moving_tip
        if f.status != "missing" and m.status != "missing":
            view.tip_midpoint = (round((f.uv[0] + m.uv[0]) / 2.0, 1), round((f.uv[1] + m.uv[1]) / 2.0, 1))
            view.tip_distance_px = round(math.hypot(f.uv[0] - m.uv[0], f.uv[1] - m.uv[1]), 1)
        else:
            view.tip_midpoint = None
            view.tip_distance_px = None

    def to_landmark_view(self, view, camera_id=None, timestamp_ns=None):
        points = {}
        for name in JOINT_ORDER:
            jp = view.joint_points.get(name)
            if jp is None:
                points[name] = {"uv": None, "confidence": 0.0, "status": "missing"}
            else:
                points[name] = {"uv": jp["uv"], "confidence": float(jp["confidence"]), "status": jp["status"]}
        for tip_name in ("fixed_tip", "moving_tip"):
            tip = getattr(view, tip_name)
            if tip is None or tip.status == "missing":
                points[tip_name] = {"uv": None, "confidence": 0.0, "status": "missing"}
            else:
                points[tip_name] = {"uv": [float(tip.uv[0]), float(tip.uv[1])], "confidence": float(tip.confidence), "status": tip.status}
        return {
            "camera_id": str(camera_id or view.camera),
            "timestamp_ns": int(timestamp_ns if timestamp_ns is not None else view.timestamp_ns),
            "width": int(view.frame_size[0]),
            "height": int(view.frame_size[1]),
            "points": points,
        }

    def observe_pair(self, cam0, frame0, cam1, frame1, p0=None, p1=None, arm_masks=None):
        m0 = arm_masks[0] if arm_masks else None
        m1 = arm_masks[1] if arm_masks else None
        t_ns = int(time.monotonic_ns())
        v0 = self.observe_view(cam0, frame0, arm_mask=m0)
        v1 = self.observe_view(cam1, frame1, arm_mask=m1)
        v0.timestamp_ns = t_ns
        v1.timestamp_ns = t_ns
        pair = MarkerlessPair(views={cam0: v0, cam1: v1})
        if p0 is not None and p1 is not None:
            pair.two_view_checked = True
            try:
                f0 = _fundamental_from_p(ensure_p(p0), ensure_p(p1))
                t0 = self._tracks.get(cam0, [])
                t1 = self._tracks.get(cam1, [])
                for tr in t0:
                    tr["two_view_ok"] = False
                    u, v = tr["uv"]
                    if not t1:
                        continue
                    line = f0 @ np.array([u, v, 1.0])
                    a, b, c = float(line[0]), float(line[1]), float(line[2])
                    denom = math.hypot(a, b)
                    if denom < 1e-9:
                        continue
                    for tr1 in t1:
                        d = abs(a * tr1["uv"][0] + b * tr1["uv"][1] + c) / denom
                        if d <= self.epipolar_px:
                            tr["two_view_ok"] = True
                            tr1["two_view_ok"] = True
                            break
                for tr in t0 + t1:
                    if tr["two_view_ok"] and tr["verified"] and tr["missed_frames"] == 0:
                        tr["confirmed_frames"] = max(tr["confirmed_frames"], self.confirm_frames)
                for view in (v0, v1):
                    for j in view.joints:
                        for tr in self._tracks.get(view.camera, []):
                            if tr["id"] == j.track_id:
                                j.two_view_ok = bool(tr.get("two_view_ok", False))
                                if j.state == "candidate" and j.two_view_ok:
                                    j.state = "confirmed"
                for view in (v0, v1):
                    view.confirmed_count = sum(1 for j in view.joints if j.state == "confirmed")
                    view.candidate_count = sum(1 for j in view.joints if j.state == "candidate")
                    view.estimated_count = sum(1 for j in view.joints if j.state == "estimated")
                    view.unconfirmed_count = sum(1 for j in view.joints if j.state == "unconfirmed")
                    view.missing_labels = [j.label for j in view.joints if j.state != "confirmed"]
                    view.two_view = "consistent" if any(j.two_view_ok for j in view.joints) else "unmatched"
            except Exception as exc:
                pair.two_view_checked = False
                v0.two_view = f"error:{type(exc).__name__}"
                v1.two_view = f"error:{type(exc).__name__}"
        pair.status = f"cam0={v0.status}:{v0.confirmed_count}/{len(v0.joints)} cam1={v1.status}:{v1.confirmed_count}/{len(v1.joints)}"
        return pair


from vision.markerless_obs import _fundamental_from_p, ensure_p

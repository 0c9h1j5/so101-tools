
import math
from dataclasses import dataclass

from vision.kinematics_math import all_finite
from vision.object_detector import Detection

@dataclass
class FollowerConfig:
    target_class: str | None = None
    min_conf: float = 0.50
    iou_lock_min: float = 0.25
    acquire_frames: int = 8
    stale_timeout_s: float = 0.30
    jump_threshold_norm: float = 0.10
    ema_tau_s: float = 0.30
    deadband_norm: float = 0.03
    deadband_deg: float = 0.5
    max_frame_goal_delta_deg: float = 2.0
    invert_x: bool = False
    invert_y: bool = False
    gain_pan_deg: float = 40.0
    gain_lift_deg: float = 20.0
    gain_elbow_deg: float = 20.0

@dataclass
class FollowerUpdate:
    state: str
    locked_detection: Detection | None
    filtered_center: tuple[float, float] | None
    goal_deg: dict[str, float] | None
    changed: bool
    reason: str
    acquire_progress: tuple[int, int]
    error_norm: tuple[float, float] | None

def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0

def _detection_finite(det: Detection) -> bool:
    return all_finite(*det.center_norm, *det.bbox_xyxy, det.area_norm, det.confidence)

class ObjectFollower:
    def __init__(self, config: FollowerConfig | None = None):
        self.config = config or FollowerConfig()
        self.reset()

    def reset(self):
        self._last = None
        self._filt = None
        self._last_t = None
        self._streak = 0
        self._ref = None
        self._goal = None

    def set_target_class(self, cls_name: str | None):
        self.config.target_class = cls_name
        self.reset()

    def set_invert(self, invert_x=None, invert_y=None):
        if invert_x is not None:
            self.config.invert_x = bool(invert_x)
        if invert_y is not None:
            self.config.invert_y = bool(invert_y)

    def _out(self, state, reason, det=None, goal=None, changed=False, err=None):
        return FollowerUpdate(state, det, self._filt, goal, changed, reason,
                              (min(self._streak, self.config.acquire_frames), self.config.acquire_frames), err)

    def _hold(self, reason):
        self.reset()
        return self._out("HOLD", reason)

    def update(self, detections, now_s, current_anchor_deg, frame_ts=None) -> FollowerUpdate:
        c = self.config
        if frame_ts is not None and now_s - frame_ts > c.stale_timeout_s:
            return self._hold("stale")
        cands = list(detections)
        if c.target_class is not None:
            want = c.target_class.strip().lower()
            cands = [d for d in cands if d.cls_name.strip().lower() == want]
        if any(not _detection_finite(d) for d in cands):
            return self._hold("invalid")
        cands = [d for d in cands if d.confidence >= c.min_conf]
        if not cands:
            return self._hold("no_detection")

        det = None
        if self._last is not None:
            best = max(cands, key=lambda d: _iou(d.bbox_xyxy, self._last.bbox_xyxy))
            if _iou(best.bbox_xyxy, self._last.bbox_xyxy) >= c.iou_lock_min:
                det = best
            else:
                far = max(cands, key=lambda d: d.confidence).center_norm
                jumped = math.hypot(far[0] - self._filt[0], far[1] - self._filt[1]) > c.jump_threshold_norm
                return self._hold("jump" if jumped else "lost")
        if det is None:
            det = max(cands, key=lambda d: d.confidence)

        cx, cy = det.center_norm
        if self._filt is not None and math.hypot(cx - self._filt[0], cy - self._filt[1]) > c.jump_threshold_norm:
            return self._hold("jump")

        dt = 0.0 if self._last_t is None else max(0.0, now_s - self._last_t)
        if self._filt is None:
            self._filt = (cx, cy)
        else:
            a = 1.0 - math.exp(-dt / c.ema_tau_s) if c.ema_tau_s > 0 else 1.0
            self._filt = (self._filt[0] + a * (cx - self._filt[0]), self._filt[1] + a * (cy - self._filt[1]))
        self._last_t = now_s
        self._last = det
        self._streak += 1

        if self._ref is None:
            if self._streak < c.acquire_frames:
                return self._out("ACQUIRING", "acquiring", det)
            anchor = dict(current_anchor_deg)
            self._ref = (self._filt[0], self._filt[1], max(det.area_norm, 1e-9), anchor)
            self._goal = dict(anchor)
            return self._out("TRACKING", "locked", det, goal=dict(anchor), err=(0.0, 0.0))

        rx, ry, rarea, anchor = self._ref
        ex, ey = self._filt[0] - rx, self._filt[1] - ry
        err = (ex, ey)
        if math.hypot(ex, ey) < c.deadband_norm:
            return self._out("TRACKING", "deadband", det, err=err)
        sx = -1.0 if c.invert_x else 1.0
        sy = -1.0 if c.invert_y else 1.0
        depth = math.log(max(det.area_norm, 1e-9) / rarea)
        target = dict(anchor)
        target["shoulder_pan"] = anchor.get("shoulder_pan", 0.0) + sx * c.gain_pan_deg * ex
        target["shoulder_lift"] = anchor.get("shoulder_lift", 0.0) + sy * c.gain_lift_deg * ey
        target["elbow_flex"] = anchor.get("elbow_flex", 0.0) + sy * c.gain_elbow_deg * depth * -1.0
        lim = c.max_frame_goal_delta_deg
        new = {}
        for j, t in target.items():
            g = self._goal.get(j, t)
            new[j] = g + max(-lim, min(lim, t - g))
        if max(abs(new[j] - self._goal.get(j, new[j])) for j in new) < c.deadband_deg:
            return self._out("TRACKING", "deadband_deg", det, err=err)
        self._goal = new
        return self._out("TRACKING", "tracking", det, goal=dict(new), changed=True, err=err)


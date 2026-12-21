
import math
import os
import tempfile
from dataclasses import dataclass

import numpy as np

from paths import DEFAULT_YOLO_MODEL

def _dir_writable(path) -> bool:
    try:
        os.makedirs(path, exist_ok=True)
        settings = os.path.join(path, "settings.json")
        if os.path.exists(settings):
            with open(settings, "r+b"):
                pass
        with tempfile.TemporaryFile(dir=path):
            pass
        return True
    except OSError:
        return False

def ensure_ultralytics_config_dir() -> str | None:
    if os.environ.get("YOLO_CONFIG_DIR"):
        return None
    appdata = os.environ.get("APPDATA")
    if appdata and _dir_writable(os.path.join(appdata, "Ultralytics")):
        return None
    fallback = os.path.join(tempfile.gettempdir(), "side_arm_ultralytics")
    os.makedirs(fallback, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = fallback
    return fallback

@dataclass
class Detection:
    cls_id: int
    cls_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    center_norm: tuple[float, float]
    area_norm: float

class YoloObjectDetector:
    def __init__(self, model_path=None, device=None, conf_default=0.5, imgsz=640):
        model_path = str(DEFAULT_YOLO_MODEL if model_path is None else model_path)
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"YOLO weights not found (no download is attempted): {model_path}")
        ensure_ultralytics_config_dir()
        os.environ["YOLO_OFFLINE"] = "1"
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from ultralytics import YOLO, settings
        settings.update({"sync": False})
        if device is None:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.conf_default = conf_default
        self.imgsz = imgsz
        self._model = YOLO(model_path)

    @property
    def class_names(self) -> dict[int, str]:
        names = self._model.names
        return dict(names) if isinstance(names, dict) else dict(enumerate(names))

    def detect(self, frame_bgr, target_classes=None, min_conf=None) -> list[Detection]:
        _check_frame(frame_bgr)
        min_conf = self.conf_default if min_conf is None else min_conf
        wanted = None if target_classes is None else {str(c).strip().lower() for c in target_classes}
        h, w = frame_bgr.shape[:2]
        res = self._model.predict(frame_bgr, imgsz=self.imgsz, conf=min_conf,
                                  device=self.device, verbose=False)[0]
        names = res.names
        xyxy = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()
        cls = res.boxes.cls.cpu().numpy()
        out = []
        for b, p, k in zip(xyxy, conf, cls):
            k = int(k)
            name = names[k]
            if float(p) < min_conf or (wanted is not None and name.strip().lower() not in wanted):
                continue
            x0, y0, x1, y1 = (float(v) for v in b)
            out.append(Detection(k, name, float(p), (x0, y0, x1, y1),
                                 ((x0 + x1) / 2 / w, (y0 + y1) / 2 / h),
                                 max(0.0, x1 - x0) * max(0.0, y1 - y0) / (w * h)))
        out.sort(key=lambda d: d.confidence, reverse=True)
        return out

def _check_frame(frame):
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("frame_bgr must be a uint8 HxWx3 BGR array")

def render_annotated_snapshot(frame_bgr, detections, locked_det=None, follower_info=None,
                              telemetry_dict=None, show_grid=True) -> np.ndarray:
    import cv2
    _check_frame(frame_bgr)
    img = frame_bgr.copy()
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = max(0.35, w / 1600)

    def put(text, org, color=(255, 255, 255), scale=fs, bg=True):
        (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
        if bg:
            cv2.rectangle(img, (org[0] - 1, org[1] - th - 2), (org[0] + tw + 1, org[1] + 3), (0, 0, 0), -1)
        cv2.putText(img, text, org, font, scale, color, 1, cv2.LINE_AA)

    if show_grid:
        layer = img.copy()
        for i in range(11):
            x, y = round(i * (w - 1) / 10), round(i * (h - 1) / 10)
            cv2.line(layer, (x, 0), (x, h - 1), (200, 200, 200), 1)
            cv2.line(layer, (0, y), (w - 1, y), (200, 200, 200), 1)
        img = cv2.addWeighted(layer, 0.35, img, 0.65, 0)
        for i in range(11):
            v = f"{i / 10:.1f}"
            put(v, (min(round(i * (w - 1) / 10) + 2, w - 22), 12), (0, 255, 255), fs * 0.8)
            put(v, (2, max(round(i * (h - 1) / 10), 24)), (0, 255, 255), fs * 0.8)

    for d in detections:
        x0, y0, x1, y1 = (int(round(v)) for v in d.bbox_xyxy)
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 200, 0), 1)
        cx, cy = round(d.center_norm[0] * w), round(d.center_norm[1] * h)
        cv2.circle(img, (cx, cy), 3, (0, 200, 0), -1)
        put(f"{d.cls_name} {d.confidence:.2f} ({d.center_norm[0]:.2f},{d.center_norm[1]:.2f})",
            (x0, max(y0 - 4, 14)), (0, 255, 0), fs * 0.9)

    info = follower_info or {}
    tele = telemetry_dict or {}
    if locked_det is not None:
        x0, y0, x1, y1 = (int(round(v)) for v in locked_det.bbox_xyxy)
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 255), 3)
    ref = info.get("ref_center")
    if ref is not None:
        rp = (round(ref[0] * w), round(ref[1] * h))
        cv2.drawMarker(img, rp, (255, 128, 0), cv2.MARKER_CROSS, 16, 2)
        db = info.get("deadband_norm")
        if db:
            cv2.circle(img, rp, max(1, round(db * w)), (255, 128, 0), 1)
        fc = info.get("filtered_center")
        err = info.get("error_norm")
        if fc is not None and err is not None:
            cv2.arrowedLine(img, rp, (round(fc[0] * w), round(fc[1] * h)), (0, 128, 255), 2, tipLength=0.25)
            put(f"err ({err[0]:+.3f},{err[1]:+.3f})", (rp[0] + 6, rp[1] + 16), (0, 180, 255), fs)
    else:
        cv2.drawMarker(img, (w // 2, h // 2), (255, 128, 0), cv2.MARKER_CROSS, 16, 1) if follower_info else None

    state = info.get("state") or tele.get("state")
    if state:
        colors = {"TRACKING": (0, 200, 0), "ACQUIRING": (0, 200, 255), "HOLD": (0, 0, 255),
                  "STALE": (0, 0, 255), "IDLE": (160, 160, 160)}
        label = str(state)
        prog = info.get("acquire_progress")
        if prog:
            label += f" {prog[0]}/{prog[1]}"
        put(label, (w - 8 - 12 * len(label), 28), colors.get(str(state), (255, 255, 255)), fs * 1.4)

    joints = tele.get("joints")
    if joints:
        y = h - 6 - 14 * len(joints)
        for name, j in joints.items():
            def g(k):
                v = j.get(k)
                return "--" if v is None else (f"{v:.1f}" if isinstance(v, (int, float)) and math.isfinite(v) else str(v))
            put(f"{name}: cur {g('current_deg')} goal {g('goal_deg')} spd {g('speed')} d {g('delta_deg')}",
                (6, y), (255, 255, 255), fs)
            y += 14
    return img


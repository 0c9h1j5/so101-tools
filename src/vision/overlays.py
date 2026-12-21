from __future__ import annotations

import cv2
import numpy as np

GRID_DIVISIONS = 10


def frame_brightness_status(frame):
    arr = np.asarray(frame)
    if arr.size == 0:
        return {"mean": 0.0, "saturated_fraction": 0.0, "std": 0.0, "status": "dark"}
    if arr.ndim == 2:
        gray = arr.astype(np.float32)
        sat_mask = arr >= 250
    else:
        gray = arr.mean(axis=2)
        sat_mask = arr.max(axis=2) >= 250
    mean = float(gray.mean())
    std = float(gray.std())
    sat_frac = float(sat_mask.mean())
    if mean < 30.0:
        status = "dark"
    elif sat_frac >= 0.03 or mean > 170.0 or std < 12.0:
        status = "washed_out"
    else:
        status = "ok"
    return {"mean": round(mean, 2), "saturated_fraction": round(sat_frac, 4), "std": round(std, 2), "status": status}


def normalize_frame(frame, *, saturation_boost=2.0, clip_limit=2.0):
    img = np.asarray(frame)
    if img.ndim == 2:
        return normalize_gray(img)
    if img.shape[2] == 4:
        img = img[:, :, :3]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lo, hi = float(np.percentile(v, 2)), float(np.percentile(v, 98))
    if hi - lo > 1e-3:
        v = np.clip((v - lo) * 255.0 / (hi - lo), 0, 255)
    if saturation_boost > 1.0:
        s = np.clip(s * float(saturation_boost), 0, 255)
    out = cv2.cvtColor(np.dstack([h, s, v]).astype(np.uint8), cv2.COLOR_HSV2BGR)
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(8, 8))
    l_ch = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def normalize_gray(gray, *, clip_limit=2.0):
    arr = np.asarray(gray)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    lo, hi = float(np.percentile(arr, 2)), float(np.percentile(arr, 98))
    if hi - lo > 1e-3:
        arr = np.clip((arr.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(8, 8))
    return clahe.apply(arr)


def normalize_for_vision(frame):
    quality = frame_brightness_status(frame)
    arr = np.asarray(frame)
    if quality["status"] in ("washed_out", "dark"):
        return normalize_frame(arr), quality
    if arr.ndim == 2:
        return arr, quality
    return arr, quality


def draw_normalized_grid(frame_bgr, divisions=GRID_DIVISIONS, labels=True):
    img = np.asarray(frame_bgr).copy()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    divisions = max(2, int(divisions))
    line = (255, 255, 255)
    dark = (30, 30, 30)
    for i in range(1, divisions):
        x = int(round(w * i / divisions))
        y = int(round(h * i / divisions))
        cv2.line(img, (x, 0), (x, h - 1), dark, 2, cv2.LINE_AA)
        cv2.line(img, (x, 0), (x, h - 1), line, 1, cv2.LINE_AA)
        cv2.line(img, (0, y), (w - 1, y), dark, 2, cv2.LINE_AA)
        cv2.line(img, (0, y), (w - 1, y), line, 1, cv2.LINE_AA)
    if labels:
        for i in range(1, divisions):
            x = int(round(w * i / divisions))
            y = int(round(h * i / divisions))
            cv2.putText(img, f"{i / divisions:.1f}", (min(w - 28, x + 2), 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35, (10, 10, 10), 2, cv2.LINE_AA)
            cv2.putText(img, f"{i / divisions:.1f}", (min(w - 28, x + 2), 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(img, f"{i / divisions:.1f}", (2, max(12, y - 2)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35, (10, 10, 10), 2, cv2.LINE_AA)
            cv2.putText(img, f"{i / divisions:.1f}", (2, max(12, y - 2)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def fit_tile(frame_bgr, width, height, bg=24, grid=False, label=None):
    arr = np.asarray(frame_bgr)
    if arr is None:
        arr = np.zeros((height, width, 3), dtype=np.uint8)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    fh, fw = arr.shape[:2]
    canvas = np.full((int(height), int(width), 3), bg, dtype=np.uint8)
    if fh <= 0 or fw <= 0:
        return canvas
    scale = min(float(width) / float(fw), float(height) / float(fh))
    dw = max(1, int(round(fw * scale)))
    dh = max(1, int(round(fh * scale)))
    resized = cv2.resize(arr, (dw, dh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_NEAREST)
    if grid:
        resized = draw_normalized_grid(resized)
    ox = (int(width) - dw) // 2
    oy = (int(height) - dh) // 2
    canvas[oy:oy + dh, ox:ox + dw] = resized
    if label:
        cv2.putText(canvas, str(label), (6, int(height) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (10, 10, 10), 3, cv2.LINE_AA)
        cv2.putText(canvas, str(label), (6, int(height) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (235, 245, 255), 1, cv2.LINE_AA)
    return canvas


def compose_views(views, *, grid=True, tile_w=480, tile_h=360):
    tiles = []
    for name, frame in views.items():
        if frame is None:
            tile = np.full((tile_h, tile_w, 3), 24, dtype=np.uint8)
            cv2.putText(tile, f"{name}: no frame", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (120, 120, 220), 1, cv2.LINE_AA)
            tiles.append(tile)
            continue
        tiles.append(fit_tile(frame, tile_w, tile_h, grid=grid, label=name))
    if not tiles:
        return np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
    return np.hstack(tiles)

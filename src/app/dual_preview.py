import base64
import os
import sys
from pathlib import Path

import cv2


DISPLAY_SIZE = (640, 480)
PREVIEW_INTERVAL_MS = 80


def configure_tcl_tk():
    if os.name == "nt":
        tcl_root = Path(sys.base_prefix) / "tcl"
        for name, folder in (("TCL_LIBRARY", "tcl8.6"), ("TK_LIBRARY", "tk8.6")):
            path = tcl_root / folder
            if path.is_dir():
                os.environ.setdefault(name, str(path))


def encode_preview(frame, size=DISPLAY_SIZE):
    height, width = frame.shape[:2]
    scale = min(size[0] / width, size[1] / height)
    dims = (max(1, round(width * scale)), max(1, round(height * scale)))
    scaled = cv2.resize(frame, dims, interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    padding_x, padding_y = size[0] - dims[0], size[1] - dims[1]
    left, top = padding_x // 2, padding_y // 2
    canvas = cv2.copyMakeBorder(scaled, top, padding_y - top, left, padding_x - left,
                                cv2.BORDER_CONSTANT, value=(23, 33, 40))
    ok, png = cv2.imencode(".png", canvas)
    return png.tobytes() if ok else None


def _panel_geometry(cam_id, canvas_size, panel_size, frame_size):
    idx = 0 if cam_id == "cam0" else 1 if cam_id == "cam1" else None
    if idx is None or frame_size is None:
        return None
    raw_w, raw_h = int(frame_size[0]), int(frame_size[1])
    if raw_w <= 0 or raw_h <= 0:
        return None
    cw, ch = max(2, int(canvas_size[0])), max(2, int(canvas_size[1]))
    pw, ph = max(1, int(panel_size[0])), max(1, int(panel_size[1]))
    half_w = max(1, cw // 2)
    scale = min(pw / raw_w, ph / raw_h)
    disp_w, disp_h = max(1, round(raw_w * scale)), max(1, round(raw_h * scale))
    left = (pw - disp_w) // 2
    top = (ph - disp_h) // 2
    img_x0 = half_w * (idx + 0.5) - pw * 0.5 + left
    img_y0 = ch * 0.5 - ph * 0.5 + top
    return img_x0, img_y0, disp_w, disp_h, scale, raw_w, raw_h


def canvas_to_image(cx, cy, canvas_size, panel_size, frame_sizes):
    cw = max(2, int(canvas_size[0]))
    cam_id = "cam0" if float(cx) < cw // 2 else "cam1"
    geom = _panel_geometry(cam_id, canvas_size, panel_size, (frame_sizes or {}).get(cam_id))
    if geom is None:
        return None
    img_x0, img_y0, disp_w, disp_h, scale, raw_w, raw_h = geom
    if not (img_x0 <= cx <= img_x0 + disp_w and img_y0 <= cy <= img_y0 + disp_h):
        return None
    u = max(0.0, min(raw_w - 1.0, (float(cx) - img_x0) / scale))
    v = max(0.0, min(raw_h - 1.0, (float(cy) - img_y0) / scale))
    return cam_id, u, v


def image_to_canvas(cam_id, u, v, canvas_size, panel_size, frame_sizes):
    geom = _panel_geometry(cam_id, canvas_size, panel_size, (frame_sizes or {}).get(cam_id))
    if geom is None:
        return None
    img_x0, img_y0, _, _, scale, _, _ = geom
    return img_x0 + float(u) * scale, img_y0 + float(v) * scale


class DualPreview:
    def __init__(self, tk, root, on_boxes_changed=None, on_drag_start=None):
        self.tk = tk
        self._size = DISPLAY_SIZE
        self._canvas_size = (1280, 480)
        self._frame_sizes = {}
        self._boxes = {}
        self._drag = None
        self._rect_ids = {}
        self._label_ids = {}
        self._rubber_id = None
        self._on_boxes_changed = on_boxes_changed
        self._on_drag_start = on_drag_start
        self._frame_stamps = {}
        self.box_stamps = {}
        root.resizable(True, True)
        width = min(1304, int(root.winfo_screenwidth() * 0.96))
        height = min(680, int(root.winfo_screenheight() * 0.88))
        root.geometry(f"{width}x{height}")
        self.canvas = tk.Canvas(root, bg="#172128", highlightthickness=0, width=1280, height=480)
        self.canvas.pack(fill="both", expand=True, padx=8, pady=5)
        self._photos = {}
        self._items = {name: self.canvas.create_image(0, 0) for name in ("cam0", "cam1")}
        self._divider = self.canvas.create_rectangle(0, 0, 0, 0, fill="#d0dce6", outline="")
        self.canvas.bind("<Configure>", self._layout)
        if on_boxes_changed is not None:
            self.canvas.bind("<ButtonPress-1>", self._on_press)
            self.canvas.bind("<B1-Motion>", self._on_motion)
            self.canvas.bind("<ButtonRelease-1>", self._on_release)
            self.canvas.bind("<Button-3>", self._on_right_click)

    @property
    def size(self):
        return self._size

    @property
    def boxes(self):
        return dict(self._boxes)

    def _layout(self, event):
        self._canvas_size = (max(2, int(event.width)), max(2, int(event.height)))
        half_width = max(1, event.width // 2)
        height = max(1, event.height)
        self._size = (min(DISPLAY_SIZE[0], max(1, half_width - 4)), min(DISPLAY_SIZE[1], height))
        for i, item in enumerate(self._items.values()):
            self.canvas.coords(item, half_width * (i + 0.5), height * 0.5)
        self.canvas.coords(self._divider, half_width - 2, 0, half_width + 2, height)
        self.canvas.tag_raise(self._divider)
        self._redraw_boxes()

    def _clamp_to_cam(self, cam_id, cx, cy):
        geom = _panel_geometry(cam_id, self._canvas_size, self._size, self._frame_sizes.get(cam_id))
        if geom is None:
            return None
        img_x0, img_y0, disp_w, disp_h, scale, raw_w, raw_h = geom
        ccx = max(img_x0, min(img_x0 + disp_w, float(cx)))
        ccy = max(img_y0, min(img_y0 + disp_h, float(cy)))
        u = max(0.0, min(raw_w - 1.0, (ccx - img_x0) / scale))
        v = max(0.0, min(raw_h - 1.0, (ccy - img_y0) / scale))
        return ccx, ccy, u, v

    def _on_press(self, event):
        hit = canvas_to_image(event.x, event.y, self._canvas_size, self._size, self._frame_sizes)
        if hit is None:
            return
        cam_id, u0, v0 = hit
        if self._on_drag_start is not None and self._on_drag_start() is False:
            return
        if len(self.box_stamps) == 2:
            self.invalidate_boxes()
        self._drag_stamp = self._frame_stamps.get(cam_id)
        self._drag = (cam_id, u0, v0, float(event.x), float(event.y))
        if self._rubber_id is not None:
            self.canvas.delete(self._rubber_id)
        self._rubber_id = self.canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline="#ffd60a", width=2, dash=(5, 3)
        )

    def _on_motion(self, event):
        if self._drag is None or self._rubber_id is None:
            return
        cam_id, _, _, x0, y0 = self._drag
        clamped = self._clamp_to_cam(cam_id, event.x, event.y)
        if clamped is None:
            return
        ccx, ccy, _, _ = clamped
        self.canvas.coords(self._rubber_id, x0, y0, ccx, ccy)

    def _on_release(self, event):
        if self._drag is None:
            return
        cam_id, u0, v0, _, _ = self._drag
        self._drag = None
        if self._rubber_id is not None:
            self.canvas.delete(self._rubber_id)
            self._rubber_id = None
        clamped = self._clamp_to_cam(cam_id, event.x, event.y)
        if clamped is None:
            return
        _, _, u1, v1 = clamped
        lo_u, hi_u = min(u0, u1), max(u0, u1)
        lo_v, hi_v = min(v0, v1), max(v0, v1)
        if hi_u - lo_u < 6.0 or hi_v - lo_v < 6.0:
            if self._on_drag_start is not None:
                self.clear_boxes()
            return
        self._boxes[cam_id] = (round(lo_u, 1), round(lo_v, 1), round(hi_u, 1), round(hi_v, 1))
        self.box_stamps[cam_id] = self._drag_stamp
        self._redraw_boxes()
        if self._on_boxes_changed is not None:
            self._on_boxes_changed(dict(self._boxes))

    def _on_right_click(self, _event):
        if self._on_drag_start is not None and self._on_drag_start() is False:
            return
        self.clear_boxes()

    def set_boxes(self, boxes):
        if not isinstance(boxes, dict):
            return
        updated = False
        for cam_id in ("cam0", "cam1"):
            box = boxes.get(cam_id)
            if isinstance(box, (list, tuple)) and len(box) == 4:
                self._boxes[cam_id] = tuple(round(float(v), 1) for v in box)
                updated = True
        if updated:
            self._redraw_boxes()

    def invalidate_boxes(self):
        self._boxes.clear()
        self.box_stamps.clear()
        self._drag = None
        if self._rubber_id is not None:
            self.canvas.delete(self._rubber_id)
            self._rubber_id = None
        self._redraw_boxes()

    def clear_boxes(self):
        self.invalidate_boxes()
        if self._on_boxes_changed is not None:
            self._on_boxes_changed({})

    def _redraw_boxes(self):
        for item_id in list(self._rect_ids.values()) + list(self._label_ids.values()):
            self.canvas.delete(item_id)
        self._rect_ids.clear()
        self._label_ids.clear()
        colors = {"cam0": "#00e5ff", "cam1": "#76ff03"}
        for cam_id, box in self._boxes.items():
            p0 = image_to_canvas(cam_id, box[0], box[1], self._canvas_size, self._size, self._frame_sizes)
            p1 = image_to_canvas(cam_id, box[2], box[3], self._canvas_size, self._size, self._frame_sizes)
            if p0 is None or p1 is None:
                continue
            color = colors.get(cam_id, "#00e5ff")
            self._rect_ids[cam_id] = self.canvas.create_rectangle(
                p0[0], p0[1], p1[0], p1[1], outline=color, width=2
            )
            self._label_ids[cam_id] = self.canvas.create_text(
                p0[0] + 4, max(10, p0[1] - 8), text=f"{cam_id} TARGET", anchor="w",
                fill=color, font=("Consolas", 10, "bold"),
            )

    def show(self, images, frame_sizes=None, frame_stamps=None):
        self._frame_stamps = dict(frame_stamps or {})
        if frame_sizes:
            self._frame_sizes.update(frame_sizes)
        for name, png in images.items():
            if png is not None and name in self._items:
                photo = self.tk.PhotoImage(data=base64.b64encode(png))
                self._photos[name] = photo
                self.canvas.itemconfigure(self._items[name], image=photo)
        if self._boxes:
            self._redraw_boxes()

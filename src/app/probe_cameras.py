import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths

paths.ensure_import_paths()

import argparse
import json
import os
import tempfile

import cv2
import numpy as np

from vision.camera_binding import probe_all_cameras


def _make_labeled_tile(frame, probe, tile_w=480, tile_h=340):
    img = cv2.resize(np.asarray(frame), (tile_w, tile_h - 60))
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    bar = np.full((60, tile_w, 3), (20, 24, 30), dtype=np.uint8)
    idx = probe["index"]
    backend = probe["backend"]
    kind = probe["stream_kind"].upper()
    name = probe.get("friendly_name") or f"Camera {idx}"
    line1 = f"idx={idx} [{backend}] {kind} | {name[:32]}"
    line2 = (
        f"{probe['width']}x{probe['height']} ch={probe['channels']} "
        f"mean={probe['mean_luma']:.1f} std={probe['std_luma']:.1f} "
        f"chroma={probe['mean_chroma_diff']:.1f} {probe['capture_ms']:.1f}ms"
    )
    color1 = (110, 240, 160) if kind == "RGB" else (180, 210, 255)
    cv2.putText(bar, line1, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color1, 1, cv2.LINE_AA)
    cv2.putText(bar, line2, (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (230, 238, 245), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def build_contact_sheet(probes, frames, tile_w=480, tile_h=340, cols=2):
    tiles = []
    for p in probes:
        key = (int(p["index"]), str(p["backend"]).upper())
        if key in frames:
            tiles.append(_make_labeled_tile(frames[key], p, tile_w=tile_w, tile_h=tile_h))
    if not tiles:
        blank = np.full((tile_h, tile_w, 3), (25, 25, 25), dtype=np.uint8)
        cv2.putText(blank, "No camera frames captured", (30, tile_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        return blank
    cols = max(1, min(int(cols), len(tiles)))
    rows = []
    blank_tile = np.full((tile_h, tile_w, 3), (18, 20, 24), dtype=np.uint8)
    for start in range(0, len(tiles), cols):
        row_tiles = tiles[start : start + cols]
        while len(row_tiles) < cols:
            row_tiles.append(blank_tile)
        rows.append(np.hstack(row_tiles))
    return np.vstack(rows)


def run_probe(
    out_dir=None,
    max_index=5,
    backends=("DSHOW", "MSMF"),
    width=640,
    height=480,
    warmup_frames=8,
    capture_factory=None,
    names_provider=None,
    pnp_runner=None,
):
    out_path = Path(out_dir or os.path.join(tempfile.gettempdir(), "side_arm_cam_probe"))
    out_path.mkdir(parents=True, exist_ok=True)

    data = probe_all_cameras(
        max_index=max_index,
        backends=backends,
        width=width,
        height=height,
        warmup_frames=warmup_frames,
        capture_factory=capture_factory,
        names_provider=names_provider,
        pnp_runner=pnp_runner,
    )

    saved_images = []
    for (idx, b_key), frame in sorted(data["frames"].items()):
        img_path = out_path / f"cam_{idx}_{b_key}.png"
        cv2.imwrite(str(img_path), frame)
        saved_images.append(str(img_path))

    sheet = build_contact_sheet(data["probes"], data["frames"])
    sheet_path = out_path / "cameras_contact_sheet.png"
    cv2.imwrite(str(sheet_path), sheet)

    report = {
        "pnp_devices": data["pnp_devices"],
        "backend_names": data["backend_names"],
        "probes": data["probes"],
        "saved_images": saved_images,
        "contact_sheet": str(sheet_path),
    }
    report_path = out_path / "camera_probe.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["report_path"] = str(report_path)
    return report


def add_arguments(ap):
    ap.add_argument("--out-dir", default=os.path.join(tempfile.gettempdir(), "side_arm_cam_probe"))
    ap.add_argument("--max-index", type=int, default=5)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--warmup", type=int, default=8)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Probe connected Windows RGB/IR cameras")
    add_arguments(ap)
    return ap.parse_args(argv)


def run(args):
    report = run_probe(
        out_dir=args.out_dir,
        max_index=args.max_index,
        width=args.width,
        height=args.height,
        warmup_frames=args.warmup,
    )
    print(
        json.dumps(
            {
                "report_path": report["report_path"],
                "contact_sheet": report["contact_sheet"],
                "opened_probes": [p for p in report["probes"] if p["opened"]],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def main(argv=None):
    return run(parse_args(argv))

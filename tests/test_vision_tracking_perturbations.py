from __future__ import annotations

import numpy as np
import pytest

from domain.robot_model import DEFAULT_ROBOT_MODEL
from domain.types import REST_JOINT_DEG
from harness import (
    PerturbedDualCamera,
    build_calibrated_mujoco_session,
    mujoco_projection_matrix,
)
from sim.mujoco_sim import MuJoCoSimEnv
from vision.geometry import project_point
from vision.joint_markers import (
    MARKER_ARUCO_IDS,
    detect_joint_markers,
    evaluate_camera_reference,
    evaluate_joint_reprojection,
)
from vision.overlays import frame_brightness_status, normalize_for_vision
from vision.target_spot import inspect_desk_spot
from vision.tracking import DualCamVisionTracker


@pytest.mark.parametrize(
    "pose",
    [
        (0.22, 0.00, 0.0),
        (0.20, 0.05, 35.0),
        (0.24, -0.05, -45.0),
        (0.23, 0.02, 65.0),
        (0.21, -0.03, -65.0),
    ],
)
def test_standing_and_slanted_eraser_tracked_across_reachable_workspace(pose):
    env = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        env.set_pen_pose(*pose)
        p0 = mujoco_projection_matrix(env, "side_cam")
        p1 = mujoco_projection_matrix(env, "top_cam")
        frames = env.render_multicam(("side_cam", "top_cam"))
        tracker = DualCamVisionTracker(p0, p1)
        obs = tracker.observe(
            frames["side_cam"],
            frames["top_cam"],
            joint_deg=dict(REST_JOINT_DEG),
            robot_model=DEFAULT_ROBOT_MODEL,
            floor_z_m=0.0,
        )
        assert obs.pen_3d_m is not None
        gt = env.body_position("pen")
        xy_err = float(np.hypot(obs.pen_3d_m[0] - gt[0], obs.pen_3d_m[1] - gt[1]))
        assert xy_err <= 0.025
    finally:
        env.close()


@pytest.mark.parametrize(
    "cam_kwargs",
    [
        {"brightness_delta": 20.0},
        {"brightness_delta": -20.0},
        {"gamma": 0.65, "noise_std": 4.0},
        {"gamma": 1.45, "shadow_strength": 0.30},
        {"distractors": [(0, (20, 20, 90, 80), (18, 18, 22)), (1, (540, 380, 620, 460), (20, 20, 24))]},
    ],
)
def test_vision_tracking_survives_exposure_gamma_shadow_and_distractors(cam_kwargs):
    env = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        env.set_pen_pose(0.23, 0.0, 15.0)
        p0 = mujoco_projection_matrix(env, "side_cam")
        p1 = mujoco_projection_matrix(env, "top_cam")
        cam = PerturbedDualCamera(env, **cam_kwargs)
        f0, f1 = cam.read_pair()
        tracker = DualCamVisionTracker(p0, p1)
        obs = tracker.observe(
            f0,
            f1,
            joint_deg=dict(REST_JOINT_DEG),
            robot_model=DEFAULT_ROBOT_MODEL,
            floor_z_m=0.0,
        )
        assert obs.pen_3d_m is not None
        gt = env.body_position("pen")
        xy_err = float(np.hypot(obs.pen_3d_m[0] - gt[0], obs.pen_3d_m[1] - gt[1]))
        assert xy_err <= 0.030
    finally:
        env.close()


def test_single_cam_blank_and_empty_scene_refuse_target_acquisition():
    env = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        env.set_pen_pose(0.23, 0.0, 0.0)
        p0 = mujoco_projection_matrix(env, "side_cam")
        p1 = mujoco_projection_matrix(env, "top_cam")
        cam_single = PerturbedDualCamera(env, single_cam_blank=1)
        f0, f1 = cam_single.read_pair()
        tracker = DualCamVisionTracker(p0, p1)
        obs_single = tracker.observe(
            f0,
            f1,
            joint_deg=dict(REST_JOINT_DEG),
            robot_model=DEFAULT_ROBOT_MODEL,
            floor_z_m=0.0,
        )
        assert not obs_single.pen_3d_m

        env.set_pen_pose(2.0, 2.0, 0.0)
        raw = env.render_multicam(("side_cam", "top_cam"))
        obs_empty = tracker.observe(
            raw["side_cam"],
            raw["top_cam"],
            joint_deg=dict(REST_JOINT_DEG),
            robot_model=DEFAULT_ROBOT_MODEL,
            floor_z_m=0.0,
        )
        assert not obs_empty.pen_3d_m
    finally:
        env.close()


def test_resolution_mismatch_blocks_motion_in_session(tmp_path):
    ctx = build_calibrated_mujoco_session(
        mode="real",
        use_perturbed_camera=True,
        camera_kwargs={"resize_to": {"cam0": (320, 240)}},
        out_dir=tmp_path,
    )
    try:
        obs = ctx.session.observe()
        assert obs.valid is False
        assert any("size" in r or "resolution" in r or "frame" in r for r in obs.reasons)
        res = ctx.session.execute_action(
            {"action": "gripper", "gripper": "open", "observation_id": obs.observation_id}
        )
        assert res["ok"] is False
        assert res.get("executed") is False
        assert res.get("error") is None
        assert any("size_mismatch" in r for r in res.get("blocked", []))
    finally:
        ctx.env.close()


def test_camera_drift_guard_flags_shifted_projection():
    import cv2

    env = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        p0 = mujoco_projection_matrix(env, "side_cam")
        raw = env.render_camera("side_cam")
        fk = DEFAULT_ROBOT_MODEL.fk_markers(REST_JOINT_DEG)
        color_dets = detect_joint_markers(raw, mode="color")
        p_shifted = p0.copy()
        p_shifted[0, :] += 60.0 * p_shifted[2, :]

        ref_ok = evaluate_joint_reprojection(color_dets, fk, p0, drift_thresh_px=15.0)
        assert ref_ok["matched_count"] >= 4
        assert ref_ok["status"] == "match"
        assert ref_ok["drift_detected"] is False

        ref_bad = evaluate_joint_reprojection(color_dets, fk, p_shifted, drift_thresh_px=15.0)
        assert ref_bad["matched_count"] >= 4
        assert ref_bad["status"] == "drift"
        assert ref_bad["drift_detected"] is True

        canvas = np.full((480, 640, 3), 240, dtype=np.uint8)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        tag_sz = 20
        placed = 0
        placed_centers = []
        for name, xyz in fk.items():
            uv = project_point(p0, xyz)
            if uv is None:
                continue
            cx, cy = int(round(uv[0])), int(round(uv[1]))
            if any(abs(cx - px) < tag_sz + 4 and abs(cy - py) < tag_sz + 4 for px, py in placed_centers):
                continue
            x0, y0 = cx - tag_sz // 2, cy - tag_sz // 2
            if x0 < 4 or y0 < 4 or x0 + tag_sz >= 636 or y0 + tag_sz >= 476:
                continue
            mid = MARKER_ARUCO_IDS[name]
            tag = cv2.aruco.generateImageMarker(dictionary, mid, tag_sz)
            canvas[y0:y0 + tag_sz, x0:x0 + tag_sz] = cv2.cvtColor(tag, cv2.COLOR_GRAY2BGR)
            placed_centers.append((cx, cy))
            placed += 1
        assert placed >= 4

        cam_ok = evaluate_camera_reference(
            canvas, None, dict(REST_JOINT_DEG), p0, DEFAULT_ROBOT_MODEL, drift_thresh_px=15.0,
        )
        assert cam_ok["status"] == "match"
        assert cam_ok["drift_detected"] is False

        cam_bad = evaluate_camera_reference(
            canvas, None, dict(REST_JOINT_DEG), p_shifted, DEFAULT_ROBOT_MODEL, drift_thresh_px=15.0,
        )
        assert cam_bad["status"] == "drift"
        assert cam_bad["drift_detected"] is True
    finally:
        env.close()


def test_raw_full_resolution_frames_and_brightness_normalization():
    env = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        cam_dark = PerturbedDualCamera(env, brightness_delta=-220.0)
        dark_f0, _ = cam_dark.read_pair()
        assert dark_f0.shape == (480, 640, 3)
        status = frame_brightness_status(dark_f0)
        assert status["status"] == "dark"
        norm, info = normalize_for_vision(dark_f0)
        assert info["status"] == "dark"
        assert norm.shape == dark_f0.shape
        assert not np.array_equal(norm, dark_f0)
        assert float(norm.mean()) > float(dark_f0.mean()) + 20.0
    finally:
        env.close()


def _draw_3d_prism(img, box, *, top_gray=64, left_gray=22, right_gray=42):
    x0, y0, x1, y1 = (int(v) for v in box)
    bw = x1 - x0
    bh = y1 - y0
    split_y = y0 + max(4, bh // 4)
    split_x = x0 + max(4, bw // 2)
    img[y0:split_y, x0:x1] = top_gray
    img[split_y:y1, x0:split_x] = left_gray
    img[split_y:y1, split_x:x1] = right_gray


@pytest.mark.parametrize("box_x", [120, 300, 480])
@pytest.mark.parametrize("shadow_strength", [0.20, 0.30, 0.45, 0.55])
@pytest.mark.parametrize("reversed_grad", [False, True])
def test_inspect_desk_spot_survives_shadow_gradient_without_false_cleared(box_x, shadow_strength, reversed_grad):
    from vision.target_spot import sample_dark_box_appearance

    h, w = 480, 640
    bw, bh = 32, 64
    y0 = 200
    box = (box_x, y0, box_x + bw, y0 + bh)
    base = np.full((h, w, 3), 235, dtype=np.uint8)
    _draw_3d_prism(base, box)
    ref_info = sample_dark_box_appearance(base, box)
    assert ref_info is not None

    grad = np.linspace(1.0 - shadow_strength, 1.0, w, dtype=np.float32)
    if reversed_grad:
        grad = grad[::-1]
    shadowed = np.clip(base.astype(np.float32) * grad[None, :, None], 0, 255).astype(np.uint8)
    res_present = inspect_desk_spot(shadowed, box, ref_info)
    assert res_present["status"] == "upright_present"
    assert res_present["upright"] is True

    empty_base = np.full((h, w, 3), 235, dtype=np.uint8)
    empty_shadowed = np.clip(empty_base.astype(np.float32) * grad[None, :, None], 0, 255).astype(np.uint8)
    res_empty = inspect_desk_spot(empty_shadowed, box, ref_info)
    assert res_empty["status"] == "cleared"
    assert res_empty["upright"] is False


def test_inspect_desk_spot_rejects_silhouette_shadow_on_empty_desk():
    import cv2
    from harness import project_eraser_drag_boxes
    from vision.target_spot import sample_dark_box_appearance

    env = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        p0 = mujoco_projection_matrix(env, "side_cam")
        p1 = mujoco_projection_matrix(env, "top_cam")
        env.set_pen_pose(0.23, 0.0, 0.0)
        raw_real = env.render_multicam(("side_cam", "top_cam"))
        f0, f1 = np.asarray(raw_real["side_cam"]), np.asarray(raw_real["top_cam"])
        b0, b1 = project_eraser_drag_boxes(env, p0, p1)
        env.set_pen_pose(2.0, 2.0, 0.0)
        raw_empty = env.render_multicam(("side_cam", "top_cam"))
        e0, e1 = np.asarray(raw_empty["side_cam"]), np.asarray(raw_empty["top_cam"])
    finally:
        env.close()

    grad = np.linspace(0.50, 1.0, f0.shape[1], dtype=np.float32)[None, :, None]
    rng = np.random.default_rng(11)
    for f_real, f_empty, box in ((f0, e0, b0), (f1, e1, b1)):
        ref = sample_dark_box_appearance(f_real, box)
        assert ref is not None and ref.get("outline_px")
        assert inspect_desk_spot(f_real, box, ref)["upright"] is True
        real_grad = np.clip(f_real.astype(np.float32) * grad, 0, 255).astype(np.uint8)
        assert inspect_desk_spot(real_grad, box, ref)["upright"] is True

        for transform in (
            lambda x: np.clip(x.astype(np.float32) * 1.8, 0, 255).astype(np.uint8),
            lambda x: np.clip(x.astype(np.float32) + 40.0, 0, 255).astype(np.uint8),
            lambda x: np.clip(x.astype(np.float32) * 0.25, 0, 255).astype(np.uint8),
            lambda x, r=np.random.default_rng(103): np.clip(x.astype(np.float32) + r.normal(0.0, 3.0, x.shape), 0, 255).astype(np.uint8),
        ):
            res_real = inspect_desk_spot(transform(f_real), box, ref)
            assert res_real["status"] == "upright_present"
            assert res_real["upright"] is True

        outline = np.asarray(ref["outline_px"], dtype=np.float32)
        for level, blur_k, offset in (
            (0.12, 0, (0, 0)),
            (0.18, 0, (0, 0)),
            (0.25, 0, (0, 0)),
            (0.18, 3, (0, 0)),
            (0.18, 5, (0, 0)),
            (0.18, 0, (2, 0)),
            (0.18, 0, (-3, 2)),
        ):
            shifted = outline + np.array(offset, dtype=np.float32)
            mask = np.zeros(f_empty.shape[:2], dtype=np.float32)
            cv2.fillConvexPoly(mask, np.rint(shifted).astype(np.int32), 1.0)
            if blur_k:
                mask = cv2.GaussianBlur(mask, (blur_k, blur_k), 0)
            shadow = np.clip(
                f_empty.astype(np.float32) * (1.0 - (1.0 - level) * mask[..., None]),
                0,
                255,
            ).astype(np.uint8)
            res = inspect_desk_spot(shadow, box, ref)
            assert res["upright"] is False
            assert res["occupied"] is False

        sil_mask = np.zeros(f_empty.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(sil_mask, np.rint(outline).astype(np.int32), 255)
        ys, xs = np.nonzero(sil_mask > 0)
        for lo, hi in ((0.10, 0.22), (0.10, 0.32), (0.14, 0.30)):
            sh = f_empty.astype(np.float32).copy()
            t = (xs - xs.min()) / max(1, xs.max() - xs.min())
            sh[ys, xs] *= (lo + (hi - lo) * t)[:, None]
            res = inspect_desk_spot(np.clip(sh, 0, 255).astype(np.uint8), box, ref)
            assert res["upright"] is False
            assert res["occupied"] is False
        for sigma in (6.0, 8.0, 12.0):
            sh = f_empty.astype(np.float32).copy()
            sh[ys, xs] *= (0.18 + rng.normal(0.0, sigma / 255.0, size=(ys.size, 1)))
            res = inspect_desk_spot(np.clip(sh, 0, 255).astype(np.uint8), box, ref)
            assert res["upright"] is False
            assert res["occupied"] is False
        sh_wood = f_empty.astype(np.float32).copy()
        sh_wood[ys, xs] *= (0.18 * (0.55 + 0.30 * (0.5 + 0.5 * np.sin(xs / 3.0 + ys / 11.0)))[:, None])
        res_wood = inspect_desk_spot(np.clip(sh_wood, 0, 255).astype(np.uint8), box, ref)
        assert res_wood["upright"] is False
        assert res_wood["occupied"] is False

    for bw, bh in ((32, 64), (8, 10), (12, 20)):
        sbox = (300, 200, 300 + bw, 200 + bh)
        flat = np.full((480, 640, 3), 235, dtype=np.uint8)
        flat[sbox[1]:sbox[3], sbox[0]:sbox[2]] = 35
        flat_ref = sample_dark_box_appearance(flat, sbox)
        res_flat = inspect_desk_spot(flat, sbox, flat_ref)
        assert res_flat["status"] == "unknown"
        assert res_flat["upright"] is False
        assert res_flat["occupied"] is False


def test_inspect_desk_spot_illum_scale_tracks_deep_shadow_and_brightening():
    from vision.target_spot import sample_dark_box_appearance

    h, w = 480, 640
    bw, bh = 32, 64
    x0, y0 = 260, 200
    box = (x0, y0, x0 + bw, y0 + bh)

    dim_base = np.full((h, w, 3), 235, dtype=np.uint8)
    _draw_3d_prism(dim_base, box, top_gray=64, left_gray=22, right_gray=42)
    ref_dim = sample_dark_box_appearance(dim_base, box)
    assert ref_dim is not None
    deep_shadow = np.clip(dim_base.astype(np.float32) * 0.40, 0, 255).astype(np.uint8)
    res_dim = inspect_desk_spot(deep_shadow, box, ref_dim)
    assert res_dim["status"] == "upright_present"
    assert res_dim["upright"] is True
    empty_dim = np.full((h, w, 3), int(round(235 * 0.40)), dtype=np.uint8)
    assert inspect_desk_spot(empty_dim, box, ref_dim)["upright"] is False

    bright_base = np.full((h, w, 3), 160, dtype=np.uint8)
    _draw_3d_prism(bright_base, box, top_gray=88, left_gray=52, right_gray=70)
    ref_bright = sample_dark_box_appearance(bright_base, box)
    assert ref_bright is not None
    brightened = np.clip(bright_base.astype(np.float32) * 1.45, 0, 255).astype(np.uint8)
    res_bright = inspect_desk_spot(brightened, box, ref_bright)
    assert res_bright["status"] == "upright_present"
    assert res_bright["upright"] is True
    empty_bright = np.full((h, w, 3), int(round(160 * 1.45)), dtype=np.uint8)
    assert inspect_desk_spot(empty_bright, box, ref_bright)["upright"] is False

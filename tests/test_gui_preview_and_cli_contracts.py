from __future__ import annotations

import time

import pytest

from app import calibrate as app_cal
from app import grasp as app_grasp
from app import manual_gui
from app.dual_preview import canvas_to_image, image_to_canvas
from harness import build_calibrated_mujoco_session, project_eraser_drag_boxes


def test_preview_cameras_performs_zero_bus_reads_across_idle_moving_hold_and_estop(tmp_path):
    ctx = build_calibrated_mujoco_session(
        eraser_orientation="standing",
        pen_pose=(0.23, 0.0, 0.0),
        mode="real",
        use_perturbed_camera=True,
        bus_kwargs={"step_on_write_s": 0.01},
        out_dir=tmp_path,
    )
    try:
        ctx.session.observe()
        ctx.bus.reset_counters()
        views_idle, _meta_idle = ctx.session.preview_cameras()
        assert "cam0" in views_idle and "cam1" in views_idle
        assert ctx.bus.read_count == 0

        ctx.session.hold("test_hold")
        ctx.bus.reset_counters()
        ctx.session.preview_cameras()
        assert ctx.bus.read_count == 0

        ctx.session.estop()
        ctx.bus.reset_counters()
        ctx.session.preview_cameras()
        assert ctx.bus.read_count == 0

        ctx.session.release_estop()
        ctx.session.release_hold()
        with ctx.rig.io_lock:
            ctx.bus.reset_counters()
            t0 = time.monotonic()
            views_locked, _ = ctx.session.preview_cameras()
            elapsed = time.monotonic() - t0
            assert "cam0" in views_locked
            assert ctx.bus.read_count == 0
            assert elapsed < 1.5
    finally:
        ctx.env.close()


def test_rapid_redrag_partial_drag_and_auto_stop_preemption(tmp_path):
    ctx = build_calibrated_mujoco_session(
        eraser_orientation="standing",
        pen_pose=(0.23, 0.0, 0.0),
        mode="mujoco",
        out_dir=tmp_path,
    )
    try:
        _views, meta1 = ctx.session.preview_cameras()
        box0, box1 = project_eraser_drag_boxes(ctx.env, ctx.p_cam0, ctx.p_cam1)

        partial = ctx.session.set_drag_target(box0, None, label="eraser")
        assert partial["ok"] is False

        r1 = ctx.session.set_drag_target(box0, box1, label="eraser", frame_stamps=meta1.get("preview_stamps"))
        assert r1["ok"] is True

        _views2, meta2 = ctx.session.preview_cameras()
        r2 = ctx.session.set_drag_target(box0, box1, label="eraser", frame_stamps=meta2.get("preview_stamps"))
        assert r2["ok"] is True

        ctx.session.request_auto_stop()
        ctx.session.hold("gui_hold")
        assert ctx.rig.telemetry().state == "HOLD"
        ctx.session.estop()
        assert ctx.rig.estopped is True
    finally:
        ctx.env.close()


def test_dual_preview_coordinate_roundtrip():
    sizes = {"cam0": (640, 480), "cam1": (640, 480)}
    cam_id, u, v = canvas_to_image(160.0, 120.0, (640, 240), (320, 240), sizes)
    assert cam_id == "cam0"
    assert abs(u - 320.0) <= 1.0 and abs(v - 240.0) <= 1.0
    cx, cy = image_to_canvas("cam0", u, v, (640, 240), (320, 240), sizes)
    assert abs(cx - 160.0) <= 1.0 and abs(cy - 120.0) <= 1.0


def test_cli_gate_validation_grasp_calibrate_manual_gui_and_dual_uvc():
    g_args = app_grasp.parse_args(["--mode", "real"])
    g_err = app_grasp.validate_gate(g_args)
    assert g_err is not None and "confirm-live" in g_err

    c_args = app_cal.parse_args(["--mode", "real"])
    c_err = app_cal.validate_gate(c_args)
    assert c_err is not None and "confirm-live" in c_err

    m_bad_speed = manual_gui.parse_args(["--confirm-live", "--v-max", "0"])
    with pytest.raises(ValueError):
        manual_gui.validate_args(m_bad_speed)

    m_bad_torque = manual_gui.parse_args(["--confirm-live", "--torque-limit", "1500"])
    with pytest.raises(ValueError):
        manual_gui.validate_args(m_bad_torque)

    duvc = app_grasp.parse_args(["--dual-uvc"])
    assert duvc.cam0_name == "GENERAL - UVC"
    assert duvc.cam1_name == "GENERAL - UVC"
    assert (duvc.cam_width, duvc.cam_height) == (640, 480)
    assert (duvc.cam1_width, duvc.cam1_height) == (640, 480)

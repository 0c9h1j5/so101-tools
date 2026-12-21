from __future__ import annotations

import numpy as np
import pytest

from harness import build_calibrated_mujoco_session, project_eraser_drag_boxes


def _run_until_done(ctx, max_iters=64):
    outcomes = []
    saw_lifted = False
    for _ in range(max_iters):
        res = ctx.session.run_step()
        outcomes.append(res)
        gt = ctx.env.get_ground_truth_metrics()
        if gt.get("pen_lifted_success") or gt.get("max_pen_lift_m", 0.0) >= 0.05:
            saw_lifted = True
        if ctx.session.status().get("done"):
            break
    return outcomes, saw_lifted


@pytest.mark.parametrize(
    "pen_pose",
    [
        (0.23, 0.00, 0.0),
        (0.21, 0.04, 30.0),
        (0.24, -0.04, -35.0),
        (0.20, 0.08, 80.0),
        (0.20, -0.08, -80.0),
    ],
)
def test_full_pick_place_end_to_end_across_poses_and_orientations(pen_pose, tmp_path):
    ctx = build_calibrated_mujoco_session(
        eraser_orientation="standing",
        pen_pose=pen_pose,
        mode="mujoco",
        place_after_lift=True,
        max_steps=64,
        out_dir=tmp_path,
    )
    try:
        ctx.env.begin_grasp_trial()
        _outcomes, saw_lifted = _run_until_done(ctx, max_iters=64)
        st = ctx.session.status()
        gt = ctx.env.get_ground_truth_metrics()
        assert st["done"] is True
        assert saw_lifted is True
        assert gt["max_pen_lift_m"] >= 0.05
        assert gt["object_tilt_deg"] <= 5.0
        assert gt["object_desk_contact_count"] >= 3
        assert gt["object_support_stable"] is True
        assert gt["desk_arm_collision"] is False
    finally:
        ctx.env.close()


@pytest.mark.parametrize(
    "pen_pose",
    [
        (0.22, 0.03, -25.0),
        (0.24, -0.04, -55.0),
    ],
)
def test_full_pick_place_via_rendered_gui_drag_target(pen_pose, tmp_path):
    ctx = build_calibrated_mujoco_session(
        eraser_orientation="standing",
        pen_pose=pen_pose,
        mode="mujoco",
        place_after_lift=True,
        max_steps=64,
        out_dir=tmp_path,
    )
    try:
        ctx.env.begin_grasp_trial()
        _views, prev_meta = ctx.session.preview_cameras()
        box0, box1 = project_eraser_drag_boxes(ctx.env, ctx.p_cam0, ctx.p_cam1)
        drag_res = ctx.session.set_drag_target(
            box0,
            box1,
            label="eraser",
            frame_stamps=prev_meta.get("preview_stamps"),
        )
        assert drag_res["ok"] is True
        _outcomes, saw_lifted = _run_until_done(ctx, max_iters=64)
        st = ctx.session.status()
        gt = ctx.env.get_ground_truth_metrics()
        assert st["done"] is True
        assert saw_lifted is True
        assert gt["max_pen_lift_m"] >= 0.05
        assert gt["object_tilt_deg"] <= 5.0
        assert gt["object_desk_contact_count"] >= 3
        assert gt["object_support_stable"] is True
        assert gt["desk_arm_collision"] is False
    finally:
        ctx.env.close()


def test_pick_and_lift_under_realistic_deadband_and_droop(tmp_path):
    ctx = build_calibrated_mujoco_session(
        eraser_orientation="standing",
        pen_pose=(0.23, 0.0, 10.0),
        mode="mujoco",
        place_after_lift=False,
        max_steps=64,
        bus_kwargs={
            "deadband_deg": 0.4,
            "droop_deg": {"shoulder_lift": 0.5},
            "quantize_ticks": True,
        },
        out_dir=tmp_path,
    )
    try:
        ctx.env.begin_grasp_trial()
        _outcomes, saw_lifted = _run_until_done(ctx, max_iters=64)
        st = ctx.session.status()
        gt = ctx.env.get_ground_truth_metrics()
        assert st["done"] is True
        assert saw_lifted is True
        assert gt["max_pen_lift_m"] >= 0.05
        assert gt["desk_arm_collision"] is False
    finally:
        ctx.env.close()


class _LightingEnvProxy:
    def __init__(self, inner):
        self.inner = inner
        self.scale = 1.0
        self.delta = 0.0

    def render_multicam(self, cams):
        raw = self.inner.render_multicam(cams)
        if abs(self.scale - 1.0) <= 1e-6 and abs(self.delta) <= 1e-6:
            return raw
        return {
            name: np.clip(np.asarray(img, dtype=np.float32) * self.scale + self.delta, 0.0, 255.0).astype(np.uint8)
            for name, img in raw.items()
        }

    def __getattr__(self, name):
        return getattr(self.inner, name)


@pytest.mark.parametrize(
    ("scale", "delta"),
    [
        (1.8, 0.0),
        (1.0, 40.0),
        (0.25, 0.0),
    ],
)
def test_full_pick_place_post_retract_lighting_shifts_verify_placement(scale, delta, tmp_path):
    ctx = build_calibrated_mujoco_session(
        eraser_orientation="standing",
        pen_pose=(0.23, 0.0, 0.0),
        mode="mujoco",
        place_after_lift=True,
        max_steps=64,
        out_dir=tmp_path,
    )
    proxy = _LightingEnvProxy(ctx.env)
    ctx.session.mujoco_env = proxy
    try:
        ctx.env.begin_grasp_trial()
        shifted = False
        for _ in range(64):
            ctx.session.run_step()
            st = ctx.session.status()
            if not shifted and st.get("flags", {}).get("placed"):
                proxy.scale = scale
                proxy.delta = delta
                shifted = True
            if st.get("done"):
                break
        assert shifted is True
        assert ctx.session.status()["done"] is True
    finally:
        ctx.env.close()

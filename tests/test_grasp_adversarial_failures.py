from __future__ import annotations


import pytest

from domain.types import PlacementSupport
from harness import build_calibrated_mujoco_session


def _advance_until(ctx, predicate, max_steps=25):
    for _ in range(max_steps):
        obs = ctx.session.observe()
        state = ctx.session.build_policy_state(obs)
        if predicate(obs, state):
            return obs, state
        res = ctx.session.run_step()
        if ctx.session.status().get("done"):
            break
    obs = ctx.session.observe()
    return obs, ctx.session.build_policy_state(obs)


def test_empty_grab_when_eraser_removed_before_close_refuses_lift_and_done(tmp_path):
    ctx = build_calibrated_mujoco_session(
        eraser_orientation="standing",
        pen_pose=(0.23, 0.0, 0.0),
        mode="mujoco",
        place_after_lift=True,
        max_steps=40,
        out_dir=tmp_path,
    )
    try:
        obs, state = _advance_until(ctx, lambda _o, st: bool(st.get("can_close")), max_steps=20)
        assert state.get("can_close") is True
        ctx.env.set_pen_pose(0.45, 0.35, 0.0)
        close_res = ctx.session.execute_action(
            {"action": "gripper", "gripper": "close", "observation_id": obs.observation_id}
        )
        assert close_res.get("error") != "invalid_command"
        for _ in range(10):
            ctx.session.run_step()
        st = ctx.session.status()
        assert st["done"] is False
        assert st["flags"]["picked"] is False
    finally:
        ctx.env.close()


def test_mid_lift_drop_refuses_place_and_done(tmp_path):
    ctx = build_calibrated_mujoco_session(
        eraser_orientation="standing",
        pen_pose=(0.23, 0.0, 0.0),
        mode="mujoco",
        place_after_lift=True,
        max_steps=40,
        out_dir=tmp_path,
    )
    try:
        _obs, state = _advance_until(ctx, lambda _o, st: bool(st["flags"]["closed"]), max_steps=25)
        assert state["flags"]["closed"] is True
        ctx.env.set_pen_pose(0.42, -0.25, 0.0)
        for _ in range(15):
            ctx.session.run_step()
            if ctx.session.status().get("done"):
                break
        st = ctx.session.status()
        assert st["done"] is False
    finally:
        ctx.env.close()


@pytest.mark.parametrize("tilt_deg", [18.0, 25.0, 45.0])
def test_tipped_or_floating_placement_refuses_place_verified_and_done(tilt_deg, tmp_path):
    ctx = build_calibrated_mujoco_session(
        eraser_orientation="standing",
        pen_pose=(0.23, 0.0, 0.0),
        mode="mujoco",
        place_after_lift=True,
        max_steps=45,
        out_dir=tmp_path,
    )
    try:
        def bad_support_reader():
            now = ctx.clock()
            return PlacementSupport(
                pickup_id="bad",
                captured_monotonic=now,
                supported_since=now,
                normal_force_n=0.0,
                tilt_deg=tilt_deg,
                speed_mps=0.2,
            )

        ctx.session.support_reader = bad_support_reader
        for _ in range(45):
            ctx.session.run_step()
            if ctx.session.status().get("done"):
                break
        st = ctx.session.status()
        assert st["done"] is False
    finally:
        ctx.env.close()


@pytest.mark.parametrize("shift_m", [0.008, 0.020])
def test_human_mid_approach_shift_refuses_stale_close(shift_m, tmp_path):
    ctx = build_calibrated_mujoco_session(
        eraser_orientation="standing",
        pen_pose=(0.23, 0.0, 0.0),
        mode="mujoco",
        place_after_lift=False,
        max_steps=35,
        out_dir=tmp_path,
    )
    try:
        obs, state = _advance_until(ctx, lambda _o, st: bool(st.get("can_close")), max_steps=20)
        assert state.get("can_close") is True
        ctx.env.set_pen_pose(0.23 + shift_m, shift_m, 0.0)
        res = ctx.session.execute_refreshed_action(
            {"action": "gripper", "gripper": "close", "observation_id": obs.observation_id}
        )
        assert res["ok"] is False
        assert res.get("executed") is False
        assert res.get("outcome") == "scene_changed_during_policy"
    finally:
        ctx.env.close()


@pytest.mark.parametrize("shift_m", [0.008, 0.020])
def test_human_visible_target_shift_exceeding_xyz_tol_refuses_stale_action(shift_m, tmp_path):
    ctx = build_calibrated_mujoco_session(
        eraser_orientation="lying",
        pen_pose=(0.23, 0.0, 0.0),
        mode="mujoco",
        place_after_lift=False,
        max_steps=35,
        out_dir=tmp_path,
    )
    try:
        obs = ctx.session.observe()
        assert obs.target is not None
        ctx.env.set_pen_pose(0.23 + shift_m, shift_m, 0.0)
        res = ctx.session.execute_refreshed_action(
            {"action": "move_toward_target", "observation_id": obs.observation_id}
        )
        assert res["ok"] is False
        assert res.get("executed") is False
        assert res.get("outcome") == "scene_changed_during_policy"
    finally:
        ctx.env.close()


def test_camera_skew_300ms_and_camera_loss_block_observation_and_close(tmp_path):
    ctx = build_calibrated_mujoco_session(
        eraser_orientation="standing",
        pen_pose=(0.23, 0.0, 0.0),
        mode="real",
        use_perturbed_camera=True,
        camera_kwargs={"skew_s": 0.30},
        out_dir=tmp_path,
    )
    try:
        obs = ctx.session.observe()
        assert obs.valid is False
        res = ctx.session.execute_action(
            {"action": "gripper", "gripper": "close", "observation_id": obs.observation_id}
        )
        assert res["ok"] is False
        assert res.get("executed") is False
        assert res.get("error") is None
        assert "camera_frame_stale" in res.get("blocked", [])
    finally:
        ctx.env.close()


def test_sensorless_release_hold_does_not_clear_grasp_uncertainty_while_closed(tmp_path):
    ctx = build_calibrated_mujoco_session(
        eraser_orientation="standing",
        pen_pose=(0.23, 0.0, 0.0),
        mode="real",
        use_perturbed_camera=True,
        bus_kwargs={"step_on_write_s": 0.01},
        out_dir=tmp_path,
    )
    try:
        ctx.session.flags.closed = True
        ctx.session.hold("test_fault")
        manual = ctx.session.operator_manual_open()
        assert manual["ok"] is False
        st_before = ctx.session.build_policy_state(ctx.session.observe())
        assert "grasp_state_uncertain" in st_before["block_reasons"]
        rel = ctx.session.release_hold()
        assert rel["ok"] is True
        st_after = ctx.session.build_policy_state(ctx.session.observe())
        assert "grasp_state_uncertain" in st_after["block_reasons"]
    finally:
        ctx.env.close()

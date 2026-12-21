from __future__ import annotations


from control.rig import SimClock
from domain.types import PolicyDecision
from harness import build_calibrated_mujoco_session


def test_illegal_transitions_combined_motion_gripper_stale_and_missing_obs_id(tmp_path):
    obs_clock = SimClock(100.0)
    ctx = build_calibrated_mujoco_session(
        eraser_orientation="standing",
        pen_pose=(0.23, 0.0, 0.0),
        mode="real",
        use_perturbed_camera=True,
        bus_kwargs={"step_on_write_s": 0.01},
        out_dir=tmp_path,
        session_clock=obs_clock,
    )
    try:
        obs = ctx.session.observe()

        res_missing = ctx.session.execute_action({"action": "gripper", "gripper": "open"})
        assert res_missing["ok"] is False
        assert res_missing.get("executed") is False
        assert res_missing.get("outcome") == "observation_id_required"

        res_stale = ctx.session.execute_action(
            {"action": "gripper", "gripper": "open", "observation_id": "obs-99999"}
        )
        assert res_stale["ok"] is False
        assert res_stale.get("executed") is False
        assert res_stale.get("outcome") == "stale_command_observation"

        res_combined = ctx.session.execute_action(
            PolicyDecision(
                action="move_to",
                observation_id=obs.observation_id,
                xyz_m=(0.22, 0.0, 0.08),
                gripper="close",
            )
        )
        assert res_combined["ok"] is False
        assert res_combined.get("executed") is False
        assert res_combined.get("outcome") == "combined_motion_and_gripper_refused"

        res_target = ctx.session.execute_action(
            {"action": "set_target", "xyz_m": [0.23, 0.0, 0.04], "observation_id": obs.observation_id}
        )
        assert res_target["ok"] is False
        assert res_target.get("executed") is False
        assert res_target.get("outcome") == "set_target_disabled_in_real"

        obs_clock.advance(10.0)
        res_aged = ctx.session.execute_action(
            {"action": "gripper", "gripper": "open", "observation_id": obs.observation_id}
        )
        assert res_aged["ok"] is False
        assert res_aged.get("executed") is False
        assert res_aged.get("outcome") == "stale_command_observation"
    finally:
        ctx.env.close()


def test_airborne_open_refused_while_holding_picked_object(tmp_path):
    ctx = build_calibrated_mujoco_session(
        eraser_orientation="standing",
        pen_pose=(0.23, 0.0, 0.0),
        mode="mujoco",
        place_after_lift=True,
        max_steps=40,
        out_dir=tmp_path,
    )
    try:
        for _ in range(35):
            ctx.session.run_step()
            if ctx.session.flags.picked:
                break
        assert ctx.session.flags.picked is True
        obs = ctx.session.observe()
        res = ctx.session.execute_action(
            {"action": "gripper", "gripper": "open", "observation_id": obs.observation_id}
        )
        assert res["ok"] is False
        assert res.get("executed") is False
        assert res.get("outcome") == "airborne_open_refused"
    finally:
        ctx.env.close()


def test_max_steps_and_done_guards_block_further_motion(tmp_path):
    ctx = build_calibrated_mujoco_session(
        eraser_orientation="standing",
        pen_pose=(0.23, 0.0, 0.0),
        mode="mujoco",
        place_after_lift=False,
        max_steps=2,
        out_dir=tmp_path,
    )
    try:
        ctx.session.run_step()
        ctx.session.run_step()
        third = ctx.session.run_step()
        assert third["ok"] is False
        assert third.get("outcome") == "max_steps_reached"
    finally:
        ctx.env.close()


def test_operator_return_rest_refused_while_loaded(tmp_path):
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
        res = ctx.session.operator_return_rest()
        assert res["ok"] is False
        assert res["outcome"] == "release_object_first"
    finally:
        ctx.env.close()


def test_operator_recovery_respects_tighter_operator_governor_limits(tmp_path):
    ctx = build_calibrated_mujoco_session(
        eraser_orientation="standing",
        pen_pose=(0.23, 0.0, 0.0),
        mode="real",
        v_max=5.0,
        a_max=20.0,
        max_cmd_delta_deg=5.0,
        use_perturbed_camera=True,
        bus_kwargs={"step_on_write_s": 0.01},
        out_dir=tmp_path,
    )
    try:
        observed_v_max = []
        observed_a_max = []
        observed_cmd_delta = []

        def on_write(name, _motor, _value):
            if name == "Goal_Position":
                cfg = ctx.rig.governor.cfg
                observed_v_max.append(cfg.v_max_deg_s)
                observed_a_max.append(cfg.a_max_deg_s2)
                observed_cmd_delta.append(cfg.max_cmd_delta_deg)

        ctx.bus.on_write_hook = on_write
        ctx.session.operator_manual_open()
        ctx.session.operator_return_rest()
        assert observed_v_max
        assert max(observed_v_max) <= 5.0 + 1e-6
        assert max(observed_a_max) <= 20.0 + 1e-6
        assert max(observed_cmd_delta) <= 5.0 + 1e-6
    finally:
        ctx.env.close()


def test_estop_and_hold_survive_shutdown_and_bus_fault_during_manual_open_marks_uncertain(tmp_path):
    ctx = build_calibrated_mujoco_session(
        eraser_orientation="standing",
        pen_pose=(0.23, 0.0, 0.0),
        mode="real",
        use_perturbed_camera=True,
        bus_kwargs={"step_on_write_s": 0.01},
        out_dir=tmp_path,
    )
    try:
        ctx.session.hold("operator_check")
        sd_hold = ctx.session.shutdown()
        assert sd_hold["ok"] is False
        assert sd_hold["error"] == "stop_latched"

        ctx.session.estop()
        sd_estop = ctx.session.shutdown()
        assert sd_estop["ok"] is False
        assert sd_estop["error"] == "stop_latched"

        ctx.session.release_estop()
        ctx.session.release_hold()
        ctx.bus.write_fail_counts["Goal_Position"] = 10
        res = ctx.session.operator_manual_open()
        assert res["ok"] is False
        st_after = ctx.session.build_policy_state(ctx.session.observe())
        assert "grasp_state_uncertain" in st_after["block_reasons"]
    finally:
        ctx.env.close()

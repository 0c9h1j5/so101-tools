from __future__ import annotations

import ast
from pathlib import Path

import pytest

from domain.types import JOINTS
from hardware.win_bus import (
    SAFE_SPEED_STEPS,
    apply_ram_safety_limits,
    deg_s2_to_sts3215_accel,
    deg_s_to_sts3215_speed_steps,
    write_ram_register,
)
from safety.governor import (
    HARD_MAX_ACCEL_DEG_S2,
    HARD_MAX_LEAD_DEG,
    HARD_MAX_STEP_DEG,
    HARD_MAX_VEL_DEG_S,
    GovernorConfig,
)
from sim.mujoco_sim import MuJoCoBus, MuJoCoSimEnv, simulated_calibration
from harness import FaultyServoBus, build_faulty_mujoco_rig


def test_safety_package_has_no_hardware_imports():
    safety_dir = Path(__file__).resolve().parents[1] / "src" / "safety"
    forbidden = {"serial", "cv2", "lerobot", "hardware", "win_bus", "mujoco"}
    for path in sorted(safety_dir.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden, f"{path.name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden, f"{path.name} imports from {node.module}"


def test_governor_config_clamps_hard_caps_and_rejects_invalid_values():
    cfg = GovernorConfig(
        v_max_deg_s=999.0,
        a_max_deg_s2=999.0,
        max_step_deg=5.0,
        max_lead_deg=50.0,
        active_joints=("shoulder_pan",),
    )
    assert cfg.v_max_deg_s == HARD_MAX_VEL_DEG_S
    assert cfg.a_max_deg_s2 == HARD_MAX_ACCEL_DEG_S2
    assert cfg.max_step_deg == HARD_MAX_STEP_DEG
    assert cfg.max_lead_deg == HARD_MAX_LEAD_DEG

    with pytest.raises(ValueError):
        GovernorConfig(v_max_deg_s=0.0)
    with pytest.raises(ValueError):
        GovernorConfig(a_max_deg_s2=-1.0)
    with pytest.raises(ValueError):
        GovernorConfig(max_step_deg=float("nan"))
    with pytest.raises(ValueError):
        GovernorConfig(active_joints=("gripper",), allow_gripper=False)
    with pytest.raises(ValueError):
        GovernorConfig(workspace_window_deg={"shoulder_pan": (10.0, -10.0)})
    with pytest.raises(ValueError, match="workspace_window_deg keys must be strings"):
        GovernorConfig(workspace_window_deg={10 ** 5000: (0.0, 1.0)})
    with pytest.raises(ValueError, match="workspace_window_deg keys must be strings"):
        GovernorConfig(workspace_window_deg={123: (0.0, 1.0)})


def test_win_bus_ram_safety_limits_and_whitelist():
    env = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        cal = simulated_calibration()
        bus = FaultyServoBus(MuJoCoBus(env, calibration=cal))
        plan = apply_ram_safety_limits(
            bus,
            JOINTS,
            vel_deg_s=100.0,
            accel_deg_s2=500.0,
            torque_limit={j: 500 if j == "gripper" else 750 for j in JOINTS},
        )
        assert plan["Goal_Velocity"] == SAFE_SPEED_STEPS
        assert plan["Acceleration"] == deg_s2_to_sts3215_accel(HARD_MAX_ACCEL_DEG_S2)
        assert deg_s_to_sts3215_speed_steps(5.0) <= SAFE_SPEED_STEPS
        with pytest.raises(ValueError):
            write_ram_register(bus, "Maximum_Acceleration", "shoulder_pan", 10)
        with pytest.raises(ValueError):
            write_ram_register(bus, "torque_limit", "shoulder_pan", True)
        with pytest.raises(ValueError):
            apply_ram_safety_limits(bus, JOINTS, torque_limit=1500)
        with pytest.raises(RuntimeError):
            bus.configure_motors()
    finally:
        env.close()


def test_governor_enforces_velocity_step_and_estop_latch():
    env = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        rig, bus, clock = build_faulty_mujoco_rig(
            env,
            v_max=5.0,
            a_max=20.0,
            max_step_deg=0.16,
            max_cmd_delta_deg=3.0,
        )
        start = rig.present_deg()["shoulder_pan"]
        assert rig.request_relative({"shoulder_pan": 20.0}) is False
        assert rig.request_relative({"shoulder_pan": 2.5}) is True
        prev = start
        max_tick_delta = 0.0
        for _ in range(40):
            rig.tick()
            cur = rig.present_deg()["shoulder_pan"]
            max_tick_delta = max(max_tick_delta, abs(cur - prev))
            prev = cur
        assert 0.0 < max_tick_delta <= 0.5
        assert abs(rig.present_deg()["shoulder_pan"] - start) <= 3.0
        res = rig.estop()
        assert res["ok"] is True
        assert rig.estopped is True
        assert rig.telemetry().state == "ESTOP"
        assert rig.release_hold() is False
        assert rig.estopped is True
        assert rig.release_estop() is True
        assert rig.estopped is False
    finally:
        env.close()


@pytest.mark.parametrize("refusal_count", [1, 2, 3, 4, 100])
def test_bus_write_refusal_during_stop_locks_hold_with_zero_residual_drift(refusal_count):
    env = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        rig, bus, clock = build_faulty_mujoco_rig(env, v_max=8.0, a_max=25.0)
        rig.request_relative({"shoulder_pan": 12.0})
        for _ in range(15):
            rig.tick()
        bus.write_fail_counts["Goal_Position"] = refusal_count
        bus.write_refuse_mode = "false"
        ok = rig.cancel_motion()
        pose_after_stop = rig.present_deg()
        if refusal_count >= 3:
            assert ok is False
            assert rig.telemetry().state in ("HOLD", "ESTOP")
            assert rig.telemetry().hold_reason == "unconfirmed_stop"
            assert rig.arm.state == "off"
            assert rig.move_relative({"shoulder_pan": 5.0}) is False
            for _ in range(10):
                rig.tick()
            pose_later = rig.present_deg()
            assert max(abs(pose_later[j] - pose_after_stop[j]) for j in JOINTS) <= 1.0
            bus.write_fail_counts.clear()
            assert rig.release_hold() is True
        else:
            assert ok is True
            assert rig.motion_stop_pending is False
            assert rig.telemetry().state != "HOLD"
            assert rig.telemetry().hold_reason != "unconfirmed_stop"
            for _ in range(5):
                rig.tick()
            pose_later = rig.present_deg()
            assert max(abs(pose_later[j] - pose_after_stop[j]) for j in JOINTS) <= 1.0
            assert rig.move_relative({"shoulder_pan": 2.0}) is True
    finally:
        env.close()


def test_estop_write_refusal_reports_unheld_and_blocks_release_until_verified_stop():
    env = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        rig, bus, clock = build_faulty_mujoco_rig(env, v_max=8.0, a_max=25.0)
        assert rig.request_relative({"shoulder_pan": 2.5}) is True
        for _ in range(10):
            rig.tick()
        bus.write_fail_counts["Goal_Position"] = 10
        bus.write_refuse_mode = "false"
        res = rig.estop()
        assert res["ok"] is False
        assert res["held"] is False
        assert res["error"] == "estop_stop_failed"
        assert rig.estopped is True
        assert rig.release_estop() is False
        bus.write_fail_counts.clear()
        rig.tick()
        assert rig.release_estop() is True
        assert rig.estopped is False
    finally:
        env.close()


def test_watchdog_distinguishes_idle_gap_from_active_tracking_stall():
    env = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        rig, bus, clock = build_faulty_mujoco_rig(
            env,
            v_max=8.0,
            a_max=25.0,
            mode="real",
            use_sim_clock=False,
            bus_kwargs={"step_on_write_s": 0.01},
        )
        rig.tick()
        assert rig.telemetry().state == "READY"
        clock.advance(2.5)
        rig.tick()
        clock.advance(0.02)
        rig.tick()
        assert rig.telemetry().state == "READY"

        assert rig.request_relative({"shoulder_pan": 2.5}) is True
        clock.advance(0.02)
        rig.tick()
        assert rig.telemetry().state == "TRACKING"
        clock.advance(0.5)
        rig.tick()
        clock.advance(0.02)
        rig.tick()
        assert rig.telemetry().state == "HOLD"
        assert "watchdog" in rig.telemetry().hold_reason.lower()
    finally:
        env.close()


def test_servo_overtemp_and_status_fault_trigger_safety_stop():
    env = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        rig, bus, clock = build_faulty_mujoco_rig(env, v_max=8.0, a_max=25.0)
        rig.tick()
        bus.temp_overrides["shoulder_lift"] = 75
        clock.advance(0.6)
        rig.tick()
        assert rig.arm.state == "off" or rig.telemetry().state in ("HOLD", "ESTOP")
    finally:
        env.close()

    env2 = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        rig2, bus2, clock2 = build_faulty_mujoco_rig(env2, v_max=8.0, a_max=25.0)
        rig2.tick()
        bus2.status_overrides["elbow_flex"] = 0x20
        clock2.advance(0.6)
        rig2.tick()
        assert rig2.arm.state == "off" or rig2.telemetry().state in ("HOLD", "ESTOP")
    finally:
        env2.close()


def test_sts3215_deadband_droop_quantization_and_zero_residual_runaway_block():
    env = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        rig, bus, clock = build_faulty_mujoco_rig(
            env,
            v_max=8.0,
            a_max=25.0,
            max_cmd_delta_deg=15.0,
            mode="mujoco",
            contact_guard=True,
            bus_kwargs={
                "deadband_deg": 1.0,
                "droop_deg": {"shoulder_lift": 1.2},
                "quantize_ticks": True,
            },
        )
        start = rig.present_deg()
        rig.move_relative({"shoulder_pan": 10.0}, step_deg=2.5)
        end = rig.present_deg()
        assert abs(end["shoulder_pan"] - start["shoulder_pan"]) >= 0.9

        frozen = bus.sync_read("Present_Position")
        bus.freeze_ticks = dict(frozen)
        pose_before_fault = rig.present_deg()
        assert rig.request_relative({"shoulder_lift": 12.0}) is True
        fault_triggered = False
        for _ in range(150):
            rig.tick()
            if rig.telemetry().state in ("HOLD", "ESTOP") or rig.arm.state == "off":
                fault_triggered = True
                break
        assert fault_triggered is True
        assert rig.telemetry().state in ("HOLD", "ESTOP") or rig.arm.state == "off"
        pose_after_fault = rig.present_deg()
        assert max(abs(pose_after_fault[j] - pose_before_fault[j]) for j in JOINTS) <= 0.5
    finally:
        env.close()

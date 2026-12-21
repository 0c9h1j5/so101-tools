from __future__ import annotations

import threading
import time

from control.follow import FollowSession
from policy.llm import VlmPolicy
from sim.mujoco_sim import MuJoCoSimEnv


def _base_vlm_state(now, oid="obs-1"):
    return {
        "observation_id": oid,
        "captured_monotonic": now,
        "calibration_valid": True,
        "task_mode": "pick_and_place",
        "target": {"xyz_m": [0.22, 0.0, 0.02], "label": "eraser"},
        "allowed_actions": ["move_to", "move_delta", "gripper", "hold", "done"],
    }


def test_vlm_policy_valid_actions_and_verified_done():
    now = 100.0
    clock = lambda: now

    responses = [
        {"observation_id": "obs-1", "action": "move_to", "confidence": 0.9, "xyz_m": [0.22, 0.0, 0.05], "yaw_deg": 10.0},
        {"observation_id": "obs-2", "action": "move_delta", "confidence": 0.85, "delta_m": [0.0, 0.0, 0.02]},
        {"observation_id": "obs-3", "action": "gripper", "confidence": 0.95, "gripper": "open"},
    ]
    idx = [0]

    def transport(_payload, _timeout):
        out = responses[idx[0]]
        idx[0] += 1
        return out

    policy = VlmPolicy(transport, timeout=1.0, confidence_min=0.4, max_age_s=2.0, clock=clock)

    d1 = policy.decide(_base_vlm_state(now, "obs-1"))
    assert d1.action == "move_to"
    assert d1.xyz_m == (0.22, 0.0, 0.05)
    assert d1.yaw_deg == 10.0

    d2 = policy.decide(_base_vlm_state(now, "obs-2"))
    assert d2.action == "move_delta"
    assert d2.delta_m == (0.0, 0.0, 0.02)

    d3 = policy.decide(_base_vlm_state(now, "obs-3"))
    assert d3.action == "gripper"
    assert d3.gripper == "open"

    done_state = _base_vlm_state(now, "obs-4")
    done_state["place_verified"] = True
    d4 = policy.decide(done_state)
    assert d4.action == "done"
    assert d4.reason == "verified_completion"


def test_vlm_policy_rejects_malformed_stale_duplicate_and_timeout():
    now = 200.0
    clock = lambda: now
    next_resp = [None]

    def transport(_payload, _timeout):
        val = next_resp[0]
        if callable(val):
            return val()
        return val

    policy = VlmPolicy(transport, timeout=0.15, confidence_min=0.5, max_age_s=2.0, clock=clock)

    assert policy.decide({"observation_id": ""}).reason == "missing_observation"

    stale = _base_vlm_state(now - 5.0, "obs-stale")
    assert policy.decide(stale).reason == "stale_observation"

    no_cal = _base_vlm_state(now, "obs-nocal")
    no_cal["calibration_valid"] = False
    assert policy.decide(no_cal).reason == "invalid_calibration"

    bad_cases = [
        ("obs-b1", "not-a-dict", "invalid_response"),
        ("obs-b2", {"observation_id": "wrong", "action": "hold", "confidence": 0.9}, "mismatched_response"),
        ("obs-b3", {"observation_id": "obs-b3", "action": "fly", "confidence": 0.9}, "invalid_action"),
        ("obs-b4", {"observation_id": "obs-b4", "action": "hold", "confidence": float("nan")}, "low_confidence"),
        ("obs-b5", {"observation_id": "obs-b5", "action": "hold", "confidence": True}, "low_confidence"),
        ("obs-b6", {"observation_id": "obs-b6", "action": "move_to", "confidence": 0.9}, "missing_xyz_m"),
        ("obs-b7", {"observation_id": "obs-b7", "action": "move_delta", "confidence": 0.9}, "missing_delta_m"),
        ("obs-b8", {"observation_id": "obs-b8", "action": "gripper", "confidence": 0.9}, "missing_gripper_state"),
        ("obs-b9", {"observation_id": "obs-b9", "action": "hold", "confidence": 0.9, "yaw_deg": float("inf")}, "invalid_yaw_deg"),
        ("obs-b10", {"observation_id": "obs-b10", "action": "move_to", "confidence": 1.5, "xyz_m": [0.22, 0.0, 0.05]}, "low_confidence"),
        ("obs-b11", {"observation_id": "obs-b11", "action": "move_to", "confidence": 5.0, "xyz_m": [0.22, 0.0, 0.05]}, "low_confidence"),
        ("obs-b12", {"observation_id": "obs-b12", "action": "move_to", "confidence": -0.5, "xyz_m": [0.22, 0.0, 0.05]}, "low_confidence"),
    ]
    for oid, resp, expected_reason in bad_cases:
        next_resp[0] = resp
        dec = policy.decide(_base_vlm_state(now, oid))
        assert dec.action == "hold"
        assert dec.reason == expected_reason

    import pytest
    for bad_min in (float("nan"), float("inf"), 1.5, -0.1, True):
        with pytest.raises(ValueError):
            VlmPolicy(transport, confidence_min=bad_min)

    huge = 10 ** 400
    for bad_min in (huge, -huge):
        with pytest.raises(ValueError):
            VlmPolicy(transport, confidence_min=bad_min)

    huge_cases = [
        ("obs-huge-conf", {"action": "move_to", "confidence": huge, "xyz_m": [0.22, 0.0, 0.05]}, "low_confidence"),
        ("obs-neghuge-conf", {"action": "move_to", "confidence": -huge, "xyz_m": [0.22, 0.0, 0.05]}, "low_confidence"),
        ("obs-huge-xyz", {"action": "move_to", "confidence": 0.9, "xyz_m": [huge, 0.0, 0.05]}, "missing_xyz_m"),
        ("obs-huge-delta", {"action": "move_delta", "confidence": 0.9, "delta_m": [huge, 0.0, 0.0]}, "missing_delta_m"),
        ("obs-huge-yaw", {"action": "move_to", "confidence": 0.9, "xyz_m": [0.22, 0.0, 0.05], "yaw_deg": huge}, "invalid_yaw_deg"),
        ("obs-huge-pitch", {"action": "move_to", "confidence": 0.9, "xyz_m": [0.22, 0.0, 0.05], "pitch_deg": huge}, "invalid_pitch_deg"),
    ]
    for oid, resp, expected_reason in huge_cases:
        next_resp[0] = dict(resp, observation_id=oid)
        dec = policy.decide(_base_vlm_state(now, oid))
        assert dec.action == "hold"
        assert dec.reason == expected_reason

    assert policy.decide(_base_vlm_state(now, "obs-b1")).reason == "duplicate_observation"

    release = threading.Event()
    next_resp[0] = lambda: (release.wait(timeout=2.0), {"action": "hold", "confidence": 0.9})[1]
    try:
        dec_to = policy.decide(_base_vlm_state(now, "obs-timeout"))
        assert dec_to.action == "hold"
        assert "timeout_or_transport_error" in dec_to.reason
    finally:
        release.set()


def test_follow_session_dry_run_and_mujoco_hold_estop_and_shutdown(tmp_path):
    import pytest
    from control.server import BridgeError

    dry = FollowSession.create_dry_run(
        require_deadman=False,
        agent_enabled=True,
        snapshot_dir=tmp_path / "snaps_dry",
    )
    try:
        st = dry.status()
        assert st["mode"] == "dry_run"
        h = dry.agent_hold()
        assert h["state"] == "HOLD"
        dry.release_hold()
        dry.tick(0.02)
        assert dry.status()["state"] == "READY"
        es = dry.agent_estop()
        assert es["state"] == "ESTOP"
        assert dry.status()["state"] == "ESTOP"
        with pytest.raises(BridgeError):
            dry.agent_step({"shoulder_pan": 1.0}, wait=False)
    finally:
        dry.close()

    env = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        sess = FollowSession.create_mujoco(
            env,
            require_deadman=False,
            agent_enabled=True,
            owns_camera=False,
            snapshot_dir=tmp_path / "snaps_mj",
        )
        try:
            sess.start_loop(hz=50.0)
            time.sleep(0.15)
            assert sess.loop_running is True
            st_mj = sess.status()
            assert st_mj["mode"] == "mujoco"
            assert sess.agent_hold()["state"] == "HOLD"
            assert sess.agent_estop()["state"] == "ESTOP"
            assert sess.status()["state"] == "ESTOP"
            assert sess.stop_loop() is True
        finally:
            sess.close()
    finally:
        env.close()

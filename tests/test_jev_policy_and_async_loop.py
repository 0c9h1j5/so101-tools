from __future__ import annotations

import threading
import time

import pytest

from domain.types import PolicyDecision
from harness import AdversarialJevServer, build_calibrated_mujoco_session
from policy.jev import JevPolicy
from policy.loop import AsyncStepLoop
from vision.jev_client import JevAnswer, JevClient


def _ok_answers(move="hold", conf=0.95, grasp_ready=False, holding=False, fine="none"):
    return {
        "status": 200,
        "body": {
            "answers": {
                "next_move": {"value": move, "confidence": conf, "type": "Choice"},
                "fine_adjust": {"value": fine, "confidence": conf, "type": "Choice"},
                "grasp_ready": {"value": grasp_ready, "confidence": conf, "type": "Noul"},
                "holding_target": {"value": holding, "confidence": conf, "type": "Noul"},
            }
        },
    }


def test_real_http_jev_policy_drives_session_and_rejects_contradictory_or_low_confidence(tmp_path):
    responses = [
        _ok_answers(move="open_gripper", conf=0.92),
        _ok_answers(move="close_gripper", conf=0.95, grasp_ready=False),
        _ok_answers(move="open_gripper", conf=0.10),
    ]

    def handle(idx, _payload, _path):
        return responses[min(idx, len(responses) - 1)]

    srv = AdversarialJevServer(handle).start()
    ctx = build_calibrated_mujoco_session(
        eraser_orientation="standing",
        pen_pose=(0.23, 0.0, 0.0),
        mode="mujoco",
        out_dir=tmp_path,
    )
    try:
        client = JevClient("test-key", srv.url, timeout=2.0, total_timeout=2.5, max_retries=0)
        policy = JevPolicy(client, confidence_min=0.5)

        obs = ctx.session.observe()
        state = ctx.session.build_policy_state(obs)
        d0 = policy.decide(state)
        assert d0.action == "gripper" and d0.gripper == "open"
        assert d0.observation_id == obs.observation_id

        d1 = policy.decide(state)
        assert d1.action == "hold"

        d2 = policy.decide(state)
        assert d2.action == "hold"
    finally:
        srv.stop()
        ctx.env.close()


@pytest.mark.parametrize(
    "bad_spec",
    [
        {"status": 429, "body": {"error": "rate_limited"}},
        {"status": 503, "body": {"error": "unavailable"}},
        {"status": 200, "raw_bytes": b"{not-valid-json"},
    ],
)
def test_http_errors_and_malformed_json_hit_bounded_failure_limit_and_trigger_recovery(bad_spec, tmp_path):
    srv = AdversarialJevServer(lambda _i, _p, _path: bad_spec).start()
    ctx = build_calibrated_mujoco_session(mode="mujoco", out_dir=tmp_path)
    try:
        client = JevClient("test-key", srv.url, timeout=0.5, total_timeout=0.6, max_retries=0)
        policy = JevPolicy(client)
        base_state = ctx.session.build_policy_state(ctx.session.observe())
        dec = policy.decide(base_state)
        assert dec.action == "hold"
        assert "jev_error" in dec.reason

        recoveries = []
        seq = [0]

        def observe():
            seq[0] += 1
            st = dict(base_state)
            st["observation_id"] = f"obs-{seq[0]}"
            return st

        class RaisingJevPolicy:
            def decide(self, state):
                client.ask(state, {"next_move": {"type": "Choice", "instructions": "pick"}})
                return PolicyDecision(action="hold", observation_id=state["observation_id"])

        loop = AsyncStepLoop(
            observe,
            RaisingJevPolicy(),
            lambda _d: {"ok": True},
            timeout=1.0,
            failure_limit=2,
            on_recovery=recoveries.append,
        )
        for _ in range(4):
            loop.request_step()
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not recoveries:
                if loop.request_step():
                    break
                time.sleep(0.02)
            if recoveries:
                break
        assert any(ev.get("event") == "recovery_required" for ev in recoveries)
    finally:
        srv.stop()
        ctx.env.close()


def test_jev_client_enforces_hard_caller_deadline():
    release = threading.Event()
    srv = AdversarialJevServer(
        lambda _i, _p, _path: {"status": 200, "delay_s": 5.0, "wait_event": release, "body": _ok_answers()["body"]}
    ).start()
    try:
        client = JevClient("test-key", srv.url, timeout=5.0, total_timeout=0.35, max_retries=0)
        t0 = time.monotonic()
        with pytest.raises(RuntimeError):
            client.ask({"x": 1}, {"next_move": {"type": "Choice", "instructions": "pick"}})
        elapsed = time.monotonic() - t0
        assert elapsed <= 0.80
    finally:
        release.set()
        srv.stop()


def test_async_step_loop_survives_four_consecutive_hung_requests_without_deadlock(tmp_path):
    import requests as _requests

    release_hung = threading.Event()
    calls = [0]

    def handle(idx, _payload, _path):
        calls[0] += 1
        if idx < 4:
            return {"status": 200, "delay_s": 8.0, "wait_event": release_hung, "body": _ok_answers()["body"]}
        return _ok_answers(move="hold", conf=0.95)

    srv = AdversarialJevServer(handle).start()
    try:
        seq = [0]
        executed = []

        class DirectHttpPolicy:
            def decide(self, state):
                resp = _requests.post(srv.url + "/v1/systemone", json={"state": state}, timeout=10.0)
                resp.raise_for_status()
                return PolicyDecision(action="hold", observation_id=state["observation_id"])

        def observe():
            seq[0] += 1
            return {"observation_id": f"obs-{seq[0]}"}

        loop = AsyncStepLoop(
            observe,
            DirectHttpPolicy(),
            lambda d: (executed.append(d), {"ok": True})[1],
            timeout=0.15,
            failure_limit=10,
        )
        for _ in range(4):
            assert loop.request_step() is True
            time.sleep(0.25)

        assert loop.request_step() is True
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and not executed:
            time.sleep(0.02)
        assert len(executed) == 1
    finally:
        release_hung.set()
        srv.stop()


def test_async_step_loop_stop_and_resume_during_slow_policy_does_not_wedge_busy():
    release_slow = threading.Event()
    entered = threading.Event()
    executed = []
    seq = [0]

    class SlowThenFastPolicy:
        def __init__(self):
            self.n = 0

        def decide(self, state):
            self.n += 1
            if self.n == 1:
                entered.set()
                release_slow.wait(timeout=5.0)
            return PolicyDecision(action="hold", observation_id=state["observation_id"])

    def observe():
        seq[0] += 1
        return {"observation_id": f"obs-{seq[0]}"}

    loop = AsyncStepLoop(
        observe,
        SlowThenFastPolicy(),
        lambda d: (executed.append(d), {"ok": True})[1],
        timeout=4.0,
        failure_limit=3,
    )
    try:
        assert loop.request_step() is True
        assert entered.wait(timeout=1.0)
        loop.stop("operator_cancel")
        loop.resume()
        assert loop.request_step() is True
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and not executed:
            time.sleep(0.02)
        assert len(executed) == 1
    finally:
        release_slow.set()


def test_make_step_loop_does_not_drop_policy_images_on_concurrent_observe(tmp_path):
    captured_images = []
    done_ev = threading.Event()

    class InspectPolicy:
        def decide(self, state, images=None):
            captured_images.append(images)
            done_ev.set()
            return PolicyDecision(action="hold", observation_id=state["observation_id"])

    ctx = build_calibrated_mujoco_session(
        eraser_orientation="standing",
        pen_pose=(0.23, 0.0, 0.0),
        mode="mujoco",
        policy=InspectPolicy(),
        allow_image_upload=True,
        out_dir=tmp_path,
    )
    try:
        orig_decide = ctx.session.policy.decide

        class ConcurrentObservePolicy:
            def decide(self, state, images=None):
                return orig_decide(state, images)

        ctx.session.policy = ConcurrentObservePolicy()
        loop = ctx.session.make_step_loop(timeout=2.0, failure_limit=3)
        orig_observe = loop.observe

        def observe_then_race():
            state = orig_observe()
            ctx.session.observe()
            return state

        loop.observe = observe_then_race
        assert loop.request_step() is True
        assert done_ev.wait(timeout=3.0)
        assert captured_images
        assert captured_images[0] is not None
        assert len(captured_images[0]) >= 2
    finally:
        ctx.env.close()


def test_jev_policy_and_answer_reject_non_finite_confidence(tmp_path):
    for bad_conf in (float("nan"), float("inf"), float("-inf")):
        ans = JevAnswer.from_raw("next_move", {"value": "open_gripper", "confidence": bad_conf, "type": "Choice"})
        assert ans.confidence == 0.0

    raw_payloads = [
        b'{"answers": {"next_move": {"value": "open_gripper", "confidence": NaN, "type": "Choice"}}}',
        b'{"answers": {"next_move": {"value": "open_gripper", "confidence": 1e309, "type": "Choice"}}}',
    ]

    def handle(idx, _payload, _path):
        return {"status": 200, "raw_bytes": raw_payloads[min(idx, len(raw_payloads) - 1)]}

    srv = AdversarialJevServer(handle).start()
    ctx = build_calibrated_mujoco_session(mode="mujoco", out_dir=tmp_path)
    try:
        client = JevClient("test-key", srv.url, timeout=2.0, total_timeout=2.5, max_retries=0)
        policy = JevPolicy(client, confidence_min=0.5)
        state = ctx.session.build_policy_state(ctx.session.observe())
        for _ in range(2):
            dec = policy.decide(state)
            assert dec.action == "hold"
            assert dec.reason == "low_confidence"
            assert dec.confidence == 0.0
    finally:
        srv.stop()
        ctx.env.close()


def test_policy_confidence_bounds_and_confidence_min_validation(tmp_path):
    for bad_conf in (1.5, 5.0, -0.5, True, False, "0.9", " 0.9 "):
        ans = JevAnswer.from_raw("next_move", {"value": "open_gripper", "confidence": bad_conf, "type": "Choice"})
        assert ans.confidence == 0.0

    class StaticClient:
        def __init__(self, conf):
            self.conf = conf

        def ask(self, _state, _questions):
            nm = JevAnswer(name="next_move", type="choice", choice="open_gripper", value="open_gripper", confidence=self.conf)
            return {"next_move": nm}, {}

    for bad_min in (float("nan"), float("inf"), 1.5, -0.1, True):
        with pytest.raises(ValueError):
            JevPolicy(StaticClient(0.9), confidence_min=bad_min)

    ctx = build_calibrated_mujoco_session(mode="mujoco", out_dir=tmp_path)
    try:
        state = ctx.session.build_policy_state(ctx.session.observe())
        for out_of_range in (1.5, 5.0, -0.5, True):
            pol = JevPolicy(StaticClient(out_of_range), confidence_min=0.0)
            dec = pol.decide(state)
            assert dec.action == "hold"
            assert dec.reason == "low_confidence"

        for bad_conf in (1.5, 5.0, -0.5, True, "0.9", " 0.9 "):
            class BadConfPolicy:
                def decide(self, st, _images=None):
                    return PolicyDecision("gripper", bad_conf, "bad", st["observation_id"], gripper="open")

            ctx.session.policy = BadConfPolicy()
            res = ctx.session.run_step()
            assert res["action"] == "hold"
            assert res["reason"] == "invalid_decision"

        obs_id = ctx.session.observe().observation_id
        for bad_str in ("0.9", " 0.9 "):
            act_res = ctx.session.execute_action({
                "action": "gripper",
                "gripper": "open",
                "confidence": bad_str,
                "observation_id": obs_id,
            })
            assert act_res["ok"] is False
            assert act_res.get("error") == "invalid_command"
    finally:
        ctx.env.close()


def test_jev_and_policy_flow_huge_int_fail_closed(tmp_path):
    huge = 10 ** 400
    for val in (huge, -huge):
        ans = JevAnswer.from_raw("next_move", {"value": "open_gripper", "confidence": val, "type": "Choice"})
        assert ans.confidence == 0.0

    class StaticClient:
        def __init__(self, conf, holding=None):
            self.conf = conf
            self.holding = holding

        def ask(self, _state, _questions):
            move = "lift" if self.holding is not None else "open_gripper"
            answers = {"next_move": JevAnswer(name="next_move", type="choice", choice=move, value=move, confidence=self.conf)}
            if self.holding is not None:
                answers["holding_target"] = JevAnswer(name="holding_target", value=self.holding)
            return answers, {}

    for bad_min in (huge, -huge):
        with pytest.raises(ValueError):
            JevPolicy(StaticClient(0.9), confidence_min=bad_min)

    ctx = build_calibrated_mujoco_session(mode="mujoco", out_dir=tmp_path)
    try:
        state = ctx.session.build_policy_state(ctx.session.observe())
        for val in (huge, -huge):
            dec = JevPolicy(StaticClient(val), confidence_min=0.0).decide(state)
            assert dec.action == "hold"
            assert dec.reason == "low_confidence"

        lift_state = dict(state, flags=dict(state.get("flags") or {}, closed=True), allowed_actions=None)
        for val in (huge, -huge):
            dec_lift = JevPolicy(StaticClient(0.9, holding=val), confidence_min=0.0).decide(lift_state)
            assert isinstance(dec_lift, PolicyDecision)
            assert dec_lift.action == "hold"

        class HugeConfPolicy:
            def decide(self, st, _images=None):
                return PolicyDecision("gripper", huge, "huge", st["observation_id"], gripper="open")

        ctx.session.policy = HugeConfPolicy()
        res = ctx.session.run_step()
        assert res["action"] == "hold"
        assert res["reason"] == "invalid_decision"

        obs_id = ctx.session.observe().observation_id
        for bad_cmd in (
            {"action": "gripper", "gripper": "open", "confidence": huge, "observation_id": obs_id},
            {"action": "move_to", "xyz_m": [huge, 0.0, 0.05], "confidence": 0.9, "observation_id": obs_id},
            {"action": "move_delta", "delta_m": [huge, 0.0, 0.0], "confidence": 0.9, "observation_id": obs_id},
            {"action": "move_to", "xyz_m": [0.22, 0.0, 0.05], "yaw_deg": huge, "confidence": 0.9, "observation_id": obs_id},
            {"action": "move_to", "xyz_m": [0.22, 0.0, 0.05], "pitch_deg": huge, "confidence": 0.9, "observation_id": obs_id},
        ):
            act_res = ctx.session.execute_action(bad_cmd)
            assert act_res["ok"] is False
            assert act_res.get("error") == "invalid_command"
    finally:
        ctx.env.close()


def test_policy_and_command_mega_int_action_and_reason_fail_closed(tmp_path):
    from policy.llm import VlmPolicy

    mega = 10 ** 5000
    ans_type = JevAnswer.from_raw("next_move", {"type": mega, "value": "hold", "confidence": 0.9})
    assert ans_type.type == ""

    now = [100.0]
    vlm_state_base = {
        "captured_monotonic": 100.0,
        "target": {"xyz_m": [0.22, 0.0, 0.02]},
        "calibration_valid": True,
    }
    vlm_bad_action = VlmPolicy(
        lambda payload, _t: {"observation_id": payload["state"]["observation_id"], "action": mega, "confidence": 0.9},
        clock=lambda: now[0],
    )
    dec_vlm_action = vlm_bad_action.decide(dict(vlm_state_base, observation_id="vlm-1"))
    assert dec_vlm_action.action == "hold"
    assert dec_vlm_action.reason == "invalid_action"

    vlm_bad_reason = VlmPolicy(
        lambda payload, _t: {
            "observation_id": payload["state"]["observation_id"],
            "action": "hold",
            "confidence": 0.9,
            "reason": mega,
        },
        clock=lambda: now[0],
    )
    dec_vlm_reason = vlm_bad_reason.decide(dict(vlm_state_base, observation_id="vlm-2"))
    assert dec_vlm_reason.action == "hold"
    assert dec_vlm_reason.reason == ""

    class MegaClient:
        def __init__(self, choice, reason=""):
            self.choice = choice
            self.reason = reason

        def ask(self, _state, _questions):
            ans = JevAnswer(name="next_move", type="choice", choice=self.choice, value=self.choice, confidence=0.9)
            return {"next_move": ans}, {"reason": self.reason}

    ctx = build_calibrated_mujoco_session(mode="mujoco", out_dir=tmp_path)
    try:
        state = ctx.session.build_policy_state(ctx.session.observe())
        dec_jev_choice = JevPolicy(MegaClient(mega), confidence_min=0.0).decide(state)
        assert dec_jev_choice.action == "hold"
        dec_jev_reason = JevPolicy(MegaClient("hold", reason=mega), confidence_min=0.0).decide(state)
        assert dec_jev_reason.action == "hold"

        obs_id = ctx.session.observe().observation_id
        res_action = ctx.session.execute_action({"action": mega, "confidence": 0.9, "observation_id": obs_id})
        assert res_action["ok"] is False
        assert res_action["error"] == "invalid_command"

        res_reason = ctx.session.execute_action(
            {"action": "hold", "confidence": 0.9, "reason": mega, "observation_id": obs_id}
        )
        assert res_reason["ok"] is True
        assert res_reason["action"] == "hold"

        class MegaReasonPolicy:
            def decide(self, st, _images=None):
                return PolicyDecision("hold", 0.9, mega, st["observation_id"])

        ctx.session.policy = MegaReasonPolicy()
        res_step = ctx.session.run_step()
        assert res_step["action"] == "hold"
    finally:
        ctx.env.close()


def test_policy_decision_non_str_reason_and_obs_id_sanitized_for_http_and_status(tmp_path):
    import http.client
    import json
    from urllib.parse import urlparse
    from control.server import SessionServer
    from domain.types import jsonable

    mega = 10 ** 5000

    class MegaReasonPolicy:
        def decide(self, st, _images=None):
            return PolicyDecision("hold", 0.9, mega, st["observation_id"])

    class MegaObsPolicy:
        def decide(self, st, _images=None):
            return PolicyDecision("hold", 0.9, "ok", mega)

    def http_req(url, method, path, token, body=None):
        parsed = urlparse(url)
        conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5.0)
        try:
            hdrs = {"Authorization": f"Bearer {token}"}
            data = None if body is None else json.dumps(body).encode("utf-8")
            if data is not None:
                hdrs["Content-Type"] = "application/json"
            conn.request(method, path, body=data, headers=hdrs)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw)
        finally:
            conn.close()

    ctx = build_calibrated_mujoco_session(mode="mujoco", out_dir=tmp_path)
    srv = SessionServer(ctx.session, port=0, session_file=tmp_path / "grasp_session.json")
    try:
        srv.start()
        for pol, exp_reason in ((MegaReasonPolicy(), ""), (MegaObsPolicy(), "ok")):
            ctx.session.policy = pol
            direct_res = ctx.session.run_step()
            assert direct_res["action"] == "hold"
            assert direct_res["reason"] == exp_reason
            assert json.dumps(jsonable(direct_res), allow_nan=False)

            direct_st = ctx.session.status()
            assert json.dumps(jsonable(direct_st), allow_nan=False)
            assert direct_st["last_decision"]["reason"] == exp_reason
            assert isinstance(direct_st["last_decision"]["observation_id"], str)

            code_g, payload_g = http_req(srv.url, "POST", "/grasp", srv.token, body={})
            assert code_g == 200
            assert payload_g["action"] == "hold"
            assert payload_g["reason"] == exp_reason

            code_s, payload_s = http_req(srv.url, "GET", "/status", srv.token)
            assert code_s == 200
            assert payload_s["last_decision"]["reason"] == exp_reason
            assert isinstance(payload_s["last_decision"]["observation_id"], str)
    finally:
        srv.stop()
        ctx.env.close()

    class UnserializableSession:
        mode = "dry_run"

        def status(self):
            return {"ok": True, "huge": mega}

    bad_srv = SessionServer(UnserializableSession(), port=0, session_file=tmp_path / "bad_session.json")
    try:
        bad_srv.start()
        code_bad, payload_bad = http_req(bad_srv.url, "GET", "/status", bad_srv.token)
        assert code_bad == 500
        assert payload_bad["ok"] is False
        assert payload_bad["error"] == "internal"
        assert payload_bad["detail"] == "serialization_error"
    finally:
        bad_srv.stop()


def test_make_step_loop_rejects_invalid_failure_limit(tmp_path):
    ctx = build_calibrated_mujoco_session(mode="mujoco", out_dir=tmp_path)
    try:
        for bad_limit in (float("inf"), float("nan"), True, False, "3", 0, -1, 10 ** 5000):
            with pytest.raises(ValueError, match="failure_limit"):
                ctx.session.make_step_loop(timeout=1.0, failure_limit=bad_limit)
        loop = ctx.session.make_step_loop(timeout=1.0, failure_limit=3)
        assert loop.failure_limit == 3
    finally:
        ctx.env.close()

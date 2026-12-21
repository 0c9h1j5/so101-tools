from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest


from bridge import ctl
from control.server import SessionServer
from harness import build_calibrated_mujoco_session, project_eraser_drag_boxes


def _http_json(url, method="GET", body=None, token=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_server_loopback_auth_401_with_unread_post_body_and_session_file_lifecycle(tmp_path):
    session_file = tmp_path / "session.json"
    ctx = build_calibrated_mujoco_session(mode="mujoco", out_dir=tmp_path)
    srv = SessionServer(ctx.session, port=0, session_file=session_file)
    try:
        info = srv.start()
        assert info["url"].startswith("http://127.0.0.1:")
        assert session_file.exists()
        saved = json.loads(session_file.read_text(encoding="utf-8"))
        assert saved["token"] == srv.token

        code, payload = _http_json(
            srv.url + "/act",
            method="POST",
            body={"action": "hold", "padding": "x" * 2048},
            token="wrong-token",
        )
        assert code == 401
        assert payload["error"] == "unauthorized"

        code_ok, st = _http_json(srv.url + "/status", token=srv.token)
        assert code_ok == 200
        assert st["mode"] == "mujoco"
    finally:
        srv.stop()
        ctx.env.close()
    assert not session_file.exists()


def test_http_endpoints_drag_hold_estop_and_operator_recovery_not_exposed(tmp_path):
    session_file = tmp_path / "session.json"
    ctx = build_calibrated_mujoco_session(mode="mujoco", out_dir=tmp_path)
    srv = SessionServer(ctx.session, port=0, session_file=session_file)
    try:
        srv.start()
        code, obs_res = _http_json(srv.url + "/observe", method="POST", body={}, token=srv.token)
        assert code == 200
        assert obs_res["ok"] is True

        box0, box1 = project_eraser_drag_boxes(ctx.env, ctx.p_cam0, ctx.p_cam1)
        code, drag_res = _http_json(
            srv.url + "/drag-target",
            method="POST",
            body={"cam0": list(box0), "cam1": list(box1), "label": "eraser"},
            token=srv.token,
        )
        assert code == 200
        assert drag_res["ok"] is True

        code, clr_res = _http_json(srv.url + "/clear-drag-target", method="POST", body={}, token=srv.token)
        assert code == 200
        assert clr_res["ok"] is True

        code, hold_res = _http_json(srv.url + "/hold", method="POST", body={}, token=srv.token)
        assert code == 200
        assert hold_res["state"] == "HOLD"

        code, rel_hold = _http_json(srv.url + "/release-hold", method="POST", body={}, token=srv.token)
        assert code == 200
        assert rel_hold["ok"] is True

        code, estop_res = _http_json(srv.url + "/estop", method="POST", body={}, token=srv.token)
        assert code == 200
        assert estop_res["ok"] is True

        code, rel_estop = _http_json(srv.url + "/release-estop", method="POST", body={}, token=srv.token)
        assert code == 200
        assert rel_estop["ok"] is True

        for hidden in ("/operator-manual-open", "/operator-return-rest", "/manual-open"):
            code_nf, _ = _http_json(srv.url + hidden, method="POST", body={}, token=srv.token)
            assert code_nf == 404
    finally:
        srv.stop()
        ctx.env.close()


def test_post_act_estop_without_observation_id_in_real_mode_succeeds_immediately(tmp_path):
    session_file = tmp_path / "session.json"
    ctx = build_calibrated_mujoco_session(
        mode="real",
        use_perturbed_camera=True,
        bus_kwargs={"step_on_write_s": 0.01},
        out_dir=tmp_path,
    )
    srv = SessionServer(ctx.session, port=0, session_file=session_file)
    try:
        srv.start()
        code, payload = _http_json(
            srv.url + "/act",
            method="POST",
            body={"action": "estop"},
            token=srv.token,
        )
        assert code == 200
        assert payload["ok"] is True
        assert ctx.rig.estopped is True
    finally:
        srv.stop()
        ctx.env.close()


def test_post_act_stale_observation_id_rejected(tmp_path):
    session_file = tmp_path / "session.json"
    ctx = build_calibrated_mujoco_session(mode="mujoco", out_dir=tmp_path)
    srv = SessionServer(ctx.session, port=0, session_file=session_file)
    try:
        srv.start()
        code_obs, obs_res = _http_json(srv.url + "/observe", method="POST", body={}, token=srv.token)
        assert code_obs == 200
        assert obs_res["ok"] is True

        _code, payload = _http_json(
            srv.url + "/act",
            method="POST",
            body={"action": "gripper", "gripper": "open", "observation_id": "obs-99999"},
            token=srv.token,
        )
        assert payload["ok"] is False
        assert payload.get("executed") is False
        assert payload.get("outcome") == "stale_command_observation"
    finally:
        srv.stop()
        ctx.env.close()


def test_concurrent_estop_and_ctl_cli_roundtrip(tmp_path, capsys):
    session_file = tmp_path / "session.json"
    ctx = build_calibrated_mujoco_session(mode="mujoco", out_dir=tmp_path)
    srv = SessionServer(ctx.session, port=0, session_file=session_file)
    try:
        srv.start()
        results = {}

        def run_grasp():
            results["grasp"] = _http_json(srv.url + "/grasp", method="POST", body={}, token=srv.token)

        def run_estop():
            results["estop"] = _http_json(srv.url + "/estop", method="POST", body={}, token=srv.token)

        t1 = threading.Thread(target=run_grasp)
        t2 = threading.Thread(target=run_estop)
        t1.start()
        t2.start()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)
        assert results["estop"][0] == 200
        assert ctx.rig.estopped is True

        rc = ctl.main(["--session-file", str(session_file), "status"])
        assert rc == 0
        out = capsys.readouterr().out
        parsed = json.loads(out)
        assert parsed["mode"] == "mujoco"
    finally:
        srv.stop()
        ctx.env.close()


def test_jog_rejects_bool_string_and_non_finite_delta_and_timestamp(tmp_path):
    session_file = tmp_path / "session.json"
    ctx = build_calibrated_mujoco_session(mode="mujoco", out_dir=tmp_path)
    srv = SessionServer(ctx.session, port=0, session_file=session_file)
    try:
        srv.start()
        code, obs_res = _http_json(srv.url + "/observe", method="POST", body={}, token=srv.token)
        assert code == 200
        t_obs = obs_res["observed_t_mono"]

        for bad_delta in (True, False, "0.5", None, [0.5]):
            res = ctx.session.jog("shoulder_pan", bad_delta, t_obs)
            assert res["ok"] is False
            assert res["error"] == "invalid_delta_deg"
            c, payload = _http_json(
                srv.url + "/jog",
                method="POST",
                body={"joint": "shoulder_pan", "delta_deg": bad_delta, "observed_t_mono": t_obs},
                token=srv.token,
            )
            assert c in (200, 400, 422)
            assert payload["ok"] is False

        for bad_ts in (True, False, str(t_obs), float("nan"), float("inf")):
            res = ctx.session.jog("shoulder_pan", 0.5, bad_ts)
            assert res["ok"] is False
            assert res["error"] == "invalid_observed_t_mono"

        c_ok, ok_payload = _http_json(
            srv.url + "/jog",
            method="POST",
            body={"joint": "shoulder_pan", "delta_deg": 0.5, "observed_t_mono": t_obs},
            token=srv.token,
        )
        assert c_ok == 200
        assert ok_payload["ok"] is True
    finally:
        srv.stop()
        ctx.env.close()


def test_server_malformed_body_and_method_rejection(tmp_path):
    import http.client
    from urllib.parse import urlparse

    session_file = tmp_path / "session.json"
    ctx = build_calibrated_mujoco_session(mode="mujoco", out_dir=tmp_path)
    srv = SessionServer(ctx.session, port=0, session_file=session_file)
    try:
        srv.start()
        parsed = urlparse(srv.url)

        conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5.0)
        conn.request(
            "POST",
            "/act",
            body=b"{}",
            headers={"Authorization": f"Bearer {srv.token}", "Content-Length": "abc"},
        )
        resp = conn.getresponse()
        body = json.loads(resp.read().decode("utf-8"))
        conn.close()
        assert resp.status == 400
        assert body["error"] == "bad_content_length"

        code_arr, payload_arr = _http_json(srv.url + "/act", method="POST", body=[1, 2, 3], token=srv.token)
        assert code_arr == 400
        assert payload_arr["ok"] is False

        code_get, payload_get = _http_json(srv.url + "/act", method="GET", token=srv.token)
        assert code_get == 405
        assert payload_get["error"] == "method_not_allowed"

        code_obs, obs_payload = _http_json(srv.url + "/observe", method="POST", body={}, token=srv.token)
        assert code_obs == 200
        for bad_str in ("0.9", " 0.9 "):
            code_act, act_payload = _http_json(
                srv.url + "/act",
                method="POST",
                body={
                    "action": "gripper",
                    "gripper": "open",
                    "confidence": bad_str,
                    "observation_id": obs_payload["observation_id"],
                },
                token=srv.token,
            )
            assert code_act == 200
            assert act_payload["ok"] is False
            assert act_payload["error"] == "invalid_command"

        conn2 = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5.0)
        conn2.request(
            "POST",
            "/drag-target",
            body=b'{"cam0": [NaN, 0, 10, 10], "cam1": [0, 0, 10, 10]}',
            headers={"Authorization": f"Bearer {srv.token}", "Content-Type": "application/json"},
        )
        resp2 = conn2.getresponse()
        body2 = json.loads(resp2.read().decode("utf-8"))
        conn2.close()
        assert resp2.status in (200, 400)
        assert body2["ok"] is False
    finally:
        srv.stop()
        ctx.env.close()


def test_server_slow_trickle_unauthenticated_drain_bounded(tmp_path):
    import socket
    import time
    from urllib.parse import urlparse

    session_file = tmp_path / "session.json"
    ctx = build_calibrated_mujoco_session(mode="mujoco", out_dir=tmp_path)
    srv = SessionServer(ctx.session, port=0, session_file=session_file)
    try:
        srv.start()
        parsed = urlparse(srv.url)
        sock = socket.create_connection((parsed.hostname, parsed.port), timeout=2.0)
        sock.settimeout(2.0)
        try:
            head = (
                f"POST /act HTTP/1.0\r\n"
                f"Host: {parsed.hostname}:{parsed.port}\r\n"
                f"Content-Length: abc\r\n\r\n"
            ).encode("ascii")
            sock.sendall(head)
            started = time.monotonic()
            sent = 0
            aborted = False
            for _ in range(30):
                try:
                    sock.sendall(b"x")
                    sent += 1
                except OSError:
                    aborted = True
                    break
                time.sleep(0.02)
            elapsed = time.monotonic() - started
            assert aborted is True
            assert elapsed < 0.25
        finally:
            sock.close()

        code_st, payload_st = _http_json(srv.url + "/status", method="GET", token=srv.token)
        assert code_st == 200
        assert payload_st["ok"] is True
    finally:
        srv.stop()
        ctx.env.close()


def test_server_and_direct_control_huge_ints_never_overflow(tmp_path):
    from control.follow import FollowSession
    from control.server import BridgeError

    huge = 10 ** 400
    neg_huge = -(10 ** 400)
    ctx = build_calibrated_mujoco_session(mode="mujoco", out_dir=tmp_path)
    srv = SessionServer(ctx.session, port=0, session_file=tmp_path / "grasp_session.json")
    try:
        srv.start()
        code_obs, obs_payload = _http_json(srv.url + "/observe", method="POST", body={}, token=srv.token)
        assert code_obs == 200
        t_obs = obs_payload["observed_t_mono"]

        direct_delta = ctx.session.jog("shoulder_pan", huge, t_obs)
        assert direct_delta["ok"] is False
        assert direct_delta["error"] == "invalid_delta_deg"
        direct_ts = ctx.session.jog("shoulder_pan", 0.5, huge)
        assert direct_ts["ok"] is False
        assert direct_ts["error"] == "invalid_observed_t_mono"

        for payload in (
            {"joint": "shoulder_pan", "delta_deg": huge, "observed_t_mono": t_obs},
            {"joint": "shoulder_pan", "delta_deg": neg_huge, "observed_t_mono": t_obs},
            {"joint": "shoulder_pan", "delta_deg": 0.5, "observed_t_mono": huge},
            {"joint": "shoulder_pan", "delta_deg": huge, "observed_t_mono": huge},
        ):
            code_jog, jog_res = _http_json(srv.url + "/jog", method="POST", body=payload, token=srv.token)
            assert code_jog in (200, 422)
            assert jog_res["ok"] is False

        code_drag, drag_res = _http_json(
            srv.url + "/drag-target",
            method="POST",
            body={
                "cam0": [0, 0, 10, 10],
                "cam1": [0, 0, 10, 10],
                "frame_stamps": {"cam0": [1, huge], "cam1": [1, t_obs]},
            },
            token=srv.token,
        )
        assert code_drag != 500
        assert drag_res["ok"] is False
    finally:
        srv.stop()
        ctx.env.close()

    follow_sess = FollowSession.create_dry_run(
        require_deadman=False,
        agent_enabled=False,
        snapshot_dir=str(tmp_path / "follow_snaps"),
    )
    follow_srv = SessionServer(follow_sess, port=0, session_file=tmp_path / "follow_session.json")
    try:
        follow_srv.start()
        for bad_timeout in (huge, neg_huge):
            code_to, res_to = _http_json(
                follow_srv.url + "/step",
                method="POST",
                body={"deltas": {"shoulder_pan": 0.1}, "timeout_s": bad_timeout, "wait": False},
                token=follow_srv.token,
            )
            assert code_to == 400
            assert res_to["error"] == "bad_request"

        follow_sess.set_agent_enabled(True)
        with pytest.raises(BridgeError) as exc_info:
            follow_sess.agent_step({"shoulder_pan": huge}, wait=False)
        assert exc_info.value.http == 422
        assert exc_info.value.error == "non_finite"

        code_step, res_step = _http_json(
            follow_srv.url + "/step",
            method="POST",
            body={"deltas": {"shoulder_pan": huge}, "timeout_s": 1.0, "wait": False},
            token=follow_srv.token,
        )
        assert code_step == 422
        assert res_step["error"] == "non_finite"
    finally:
        follow_srv.stop()
        follow_sess.close()


def test_server_valid_content_length_slow_body_bounded(tmp_path):
    import http.client
    import socket
    import time
    from urllib.parse import urlparse

    ctx = build_calibrated_mujoco_session(mode="mujoco", out_dir=tmp_path)
    srv = SessionServer(ctx.session, port=0, session_file=tmp_path / "session.json")
    try:
        srv.start()
        parsed = urlparse(srv.url)

        sock_trickle = socket.create_connection((parsed.hostname, parsed.port), timeout=2.0)
        sock_trickle.settimeout(2.0)
        try:
            head = (
                f"POST /act HTTP/1.0\r\n"
                f"Host: {parsed.hostname}:{parsed.port}\r\n"
                f"Content-Length: 25\r\n\r\n"
            ).encode("ascii")
            started = time.monotonic()
            sock_trickle.sendall(head)
            aborted = False
            for _ in range(25):
                try:
                    sock_trickle.sendall(b"x")
                except OSError:
                    aborted = True
                    break
                time.sleep(0.02)
            elapsed = time.monotonic() - started
            assert aborted is True
            assert elapsed < 0.25
        finally:
            sock_trickle.close()

        sock_stall_unauth = socket.create_connection((parsed.hostname, parsed.port), timeout=2.0)
        sock_stall_unauth.settimeout(2.0)
        try:
            head = (
                f"POST /act HTTP/1.0\r\n"
                f"Host: {parsed.hostname}:{parsed.port}\r\n"
                f"Content-Length: 65536\r\n\r\n"
            ).encode("ascii")
            started = time.monotonic()
            sock_stall_unauth.sendall(head)
            sock_stall_unauth.sendall(b"x")
            chunks = []
            while True:
                try:
                    data = sock_stall_unauth.recv(4096)
                except OSError:
                    break
                if not data:
                    break
                chunks.append(data)
            elapsed = time.monotonic() - started
            raw = b"".join(chunks)
            assert raw.startswith(b"HTTP/1.0 401")
            assert elapsed < 0.25
        finally:
            sock_stall_unauth.close()

        sock_stall_auth = socket.create_connection((parsed.hostname, parsed.port), timeout=2.5)
        sock_stall_auth.settimeout(2.5)
        try:
            head = (
                f"POST /act HTTP/1.0\r\n"
                f"Host: {parsed.hostname}:{parsed.port}\r\n"
                f"Authorization: Bearer {srv.token}\r\n"
                f"Content-Length: 100\r\n\r\n"
            ).encode("ascii")
            started = time.monotonic()
            sock_stall_auth.sendall(head)
            sock_stall_auth.sendall(b"x")
            chunks = []
            while True:
                try:
                    data = sock_stall_auth.recv(4096)
                except OSError:
                    break
                if not data:
                    break
                chunks.append(data)
            elapsed = time.monotonic() - started
            raw = b"".join(chunks)
            assert raw.startswith(b"HTTP/1.0 408")
            assert b"request_timeout" in raw
            assert elapsed < 1.5
        finally:
            sock_stall_auth.close()

        sock_trickle_auth = socket.create_connection((parsed.hostname, parsed.port), timeout=2.5)
        sock_trickle_auth.settimeout(2.5)
        try:
            head = (
                f"POST /act HTTP/1.0\r\n"
                f"Host: {parsed.hostname}:{parsed.port}\r\n"
                f"Authorization: Bearer {srv.token}\r\n"
                f"Content-Length: 25\r\n\r\n"
            ).encode("ascii")
            started = time.monotonic()
            sock_trickle_auth.sendall(head)
            aborted = False
            for _ in range(25):
                try:
                    sock_trickle_auth.sendall(b"x")
                except OSError:
                    aborted = True
                    break
                time.sleep(0.06)
            elapsed = time.monotonic() - started
            assert aborted is True
            assert elapsed < 1.2
        finally:
            sock_trickle_auth.close()

        for size in (2, 60 * 1024, 100 * 1024):
            conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5.0)
            conn.request("POST", "/act", body=b"x" * size, headers={"Content-Length": str(size)})
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
            conn.close()
            assert resp.status == 401
            assert body["error"] == "unauthorized"

        code_st, payload_st = _http_json(srv.url + "/status", method="GET", token=srv.token)
        assert code_st == 200
        assert payload_st["ok"] is True
    finally:
        srv.stop()
        ctx.env.close()


def test_server_and_loaders_deeply_nested_json_no_recursion_error(tmp_path):
    import http.client
    from urllib.parse import urlparse
    from vision.calibration_site import SiteCalibration
    from vision.jev_client import extract_json_object

    deep_text = "[" * 5000 + "]" * 5000
    deep_file = tmp_path / "deep.json"
    deep_file.write_text(deep_text, encoding="utf-8")
    with pytest.raises(ValueError):
        SiteCalibration.load(deep_file)
    assert extract_json_object(deep_text) is None

    ctx = build_calibrated_mujoco_session(mode="mujoco", out_dir=tmp_path)
    srv = SessionServer(ctx.session, port=0, session_file=tmp_path / "session.json")
    try:
        srv.start()
        parsed = urlparse(srv.url)
        conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5.0)
        conn.request(
            "POST",
            "/act",
            body=deep_text.encode("ascii"),
            headers={"Authorization": f"Bearer {srv.token}", "Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        payload = json.loads(resp.read().decode("utf-8"))
        conn.close()
        assert resp.status == 400
        assert payload["error"] == "bad_json"

        code_st, payload_st = _http_json(srv.url + "/status", method="GET", token=srv.token)
        assert code_st == 200
        assert payload_st["ok"] is True
    finally:
        srv.stop()
        ctx.env.close()


def test_follow_session_direct_agent_step_rejects_invalid_timeout_without_motion(tmp_path):
    from control.follow import FollowSession
    from control.server import BridgeError

    huge = 10 ** 400
    mega = 10 ** 5000
    fs = FollowSession.create_dry_run(
        require_deadman=False,
        agent_enabled=True,
        snapshot_dir=tmp_path / "snaps",
    )
    try:
        for bad_hz in (huge, -huge, mega, "50", None, True, float("nan"), float("inf"), 0, -1.0):
            with pytest.raises(ValueError):
                fs.start_loop(hz=bad_hz)

        fs.start_loop(hz=50.0)
        try:
            before = dict(fs.governor.telemetry().target_deg)
            for bad_timeout in (
                huge, -huge, mega, "1.0", None, True,
                float("nan"), float("inf"), 0, 0.0, -1.0, 61.0,
            ):
                with pytest.raises(BridgeError) as exc_info:
                    fs.agent_step({"shoulder_pan": 0.05}, wait=True, timeout_s=bad_timeout)
                assert exc_info.value.http == 400
                assert exc_info.value.error == "bad_request"
                assert dict(fs.governor.telemetry().target_deg) == before

            ok_res = fs.agent_step({"shoulder_pan": 0.05}, wait=True, timeout_s=2.0)
            assert ok_res["ok"] is True
            assert ok_res["accepted"] is True
        finally:
            fs.stop_loop()
    finally:
        fs.close()

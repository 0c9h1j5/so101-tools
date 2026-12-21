from __future__ import annotations

import hmac
import json
import os
import secrets
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from domain.config import DEFAULT_SESSION_FILE
from domain.types import COMMAND_ACTIONS, is_finite_number, jsonable, strict_finite_float

HOST = "127.0.0.1"
MAX_BODY = 64 * 1024
BODY_READ_DEADLINE_S = 0.5


class BridgeError(Exception):
    def __init__(self, http, error, **detail):
        super().__init__(error)
        self.http, self.error, self.detail = http, error, detail


class _ExclusiveHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


_GRASP_ONLY = {"/observe", "/act", "/jog", "/grasp", "/views", "/release-hold", "/release-estop", "/shutdown", "/frame", "/drag-target", "/clear-drag-target"}
_FOLLOW_ONLY = {"/step", "/follow", "/rest"}
_ALL_PATHS = {"/status", "/snapshot", "/hold", "/estop"} | _GRASP_ONLY | _FOLLOW_ONLY


class SessionServer:
    def __init__(self, session, port=0, session_file=None):
        self.session = session
        self.requested_port = int(port)
        self.session_file = os.fspath(session_file or DEFAULT_SESSION_FILE)
        self.token = secrets.token_urlsafe(24)
        self._httpd = None
        self._thread = None
        self._stop_lock = threading.Lock()

    @property
    def port(self):
        return self._httpd.server_address[1]

    @property
    def url(self):
        return f"http://{HOST}:{self.port}"

    def start(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            timeout = 5

            def log_message(self, *_):
                pass

            def _drain_and_half_close(self):
                self.close_connection = True
                sock = getattr(self, "connection", None)
                if sock is None:
                    return
                try:
                    sock.shutdown(socket.SHUT_WR)
                except OSError:
                    pass
                try:
                    deadline = time.monotonic() + 0.05
                    drained = 0
                    while drained < MAX_BODY:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0.0:
                            break
                        sock.settimeout(remaining)
                        chunk = sock.recv(min(4096, MAX_BODY - drained))
                        if not chunk:
                            break
                        drained += len(chunk)
                except OSError:
                    pass

            def _send(self, code, payload):
                try:
                    body = json.dumps(jsonable(payload), allow_nan=False).encode()
                except (TypeError, ValueError, OverflowError, RecursionError):
                    code = 500
                    body = json.dumps(
                        {"ok": False, "error": "internal", "detail": "serialization_error"},
                        allow_nan=False,
                    ).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                if code == 401:
                    self.send_header("WWW-Authenticate", "Bearer")
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
                if code >= 400:
                    self._drain_and_half_close()

            def _send_bytes(self, code, data, content_type="image/jpeg"):
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _authorized(self):
                got = self.headers.get("Authorization", "")
                return hmac.compare_digest(got.encode(), f"Bearer {outer.token}".encode())

            def _body_bytes(self):
                raw = (self.headers.get("Content-Length") or "0").strip()
                if not raw.isascii() or not raw.isdigit():
                    raise BridgeError(400, "bad_content_length")
                digits = raw.lstrip("0") or "0"
                if len(digits) > len(str(MAX_BODY)) or int(digits) > MAX_BODY:
                    raise BridgeError(400, "bad_content_length")
                length = int(digits)
                if length == 0:
                    return b""
                sock = getattr(self, "connection", None)
                prev_timeout = sock.gettimeout() if sock is not None else None
                deadline = time.monotonic() + BODY_READ_DEADLINE_S
                chunks = []
                received = 0
                try:
                    while received < length:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0.0:
                            raise BridgeError(408, "request_timeout")
                        if sock is not None:
                            sock.settimeout(remaining)
                        try:
                            if hasattr(self.rfile, "read1"):
                                chunk = self.rfile.read1(length - received)
                            else:
                                chunk = self.rfile.read(length - received)
                        except (TimeoutError, socket.timeout):
                            raise BridgeError(408, "request_timeout") from None
                        if not chunk:
                            break
                        chunks.append(chunk)
                        received += len(chunk)
                finally:
                    if sock is not None:
                        try:
                            sock.settimeout(prev_timeout)
                        except OSError:
                            pass
                if received != length:
                    raise BridgeError(400, "bad_content_length")
                return b"".join(chunks)

            def _body(self):
                data = self._body_bytes()
                if not data:
                    return {}
                try:
                    body = json.loads(data)
                except (ValueError, RecursionError, OverflowError):
                    raise BridgeError(400, "bad_json")
                if not isinstance(body, dict):
                    raise BridgeError(400, "bad_request", detail="body must be a JSON object")
                return body

            def _handle(self, method):
                if not self._authorized():
                    return self._send(401, {"ok": False, "error": "unauthorized"})
                path = self.path.split("?")[0]
                try:
                    if method == "GET" and path == "/frame":
                        data = outer._frame_jpeg(self.path)
                        if data is None:
                            return self._send(503, {"ok": False, "error": "no_frame"})
                        return self._send_bytes(200, data)
                    code, payload = outer._dispatch(method, path, self._body() if method == "POST" else {})
                except BridgeError as e:
                    code, payload = e.http, {"ok": False, "error": e.error, **e.detail}
                except Exception as e:
                    code, payload = 500, {"ok": False, "error": "internal", "detail": f"{type(e).__name__}: {e}"}
                self._send(code, payload)
                if (path == "/shutdown" and code == 200 and payload.get("ok")
                        and payload.get("state") != "SHUTDOWN_PENDING"):
                    threading.Thread(target=outer.stop, name="SessionServerShutdown", daemon=True).start()

            def do_GET(self):
                self._handle("GET")

            def do_POST(self):
                self._handle("POST")

        self._httpd = _ExclusiveHTTPServer((HOST, self.requested_port), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="SessionServer", daemon=True)
        tmp = self.session_file + f".{os.getpid()}.tmp"
        started = False
        try:
            self._thread.start()
            started = True
            os.makedirs(os.path.dirname(os.path.abspath(self.session_file)), exist_ok=True)
            info = {"url": self.url, "port": self.port, "token": self.token,
                    "mode": getattr(self.session, "mode", None), "pid": os.getpid()}
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(info, f)
            os.replace(tmp, self.session_file)
        except BaseException:
            if started:
                self.stop()
            else:
                self._httpd.server_close()
                self._httpd = None
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise
        return info

    def stop(self):
        with self._stop_lock:
            httpd, thread = self._httpd, self._thread
            self._httpd = None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=3.0)
        try:
            with open(self.session_file, encoding="utf-8") as f:
                mine = json.load(f).get("token") == self.token
            if mine:
                os.remove(self.session_file)
        except (OSError, ValueError, RecursionError):
            pass

    def _frame_jpeg(self, raw_path):
        if not hasattr(self.session, "view_frames"):
            return None
        views = self.session.view_frames(grid=True)
        cam = "cam0"
        if "?" in raw_path:
            query = dict(pair.split("=", 1) for pair in raw_path.split("?", 1)[1].split("&") if "=" in pair)
            cam = query.get("cam", "cam0")
        key = {"0": "cam0", "1": "cam1", "cam0": "cam0", "cam1": "cam1", "ir": "ir"}.get(str(cam), "cam0")
        frame = views.get(key)
        if frame is None:
            return None
        import cv2
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return buf.tobytes() if ok else None

    def _dispatch(self, method, path, body):
        s = self.session
        if method == "GET" and path == "/status":
            return 200, s.status()
        if method == "POST" and path == "/snapshot":
            return 200, s.snapshot()
        if method == "POST" and path == "/hold":
            if hasattr(s, "agent_hold"):
                return 200, s.agent_hold()
            if hasattr(s, "hold"):
                return 200, s.hold("agent_hold")
        if method == "POST" and path == "/estop":
            if hasattr(s, "agent_estop"):
                return 200, s.agent_estop()
            if hasattr(s, "estop"):
                return 200, s.estop()
        if method == "POST" and path == "/release-hold" and hasattr(s, "release_hold"):
            return 200, s.release_hold()
        if method == "POST" and path == "/release-estop" and hasattr(s, "release_estop"):
            return 200, s.release_estop()
        if method == "POST" and path == "/shutdown" and hasattr(s, "shutdown"):
            return 200, s.shutdown()
        if method == "POST" and path == "/rest" and hasattr(s, "agent_rest"):
            return 200, s.agent_rest()
        if method == "POST" and path == "/step" and hasattr(s, "agent_step"):
            return 200, self._step(body)
        if method == "POST" and path == "/follow" and hasattr(s, "agent_follow"):
            return 200, self._follow(body)
        if method == "POST" and path == "/observe" and hasattr(s, "observe") and hasattr(s, "build_policy_state"):
            obs = s.observe()
            state = s.build_policy_state(obs)
            views = s.save_views() if hasattr(s, "save_views") else {}
            return 200, {"ok": True, "observation_id": obs.observation_id,
                         "captured_monotonic": state.get("captured_monotonic"), "observed_t_mono": obs.t_mono,
                         "state": state, "observation_valid": obs.valid, "reasons": obs.reasons, "views": views}
        if method == "POST" and path == "/act" and hasattr(s, "execute_action"):
            action = body.get("action")
            if action == "estop":
                return 200, s.execute_action(body)
            if action not in COMMAND_ACTIONS:
                raise BridgeError(422, "action_not_allowed", actions=list(COMMAND_ACTIONS))
            if s.mode == "real" and action != "hold" and not body.get("observation_id"):
                raise BridgeError(409, "observation_id_required")
            if body.get("refresh_observation") is True:
                return 200, s.execute_refreshed_action(body)
            return 200, s.execute_action(body)
        if method == "POST" and path == "/jog" and hasattr(s, "jog"):
            delta_deg = body.get("delta_deg")
            obs_t = body.get("observed_t_mono")
            if not is_finite_number(delta_deg):
                return 422, {"ok": False, "error": "invalid_delta_deg"}
            if obs_t is not None and not is_finite_number(obs_t):
                return 422, {"ok": False, "error": "invalid_observed_t_mono"}
            return 200, s.jog(body.get("joint"), delta_deg, obs_t)
        if method == "POST" and path == "/grasp" and hasattr(s, "run_step"):
            return 200, s.run_step()
        if method == "POST" and path == "/views" and hasattr(s, "save_views"):
            return 200, {"ok": True, "views": s.save_views()}
        if method == "POST" and path == "/drag-target" and hasattr(s, "set_drag_target"):
            frame_stamps = self._parse_frame_stamps(body.get("frame_stamps"))
            return 200, s.set_drag_target(
                body.get("cam0"), body.get("cam1"), label=body.get("label"), frame_stamps=frame_stamps,
            )
        if method == "POST" and path == "/clear-drag-target" and hasattr(s, "clear_drag_target"):
            return 200, s.clear_drag_target()
        if path in _ALL_PATHS:
            known_here = any(
                hasattr(s, attr) for attr in ("agent_hold", "hold", "agent_estop", "estop", "release_hold",
                                              "release_estop", "shutdown", "agent_rest", "agent_step",
                                              "agent_follow", "observe", "execute_action", "jog", "run_step",
                                              "save_views")
            )
            raise BridgeError(405 if known_here else 404, "method_not_allowed" if known_here else "not_found")
        raise BridgeError(404, "not_found")

    @staticmethod
    def _parse_frame_stamps(raw):
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise BridgeError(400, "bad_request", detail="frame_stamps must be an object or null")
        parsed = {}
        for cid in ("cam0", "cam1"):
            item = raw.get(cid)
            if isinstance(item, (list, tuple)) and len(item) == 2:
                seq, ts = item[0], item[1]
                ts_val = strict_finite_float(ts)
                if type(seq) is int and seq >= 0 and ts_val is not None:
                    parsed[cid] = (seq, ts_val)
                else:
                    parsed[cid] = None
            else:
                parsed[cid] = None
        return parsed

    def _step(self, body):
        wait = body.get("wait", True)
        snap = body.get("snapshot", False)
        timeout_s = body.get("timeout_s", 5.0)
        if not isinstance(wait, bool) or not isinstance(snap, bool):
            raise BridgeError(400, "bad_request", detail="wait/snapshot must be booleans")
        timeout_val = strict_finite_float(timeout_s)
        if timeout_val is None or not 0 < timeout_val <= 60:
            raise BridgeError(400, "bad_request", detail="timeout_s must be in (0, 60]")
        return self.session.agent_step(body.get("deltas"), wait=wait, timeout_s=timeout_val, snapshot=snap)

    def _follow(self, body):
        enabled = body.get("enabled")
        if not isinstance(enabled, bool):
            raise BridgeError(400, "bad_request", detail="enabled must be a boolean")
        kw = {}
        if "target_class" in body:
            tc = body["target_class"]
            if tc is not None and not isinstance(tc, str):
                raise BridgeError(400, "bad_request", detail="target_class must be a string or null")
            kw["target_class"] = tc
        for k in ("invert_x", "invert_y"):
            v = body.get(k)
            if v is not None and not isinstance(v, bool):
                raise BridgeError(400, "bad_request", detail=f"{k} must be a boolean or null")
            kw[k] = v
        return self.session.agent_follow(enabled, **kw)

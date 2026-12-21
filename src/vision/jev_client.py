import inspect
import json
import math
import os
import re
import socket
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path

import requests
import urllib3

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_PATH = REPO_ROOT / ".env"
DEFAULT_BASE_URL = "https://api.typesafe.ai"
DEFAULT_MODEL = "jev-latest"
DEFAULT_TOTAL_TIMEOUT_S = 20.0

class JevConfigError(RuntimeError):
    pass

def parse_dotenv_text(text):
    out = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, sep, val = line.partition("=")
        if not sep:
            continue
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        if key:
            out[key] = val
    return out

def load_dotenv(path=None, override=False):
    env_path = Path(path or os.environ.get("TYPESAFE_ENV_FILE") or DEFAULT_ENV_PATH)
    if not env_path.is_file():
        return {}
    vals = parse_dotenv_text(env_path.read_text(encoding="utf-8"))
    for key, val in vals.items():
        if override or not os.environ.get(key):
            os.environ[key] = val
    return vals

def extract_json_object(text):
    if not text:
        return None
    text = text.strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except (ValueError, RecursionError):
        pass
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidates = [fenced.group(1)] if fenced else []
    start = text.find("{")
    if start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start:i + 1])
                    break
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except (ValueError, RecursionError):
            continue
        if isinstance(obj, dict):
            return obj
    return None

def Choice(instructions, criteria):
    return {"type": "choice", "instructions": instructions, "criteria": dict(criteria)}

def Score(instructions, criteria):
    return {"type": "score", "instructions": instructions, "criteria": list(criteria)}

def Noul(instructions):
    return {"type": "noul", "instructions": instructions}

@dataclass
class JevAnswer:
    name: str
    type: str = ""
    choice: object = None
    value: object = None
    probabilities: dict = field(default_factory=dict)
    confidence: float = 0.0
    raw: dict = field(default_factory=dict)

    @classmethod
    def from_raw(cls, name, raw):
        raw = raw if isinstance(raw, dict) else {"value": raw}
        raw_qtype = raw.get("type") if raw.get("type") is not None else raw.get("question_type")
        qtype = raw_qtype.lower() if isinstance(raw_qtype, str) else ""
        choice = raw.get("choice", raw.get("selected", raw.get("option")))
        value = raw.get("value")
        if value is None:
            for key in ("score", "noul", "probability", "prob", "answer", "bool"):
                if key in raw:
                    value = raw[key]
                    break
        if value is None and qtype == "noul":
            value = raw.get("probability", raw.get("prob"))
        probs = raw.get("probabilities") or raw.get("distribution") or {}
        raw_conf = raw.get("confidence")
        if isinstance(raw_conf, (int, float)) and not isinstance(raw_conf, bool):
            try:
                conf = float(raw_conf)
            except OverflowError:
                conf = 0.0
            if not math.isfinite(conf) or not (0.0 <= conf <= 1.0):
                conf = 0.0
        else:
            conf = 0.0
        return cls(name=name, type=qtype, choice=choice, value=value, probabilities=probs, confidence=conf, raw=raw)

class JevClient:
    def __init__(self, api_key, base_url=DEFAULT_BASE_URL, model=DEFAULT_MODEL, timeout=15.0,
                 max_retries=2, session=None, total_timeout=None, clock=time.monotonic, sleep=time.sleep):
        self.api_key = str(api_key).strip()
        self.base_url = str(base_url or DEFAULT_BASE_URL).strip().rstrip("/")
        self.model = str(model or DEFAULT_MODEL).strip()
        self.timeout = float(timeout)
        self.total_timeout = DEFAULT_TOTAL_TIMEOUT_S if total_timeout is None else float(total_timeout)
        self.max_retries = max(0, int(max_retries))
        self._session = session or requests.Session()
        self._clock = clock
        self._sleep = sleep
        self._in_flight = threading.Lock()

    @classmethod
    def from_env(cls, env_path=None, timeout=15.0, max_retries=2, session=None,
                 total_timeout=None, clock=time.monotonic, sleep=time.sleep):
        load_dotenv(env_path)
        api_key = (os.environ.get("TYPESAFE_API_KEY") or os.environ.get("JEV_API_KEY") or "").strip()
        if not api_key:
            env_path = Path(env_path or os.environ.get("TYPESAFE_ENV_FILE") or DEFAULT_ENV_PATH)
            raise JevConfigError(
                f"missing TYPESAFE_API_KEY in {env_path}; get a key at "
                "https://console.typesafe.ai/settings/keys and put it there"
            )
        base_url = (os.environ.get("TYPESAFE_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/")
        model = (os.environ.get("TYPESAFE_MODEL") or DEFAULT_MODEL).strip()
        return cls(
            api_key, base_url, model, timeout=timeout, max_retries=max_retries, session=session,
            total_timeout=total_timeout, clock=clock, sleep=sleep,
        )

    def _post(self, url, headers, payload, req_timeout):
        post_fn = self._session.post
        try:
            params = inspect.signature(post_fn).parameters
            accepts_stream = "stream" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            accepts_stream = isinstance(self._session, requests.Session)
        if accepts_stream:
            return post_fn(url, headers=headers, json=payload, timeout=req_timeout, stream=True)
        return post_fn(url, headers=headers, json=payload, timeout=req_timeout)

    @staticmethod
    def _set_socket_timeout(resp, timeout_s):
        raw = getattr(resp, "raw", None)
        candidates = []
        fp = getattr(raw, "_fp", None)
        inner_fp = getattr(fp, "fp", None)
        inner_raw = getattr(inner_fp, "raw", None)
        candidates.append(getattr(inner_raw, "_sock", None))
        conn = getattr(raw, "_connection", None)
        candidates.append(getattr(conn, "sock", None))
        for sock in candidates:
            if sock is not None and callable(getattr(sock, "settimeout", None)):
                try:
                    sock.settimeout(max(0.001, float(timeout_s)))
                except OSError:
                    pass
                return

    @staticmethod
    def _close_response(resp):
        if resp is None:
            return
        close_fn = getattr(resp, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass

    def _read_body_until(self, resp, deadline):
        raw = getattr(resp, "raw", None)
        if (raw is not None and callable(getattr(raw, "read1", None))
                and getattr(resp, "_content_consumed", False) is False):
            chunks = []
            if getattr(raw, "chunked", False) and callable(getattr(raw, "read_chunked", None)):
                stream = raw.read_chunked(amt=4096, decode_content=True)
                while True:
                    remaining = deadline - self._clock()
                    if remaining <= 0.0:
                        raise TimeoutError("TypeSafe API request timed out")
                    self._set_socket_timeout(resp, remaining)
                    try:
                        chunk = next(stream)
                    except StopIteration:
                        break
                    if self._clock() >= deadline:
                        raise TimeoutError("TypeSafe API request timed out")
                    if chunk:
                        chunks.append(chunk)
                return b"".join(chunks)
            while True:
                remaining = deadline - self._clock()
                if remaining <= 0.0:
                    raise TimeoutError("TypeSafe API request timed out")
                self._set_socket_timeout(resp, remaining)
                chunk = raw.read1(4096, decode_content=True)
                if self._clock() >= deadline:
                    raise TimeoutError("TypeSafe API request timed out")
                if not chunk:
                    break
                chunks.append(chunk)
            return b"".join(chunks)
        if callable(getattr(resp, "iter_content", None)):
            chunks = []
            for chunk in resp.iter_content(chunk_size=1024):
                if self._clock() >= deadline:
                    raise TimeoutError("TypeSafe API request timed out")
                if chunk:
                    chunks.append(chunk)
            if self._clock() >= deadline:
                raise TimeoutError("TypeSafe API request timed out")
            return b"".join(chunks)
        if self._clock() >= deadline:
            raise TimeoutError("TypeSafe API request timed out")
        return None

    def ask(self, state, questions):
        started = time.monotonic()
        deadline = self._clock() + self.total_timeout
        if self.total_timeout <= 0 or not self._in_flight.acquire(blocking=False):
            raise RuntimeError("TypeSafe API request timed out")
        future = Future()

        def request():
            try:
                try:
                    result = self._ask_until(state, questions, deadline)
                finally:
                    self._in_flight.release()
            except BaseException as exc:
                future.set_exception(exc)
            else:
                future.set_result(result)

        worker = threading.Thread(target=request, daemon=True)
        try:
            worker.start()
        except BaseException:
            self._in_flight.release()
            raise
        deadline_wall = started + self.total_timeout
        try:
            remaining = deadline_wall - time.monotonic()
            wakeup_margin = min(0.030, 0.25 * self.total_timeout)
            result = future.result(timeout=max(0.0, remaining - wakeup_margin))
        except TimeoutError:
            raise RuntimeError("TypeSafe API request timed out") from None
        if time.monotonic() - started >= self.total_timeout:
            raise RuntimeError("TypeSafe API request timed out")
        return result

    def _ask_until(self, state, questions, deadline):
        url = self.base_url + "/v1/systemone"
        payload = {"state": state, "model": self.model, "questions": questions}
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        last_err = None
        resp = None
        for attempt in range(self.max_retries + 1):
            remaining = deadline - self._clock()
            if remaining <= 0.0:
                raise RuntimeError("TypeSafe API request timed out")
            req_timeout = min(self.timeout, remaining)
            try:
                resp = self._post(url, headers, payload, req_timeout)
                if self._clock() >= deadline:
                    self._close_response(resp)
                    raise RuntimeError("TypeSafe API request timed out")
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    self._close_response(resp)
                    resp = None
                    backoff = 0.5 * (attempt + 1)
                    if deadline - self._clock() > backoff:
                        self._sleep(backoff)
                        continue
                    raise RuntimeError("TypeSafe API request timed out")
                break
            except requests.RequestException as exc:
                self._close_response(resp)
                resp = None
                last_err = exc
                if attempt < self.max_retries:
                    backoff = 0.5 * (attempt + 1)
                    if deadline - self._clock() > backoff:
                        self._sleep(backoff)
                        continue
                raise RuntimeError(f"TypeSafe API request failed: {type(exc).__name__}") from None
        if resp is None:
            raise RuntimeError(f"TypeSafe API request failed: {type(last_err).__name__}")
        try:
            try:
                body = self._read_body_until(resp, deadline)
            except (TimeoutError, socket.timeout, urllib3.exceptions.ReadTimeoutError) as exc:
                raise RuntimeError(f"TypeSafe API request timed out: {type(exc).__name__}") from None
            except (requests.RequestException, urllib3.exceptions.HTTPError, OSError) as exc:
                raise RuntimeError(f"TypeSafe API request failed: {type(exc).__name__}") from None
            if self._clock() >= deadline:
                raise RuntimeError("TypeSafe API request timed out")
            if resp.status_code >= 400:
                err_text = body.decode("utf-8", errors="replace") if body is not None else str(getattr(resp, "text", ""))
                raise RuntimeError(f"TypeSafe API HTTP {resp.status_code}: {err_text[:500]}")
            if body is not None:
                try:
                    data = json.loads(body.decode("utf-8"))
                except (UnicodeDecodeError, ValueError, RecursionError) as exc:
                    raise RuntimeError(f"invalid TypeSafe API JSON: {type(exc).__name__}") from None
            else:
                data = resp.json()
            if self._clock() >= deadline:
                raise RuntimeError("TypeSafe API request timed out")
        finally:
            self._close_response(resp)
        raw_answers = data.get("answers") if isinstance(data, dict) else None
        if not isinstance(raw_answers, dict):
            raise RuntimeError(f"unexpected TypeSafe API response: {str(data)[:500]}")
        out = {}
        for name, q in questions.items():
            raw = raw_answers.get(name)
            ans = JevAnswer.from_raw(name, raw)
            if not ans.type:
                ans.type = q.get("type", "")
            out[name] = ans
        if self._clock() >= deadline:
            raise RuntimeError("TypeSafe API request timed out")
        return out, data

    def system_one(self, state, questions):
        answers, _data = self.ask(state, questions)
        return answers

from __future__ import annotations

import concurrent.futures
import json
import math
import threading
import time

import requests

from domain.types import COMMAND_ACTIONS, PolicyDecision
from vision.jev_client import extract_json_object

VLM_INSTRUCTIONS = (
    "You control a SO-101 robot arm with a parallel gripper. You receive two calibrated camera views "
    "(cam0, cam1) of the workspace and the current numeric state: the observed target 3D position, the "
    "gripper pinch-centre 3D position, the 3D error vector target-minus-gripper in millimetres, the gripper "
    "state, floor clearance and safety state. Coordinates are in the robot base frame: x forward, y left, "
    "z up, metres. Analyze the images and the state, then return the single next command as JSON with "
    "observation_id, action, confidence, reason and the action's parameters. The controller bounds every "
    "motion (workspace, floor clearance, smaller steps near the floor); you choose the target/delta from "
    "what you see. Actions: move_to (xyz_m, optional yaw_deg/pitch_deg/gripper), move_delta (delta_m), "
    "move_toward_target, raise, lower, gripper (gripper=open|close), set_target (xyz_m to correct the "
    "perceived target), hold, done. Prefer hold when the observation or safety is not valid."
)

DECISION_SCHEMA = {
    "type": "object",
    "required": ["observation_id", "action", "confidence"],
    "properties": {
        "observation_id": {"type": "string"},
        "action": {"type": "string", "enum": list(COMMAND_ACTIONS)},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "reason": {"type": "string"},
        "xyz_m": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
        "delta_m": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
        "yaw_deg": {"type": "number"},
        "pitch_deg": {"type": "number"},
        "gripper": {"type": "string", "enum": ["open", "close"]},
    },
}


class VlmHttpTransport:
    def __init__(self, endpoint, model, api_key=None, session=None):
        self.endpoint, self.model, self.api_key = endpoint, model, api_key
        self.session = session or requests.Session()

    def __call__(self, payload, timeout):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        content = {
            "model": self.model,
            "instructions": payload.get("instructions"),
            "observation": payload["state"],
            "images": payload.get("images"),
            "schema": payload["schema"],
        }
        response = self.session.post(self.endpoint, headers=headers, json=content, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        if isinstance(data, dict) and isinstance(data.get("choices"), list):
            content = data["choices"][0]["message"]["content"]
            try:
                data = json.loads(content)
            except (TypeError, ValueError, RecursionError):
                data = extract_json_object(content)
        return data


class VlmPolicy:

    def __init__(self, transport, timeout=15.0, confidence_min=0.3, max_age_s=2.0, clock=time.monotonic):
        self.transport = transport
        self.timeout = float(timeout)
        if not self._finite(confidence_min) or not (0.0 <= float(confidence_min) <= 1.0):
            raise ValueError("confidence_min must be a finite number in [0.0, 1.0]")
        self.confidence_min = float(confidence_min)
        self.max_age_s = float(max_age_s)
        self.clock = clock
        self._seen = set()
        self._lock = threading.Lock()
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    @staticmethod
    def _finite(value):
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return False
        try:
            return math.isfinite(float(value))
        except OverflowError:
            return False

    @classmethod
    def _vec3(cls, value):
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            return None
        if not all(cls._finite(v) for v in value):
            return None
        return tuple(float(v) for v in value)

    def _hold(self, reason, oid=None):
        return PolicyDecision("hold", 0.0, reason, oid)

    def decide(self, state, images=None):
        started = self.clock()
        oid = state.get("observation_id") if isinstance(state, dict) else None
        if not isinstance(state, dict) or not isinstance(oid, str) or not oid:
            return self._hold("missing_observation", oid)
        with self._lock:
            if oid in self._seen:
                return self._hold("duplicate_observation", oid)
            self._seen.add(oid)
            if len(self._seen) > 2048:
                self._seen = set(list(self._seen)[-1024:])
        if "done" in (state.get("allowed_actions") or ()) and state.get("calibration_valid") is True:
            verified = state.get("place_verified") if state.get("task_mode") == "pick_and_place" else state.get("lift_verified")
            if verified is True:
                return PolicyDecision("done", 1.0, "verified_completion", oid)
        now = self.clock()
        stamp = state.get("captured_monotonic")
        if not self._finite(stamp) or stamp > now + 1e-6 or now - stamp > self.max_age_s:
            return self._hold("stale_observation", oid)
        if state.get("target") is None and not state.get("contact_retract_available"):
            return self._hold("missing_target", oid)
        if state.get("calibration_valid") is not True:
            return self._hold("invalid_calibration", oid)
        payload = {"state": state, "images": images, "schema": DECISION_SCHEMA, "instructions": VLM_INSTRUCTIONS}
        future = self._executor.submit(self.transport, payload, self.timeout)
        try:
            raw = future.result(timeout=self.timeout)
        except Exception as exc:
            future.cancel()
            return self._hold("timeout_or_transport_error:" + type(exc).__name__, oid)
        if not isinstance(raw, dict):
            return self._hold("invalid_response", oid)
        if raw.get("observation_id") not in (None, oid):
            return self._hold("mismatched_response", oid)
        raw_action = raw.get("action")
        if not isinstance(raw_action, str):
            return self._hold("invalid_action", oid)
        action = raw_action.strip()
        conf = raw.get("confidence")
        if action not in COMMAND_ACTIONS:
            return self._hold("invalid_action", oid)
        if not self._finite(conf) or not (0.0 <= float(conf) <= 1.0) or float(conf) < self.confidence_min:
            return self._hold("low_confidence", oid)
        xyz = self._vec3(raw.get("xyz_m")) if raw.get("xyz_m") is not None else None
        delta = self._vec3(raw.get("delta_m")) if raw.get("delta_m") is not None else None
        yaw = raw.get("yaw_deg")
        pitch = raw.get("pitch_deg")
        gripper = raw.get("gripper")
        if action in ("move_to", "set_target") and xyz is None:
            return self._hold("missing_xyz_m", oid)
        if action == "move_delta" and delta is None:
            return self._hold("missing_delta_m", oid)
        if action == "gripper" and gripper not in ("open", "close"):
            return self._hold("missing_gripper_state", oid)
        if gripper is not None and gripper not in ("open", "close"):
            return self._hold("invalid_gripper_state", oid)
        if yaw is not None and not self._finite(yaw):
            return self._hold("invalid_yaw_deg", oid)
        if pitch is not None and not self._finite(pitch):
            return self._hold("invalid_pitch_deg", oid)
        raw_reason = raw.get("reason")
        reason = raw_reason if isinstance(raw_reason, str) else ""
        return PolicyDecision(
            action, float(conf), reason, oid,
            xyz_m=xyz, delta_m=delta,
            yaw_deg=None if yaw is None else float(yaw),
            pitch_deg=None if pitch is None else float(pitch),
            gripper=gripper,
        )

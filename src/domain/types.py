from __future__ import annotations

import math
from dataclasses import dataclass, field

STANDING_ERASER_SIZE_M = (0.013, 0.050, 0.023)


JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
BODY_JOINTS = JOINTS[:5]

COMMAND_ACTIONS = (
    "move_to",
    "move_delta",
    "move_toward_target",
    "raise",
    "clear_view",
    "lower",
    "gripper",
    "set_target",
    "hold",
    "done",
)


JOINT_LIMITS_DEG = {
    "shoulder_pan": (-111.0, 111.0),
    "shoulder_lift": (-96.0, 96.0),
    "elbow_flex": (-93.0, 96.0),
    "wrist_flex": (-97.0, 97.0),
    "wrist_roll": (-177.0, 177.0),
    "gripper": (-8.0, 80.0),
}

REST_JOINT_DEG = {
    "shoulder_pan": 0.0,
    "shoulder_lift": 5.0,
    "elbow_flex": 18.0,
    "wrist_flex": 49.0,
    "wrist_roll": 0.0,
    "gripper": 10.0,
}


def is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def strict_finite_float(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) else None


def finite_float(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) else None


def finite_vec3(value):
    if value is None or isinstance(value, (str, bytes, dict)):
        return None
    if hasattr(value, "ndim"):
        if getattr(value, "ndim", None) != 1 or len(value) != 3:
            return None
    elif not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    out = tuple(finite_float(v) for v in value)
    if any(v is None for v in out):
        return None
    return out


def jsonable(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    return obj


@dataclass(frozen=True)
class TargetSpec:

    kind: str = "pen"
    label: str | None = None
    xyz_m: tuple | None = None
    yaw_deg: float = 0.0

    @classmethod
    def parse(cls, raw):
        if isinstance(raw, cls):
            return raw
        text = str(raw if raw is not None else "pen").strip()
        low = text.lower()
        if low in ("", "pen", "auto"):
            return cls(kind="pen")
        if low.startswith("xyz:"):
            parts = [float(p) for p in text[4:].split(",")]
            if len(parts) != 3 or not all(math.isfinite(p) for p in parts):
                raise ValueError(f"target xyz must be 'xyz:x,y,z' in metres, got {raw!r}")
            return cls(kind="xyz", xyz_m=tuple(parts))
        return cls(kind="object", label=text)

    def describe(self):
        if self.kind == "object":
            return f"object:{self.label}"
        if self.kind == "xyz":
            return "xyz:" + ",".join(f"{v:.3f}" for v in (self.xyz_m or ()))
        return "pen"


@dataclass
class TargetObservation:
    kind: str
    label: str
    xyz_m: tuple
    yaw_deg: float = 0.0
    confidence: float = 1.0
    reproj_err_px: float | None = None
    source: str = ""
    visible_cams: tuple = ()
    t_mono: float = 0.0
    radius_m: float | None = None
    grasp_point_m: tuple | None = None
    object_confirmed_t_mono: float | None = None
    confirmed_source: str | None = None
    confirmed_capture_t_mono: float | None = None
    confirmed_reproj_err_px: float | None = None
    self_occluded_cam: str | None = None
    height_m: float | None = None
    length_m: float | None = None
    stereo_confirmed_t_mono: float | None = None
    mono_confirmed_t_mono: float | None = None
    frame_sequences: tuple = ()
    selection_generation: int | None = None
    calibration_version: int | None = None

    @property
    def xyz_mm(self):
        vec = finite_vec3(self.xyz_m)
        if vec is None:
            return {"x": None, "y": None, "z": None}
        return {
            "x": round(vec[0] * 1000.0, 1),
            "y": round(vec[1] * 1000.0, 1),
            "z": round(vec[2] * 1000.0, 1),
        }

    def to_dict(self):
        vec = finite_vec3(self.xyz_m)
        grasp_vec = None if self.grasp_point_m is None else finite_vec3(self.grasp_point_m)
        return jsonable({
            "kind": self.kind,
            "label": self.label,
            "xyz_m": [None, None, None] if vec is None else list(vec),
            "xyz_mm": self.xyz_mm,
            "yaw_deg": finite_float(self.yaw_deg),
            "confidence": finite_float(self.confidence),
            "reproj_err_px": finite_float(self.reproj_err_px),
            "source": self.source,
            "visible_cams": list(self.visible_cams),
            "t_mono": finite_float(self.t_mono),
            "radius_m": finite_float(self.radius_m),
            "height_m": finite_float(self.height_m),
            "length_m": finite_float(self.length_m),
            "grasp_point_m": None if grasp_vec is None else list(grasp_vec),
            "object_confirmed_t_mono": finite_float(self.object_confirmed_t_mono),
            "confirmed_source": self.confirmed_source,
            "confirmed_capture_t_mono": finite_float(self.confirmed_capture_t_mono),
            "confirmed_reproj_err_px": finite_float(self.confirmed_reproj_err_px),
            "self_occluded_cam": self.self_occluded_cam,
            "stereo_confirmed_t_mono": finite_float(self.stereo_confirmed_t_mono),
            "mono_confirmed_t_mono": finite_float(self.mono_confirmed_t_mono),
            "frame_sequences": list(self.frame_sequences),
            "selection_generation": self.selection_generation,
            "calibration_version": self.calibration_version,
        })


@dataclass(frozen=True)
class FloorEstimate:

    z_m: float
    uncertainty_m: float
    source: str = "auto_probe"
    calibrated: bool = True
    frame: str = "robot_base"

    def to_dict(self):
        return {
            "z_m": float(self.z_m),
            "uncertainty_m": float(self.uncertainty_m),
            "source": self.source,
            "calibrated": bool(self.calibrated),
            "frame": self.frame,
        }

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("floor estimate must be an object")
        required = {"z_m", "uncertainty_m", "source", "calibrated", "frame"}
        unknown = data.keys() - required
        if unknown:
            raise ValueError(f"unsupported floor estimate fields: {sorted(unknown)}")
        missing = required - data.keys()
        if missing:
            raise ValueError(f"floor estimate missing required fields: {sorted(missing)}")
        raw_z = data["z_m"]
        if isinstance(raw_z, bool) or not isinstance(raw_z, (int, float)):
            raise ValueError("floor z_m must be a finite number")
        try:
            z_val = float(raw_z)
        except OverflowError as exc:
            raise ValueError("floor z_m must be a finite number") from exc
        if not math.isfinite(z_val):
            raise ValueError("floor z_m must be a finite number")
        raw_unc = data["uncertainty_m"]
        if isinstance(raw_unc, bool) or not isinstance(raw_unc, (int, float)):
            raise ValueError("floor uncertainty_m must be a finite non-negative number")
        try:
            unc_val = float(raw_unc)
        except OverflowError as exc:
            raise ValueError("floor uncertainty_m must be a finite non-negative number") from exc
        if not math.isfinite(unc_val) or unc_val < 0.0:
            raise ValueError("floor uncertainty_m must be a finite non-negative number")
        raw_source = data["source"]
        if not isinstance(raw_source, str) or not raw_source.strip():
            raise ValueError("floor source must be a non-empty string")
        raw_cal = data["calibrated"]
        if type(raw_cal) is not bool:
            raise ValueError("floor calibrated must be a boolean")
        raw_frame = data["frame"]
        if raw_frame != "robot_base":
            raise ValueError(f"unsupported floor frame: {raw_frame!r}")
        return cls(
            z_m=z_val,
            uncertainty_m=unc_val,
            source=raw_source,
            calibrated=raw_cal,
            frame=raw_frame,
        )


@dataclass(frozen=True)
class PolicyDecision:
    action: str
    confidence: float = 1.0
    reason: str = ""
    observation_id: str | None = None
    xyz_m: tuple | None = None
    delta_m: tuple | None = None
    yaw_deg: float | None = None
    pitch_deg: float | None = None
    gripper: str | None = None

    def to_dict(self):
        return {
            "action": self.action, "confidence": self.confidence, "reason": self.reason,
            "observation_id": self.observation_id,
            "xyz_m": None if self.xyz_m is None else list(self.xyz_m),
            "delta_m": None if self.delta_m is None else list(self.delta_m),
            "yaw_deg": self.yaw_deg, "pitch_deg": self.pitch_deg, "gripper": self.gripper,
        }


@dataclass
class GraspFlags:
    closed: bool = False
    lifted: bool = False
    picked: bool = False
    placed: bool = False
    retracted: bool = False

    def reset(self):
        self.closed = self.lifted = False

    def reset_all(self):
        self.closed = self.lifted = self.picked = self.placed = self.retracted = False

    def to_dict(self):
        return {
            "closed": self.closed,
            "lifted": self.lifted,
            "picked": self.picked,
            "placed": self.placed,
            "retracted": self.retracted,
        }


@dataclass(frozen=True)
class PlacementSupport:
    pickup_id: str
    captured_monotonic: float
    supported_since: float
    normal_force_n: float
    tilt_deg: float
    speed_mps: float


@dataclass
class Observation:

    t_mono: float
    observation_id: str
    q_deg: dict
    command_epoch: int | None = None
    captured_monotonic: float | None = None
    lift_visual_mm: float = 0.0
    target: TargetObservation | None = None
    target_spec: TargetSpec | None = None
    markerless: dict = field(default_factory=dict)
    ir: dict = field(default_factory=dict)
    cameras: dict = field(default_factory=dict)
    floor: FloorEstimate | None = None
    drift_detected: bool = False
    gripper_visual_3d_mm: dict = field(default_factory=dict)
    pen_analysis: dict = field(default_factory=dict)
    reasons: list = field(default_factory=list)
    support: PlacementSupport | None = None

    @property
    def valid(self):
        return not self.reasons

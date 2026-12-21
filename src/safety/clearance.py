from __future__ import annotations

import math
from dataclasses import dataclass, replace

from domain.types import FloorEstimate, JOINT_LIMITS_DEG, JOINTS
from safety.surface_clearance import (
    ClearanceLimits,
    SurfacePlane,
    check_surface_clearance,
    required_surface_clearance,
)
from vision.calibration_types import SO101Kinematics

DEFAULT_FLOOR_Z_M = 0.0
MIN_TOOL_CLEARANCE_M = 0.0035


@dataclass(frozen=True)
class NearFloorPolicy:
    near_margin_m: float = 0.040
    hard_margin_m: float = 0.012
    normal_step_deg: float = 3.0
    min_step_deg: float = 0.25
    normal_cmd_delta_deg: float = 3.0
    min_cmd_delta_deg: float = 0.5
    normal_step_m: float = 0.030
    min_step_m: float = 0.003
    fine_step_m: float = 0.005

    def _scale(self, distance_m):
        d = float(distance_m)
        if not math.isfinite(d):
            return 0.0
        if d >= self.near_margin_m:
            return 1.0
        if d <= self.hard_margin_m:
            return 0.0
        return (d - self.hard_margin_m) / max(1e-9, self.near_margin_m - self.hard_margin_m)

    def step_limit_m(self, distance_m):
        t = self._scale(distance_m)
        return float(self.min_step_m + t * (self.normal_step_m - self.min_step_m))

    def step_limit_deg(self, distance_m):
        d = float(distance_m)
        if not math.isfinite(d):
            return self.min_step_deg
        if d >= self.near_margin_m:
            return float(self.normal_step_deg)
        if d <= self.hard_margin_m:
            return float(self.min_step_deg)
        t = (d - self.hard_margin_m) / max(1e-9, self.near_margin_m - self.hard_margin_m)
        return float(self.min_step_deg + t * (self.normal_step_deg - self.min_step_deg))

    def cmd_delta_limit_deg(self, distance_m):
        d = float(distance_m)
        if not math.isfinite(d):
            return self.min_cmd_delta_deg
        if d >= self.near_margin_m:
            return float(self.normal_cmd_delta_deg)
        if d <= self.hard_margin_m:
            return float(self.min_cmd_delta_deg)
        t = (d - self.hard_margin_m) / max(1e-9, self.near_margin_m - self.hard_margin_m)
        return float(self.min_cmd_delta_deg + t * (self.normal_cmd_delta_deg - self.min_cmd_delta_deg))


def _end_effector_points_m(q_deg, robot_model=None):
    model = robot_model or SO101Kinematics.model
    return model.tool_points(q_deg)


class FloorGuard:
    def __init__(self, floor: FloorEstimate | None = None, policy: NearFloorPolicy | None = None, robot_model=None):
        self.floor = floor
        self.policy = policy or NearFloorPolicy()
        self.robot_model = robot_model

    @property
    def ready(self):
        return self.floor is not None and self.floor.calibrated

    def distance_m(self, q_deg):
        if not self.ready:
            return None
        z_floor = float(self.floor.z_m)
        return min(
            float(p[2]) - z_floor
            for _, p in _end_effector_points_m(q_deg, robot_model=self.robot_model)
        )

    def end_effector_distance_m(self, q_deg):
        return self.distance_m(q_deg)

    def step_limit_deg(self, q_deg):
        d = self.distance_m(q_deg)
        if d is None:
            return float(self.policy.min_step_deg)
        return self.policy.step_limit_deg(d)

    def cmd_delta_limit_deg(self, q_deg):
        d = self.distance_m(q_deg)
        if d is None:
            return float(self.policy.min_cmd_delta_deg)
        return self.policy.cmd_delta_limit_deg(d)

    def step_limit_m(self, q_deg):
        d = self.distance_m(q_deg)
        if d is None:
            return float(self.policy.min_step_m)
        return self.policy.step_limit_m(d)

    def min_pinch_z_m(self, clearance_config, q_deg=None, robot_model=None, jaw_range_deg=None):
        if not self.ready:
            return None
        config = clearance_config or build_clearance_config(self.floor)
        limits = config["limits"]
        if q_deg is None:
            pinch = (0.0, 0.0, float(self.floor.z_m))
        else:
            model = robot_model or self.robot_model or SO101Kinematics.model
            pinch = model.fk_pinch_center(q_deg)
        minimum = -math.inf
        for plane in (config["desk_plane"], config["floor_plane"]):
            rise = float(plane.normal_xyz[2])
            if rise <= 0.0:
                return math.inf
            points = [pinch] if q_deg is None else [
                p for _, p in model.tool_points(q_deg, full_jaw_sweep=jaw_range_deg is None,
                                               jaw_range_deg=jaw_range_deg, normal_xyz=plane.normal_xyz)
            ]
            required = required_surface_clearance(plane, limits) + float(limits.link_inflation_m)
            lowest = min(plane.signed_distance(p) for p in points)
            minimum = max(minimum, float(pinch[2]) + (required - lowest) / rise)
        return minimum

    def near_floor(self, q_deg):
        d = self.distance_m(q_deg)
        return d is not None and d <= self.policy.near_margin_m

    def to_dict(self, q_deg=None):
        out = {
            "floor": None if self.floor is None else self.floor.to_dict(),
            "ready": bool(self.ready),
        }
        if q_deg is not None and self.ready:
            d = self.distance_m(q_deg)
            out["clearance_m"] = None if d is None else round(float(d), 5)
            out["near_floor"] = bool(self.near_floor(q_deg))
            out["step_limit_deg"] = round(float(self.step_limit_deg(q_deg)), 3)
            out["step_limit_m"] = round(float(self.step_limit_m(q_deg)), 4)
            out["fine_step_m"] = round(float(self.policy.fine_step_m), 4)
        return out


def _normalize_joint_limits_dict(limits):
    if limits is None:
        return None
    return {j: (float(v[0]), float(v[1])) for j, v in limits.items()}


def build_clearance_config(
    floor: FloorEstimate,
    *,
    joint_limits_deg=None,
    joint_limits_frame=None,
    margin_m=0.0,
    margin_uncertainty_m=0.0,
    kinematic_uncertainty_m=0.001,
    link_inflation_m=0.0005,
    source="auto_floor",
):
    if floor is None or not floor.calibrated:
        raise ValueError("floor estimate must be calibrated")
    if floor.frame != "robot_base":
        raise ValueError("floor estimate must be in the robot_base frame")
    z, uncertainty = float(floor.z_m), float(floor.uncertainty_m)
    if not math.isfinite(z) or not math.isfinite(uncertainty) or uncertainty < 0:
        raise ValueError("invalid floor height or uncertainty")
    uncertainty = max(uncertainty, 0.0005)
    plane = SurfacePlane(
        point_m=(0.0, 0.0, float(floor.z_m)),
        normal_xyz=(0.0, 0.0, 1.0),
        uncertainty_m=uncertainty,
        calibrated=True,
        source=str(floor.source or "auto_floor"),
    )
    limits = ClearanceLimits(
        margin_m=max(float(margin_m), MIN_TOOL_CLEARANCE_M - uncertainty - float(link_inflation_m)
                     - float(kinematic_uncertainty_m) - float(margin_uncertainty_m)),
        margin_verified=True,
        margin_uncertainty_m=float(margin_uncertainty_m),
        kinematic_uncertainty_m=float(kinematic_uncertainty_m),
        link_inflation_m=float(link_inflation_m),
        link_inflation_verified=True,
        source=str(source),
    )
    norm_limits = _normalize_joint_limits_dict(joint_limits_deg) if joint_limits_deg else dict(JOINT_LIMITS_DEG)
    frame = str(joint_limits_frame or ("servo" if joint_limits_deg is not None else "physical"))
    return {
        "desk_plane": plane,
        "floor_plane": plane,
        "limits": limits,
        "joint_limits_deg": norm_limits,
        "joint_limits_frame": frame,
        "plane_frame": "robot_base",
    }


def clearance_config_to_dict(config):
    if config is None:
        return None
    out = {
        "desk_plane": {
            "point_m": list(config["desk_plane"].point_m),
            "normal_xyz": list(config["desk_plane"].normal_xyz),
            "uncertainty_m": config["desk_plane"].uncertainty_m,
            "calibrated": config["desk_plane"].calibrated,
            "source": config["desk_plane"].source,
        },
        "floor_plane": {
            "point_m": list(config["floor_plane"].point_m),
            "normal_xyz": list(config["floor_plane"].normal_xyz),
            "uncertainty_m": config["floor_plane"].uncertainty_m,
            "calibrated": config["floor_plane"].calibrated,
            "source": config["floor_plane"].source,
        },
        "limits": {
            "margin_m": config["limits"].margin_m,
            "margin_verified": config["limits"].margin_verified,
            "margin_uncertainty_m": config["limits"].margin_uncertainty_m,
            "kinematic_uncertainty_m": config["limits"].kinematic_uncertainty_m,
            "link_inflation_m": config["limits"].link_inflation_m,
            "link_inflation_verified": config["limits"].link_inflation_verified,
            "source": config["limits"].source,
        },
        "joint_limits_deg": (
            {j: list(v) for j, v in config["joint_limits_deg"].items()}
            if config.get("joint_limits_deg")
            else None
        ),
    }
    out["plane_frame"] = config.get("plane_frame", "robot_base")
    if "joint_limits_frame" in config and config["joint_limits_frame"] is not None:
        out["joint_limits_frame"] = str(config["joint_limits_frame"])
    return out


def _strict_bool(value, name):
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")
    return value


def _strict_float(value, name, *, non_negative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be a finite number")
    if non_negative and out < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return out


def _strict_vec3(value, name, *, unit=False):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{name} must be a 3-element sequence")
    vec = tuple(_strict_float(x, name) for x in value)
    if unit:
        norm = math.sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2])
        if not math.isfinite(norm) or abs(norm - 1.0) > 1e-3:
            raise ValueError(f"{name} must be a unit vector")
    return vec


def _strict_nonempty_str(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _strict_joint_limits_dict(limits):
    if limits is None:
        return None
    if not isinstance(limits, dict):
        raise ValueError("joint_limits_deg must be an object")
    expected = set(JOINTS)
    unknown = limits.keys() - expected
    if unknown:
        raise ValueError(f"joint_limits_deg contains unknown joints: {sorted(unknown)}")
    missing = expected - limits.keys()
    if missing:
        raise ValueError(f"joint_limits_deg missing required joints: {sorted(missing)}")
    out = {}
    for j in JOINTS:
        v = limits[j]
        if not isinstance(v, (list, tuple)) or len(v) != 2:
            raise ValueError(f"joint_limits_deg[{j!r}] must be a 2-element sequence")
        lo = _strict_float(v[0], f"joint_limits_deg[{j}][0]")
        hi = _strict_float(v[1], f"joint_limits_deg[{j}][1]")
        if not lo < hi:
            raise ValueError(f"joint_limits_deg[{j!r}] must satisfy lo < hi")
        out[j] = (lo, hi)
    return out


def _check_dict_keys(d, required, allowed, label):
    unknown = d.keys() - allowed
    if unknown:
        raise ValueError(f"{label} contains unsupported fields: {sorted(unknown)}")
    missing = required - d.keys()
    if missing:
        raise ValueError(f"{label} missing required fields: {sorted(missing)}")


def clearance_config_from_dict(data):
    if not isinstance(data, dict):
        raise ValueError("clearance config must be a JSON object")
    top_allowed = {"desk_plane", "floor_plane", "limits", "joint_limits_deg", "joint_limits_frame", "plane_frame"}
    _check_dict_keys(data, {"limits"}, top_allowed, "clearance config")

    def plane(d, label):
        if not isinstance(d, dict):
            raise ValueError(f"{label} must be an object")
        plane_keys = {"point_m", "normal_xyz", "uncertainty_m", "calibrated", "source"}
        _check_dict_keys(d, plane_keys, plane_keys, label)
        return SurfacePlane(
            point_m=_strict_vec3(d["point_m"], f"{label}.point_m"),
            normal_xyz=_strict_vec3(d["normal_xyz"], f"{label}.normal_xyz", unit=True),
            uncertainty_m=_strict_float(d["uncertainty_m"], f"{label}.uncertainty_m", non_negative=True),
            calibrated=_strict_bool(d["calibrated"], f"{label}.calibrated"),
            source=_strict_nonempty_str(d["source"], f"{label}.source"),
        )

    lim = data.get("limits")
    if not isinstance(lim, dict):
        raise ValueError("limits must be an object")
    lim_required = {
        "margin_m", "margin_verified", "margin_uncertainty_m",
        "kinematic_uncertainty_m", "link_inflation_m", "link_inflation_verified",
    }
    _check_dict_keys(lim, lim_required, lim_required | {"source"}, "limits")
    lim_source = _strict_nonempty_str(lim["source"], "limits.source") if "source" in lim else "caller"
    limits = ClearanceLimits(
        margin_m=_strict_float(lim["margin_m"], "margin_m", non_negative=True),
        margin_verified=_strict_bool(lim["margin_verified"], "margin_verified"),
        margin_uncertainty_m=_strict_float(lim["margin_uncertainty_m"], "margin_uncertainty_m", non_negative=True),
        kinematic_uncertainty_m=_strict_float(lim["kinematic_uncertainty_m"], "kinematic_uncertainty_m", non_negative=True),
        link_inflation_m=_strict_float(lim["link_inflation_m"], "link_inflation_m", non_negative=True),
        link_inflation_verified=_strict_bool(lim["link_inflation_verified"], "link_inflation_verified"),
        source=lim_source,
    )
    raw_limits = _strict_joint_limits_dict(data.get("joint_limits_deg"))
    frame = data.get("joint_limits_frame")
    if frame is None and raw_limits == JOINT_LIMITS_DEG:
        frame = "physical"
    plane_frame = data.get("plane_frame", "robot_base")
    if plane_frame != "robot_base":
        raise ValueError(f"unsupported plane_frame: {plane_frame!r}")
    raw_desk = data.get("desk_plane")
    if raw_desk is not None and not isinstance(raw_desk, dict):
        raise ValueError("desk_plane must be an object or null")
    raw_floor = data.get("floor_plane")
    if raw_floor is not None and not isinstance(raw_floor, dict):
        raise ValueError("floor_plane must be an object or null")
    out = {
        "desk_plane": plane(raw_desk, "desk_plane") if raw_desk is not None else None,
        "floor_plane": plane(raw_floor, "floor_plane") if raw_floor is not None else None,
        "limits": limits,
        "joint_limits_deg": raw_limits,
        "plane_frame": plane_frame,
    }
    if frame is not None:
        frame_str = _strict_nonempty_str(frame, "joint_limits_frame")
        if frame_str not in ("servo", "physical"):
            raise ValueError(f"unsupported joint_limits_frame: {frame_str!r}")
        out["joint_limits_frame"] = frame_str
    return out


def synchronize_floor_clearance(floor, config=None, *, joint_limits_deg=None):
    if config is not None and config.get("plane_frame", "robot_base") != "robot_base":
        raise ValueError("clearance planes must be in the robot_base frame")
    if floor is None or not floor.calibrated:
        if config is not None:
            raise ValueError("clearance configuration requires a calibrated floor estimate")
        return None
    expected = build_clearance_config(floor, joint_limits_deg=joint_limits_deg)
    if config is None:
        return expected
    active = expected["floor_plane"]
    saved = config.get("floor_plane")
    if saved is not None and (
        not saved.calibrated or tuple(saved.normal_xyz) != active.normal_xyz
        or not all(math.isfinite(v) for v in saved.point_m)
        or saved.point_m[2] != active.point_m[2]
        or saved.source != active.source or saved.uncertainty_m != active.uncertainty_m
    ):
        raise ValueError("clearance floor plane contradicts the calibrated floor estimate")
    desk = config.get("desk_plane")
    if desk is not None and desk.source == active.source and desk != active:
        raise ValueError("clearance desk plane contradicts the calibrated floor estimate")
    limits = config["limits"]
    physical = required_surface_clearance(active, limits) + float(limits.link_inflation_m)
    if physical < MIN_TOOL_CLEARANCE_M:
        limits = replace(limits, margin_m=limits.margin_m + MIN_TOOL_CLEARANCE_M - physical)
    return dict(config, floor_plane=active, desk_plane=desk or active, limits=limits, plane_frame="robot_base")


def clearance_limits_to_servo(config, robot_model):
    if config is None:
        return None
    out = dict(config)
    if out.get("joint_limits_frame") == "servo":
        return out
    limits = out.get("joint_limits_deg")
    if limits is None:
        limits = dict(JOINT_LIMITS_DEG)
    if hasattr(robot_model, "servo_limits_for"):
        out["joint_limits_deg"] = {
            j: robot_model.servo_limits_for(j, float(pair[0]), float(pair[1]))
            for j, pair in limits.items()
        }
    else:
        offsets = getattr(robot_model, "joint_offset_deg", None) or {}
        out["joint_limits_deg"] = {
            j: (float(pair[0]) - float(offsets.get(j, 0.0)), float(pair[1]) - float(offsets.get(j, 0.0)))
            for j, pair in limits.items()
        }
    out["joint_limits_frame"] = "servo"
    return out


def check_path(path_deg, config, *, joint_limits_deg=None, robot_model=None):
    kwargs = {}
    limits = config.get("joint_limits_deg") if joint_limits_deg is None else joint_limits_deg
    if limits is not None:
        kwargs["joint_limits_deg"] = limits
    return check_surface_clearance(
        path_deg,
        desk_plane=config.get("desk_plane"),
        floor_plane=config.get("floor_plane"),
        limits=config.get("limits"),
        robot_model=robot_model,
        **kwargs,
    )

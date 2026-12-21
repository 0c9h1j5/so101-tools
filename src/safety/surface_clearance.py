from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Mapping

from domain.types import strict_finite_float
from vision.calibration_types import SO101Kinematics

JOINT_ORDER = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

_LINK_NAMES = {
    "shoulder_origin": "shoulder_base",
    "marker_shoulder": "shoulder_link",
    "marker_elbow": "elbow_link",
    "marker_wrist": "wrist_link",
    "marker_roll": "wrist_roll_link",
    "marker_fixed_jaw": "fixed_finger",
    "marker_moving_jaw": "moving_finger",
    "pinch_center": "pinch_center",
    "yellow_tip": "gripper_tip",
    "gripper_tip": "gripper_tip",
    "fixed_tip": "fixed_jaw_tip",
    "moving_tip": "moving_jaw_tip",
    "fixed_pad": "fixed_finger",
    "moving_pad": "moving_finger",
}

_JAW_PIVOT_REACH_M = math.hypot(0.014, 0.010)
_JAW_MARKER_REACH_M = math.hypot(0.0065, 0.009, 0.038)
_JAW_TIP_REACH_M = max(
    _JAW_PIVOT_REACH_M + _JAW_MARKER_REACH_M,
    math.hypot(0.001, 0.0, 0.057),
    _JAW_PIVOT_REACH_M + math.hypot(0.0085, 0.0, 0.044),
    _JAW_PIVOT_REACH_M + math.hypot(0.0065, 0.0, 0.0285) + math.hypot(0.0025, 0.009, 0.0205),
)
_REACH_BOUND_M = (
    0.032
    + 0.053
    + 0.115
    + 0.135
    + 0.030
    + _JAW_TIP_REACH_M
)
DEFAULT_SAMPLING_BOUND_M = 0.0002
_DEFAULT_MAX_DEPTH = 16
_MAX_DEPTH_LIMIT = 64
_UNIT_TOL = 1e-6
_LIMIT_TOL = 1e-9


def _safe_label(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, int):
        return f"int({value.bit_length()}b)" if value.bit_length() > 128 else str(value)
    if isinstance(value, float):
        return str(value)
    return type(value).__name__


def required_surface_clearance(plane, limits):
    return (float(limits.margin_m) + float(limits.margin_uncertainty_m)
            + float(limits.kinematic_uncertainty_m) + float(plane.uncertainty_m))


@dataclass(frozen=True)
class SurfacePlane:
    point_m: tuple
    normal_xyz: tuple
    uncertainty_m: float
    calibrated: bool
    source: str

    def signed_distance(self, point_m):
        return sum(
            float(self.normal_xyz[i]) * (float(point_m[i]) - float(self.point_m[i]))
            for i in range(3)
        )


@dataclass(frozen=True)
class ClearanceLimits:
    margin_m: float
    margin_verified: bool
    margin_uncertainty_m: float
    kinematic_uncertainty_m: float
    link_inflation_m: float
    link_inflation_verified: bool
    source: str = ""


@dataclass(frozen=True)
class SurfaceClearanceVerdict:
    status: str
    ok: bool
    reasons: tuple
    path_model: str
    path_states: int
    samples_evaluated: int
    joint_limits_source: str
    desk_swept_clearance_m: float | None = None
    floor_swept_clearance_m: float | None = None
    desk_sampled_clearance_m: float | None = None
    floor_sampled_clearance_m: float | None = None
    desk_required_clearance_m: float | None = None
    floor_required_clearance_m: float | None = None
    desk_min_link: str | None = None
    floor_min_link: str | None = None
    desk_min_t: float | None = None
    floor_min_t: float | None = None
    min_surface: str | None = None
    min_link: str | None = None
    min_t: float | None = None
    min_swept_clearance_m: float | None = None
    required_clearance_m: float | None = None
    uncertainty_m: dict = field(default_factory=dict)

    def to_dict(self):
        data = asdict(self)
        data["reasons"] = list(self.reasons)
        return data


def _is_unit_vector(value):
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        return None
    numbers = [strict_finite_float(item) for item in value]
    if any(item is None for item in numbers):
        return None
    norm = math.sqrt(sum(item * item for item in numbers))
    if abs(norm - 1.0) > _UNIT_TOL:
        return None
    return tuple(numbers)


def _is_point(value):
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        return None
    numbers = [strict_finite_float(item) for item in value]
    if any(item is None for item in numbers):
        return None
    return tuple(numbers)


def _plane_reasons(label, plane):
    reasons = []
    if plane is None:
        return [f"{label}_plane_missing"]
    if not isinstance(plane, SurfacePlane):
        return [f"{label}_plane_invalid_type:{type(plane).__name__}"]
    if plane.calibrated is not True:
        reasons.append(f"{label}_plane_not_calibrated")
    if not isinstance(plane.source, str) or not plane.source.strip():
        reasons.append(f"{label}_plane_source_missing")
    if _is_point(plane.point_m) is None:
        reasons.append(f"{label}_plane_invalid_point")
    if _is_unit_vector(plane.normal_xyz) is None:
        reasons.append(f"{label}_plane_invalid_normal")
    uncertainty = strict_finite_float(plane.uncertainty_m)
    if uncertainty is None or uncertainty < 0.0:
        reasons.append(f"{label}_plane_invalid_uncertainty")
    return reasons


def _resolve_joint_limits(joint_limits_deg):
    if joint_limits_deg is None:
        try:
            from domain.types import JOINT_LIMITS_DEG
        except Exception as exc:
            return None, "", [f"joint_limits_contract_unavailable:{type(exc).__name__}"]
        source = "domain.types.JOINT_LIMITS_DEG"
        joint_limits_deg = JOINT_LIMITS_DEG
    else:
        source = "caller"
    if not isinstance(joint_limits_deg, Mapping):
        return None, source, [f"joint_limits_invalid_type:{type(joint_limits_deg).__name__}"]
    out = {}
    reasons = []
    for joint in JOINT_ORDER:
        if joint not in joint_limits_deg:
            reasons.append(f"joint_limits_missing:{joint}")
            continue
        pair = joint_limits_deg[joint]
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            reasons.append(f"joint_limits_invalid:{joint}")
            continue
        lo = strict_finite_float(pair[0])
        hi = strict_finite_float(pair[1])
        if lo is None or hi is None or lo > hi:
            reasons.append(f"joint_limits_invalid:{joint}")
            continue
        out[joint] = (lo, hi)
    if reasons:
        return None, source, reasons
    return out, source, []


def _path_reasons(path_deg, joint_limits):
    if path_deg is None:
        return None, ["path_missing"]
    if isinstance(path_deg, Mapping):
        return None, ["path_missing_state_dimension"]
    try:
        raw_states = list(path_deg)
    except TypeError:
        return None, [f"path_invalid_type:{type(path_deg).__name__}"]
    if not raw_states:
        return None, ["path_empty"]
    states = []
    reasons = []
    for index, state in enumerate(raw_states):
        if not isinstance(state, Mapping):
            reasons.append(f"state_invalid_type:{index}:{type(state).__name__}")
            continue
        unknown = sorted(
            (key for key in state if key not in JOINT_ORDER),
            key=lambda key: (type(key).__name__, _safe_label(key)),
        )
        for joint in unknown:
            reasons.append(f"state_unknown_joint:{index}:{_safe_label(joint)}")
        values = []
        for joint in JOINT_ORDER:
            if joint not in state:
                reasons.append(f"state_missing_joint:{index}:{joint}")
                values.append(None)
                continue
            value = strict_finite_float(state[joint])
            if value is None:
                reasons.append(f"state_non_finite_joint:{index}:{joint}")
                values.append(None)
                continue
            lo, hi = joint_limits[joint]
            if value < lo - _LIMIT_TOL or value > hi + _LIMIT_TOL:
                reasons.append(
                    f"state_joint_limit_exceeded:{index}:{joint}:{value:.6f}:{lo:.6f}:{hi:.6f}"
                )
            values.append(value)
        if all(value is not None for value in values):
            states.append(tuple(values))
    if reasons:
        return None, reasons
    return states, []


def _limits_reasons(limits):
    if limits is None:
        return ["limits_missing"]
    if not isinstance(limits, ClearanceLimits):
        return [f"limits_invalid_type:{type(limits).__name__}"]
    reasons = []
    margin = strict_finite_float(limits.margin_m)
    if margin is None:
        reasons.append("margin_missing")
    elif margin < 0.0:
        reasons.append(f"margin_invalid:{margin:.6f}")
    if limits.margin_verified is not True:
        reasons.append("margin_unverified")
    margin_uncertainty = strict_finite_float(limits.margin_uncertainty_m)
    if margin_uncertainty is None:
        reasons.append("margin_uncertainty_missing")
    elif margin_uncertainty < 0.0:
        reasons.append(f"margin_uncertainty_invalid:{margin_uncertainty:.6f}")
    kinematic_uncertainty = strict_finite_float(limits.kinematic_uncertainty_m)
    if kinematic_uncertainty is None:
        reasons.append("kinematic_uncertainty_missing")
    elif kinematic_uncertainty < 0.0:
        reasons.append(f"kinematic_uncertainty_invalid:{kinematic_uncertainty:.6f}")
    inflation = strict_finite_float(limits.link_inflation_m)
    if inflation is None:
        reasons.append("link_inflation_missing")
    elif inflation < 0.0:
        reasons.append(f"link_inflation_invalid:{inflation:.6f}")
    if limits.link_inflation_verified is not True:
        reasons.append("link_inflation_unverified")
    if not isinstance(limits.source, str) or not limits.source.strip():
        reasons.append("limits_source_missing")
    return reasons


def _points(q_deg, robot_model=None):
    model = robot_model or SO101Kinematics.model
    markers = model.fk_markers(q_deg)
    points = [("shoulder_origin", (0.0, 0.0, float(model.base_z_m)))]
    points.extend(
        (name, tuple(float(x) for x in point)) for name, point in markers.items()
        if (name not in model.marker_frames or name in model.bounded_marker_names)
        and name not in ("marker_fixed_jaw", "marker_moving_jaw")
    )
    points.extend(model.tool_points(q_deg))
    return points


def _model_reach_bound_m(robot_model=None):
    model = robot_model or SO101Kinematics.model
    jaw_pivot = math.hypot(*model.jaw_pivot_local_m)
    fixed_pad_c = tuple(float(a) + b for a, b in zip(model.fixed_pad_inner_local_m, (0.0025, 0.0, 0.0)))
    moving_pad_c = tuple(float(a) + b for a, b in zip(model.moving_pad_inner_local_m, (0.0025, 0.0, 0.0)))
    jaw_tip = max(
        jaw_pivot + math.hypot(*model.marker_moving_jaw_local_m),
        math.hypot(*model.pinch_local_m),
        math.hypot(*model.yellow_tip_local_m),
        math.hypot(*model.tip_local_m),
        math.hypot(*model.fixed_jaw_tip_local_m),
        math.hypot(*fixed_pad_c) + math.hypot(0.0025, 0.009, 0.0185),
        jaw_pivot + math.hypot(*model.moving_jaw_tip_local_m),
        jaw_pivot + math.hypot(*moving_pad_c) + math.hypot(0.0025, 0.009, 0.0205),
    )
    return max(
        _REACH_BOUND_M,
        float(model.base_z_m + math.hypot(model.shoulder_x_m, model.shoulder_z_m)
              + model.upper_arm_m + model.forearm_m + model.wrist_m + jaw_tip),
    )


class _ClearanceSweep:
    def __init__(self, planes, required, inflation, sampling_bound_m, max_depth, robot_model=None):
        self.planes = planes
        self.required = required
        self.inflation = inflation
        self.sampling_bound_m = sampling_bound_m
        self.max_depth = max_depth
        self.robot_model = robot_model
        self.reach_bound_m = _model_reach_bound_m(robot_model)
        self.surfaces = tuple(planes)
        self.swept = {surface: math.inf for surface in self.surfaces}
        self.sampled = {surface: math.inf for surface in self.surfaces}
        self.swept_link = {surface: None for surface in self.surfaces}
        self.sampled_link = {surface: None for surface in self.surfaces}
        self.swept_t = {surface: None for surface in self.surfaces}
        self.sampled_t = {surface: None for surface in self.surfaces}
        self.unresolved = set()
        self.collision = set()
        self.samples = 0

    def _evaluate(self, q, t):
        self.samples += 1
        q_deg = dict(zip(JOINT_ORDER, q))
        points = _points(q_deg, robot_model=self.robot_model)
        result = {}
        for surface in self.surfaces:
            plane = self.planes[surface]
            best_clearance = None
            best_link = None
            for name, point_m in points:
                clearance = plane.signed_distance(point_m) - self.inflation
                if best_clearance is None or clearance < best_clearance:
                    best_clearance = clearance
                    best_link = _LINK_NAMES[name]
            result[surface] = (best_clearance, best_link)
            if best_clearance < self.sampled[surface]:
                self.sampled[surface] = best_clearance
                self.sampled_link[surface] = best_link
                self.sampled_t[surface] = t
        return result

    def _record_swept(self, surface, clearance, link, t):
        if clearance < self.swept[surface]:
            self.swept[surface] = clearance
            self.swept_link[surface] = link
            self.swept_t[surface] = t

    def state(self, q, t):
        result = self._evaluate(q, t)
        for surface in self.surfaces:
            clearance = result[surface][0]
            self._record_swept(surface, clearance, result[surface][1], t)
            if clearance < self.required[surface]:
                self.collision.add(surface)

    def segment(self, qa, qb, ta, tb, depth=0):
        delta_sum = sum(abs(qb[i] - qa[i]) for i in range(len(JOINT_ORDER)))
        bound = 0.5 * self.reach_bound_m * math.radians(delta_sum)
        qm = tuple((qa[i] + qb[i]) / 2.0 for i in range(len(JOINT_ORDER)))
        tm = (ta + tb) / 2.0
        result = self._evaluate(qm, tm)
        unsafe = [
            surface
            for surface in self.surfaces
            if result[surface][0] - bound < self.required[surface]
        ]
        if not unsafe:
            for surface in self.surfaces:
                self._record_swept(
                    surface,
                    result[surface][0] - bound,
                    result[surface][1],
                    tm,
                )
            return
        if depth >= self.max_depth or bound <= self.sampling_bound_m:
            for surface in self.surfaces:
                clearance = result[surface][0]
                lower_bound = clearance - bound
                self._record_swept(surface, lower_bound, result[surface][1], tm)
                if lower_bound < self.required[surface]:
                    if clearance < self.required[surface]:
                        self.collision.add(surface)
                    else:
                        self.unresolved.add(surface)
            return
        self.segment(qa, qm, ta, tm, depth + 1)
        self.segment(qm, qb, tm, tb, depth + 1)


def _refused(
    reasons,
    path_states=0,
    samples=0,
    joint_limits_source="",
    path_model="joint_linear_between_given_states",
):
    return SurfaceClearanceVerdict(
        status="REFUSED",
        ok=False,
        reasons=tuple(reasons),
        path_model=path_model,
        path_states=path_states,
        samples_evaluated=samples,
        joint_limits_source=joint_limits_source,
    )


def check_surface_clearance(
    path_deg,
    *,
    desk_plane,
    floor_plane,
    limits,
    joint_limits_deg=None,
    sampling_bound_m=DEFAULT_SAMPLING_BOUND_M,
    max_depth=_DEFAULT_MAX_DEPTH,
    robot_model=None,
):
    plane_reasons = _plane_reasons("desk", desk_plane) + _plane_reasons("floor", floor_plane)
    limit_reasons = _limits_reasons(limits)
    resolved_limits, limits_source, joint_limit_reasons = _resolve_joint_limits(joint_limits_deg)
    if plane_reasons or limit_reasons or joint_limit_reasons:
        return _refused(
            plane_reasons + limit_reasons + joint_limit_reasons,
            joint_limits_source=limits_source,
        )
    states, path_reasons = _path_reasons(path_deg, resolved_limits)
    if path_reasons:
        return _refused(path_reasons, joint_limits_source=limits_source)
    sampling_bound = strict_finite_float(sampling_bound_m)
    if sampling_bound is None or sampling_bound < 0.0:
        return _refused(
            [f"sampling_bound_invalid:{_safe_label(sampling_bound_m)}"],
            path_states=len(states),
            joint_limits_source=limits_source,
        )
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0 or max_depth > _MAX_DEPTH_LIMIT:
        return _refused(
            [f"max_depth_invalid:{_safe_label(max_depth)}"],
            path_states=len(states),
            joint_limits_source=limits_source,
        )
    plane_uncertainty = {
        "desk": float(desk_plane.uncertainty_m),
        "floor": float(floor_plane.uncertainty_m),
    }
    margin = float(limits.margin_m)
    margin_uncertainty = float(limits.margin_uncertainty_m)
    kinematic_uncertainty = float(limits.kinematic_uncertainty_m)
    required = {
        surface: required_surface_clearance(plane, limits)
        for surface, plane in (("desk", desk_plane), ("floor", floor_plane))
    }
    sweep = _ClearanceSweep(
        {"desk": desk_plane, "floor": floor_plane},
        required,
        float(limits.link_inflation_m),
        sampling_bound,
        max_depth,
        robot_model=robot_model,
    )
    if len(states) == 1:
        sweep.state(states[0], 0.0)
    else:
        for index, state in enumerate(states):
            sweep.state(state, index / (len(states) - 1))
        for index in range(len(states) - 1):
            sweep.segment(
                states[index],
                states[index + 1],
                index / (len(states) - 1),
                (index + 1) / (len(states) - 1),
            )
    reasons = []
    if sweep.collision:
        for surface in sorted(sweep.collision):
            reasons.append(
                f"collision:{surface}:{sweep.sampled_link[surface]}:"
                f"{sweep.sampled[surface]:.6f}:required={required[surface]:.6f}:"
                f"t={sweep.sampled_t[surface]:.6f}"
            )
    if sweep.unresolved:
        for surface in sorted(sweep.unresolved):
            reasons.append(
                f"swept_clearance_unresolved:{surface}:"
                f"lower_bound={sweep.swept[surface]:.6f}:"
                f"required={required[surface]:.6f}"
            )
    if sweep.collision:
        status = "COLLISION"
    elif sweep.unresolved:
        status = "REFUSED"
    else:
        status = "CLEAR"
    min_surface = min(sweep.swept, key=lambda surface: sweep.swept[surface])
    uncertainty = {
        "desk_plane": plane_uncertainty["desk"],
        "floor_plane": plane_uncertainty["floor"],
        "kinematic": kinematic_uncertainty,
        "margin": margin,
        "margin_uncertainty": margin_uncertainty,
        "link_inflation": float(limits.link_inflation_m),
    }
    return SurfaceClearanceVerdict(
        status=status,
        ok=status == "CLEAR",
        reasons=tuple(reasons),
        path_model="joint_linear_between_given_states",
        path_states=len(states),
        samples_evaluated=sweep.samples,
        joint_limits_source=limits_source,
        desk_swept_clearance_m=sweep.swept["desk"],
        floor_swept_clearance_m=sweep.swept["floor"],
        desk_sampled_clearance_m=sweep.sampled["desk"],
        floor_sampled_clearance_m=sweep.sampled["floor"],
        desk_required_clearance_m=required["desk"],
        floor_required_clearance_m=required["floor"],
        desk_min_link=sweep.swept_link["desk"],
        floor_min_link=sweep.swept_link["floor"],
        desk_min_t=sweep.swept_t["desk"],
        floor_min_t=sweep.swept_t["floor"],
        min_surface=min_surface,
        min_link=sweep.swept_link[min_surface],
        min_t=sweep.swept_t[min_surface],
        min_swept_clearance_m=sweep.swept[min_surface],
        required_clearance_m=required[min_surface],
        uncertainty_m=uncertainty,
    )

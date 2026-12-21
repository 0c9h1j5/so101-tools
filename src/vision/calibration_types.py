import hashlib
import json
import math
import warnings
from dataclasses import asdict, dataclass, fields, replace as dataclass_replace

import numpy as np

from domain.robot_model import DEFAULT_MARKER_FRAMES, DEFAULT_ROBOT_MODEL
from domain.types import REST_JOINT_DEG, is_finite_number
from vision.kinematics_math import camera_center_from_p, compute_ray_angle_deg

FRAME_KEYS = ("base", "ua", "fa", "wr", "roll", "jaw")
JOINT_OFFSET_KEYS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
KINEMATIC_FIT_JOINTS = ("shoulder_lift", "elbow_flex", "wrist_flex")
MARKER_FRAME_CANDIDATES = {
    "marker_shoulder": ("ua", "base"),
    "marker_elbow": ("fa", "ua"),
    "marker_wrist": ("wr", "fa"),
    "marker_roll": ("roll", "wr"),
    "marker_fixed_jaw": ("roll",),
    "marker_moving_jaw": ("jaw", "roll"),
}
_MARKER_FRAMES = {name: (frame, name + "_local_m") for name, frame in DEFAULT_MARKER_FRAMES.items()}

KINEMATIC_OFFSET_BOUND_DEG = 90.0
MIN_OBS_PER_CAMERA = 12
MIN_POSES_PER_CAMERA = 4
MIN_SHARED_OBS = 3
MARKER_PRIOR_SCALE_M = 0.05
KINEMATIC_PRIOR_SCALE_DEG = 90.0
ROBUST_SCALE_PX = 4.0
FRAME_COARSE_NFEV = 60
FRAME_SELECTION_NFEV = 150
FRAME_REFINE_TOP = 4
FINAL_FIT_NFEV = 300
NON_DEFAULT_FRAME_PENALTY = 0.5

PLACEMENT_MIN_RAY_ANGLE_DEG = 25.0
PLACEMENT_MAX_RAY_ANGLE_DEG = 155.0
PLACEMENT_MIN_TAG_SIDE_FRAC = 0.008
PLACEMENT_MAX_TAG_ASPECT = 2.2
PLACEMENT_MIN_TAG_AREA_RATIO = 0.4
PLACEMENT_MAX_MEAN_REPROJ_PX = 8.0


class SO101Kinematics:

    model = DEFAULT_ROBOT_MODEL

    @classmethod
    def set_model(cls, model):
        cls.model = model

    @classmethod
    def reset_model(cls):
        cls.model = DEFAULT_ROBOT_MODEL

    @classmethod
    def _chain(cls, q_deg):
        frames = cls.model.link_frames(q_deg)
        p, r = frames["roll"]
        p_jaw, r_jaw = frames["jaw"]
        return p, r, p_jaw, r_jaw

    @classmethod
    def fk_pinch_center(cls, q_deg):
        return cls.model.fk_pinch_center(q_deg)

    @classmethod
    def fk_yellow_tip(cls, q_deg):
        return cls.model.fk_yellow_tip(q_deg)

    @classmethod
    def fk_gripper_tip(cls, q_deg):
        return cls.model.fk_gripper_tip(q_deg)

    @classmethod
    def fk_yellow_jaw_center(cls, q_deg):
        return cls.model.fk_yellow_jaw_center(q_deg)

    @classmethod
    def fk_gripper_axis(cls, q_deg):
        return cls.model.fk_gripper_axis(q_deg)

    @classmethod
    def fk_grasp_offset(cls, q_deg, object_radius_m, close_deg=None, open_deg=None):
        return cls.model.fk_grasp_offset(q_deg, object_radius_m, close_deg=close_deg, open_deg=open_deg)

    @classmethod
    def fk_jaw_tips(cls, q_deg):
        return cls.model.fk_jaw_tips(q_deg)

    @classmethod
    def fk_markers(cls, q_deg):
        return cls.model.fk_markers(q_deg)


def _is_bounded_int(value, *, min_value=None):
    if type(value) is not int or abs(value) > 10 ** 9:
        return False
    if min_value is not None and value < min_value:
        return False
    return True


@dataclass
class DualCamCalibration:
    cam0_index: int
    cam0_name: str
    cam1_index: int
    cam1_name: str
    backend: str
    p_cam0: list
    p_cam1: list
    mean_reproj_err_px_cam0: float
    max_reproj_err_px_cam0: float
    mean_reproj_err_px_cam1: float
    max_reproj_err_px_cam1: float
    mean_triang_err_mm: float
    max_triang_err_mm: float
    num_samples: int
    used_samples: int
    desk_z_m: float
    created_at_iso: str
    ray_angle_deg: float = 0.0
    marker_offsets_m: dict | None = None
    model_marker_offsets_m: dict | None = None
    marker_frames: dict | None = None
    joint_offset_deg: dict | None = None
    joint_sign: dict | None = None
    observation_counts: dict | None = None
    inlier_counts: dict | None = None
    shared_observations: int = 0
    cam0_size: list | None = None
    cam1_size: list | None = None
    cam0_stable_id: str = ""
    cam1_stable_id: str = ""
    baseline_m: float | None = None
    shoulder_x_m: float | None = None
    wrist_m: float | None = None
    p90_reproj_err_px_cam0: float | None = None
    p90_reproj_err_px_cam1: float | None = None
    p90_triang_err_mm: float | None = None
    holdout_verified: bool = False

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("dual camera calibration must be an object")
        values = dict(data)
        alias = values.pop("joint_zero_offsets_deg", None)
        if alias is not None:
            if values.get("joint_offset_deg") not in (None, alias):
                raise ValueError("conflicting joint offset fields")
            values["joint_offset_deg"] = alias
        offsets = values.get("joint_offset_deg")
        if offsets is not None and (
            not isinstance(offsets, dict) or any(
                k not in JOINT_OFFSET_KEYS or not is_finite_number(v)
                for k, v in offsets.items()
            )
        ):
            raise ValueError("invalid joint zero offsets")
        signs = values.get("joint_sign")
        if signs is not None and (
            not isinstance(signs, dict) or any(
                k not in JOINT_OFFSET_KEYS or not is_finite_number(v) or float(v) not in (-1.0, 1.0)
                for k, v in signs.items()
            )
        ):
            raise ValueError("invalid joint signs")
        unknown = values.keys() - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unsupported dual camera fields: {sorted(unknown)}")
        values.setdefault("backend", "DSHOW")
        values.setdefault("desk_z_m", 0.0)
        values.setdefault("created_at_iso", "")
        if "holdout_verified" in values and type(values["holdout_verified"]) is not bool:
            raise ValueError("holdout_verified must be a boolean")
        for int_key in ("cam0_index", "cam1_index", "num_samples", "used_samples", "shared_observations"):
            if int_key in values and values[int_key] is not None and not _is_bounded_int(values[int_key]):
                raise ValueError(f"{int_key} must be a bounded integer")
        for size_key in ("cam0_size", "cam1_size"):
            if size_key in values and values[size_key] is not None:
                sz = values[size_key]
                if (not isinstance(sz, (list, tuple)) or len(sz) != 2
                        or any(not _is_bounded_int(x, min_value=1) for x in sz)):
                    raise ValueError(f"{size_key} must be a pair of positive integers")
        for off_key in ("marker_offsets_m", "model_marker_offsets_m"):
            if off_key in values and values[off_key] is not None:
                mapping = values[off_key]
                if not isinstance(mapping, dict) or any(
                    not isinstance(k, str)
                    or not isinstance(v, (list, tuple))
                    or len(v) != 3
                    or any(not is_finite_number(x) for x in v)
                    for k, v in mapping.items()
                ):
                    raise ValueError(f"{off_key} must map marker names to finite 3-vectors")
        if "marker_frames" in values and values["marker_frames"] is not None:
            mframes = values["marker_frames"]
            if not isinstance(mframes, dict) or any(
                not isinstance(k, str) or not isinstance(v, str) or v not in FRAME_KEYS
                for k, v in mframes.items()
            ):
                raise ValueError("marker_frames must map marker names to valid frame names")
        for count_key in ("observation_counts", "inlier_counts"):
            if count_key in values and values[count_key] is not None:
                counts = values[count_key]
                if not isinstance(counts, dict) or any(
                    not isinstance(k, str) or not _is_bounded_int(v, min_value=0)
                    for k, v in counts.items()
                ):
                    raise ValueError(f"{count_key} must map camera names to non-negative integers")
        for num_key in (
            "mean_reproj_err_px_cam0", "max_reproj_err_px_cam0",
            "mean_reproj_err_px_cam1", "max_reproj_err_px_cam1",
            "mean_triang_err_mm", "max_triang_err_mm",
            "desk_z_m", "ray_angle_deg", "baseline_m", "shoulder_x_m", "wrist_m",
            "p90_reproj_err_px_cam0", "p90_reproj_err_px_cam1", "p90_triang_err_mm",
        ):
            if num_key in values and values[num_key] is not None and not is_finite_number(values[num_key]):
                raise ValueError(f"{num_key} must be a finite number")
        try:
            cal = cls(**values)
            for mat in (cal.p_cam0, cal.p_cam1):
                if isinstance(mat, (list, tuple)) and any(
                    isinstance(x, bool)
                    for row in mat
                    for x in (row if isinstance(row, (list, tuple)) else [row])
                ):
                    raise ValueError("projection matrix cannot contain booleans")
                arr = np.asarray(mat, dtype=float)
                if arr.shape != (3, 4) or not np.all(np.isfinite(arr)):
                    raise ValueError("projection must be a finite 3x4 matrix")
            return cal
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"invalid dual camera calibration: {exc}") from exc


@dataclass
class MarkerBundleResult:
    p_cam0: np.ndarray
    p_cam1: np.ndarray
    errors_px: dict
    inlier_counts: dict
    observation_counts: dict
    rejected: dict
    triang_mm: list
    offsets_m: dict
    model_offsets_m: dict
    marker_frames: dict
    joint_offset_deg: dict
    frame_search: list
    joint_sign: dict | None = None


def fk_pinch_center(q_deg):
    return SO101Kinematics.fk_pinch_center(q_deg)


def point_errors_mm(point_m, q_deg, robot_model=None):
    grip = (robot_model or SO101Kinematics.model).fk_pinch_center(q_deg)
    gx, gy, gz = (float(grip[0]) * 1000.0, float(grip[1]) * 1000.0, float(grip[2]) * 1000.0)
    px, py, pz = (float(point_m[0]) * 1000.0, float(point_m[1]) * 1000.0, float(point_m[2]) * 1000.0)
    dx, dy, dz = px - gx, py - gy, pz - gz
    return {
        "dx": round(dx, 1),
        "dy": round(dy, 1),
        "dz": round(dz, 1),
        "xy_dist": round(math.hypot(dx, dy), 1),
        "z_above_target": round(gz - pz, 1),
        "distance": round(math.sqrt(dx * dx + dy * dy + dz * dz), 1),
    }


def target_errors_mm(target, q_deg, robot_model=None):
    return point_errors_mm(target.xyz_m, q_deg, robot_model)


def validate_calibration_errors(cal, max_reproj_px=8.0, max_triang_mm=12.0):
    for name in ("reproj_err_px_cam0", "reproj_err_px_cam1", "triang_err_mm"):
        mean, maximum = getattr(cal, "mean_" + name), getattr(cal, "max_" + name)
        if not math.isfinite(mean) or not math.isfinite(maximum) or not 0.0 <= mean <= maximum:
            raise ValueError(f"invalid quality metrics for {name}")
        limit = max_triang_mm if name == "triang_err_mm" else max_reproj_px
        if mean > limit:
            raise ValueError(f"mean_{name}={mean} > {limit}")
        if maximum > 3.0 * limit:
            raise ValueError(f"max_{name}={maximum} > {3.0 * limit}")
        percentile = getattr(cal, "p90_" + name)
        percentile = maximum if percentile is None else percentile
        if not math.isfinite(percentile) or not 0.0 <= percentile <= min(maximum, 2.0 * limit):
            raise ValueError(f"p90_{name}={percentile} exceeds calibration bounds")


def validate_calibration(cal, max_reproj_px=8.0, max_triang_mm=12.0):
    if not isinstance(cal, DualCamCalibration):
        raise ValueError("calibration must be a DualCamCalibration instance")
    for label, mat in (("p_cam0", cal.p_cam0), ("p_cam1", cal.p_cam1)):
        arr = np.asarray(mat, dtype=float)
        if arr.shape != (3, 4) or not np.all(np.isfinite(arr)):
            raise ValueError(f"{label} must be a finite 3x4 matrix")
    if not isinstance(cal.used_samples, int) or cal.used_samples < 6:
        raise ValueError(f"used_samples={cal.used_samples} < 6")
    c0, c1 = camera_center_from_p(cal.p_cam0), camera_center_from_p(cal.p_cam1)
    baseline = float(np.linalg.norm(c1 - c0))
    if not math.isfinite(baseline) or baseline <= 1e-9:
        raise ValueError("zero stereo baseline")
    angle = compute_ray_angle_deg(cal.p_cam0, cal.p_cam1)
    if not 15.0 <= angle <= 165.0:
        raise ValueError(f"degenerate stereo ray angle: {angle:.2f} deg")
    cal.baseline_m = baseline
    cal.ray_angle_deg = angle
    validate_calibration_errors(cal, max_reproj_px, max_triang_mm)
    if not isinstance(cal.shared_observations, int) or cal.shared_observations <= 0:
        raise ValueError("no shared stereo inlier observations")
    check_model = kinematic_model_from_calibration(cal)
    impossible = []
    for name, offset in (cal.marker_offsets_m or {}).items():
        frame = (cal.marker_frames or {}).get(name, DEFAULT_MARKER_FRAMES.get(name))
        if frame not in MARKER_FRAME_CANDIDATES.get(name, ()) or not check_model.marker_offset_plausible(
            name, frame, offset
        ):
            impossible.append(f"{name} in {frame}: {offset}")
    if impossible:
        raise ValueError("physically impossible fitted marker offsets: " + ", ".join(impossible))
    if not 25.0 <= angle <= 155.0:
        warnings.warn(f"weak stereo ray angle: {angle:.2f} deg", RuntimeWarning, stacklevel=2)
    return True


def _extract_uv(val):
    if val is None:
        return None
    if isinstance(val, dict):
        uv = val.get("uv")
        if uv is None or len(uv) != 2:
            return None
        return [float(uv[0]), float(uv[1])]
    if len(val) == 2:
        return [float(val[0]), float(val[1])]
    return None


def _link_frames(q_deg, model=None):
    m = model if model is not None else SO101Kinematics.model
    return m.link_frames(q_deg)


def _rz_batch(a):
    c, s = np.cos(a), np.sin(a)
    out = np.zeros((len(a), 3, 3))
    out[:, 0, 0], out[:, 0, 1], out[:, 1, 0], out[:, 1, 1], out[:, 2, 2] = c, -s, s, c, 1.0
    return out


def _ry_batch(a):
    c, s = np.cos(a), np.sin(a)
    out = np.zeros((len(a), 3, 3))
    out[:, 0, 0], out[:, 0, 2], out[:, 2, 0], out[:, 2, 2], out[:, 1, 1] = c, s, -s, c, 1.0
    return out


def _link_frames_batch(q_rows, model, offsets_deg, signs=None):
    n = len(q_rows)
    s_arr = (np.asarray([model.joint_sign[k] for k in JOINT_OFFSET_KEYS], dtype=float)
             if signs is None else np.asarray(signs, dtype=float))
    ang = np.radians(q_rows[:, :5] * s_arr[None, :] + np.asarray(offsets_deg, dtype=float)[None, :])
    q5 = np.radians(q_rows[:, 5])

    def vec(v):
        return np.asarray(v, dtype=float)

    p_base = np.tile(vec([0.0, 0.0, model.base_z_m]), (n, 1))
    r = _rz_batch(ang[:, 0])
    p = p_base + np.einsum("nij,j->ni", r, vec([model.shoulder_x_m, 0.0, model.shoulder_z_m]))
    r = r @ _ry_batch(ang[:, 1])
    p_ua, r_ua = p, r
    p = p + np.einsum("nij,j->ni", r, vec([0.0, 0.0, model.upper_arm_m]))
    r = r @ _ry_batch(math.pi / 2.0 + ang[:, 2])
    p_fa, r_fa = p, r
    p = p + np.einsum("nij,j->ni", r, vec([0.0, 0.0, model.forearm_m]))
    r = r @ _ry_batch(ang[:, 3])
    p_wr, r_wr = p, r
    p = p + np.einsum("nij,j->ni", r, vec([0.0, 0.0, model.wrist_m]))
    r = r @ _rz_batch(ang[:, 4])
    p_roll, r_roll = p, r
    p_jaw = p_roll + np.einsum("nij,j->ni", r_roll, vec(model.jaw_pivot_local_m))
    r_jaw = r_roll @ _ry_batch(-q5)
    eye = np.tile(np.eye(3), (n, 1, 1))
    return {"base": (p_base, eye), "ua": (p_ua, r_ua), "fa": (p_fa, r_fa), "wr": (p_wr, r_wr),
            "roll": (p_roll, r_roll), "jaw": (p_jaw, r_jaw)}


def _zero_offset_model(model=None):
    m = model if model is not None else SO101Kinematics.model
    return dataclass_replace(m, joint_offset_deg={k: 0.0 for k in JOINT_OFFSET_KEYS})


def _marker_center_m(name, frame, model=None):
    m = _zero_offset_model(model)
    rest = _link_frames(REST_JOINT_DEG, m)
    base_frame = m.marker_frames[name]
    p0, r0 = rest[base_frame]
    world = p0 + r0 @ np.asarray(getattr(m, name + "_local_m"), dtype=float)
    p, r = rest[frame]
    return r.T @ (world - p)


def marker_candidate_points(q_deg, name, robot_model=None):
    m = robot_model or SO101Kinematics.model
    frames = _link_frames(q_deg, m)
    out = []
    for frame in MARKER_FRAME_CANDIDATES[name]:
        p, r = frames[frame]
        out.append(p + r @ _marker_center_m(name, frame, m))
    return out


def marker_world_points(q_deg, offsets_m, frames=None, joint_offset_deg=None, joint_sign=None):
    m = SO101Kinematics.model
    changes = {}
    if joint_offset_deg is not None:
        changes["joint_offset_deg"] = dict(joint_offset_deg)
    if joint_sign is not None:
        changes["joint_sign"] = dict(joint_sign)
    if changes:
        m = dataclass_replace(m, **changes)
    links = _link_frames(q_deg, m)
    out = {}
    for name, vec in offsets_m.items():
        frame = (frames or m.marker_frames)[name]
        p, r = links[frame]
        out[name] = p + r @ np.asarray(vec, dtype=float)
    return out


def kinematic_model_from_calibration(cal, base=None):
    m = base if base is not None else DEFAULT_ROBOT_MODEL
    changes = {}
    if getattr(cal, "shoulder_x_m", None) is not None:
        changes["shoulder_x_m"] = float(cal.shoulder_x_m)
    if getattr(cal, "wrist_m", None) is not None:
        changes["wrist_m"] = float(cal.wrist_m)
    if getattr(cal, "joint_offset_deg", None):
        changes["joint_offset_deg"] = dict(cal.joint_offset_deg)
    if getattr(cal, "joint_sign", None):
        changes["joint_sign"] = dict(cal.joint_sign)
    if getattr(cal, "marker_frames", None):
        changes["marker_frames"] = dict(cal.marker_frames)
    for name, vec in (getattr(cal, "marker_offsets_m", None) or {}).items():
        if name in DEFAULT_MARKER_FRAMES:
            changes[name + "_local_m"] = tuple(float(v) for v in vec)
    return dataclass_replace(m, **changes) if changes else m


def robot_calibration_digest(robot_cal, model):
    payload = json.dumps([robot_cal, asdict(model)], sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def camera_calibration_digest(dual_cam):
    if dual_cam is None:
        return None
    p0 = np.asarray(dual_cam.p_cam0, dtype=float)
    p1 = np.asarray(dual_cam.p_cam1, dtype=float)
    baseline_val = dual_cam.baseline_m
    angle_val = dual_cam.ray_angle_deg
    try:
        c0, c1 = camera_center_from_p(p0), camera_center_from_p(p1)
        baseline_val = float(np.linalg.norm(c1 - c0))
        angle_val = compute_ray_angle_deg(p0, p1)
    except ValueError:
        pass
    body = {
        "p_cam0": p0.tolist(),
        "p_cam1": p1.tolist(),
        "cam0_size": None if dual_cam.cam0_size is None else [int(x) for x in dual_cam.cam0_size],
        "cam1_size": None if dual_cam.cam1_size is None else [int(x) for x in dual_cam.cam1_size],
        "cam0_stable_id": str(dual_cam.cam0_stable_id or ""),
        "cam1_stable_id": str(dual_cam.cam1_stable_id or ""),
        "marker_offsets_m": dual_cam.marker_offsets_m,
        "model_marker_offsets_m": dual_cam.model_marker_offsets_m,
        "marker_frames": dual_cam.marker_frames,
        "joint_offset_deg": dual_cam.joint_offset_deg,
        "joint_sign": dual_cam.joint_sign,
        "holdout_verified": bool(dual_cam.holdout_verified),
        "wrist_m": None if dual_cam.wrist_m is None else float(dual_cam.wrist_m),
        "desk_z_m": float(dual_cam.desk_z_m),
        "baseline_m": None if baseline_val is None else float(baseline_val),
        "ray_angle_deg": float(angle_val),
    }
    if getattr(dual_cam, "shoulder_x_m", None) is not None:
        body["shoulder_x_m"] = float(dual_cam.shoulder_x_m)
    payload = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _marker_boxes(model, names, assignment):
    lower, upper = zip(*(model.marker_local_bounds(name, assignment[name]) for name in names), strict=True)
    return np.asarray(lower), np.asarray(upper)

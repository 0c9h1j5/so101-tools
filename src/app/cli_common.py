import json
import math
import os


def parse_mujoco_cams(raw):
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"--mujoco-cams must be 'cam0,cam1', got {raw!r}")
    return parts[0], parts[1]


def parse_mujoco_pen_pose(raw):
    parts = [float(p) for p in str(raw).split(",")]
    if len(parts) != 3 or not all(math.isfinite(p) for p in parts):
        raise ValueError(f"--mujoco-pen-pose must be 'x,y,yaw', got {raw!r}")
    return parts


def validate_positive_bound(flag, value, maximum=None):
    if maximum is None:
        if not math.isfinite(value) or value <= 0.0:
            return f"{flag} must be > 0, got {value}"
        return None
    if not math.isfinite(value) or not (0.0 < value <= maximum):
        return f"{flag} must be in (0, {maximum}], got {value}"
    return None


def validate_torque_limit(torque_limit):
    if not (1 <= int(torque_limit) <= 1000):
        return f"--torque-limit must be in 1..1000, got {torque_limit}"
    return None


def validate_live_hardware_gate(
    confirm_live,
    cal_path,
    *,
    confirm_error="--mode real requires --confirm-live; refusing to open hardware",
    cal_error_prefix="--mode real requires an existing robot calibration JSON: ",
):
    if not confirm_live:
        return confirm_error
    if not cal_path or not os.path.isfile(cal_path):
        return f"{cal_error_prefix}{cal_path}"
    return None


def emit_json(payload):
    print(json.dumps(payload, ensure_ascii=False), flush=True)

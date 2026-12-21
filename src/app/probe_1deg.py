import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths

paths.ensure_import_paths()

import argparse
import json
import math
import os
import signal
import tempfile
import threading
import time

import cv2
import numpy as np

import so101_gui as g
from app.cli_common import validate_live_hardware_gate, validate_positive_bound, validate_torque_limit
from control.rig import FilteredArm, synthetic_calibration
from hardware.win_bus import install_windows_signal_handlers
from safety.governor import (
    CsvTelemetryLogger,
    DryRunBus,
    GovernorConfig,
    SafetyGovernor,
    verify_telemetry_csv,
)
from vision.camera_binding import is_frame_dark_or_empty

MAX_ALLOWED_STEP_DEG = 10.0
TEMP_ABORT_C = 55.0
SETTLE_TICK_TOL_DEG = 0.08
DEFAULT_V_MAX = 5.0
DEFAULT_A_MAX = 20.0
DEFAULT_TORQUE_LIMIT = 333

def choose_safe_probe_sign(present_tick: float, range_min: float, range_max: float) -> float:
    if (float(range_max) - float(present_tick)) >= (float(present_tick) - float(range_min)):
        return 1.0
    return -1.0

def plan_probe_directions(present_tick: float, range_min: float, range_max: float, step_deg: float):
    step_ticks = abs(float(step_deg)) * g.TPD
    p = float(present_tick)
    rmin = float(range_min)
    rmax = float(range_max)
    dirs = []
    skipped = []
    if p + step_ticks <= rmax - g.MARGIN:
        dirs.append(1.0)
    else:
        skipped.append({"sign": 1.0, "reason": "near_range_max"})
    if p - step_ticks >= rmin + g.MARGIN:
        dirs.append(-1.0)
    else:
        skipped.append({"sign": -1.0, "reason": "near_range_min"})
    if not dirs:
        fallback = choose_safe_probe_sign(p, rmin, rmax)
        dirs.append(fallback)
        skipped = [s for s in skipped if s["sign"] != fallback]
    return dirs, skipped

class SyntheticProbeCamera:
    def __init__(self, bus, width=640, height=480):
        self.bus = bus
        self.width = width
        self.height = height
        self._opened = False

    def open(self):
        self._opened = True

    def warmup_and_check(self, discard=10, min_mean=5.0, min_std=2.0):
        if not self._opened:
            self.open()
        frame = self.capture_frame()
        if is_frame_dark_or_empty(frame, min_mean=min_mean, min_std=min_std):
            raise RuntimeError("synthetic camera produced dark/empty frame")
        return frame

    def capture_frame(self):
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        img[:, :] = (42, 48, 54)
        for x in range(0, self.width, 40):
            cv2.line(img, (x, 0), (x, self.height - 1), (56, 62, 68), 1)
        for y in range(0, self.height, 40):
            cv2.line(img, (0, y), (self.width - 1, y), (56, 62, 68), 1)
        pos = self.bus.sync_read("Present_Position", normalize=False)
        px = self.width // 2
        py = self.height - 80
        angles = [
            (pos.get("shoulder_pan", 2048) - 2048) * 0.08,
            (pos.get("shoulder_lift", 2048) - 2048) * 0.08,
            (pos.get("elbow_flex", 2048) - 2048) * 0.08,
            (pos.get("wrist_flex", 2048) - 2048) * 0.08,
            (pos.get("wrist_roll", 2048) - 2048) * 0.08,
        ]
        lengths = (75, 70, 60, 45, 30)
        acc = -math.pi / 2.0
        for idx, (ang, length) in enumerate(zip(angles, lengths)):
            acc += ang * 0.35
            nx = int(round(px + length * math.cos(acc)))
            ny = int(round(py + length * math.sin(acc)))
            color = (70 + idx * 35, 180, 220 - idx * 25)
            cv2.line(img, (px, py), (nx, ny), color, 6)
            cv2.circle(img, (nx, ny), 7, (240, 240, 240), -1)
            px, py = nx, ny
        grip_open = 10 + (int(round(pos.get("gripper", 2048) * 0.3)) % 80)
        cv2.line(img, (px - grip_open, py), (px - grip_open, py - 18), (0, 220, 255), 4)
        cv2.line(img, (px + grip_open, py), (px + grip_open, py - 18), (0, 220, 255), 4)
        return img

    def stop(self):
        self._opened = False

def add_arguments(ap):
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--real", action="store_true")
    ap.add_argument("--confirm-live", action="store_true")
    ap.add_argument("--cal", default=None)
    ap.add_argument("--port", default="COM3")
    ap.add_argument("--step-deg", type=float, default=1.0)
    ap.add_argument("--v-max", type=float, default=DEFAULT_V_MAX)
    ap.add_argument("--a-max", type=float, default=DEFAULT_A_MAX)
    ap.add_argument("--torque-limit", type=int, default=DEFAULT_TORQUE_LIMIT)
    ap.add_argument("--joints", default=None)
    ap.add_argument("--single-direction", action="store_true")
    ap.add_argument("--no-camera", action="store_true")
    ap.add_argument("--camera-index", type=int, default=0)
    ap.add_argument(
        "--out-dir",
        default=os.path.join(tempfile.gettempdir(), "side_arm_1deg_probe"),
    )


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="SO-101 1-deg environment-aware probe")
    add_arguments(ap)
    return ap.parse_args(argv)

def parse_joints_arg(joints_arg):
    if joints_arg is None:
        return list(g.JOINTS)
    parts = [p.strip() for p in str(joints_arg).split(",") if p.strip()]
    if not parts:
        raise ValueError("--joints must specify at least one joint")
    invalid = [p for p in parts if p not in g.JOINTS]
    if invalid:
        raise ValueError(f"--joints contains unknown joint(s): {', '.join(invalid)}")
    return list(dict.fromkeys(parts))

def validate_gate(args):
    for err in (
        validate_positive_bound("--step-deg", args.step_deg, MAX_ALLOWED_STEP_DEG),
        validate_positive_bound("--v-max", args.v_max),
        validate_positive_bound("--a-max", args.a_max),
        validate_torque_limit(args.torque_limit),
    ):
        if err is not None:
            return err
    try:
        parse_joints_arg(getattr(args, "joints", None))
    except ValueError as exc:
        return str(exc)
    if args.real:
        return validate_live_hardware_gate(
            args.confirm_live,
            args.cal,
            confirm_error="--real requires --confirm-live; refusing to open hardware",
            cal_error_prefix="--real requires an existing --cal JSON file: ",
        )
    return None

def _read_camera_frame(camera):
    if hasattr(camera, "capture_frame"):
        return camera.capture_frame()
    if hasattr(camera, "_cap") and camera._cap is not None:
        ok, frame = camera._cap.read()
        if ok and frame is not None:
            return np.asarray(frame)
    latest = camera.get_latest() if hasattr(camera, "get_latest") else None
    if latest is not None:
        return np.asarray(latest[0])
    raise RuntimeError("failed to capture camera frame")

def _compute_motion_metrics(before_bgr, moved_bgr):
    diff = cv2.absdiff(before_bgr, moved_bgr)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY) if diff.ndim == 3 else diff
    mask = gray > 15
    changed_pixels = int(np.count_nonzero(mask))
    energy = float(gray[mask].sum()) if changed_pixels > 0 else 0.0
    h, w = gray.shape[:2]
    if energy > 0.0:
        ys, xs = np.indices((h, w))
        cx = float((xs[mask] * gray[mask]).sum() / energy)
        cy = float((ys[mask] * gray[mask]).sum() / energy)
        ys_nz, xs_nz = np.where(mask)
        bbox = [int(xs_nz.min()), int(ys_nz.min()), int(xs_nz.max()), int(ys_nz.max())]
    else:
        cx = w / 2.0
        cy = h / 2.0
        bbox = None
    return {
        "changed_pixels": changed_pixels,
        "centroid_px": [round(cx, 2), round(cy, 2)],
        "centroid_norm": [round(cx / max(1, w), 4), round(cy / max(1, h), 4)],
        "bbox_px": bbox,
    }

def _draw_grid_and_overlay(frame_bgr, joint, sign, step_deg, actual_deg, motion):
    tile = frame_bgr.copy()
    h, w = tile.shape[:2]
    for i in range(1, 10):
        x = int(round(w * i / 10.0))
        y = int(round(h * i / 10.0))
        cv2.line(tile, (x, 0), (x, h - 1), (90, 90, 90), 1)
        cv2.line(tile, (0, y), (w - 1, y), (90, 90, 90), 1)
    bbox = motion.get("bbox_px")
    if bbox is not None:
        cv2.rectangle(tile, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 255), 2)
    cx, cy = motion["centroid_px"]
    cv2.circle(tile, (int(round(cx)), int(round(cy))), 8, (0, 0, 255), 2)
    tile = cv2.resize(tile, (320, 240))
    label1 = f"{joint} cmd={sign * step_deg:+.1f}d"
    label2 = f"act={actual_deg:+.2f}d px={motion['changed_pixels']}"
    cv2.rectangle(tile, (0, 0), (320, 42), (0, 0, 0), -1)
    cv2.putText(tile, label1, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(tile, label2, (6, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 180), 1)
    return tile

def _build_contact_sheet(tiles):
    if not tiles:
        return np.zeros((240, 320, 3), dtype=np.uint8)
    cols = 3
    rows = math.ceil(len(tiles) / cols)
    blank = np.zeros_like(tiles[0])
    padded = list(tiles) + [blank] * (rows * cols - len(tiles))
    row_imgs = [np.hstack(padded[r * cols:(r + 1) * cols]) for r in range(rows)]
    return np.vstack(row_imgs)

def _drive_to_target(arm, gov, logger, joint, target_deg, clock, real_sleep, bus=None, max_ticks=500, stop_requested=None):
    if not gov.request_target_deg(joint, target_deg):
        raise RuntimeError(f"governor rejected target {target_deg} for {joint}")
    prev_stalls = arm.stalls + arm.grip_stalls
    for _ in range(max_ticks):
        if stop_requested is not None and stop_requested.is_set():
            raise KeyboardInterrupt
        dt = 0.02
        now = clock()
        tel = gov.step(dt)
        logger.log(tel, t=now)
        if bus is not None and hasattr(bus, "step") and not real_sleep:
            bus.step(dt)
        arm.tick()
        if arm.stalls + arm.grip_stalls > prev_stalls:
            raise RuntimeError(f"stall detected on {joint}: {arm.message}")
        if arm.state != "on" or tel.state in ("HOLD", "ESTOP", "SHUTDOWN", "DEADMAN_OFF"):
            raise RuntimeError(f"arm stopped on {joint}: {arm.message}")
        if arm.temps and max(arm.temps.values()) >= TEMP_ABORT_C:
            raise RuntimeError(f"temperature limit exceeded: {arm.temps}")
        err = abs(tel.governed_deg.get(joint, 0.0) - target_deg)
        cmd_err = abs(arm.cmd[joint] - (arm.anchor[joint] + target_deg * g.TPD)) / g.TPD
        if tel.state == "READY" and err < 1e-3 and cmd_err < SETTLE_TICK_TOL_DEG:
            break
        if real_sleep:
            time.sleep(dt)
    else:
        raise RuntimeError(f"{joint}: target timed out")
    if real_sleep:
        settle_start = clock()
        prev_pos = int(arm.present[joint])
        stable_count = 0
        while True:
            time.sleep(0.05)
            if stop_requested is not None and stop_requested.is_set():
                raise KeyboardInterrupt
            arm.tick()
            if arm.state != "on":
                raise RuntimeError(f"arm faulted while settling {joint}: {arm.message}")
            curr_pos = int(arm.present[joint])
            if abs(curr_pos - prev_pos) <= 1:
                stable_count += 1
            else:
                stable_count = 0
            prev_pos = curr_pos
            elapsed = clock() - settle_start
            if elapsed >= 0.8:
                raise RuntimeError(f"{joint}: feedback settling timed out")
            if elapsed >= 0.3 and stable_count >= 3:
                break

def run_probe(
    args,
    bus_override=None,
    camera_override=None,
    cal_override=None,
    real_sleep=None,
):
    err = validate_gate(args)
    if err:
        raise ValueError(err)

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "telemetry.csv")
    summary_path = os.path.join(args.out_dir, "probe_summary.json")
    sheet_path = os.path.join(args.out_dir, "contact_sheet.png")

    is_real = bool(args.real)
    if real_sleep is None:
        real_sleep = is_real and bus_override is None

    if cal_override is not None:
        cal = cal_override
    elif args.cal:
        from control.rig import load_robot_calibration

        cal = load_robot_calibration(args.cal)
    else:
        cal = synthetic_calibration()

    no_camera = bool(getattr(args, "no_camera", False))
    camera = None if no_camera else camera_override
    if not no_camera and camera is None and is_real:
        from vision.camera_devices import WinCamera
        camera = WinCamera(device_index=args.camera_index)

    bus = bus_override
    arm = None
    gov = None
    logger = None
    tiles = []
    results = []
    aborted_reason = None

    sim_t = [0.0]

    def sim_clock():
        sim_t[0] += 0.02
        return sim_t[0]

    clock = time.monotonic if real_sleep else sim_clock
    stop_requested = threading.Event()
    previous_handlers = {}
    if threading.current_thread() is threading.main_thread():
        previous_handlers = {sig: signal.getsignal(sig) for name in ("SIGINT", "SIGTERM", "SIGBREAK")
                             if (sig := getattr(signal, name, None)) is not None}
        install_windows_signal_handlers(stop_requested.set, stop_requested.set)

    try:
        if is_real:
            if not no_camera:
                camera.open()
                camera.warmup_and_check(discard=10)
            if bus is None:
                from hardware.win_bus import open_windows_real_bus
                bus = open_windows_real_bus(
                    cal,
                    port=args.port,
                    vel_deg_s=args.v_max,
                    accel_deg_s2=args.a_max,
                    torque_limit=args.torque_limit,
                    enable_torque=False,
                )
        else:
            if bus is None:
                bus = DryRunBus(initial_ticks=g.REST, calibration=cal, clock=clock)
                bus.write("Goal_Velocity", "shoulder_pan", 57)
                for j in g.JOINTS:
                    bus.write("Goal_Velocity", j, max(1, round(args.v_max * g.TPD)))
                    bus.write("Acceleration", j, max(1, int(args.a_max * g.TPD / 100)))
                    bus.write("Torque_Limit", j, int(args.torque_limit))
            if not no_camera:
                if camera is None:
                    camera = SyntheticProbeCamera(bus)
                camera.open()
                camera.warmup_and_check(discard=10)

        selected_joints = parse_joints_arg(getattr(args, "joints", None))
        limit_deg = max(abs(float(args.step_deg)) + 2.0, 5.0)
        arm = FilteredArm(bus, cal, clock=clock, test_limit_deg=limit_deg)
        if not arm.power_on():
            raise RuntimeError(f"arm power_on failed: {arm.message}")

        cfg = GovernorConfig(
            v_max_deg_s=args.v_max,
            a_max_deg_s2=args.a_max,
            max_step_deg=0.16,
            test_limit_deg=limit_deg,
            active_joints=tuple(selected_joints),
            workspace_window_deg={j: (-limit_deg, limit_deg) for j in g.JOINTS},
            require_deadman=True,
            allow_gripper=True,
        )
        gov = SafetyGovernor(arm, config=cfg, clock=clock)
        gov.set_deadman(bool(args.confirm_live) if is_real else True)
        logger = CsvTelemetryLogger(csv_path)

        single_dir = bool(getattr(args, "single_direction", False))
        for joint in selected_joints:
            if stop_requested.is_set():
                raise KeyboardInterrupt
            arm.read_present()
            arm.check_health()
            joint_start_tick = int(arm.present[joint])
            if single_dir:
                sign = choose_safe_probe_sign(
                    joint_start_tick,
                    cal[joint]["range_min"],
                    cal[joint]["range_max"],
                )
                dirs = [sign]
                skipped = [{"sign": -sign, "reason": "single_direction"}]
                base_deg = (joint_start_tick - arm.anchor[joint]) / g.TPD
            else:
                dirs, skipped = plan_probe_directions(
                    joint_start_tick,
                    cal[joint]["range_min"],
                    cal[joint]["range_max"],
                    args.step_deg,
                )
                base_deg = 0.0
            dir_results = []
            for sign in dirs:
                arm.read_present()
                before_tick = int(arm.present[joint])
                target_deg = base_deg + sign * float(args.step_deg)
                before_frame = None if no_camera else _read_camera_frame(camera)

                _drive_to_target(arm, gov, logger, joint, target_deg, clock, real_sleep, bus=bus, stop_requested=stop_requested)

                arm.read_present()
                arm.check_health()
                moved_tick = int(arm.present[joint])
                actual_deg = (moved_tick - before_tick) / g.TPD
                if sign * actual_deg < max(1.0 / g.TPD, abs(args.step_deg) - SETTLE_TICK_TOL_DEG):
                    raise RuntimeError(f"{joint}: measured displacement {actual_deg:.3f} deg did not match the command")
                if no_camera:
                    motion = None
                else:
                    moved_frame = _read_camera_frame(camera)
                    motion = _compute_motion_metrics(before_frame, moved_frame)
                    tiles.append(_draw_grid_and_overlay(moved_frame, joint, sign, args.step_deg, actual_deg, motion))

                _drive_to_target(arm, gov, logger, joint, base_deg, clock, real_sleep, bus=bus, stop_requested=stop_requested)
                arm.read_present()
                returned_tick = int(arm.present[joint])
                if abs(returned_tick - before_tick) / g.TPD > SETTLE_TICK_TOL_DEG:
                    raise RuntimeError(f"{joint}: measured return error exceeded tolerance")

                status_map = bus.sync_read("Status", [joint], normalize=False)
                temp_map = bus.sync_read("Present_Temperature", [joint], normalize=False)
                dir_results.append(
                    {
                        "sign": sign,
                        "cmd_deg": target_deg,
                        "before_tick": before_tick,
                        "moved_tick": moved_tick,
                        "returned_tick": returned_tick,
                        "actual_deg": round(actual_deg, 3),
                        "return_err_deg": round((returned_tick - before_tick) / g.TPD, 3),
                        "status": int(status_map[joint]),
                        "temp_c": int(temp_map[joint]),
                        "motion": motion,
                    }
                )
            results.append(
                {
                    "joint": joint,
                    "before_tick": joint_start_tick,
                    "directions": dir_results,
                    "skipped_directions": skipped,
                }
            )
        if stop_requested.is_set():
            raise KeyboardInterrupt
    except KeyboardInterrupt:
        aborted_reason = "KeyboardInterrupt"
        if gov is not None:
            gov.trigger_estop()
        raise
    except Exception as exc:
        aborted_reason = str(exc)
        raise
    finally:
        if stop_requested.is_set() and gov is not None and not gov.estop_latched:
            gov.trigger_estop()
        estop_held = gov is not None and gov.estop_latched
        if arm is not None:
            try:
                if not is_real and not estop_held:
                    if not arm.power_off("probe finished"):
                        raise RuntimeError(arm.message)
                elif arm.state in ("on", "held", "returning") and not estop_held and not arm.has_calibrated_rest:
                    arm.stop_hold("calibrated REST unavailable; torque held")
                    aborted_reason = "calibrated REST unavailable"
                elif arm.state in ("on", "held", "returning") and not estop_held:
                    body = [joint for joint in g.JOINTS if joint != "gripper"]
                    arm.read_present()

                    def supported_at_rest():
                        return all(abs(arm.present[joint] - g.REST[joint]) <= 3 * g.TPD for joint in body)

                    if arm.state == "held" and hasattr(arm, "resume_hold"):
                        arm.resume_hold()
                    if not supported_at_rest() and arm.state == "on":
                        for joint in body:
                            rmin = cal[joint]["range_min"] + g.MARGIN
                            rmax = cal[joint]["range_max"] - g.MARGIN
                            arm.limits[joint] = (min(rmin, arm.present[joint]), max(rmax, arm.present[joint]))
                            arm.goal[joint] = arm.clamp(joint, g.REST[joint])
                            arm.speed[joint] = 5.0 * g.TPD
                        arm.goal["gripper"] = arm.cmd["gripper"]
                        rest_start = time.monotonic()
                        while time.monotonic() - rest_start < 15.0 and not gov.estop_latched:
                            if stop_requested.is_set():
                                gov.trigger_estop()
                                break
                            arm.tick()
                            if supported_at_rest():
                                break
                            time.sleep(0.02)
                        arm.read_present()
                    if stop_requested.is_set() and not gov.estop_latched:
                        gov.trigger_estop()
                    if not gov.estop_latched and supported_at_rest():
                        if not arm.power_off("probe finished"):
                            raise RuntimeError(arm.message)
                    else:
                        arm.message = "probe finished: torque held away from supported rest position"
            except Exception as exc:
                aborted_reason = f"probe shutdown failed: {exc}"
                arm.message = aborted_reason
        if bus is not None:
            try:
                bus.disconnect(disable_torque=False)
            except Exception:
                pass
        if camera is not None:
            try:
                camera.stop()
            except Exception:
                pass
        try:
            if logger is not None:
                logger.close()
        finally:
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)

    if stop_requested.is_set():
        raise KeyboardInterrupt
    if aborted_reason is not None:
        raise RuntimeError(aborted_reason)
    csv_check = verify_telemetry_csv(csv_path, max_step_deg=0.16, max_accel_deg_s2=40.0)
    if no_camera:
        out_sheet_path = None
    else:
        sheet = _build_contact_sheet(tiles)
        if not cv2.imwrite(sheet_path, sheet):
            raise RuntimeError(f"could not write contact sheet: {sheet_path}")
        out_sheet_path = sheet_path
    summary = {
        "mode": "real" if is_real else "dry_run",
        "step_deg": float(args.step_deg),
        "aborted": aborted_reason,
        "results": results,
        "telemetry_check": csv_check,
        "telemetry_csv": csv_path,
        "contact_sheet_png": out_sheet_path,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary

def main(argv=None):
    return run(parse_args(argv))


def run(args):
    err = validate_gate(args)
    if err:
        print(err, file=sys.stderr)
        return 2
    try:
        summary = run_probe(args)
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0

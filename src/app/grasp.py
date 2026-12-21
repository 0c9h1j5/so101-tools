import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths

paths.ensure_import_paths()

import argparse
import math
import signal
import threading
import time

from app.camera_args import add_camera_arguments, normalize_dual_uvc
from app.cli_common import (
    emit_json,
    validate_live_hardware_gate,
    validate_positive_bound,
    validate_torque_limit,
)
from app.dual_preview import configure_tcl_tk
from app.grasp_gui import GraspGui
from app.session_builder import build_session as _build_session_impl, resolve_policy_name
from control.server import SessionServer
from domain.config import DEFAULT_OUT_DIR, DEFAULT_SESSION_FILE, default_robot_cal
from safety.governor import HARD_MAX_ACCEL_DEG_S2, HARD_MAX_VEL_DEG_S
from vision.jev_client import JevConfigError


def add_arguments(ap):
    ap.add_argument("--mode", choices=("dry-run", "mujoco", "real"), default="dry-run")
    ap.add_argument("--confirm-live", action="store_true")
    ap.add_argument("--port", default=None)
    ap.add_argument("--robot-cal", default=None)
    ap.add_argument("--robot-model", default=None, help="JSON overriding the SO-101 kinematic model (real arm geometry)")
    ap.add_argument("--site-cal", default=None)
    ap.add_argument("--calibrate", action="store_true", help="run automatic site calibration before controlling")
    ap.add_argument("--no-probe-floor", "--skip-floor", action="store_true",
                    help="reuse a verified floor for the current robot calibration")
    ap.add_argument("--target", default="pen", help="pen | <object label> | xyz:x,y,z")
    ap.add_argument("--policy", choices=("mock", "jev", "llm"), default=None)
    ap.add_argument("--mock-jev", action="store_true")
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--jev-timeout", type=float, default=20.0)
    ap.add_argument("--llm-endpoint", default=None)
    ap.add_argument("--llm-model", default=None)
    ap.add_argument("--llm-api-key", default=None)
    ap.add_argument("--llm-timeout", type=float, default=15.0)
    ap.add_argument("--allow-image-upload", action="store_true",
                    help="allow sending the two camera frames to the LLM endpoint")
    add_camera_arguments(ap)
    ap.add_argument("--mujoco-cams", default="side_cam,top_cam")
    ap.add_argument("--mujoco-pen-pose", default="0.23,0.0,0.0")
    ap.add_argument("--yolo-model", default=None)
    ap.add_argument("--require-ir", action="store_true")
    ap.add_argument("--marker-mode", choices=("markerless", "auto", "color", "aruco"), default="markerless")
    ap.add_argument("--max-joint-drift-px", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--place-after-lift", action="store_true",
                    help="lower the lifted target back upright, release, and retract vertically")
    ap.add_argument("--place-offset-xy", default="0.0,0.0",
                    help="lateral placement offset dx,dy in metres relative to pickup")
    ap.add_argument("--step-deg", type=float, default=3.0)
    ap.add_argument("--step-interval", type=float, default=0.1)
    ap.add_argument("--v-max", type=float, default=5.0)
    ap.add_argument("--a-max", type=float, default=20.0)
    ap.add_argument("--torque-limit", type=int, default=800)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--serve", action="store_true", help="start the authenticated loopback HTTP bridge")
    ap.add_argument("--http-port", type=int, default=0)
    ap.add_argument("--session-file", default=DEFAULT_SESSION_FILE)
    ap.add_argument("--auto", action="store_true", help="with --serve: also run the internal policy loop")
    ap.add_argument("--gui", action="store_true", help="show the Tk control window")
    ap.add_argument("--live-cameras", action="store_true", help="open real dual cameras in dry-run mode for preview/drag testing")
    ap.add_argument("--snapshot-out", default=None)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="SO-101 unified grasp controller: 2 cameras (+IR) -> JEV/LLM policy -> guarded arm motion"
    )
    add_arguments(ap)
    return ap.parse_args(argv)


def validate_gate(args):
    from vision.joint_markers import validate_joint_drift_px

    normalize_dual_uvc(args)
    try:
        if args.max_joint_drift_px is not None:
            validate_joint_drift_px(args.max_joint_drift_px)
    except (TypeError, ValueError) as exc:
        return str(exc)
    for err in (
        validate_positive_bound("--v-max", args.v_max, HARD_MAX_VEL_DEG_S),
        validate_positive_bound("--a-max", args.a_max, HARD_MAX_ACCEL_DEG_S2),
        validate_positive_bound("--step-deg", args.step_deg, 3.0),
    ):
        if err is not None:
            return err
    if not math.isfinite(args.jev_timeout) or args.jev_timeout <= 0.0:
        return f"--jev-timeout must be positive, got {args.jev_timeout}"
    if not math.isfinite(args.llm_timeout) or args.llm_timeout <= 0.0:
        return f"--llm-timeout must be positive, got {args.llm_timeout}"
    torque_err = validate_torque_limit(args.torque_limit)
    if torque_err is not None:
        return torque_err
    if args.calibrate and args.mode == "dry-run":
        return "automatic calibration needs real cameras or MuJoCo"
    if args.mode == "real" and args.backend.upper() not in ("DSHOW", "MSMF"):
        return "invalid RGB camera backend"
    if min(args.cam_width, args.cam_height, args.cam1_width, args.cam1_height) <= 0:
        return "camera dimensions must be positive"
    policy = resolve_policy_name(args)
    if policy == "llm" and (not args.llm_endpoint or not args.llm_model):
        return "--policy llm requires --llm-endpoint and --llm-model"
    if args.mode == "real":
        return validate_live_hardware_gate(args.confirm_live, args.robot_cal or default_robot_cal())
    return None


def build_session(args, logger=None):
    return _build_session_impl(args, logger=logger, gate_validator=validate_gate)


def _summary(result):
    state = result.get("state") or {}
    out = {
        "ok": result.get("ok"),
        "executed": result.get("executed"),
        "action": result.get("action"),
        "outcome": result.get("outcome"),
        "confidence": result.get("confidence"),
        "reason": result.get("reason"),
        "blocked": result.get("blocked"),
        "target": state.get("target"),
        "error_mm": state.get("error_mm"),
        "step": state.get("step"),
        "hold_reasons": state.get("block_reasons"),
    }
    res = result.get("result") or {}
    if res:
        out["result"] = {k: res.get(k) for k in ("requested_xyz_m", "commanded_xyz_m", "reached_xyz_m", "position_error_mm") if k in res}
    return out


def run_headless(session, args, max_steps=None, step_interval=None):
    default_steps = int(args.max_steps) if args.max_steps is not None else int(session.max_steps)
    max_steps = int(max_steps if max_steps is not None else default_steps)
    interval = float(step_interval if step_interval is not None else args.step_interval)
    steps = 0
    holds = 0
    calls = 0
    while not session._done and not session._shutdown_requested and calls < max_steps:
        calls += 1
        res = session.run_step()
        emit_json(_summary(res))
        if res.get("action") == "done":
            break
        if res.get("executed") and res.get("ok"):
            steps += 1
            holds = 0
        else:
            holds += 1
            if holds >= 6:
                break
        if interval > 0:
            time.sleep(interval)
    stop_reason = "done" if session._done else "held" if holds >= 6 else "step_limit"
    return {"ok": session._done, "steps": steps, "done": bool(session._done), "stop_reason": stop_reason}


def main(argv=None):
    return run(parse_args(argv))


def run(args):
    err = validate_gate(args)
    if err is not None:
        emit_json({"ok": False, "error": err})
        return 2
    try:
        session = build_session(args)
    except JevConfigError as exc:
        emit_json({"ok": False, "error": str(exc)})
        return 2
    except Exception as exc:
        emit_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return 1
    from hardware.win_bus import install_windows_signal_handlers

    server = None
    handlers = {}

    def stop():
        session._shutdown_requested = True
        session.rig.request_estop()

    try:
        if threading.current_thread() is threading.main_thread():
            handlers = {sig: signal.getsignal(sig) for sig in
                        (getattr(signal, name, None) for name in ("SIGINT", "SIGTERM", "SIGBREAK")) if sig is not None}
            install_windows_signal_handlers(stop, stop)
        if not session.rig.settle():
            emit_json({"ok": False, "error": "rig_not_ready"})
            return 1
        if session.mode != "mujoco" or args.serve or args.gui:
            session.start_tick(50.0)
        if args.serve:
            server = SessionServer(session, port=args.http_port, session_file=args.session_file)
            emit_json({"ok": True, "bridge": server.start()})
            if not args.auto and not args.gui:
                emit_json({"ok": True, "serving": True})
                while not session._closed and not session._shutdown_requested:
                    time.sleep(0.2)
                return 0
        if args.gui:
            import tkinter as tk

            configure_tcl_tk()
            root = tk.Tk()
            GraspGui(root, session)
            root.mainloop()
            return 0

        result = run_headless(session, args)
        if args.snapshot_out:
            from shutil import copyfile

            snap = session.snapshot()
            if snap.get("snapshot_path"):
                copyfile(snap["snapshot_path"], args.snapshot_out)
                result["snapshot_out"] = args.snapshot_out
        if session.mujoco_env is not None:
            result["simulation_metrics"] = session.mujoco_env.metrics()
            result["strict_feedback"] = session.rig.strict_feedback
        emit_json(result)
        return 0 if result["ok"] else 1
    except KeyboardInterrupt:
        stop()
        emit_json({"ok": False, "stop_reason": "interrupted"})
        return 130
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        if server is not None:
            server.stop()
        try:
            if session.rig.estopped and not session.rig.governor.estop_latched:
                session.estop()
        finally:
            session.close()

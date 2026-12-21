import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths

paths.ensure_import_paths()

import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
import math
import signal
import threading
import time

from control.calibrate import AutoCalibrator
from control.camera_sweep import check_camera_observability
from control.floor_probe import measure_floor_without_torque
from control.rig import ArmRig, load_robot_calibration
from domain.config import DEFAULT_MUJOCO_SITE_CAL, default_robot_cal, default_site_cal
from domain.types import BODY_JOINTS, JOINTS, REST_JOINT_DEG, FloorEstimate, TargetSpec
from hardware.win_bus import install_windows_signal_handlers
from safety.governor import HARD_MAX_ACCEL_DEG_S2, HARD_MAX_VEL_DEG_S
from vision.calibration_site import SiteCalibration
from vision.calibration_types import (
    SO101Kinematics,
    camera_calibration_digest,
    kinematic_model_from_calibration,
    robot_calibration_digest,
)
from app.camera_args import add_camera_arguments, normalize_dual_uvc
from app.cli_common import parse_mujoco_cams as _parse_cams, validate_live_hardware_gate


def add_arguments(ap):
    ap.add_argument("--mode", choices=("mujoco", "real"), default="real")
    ap.add_argument("--confirm-live", action="store_true")
    ap.add_argument("--port", default=None)
    ap.add_argument("--robot-cal", default=None)
    ap.add_argument("--robot-model", default=None)
    ap.add_argument("--site-cal", default=None)
    add_camera_arguments(ap)
    ap.add_argument("--mujoco-cams", default="side_cam,top_cam")
    ap.add_argument("--target", default="pen", help="pen | <label> | xyz:x,y,z (used for the floor estimate)")
    ap.add_argument("--no-probe-floor", "--skip-floor", action="store_true", help="do not touch-probe the work surface")
    ap.add_argument("--floor-only", action="store_true",
                    help="keep the existing dual-camera calibration and only run the guarded floor probe")
    floor_method = ap.add_mutually_exclusive_group()
    floor_method.add_argument("--floor-touch", action="store_true", help="measure the desk manually with servo torque off")
    floor_method.add_argument("--floor-z", type=float, help="set the desk height in metres")
    ap.add_argument("--v-max", type=float, default=5.0)
    ap.add_argument("--a-max", type=float, default=20.0)
    ap.add_argument("--step-deg", type=float, default=3.0)
    ap.add_argument("--torque-limit", type=int, default=800)
    ap.add_argument("--max-reproj-px", type=float, default=8.0)
    ap.add_argument("--max-triang-mm", type=float, default=12.0)
    ap.add_argument("--verify-png", default=None, help="write a calibration verification overlay PNG")
    ap.add_argument("--export-marker-sheet", default=None, help="write the printable joint marker sheet PNG and exit")
    ap.add_argument("--eeprom-cal-out", default=None, help="read servo EEPROM calibration (read-only) and write JSON, then exit")
    ap.add_argument("--gui", action="store_true", help="show a Tk window with a big emergency-stop button (freeze, torque stays on)")
    ap.add_argument("--enable-ir", action="store_true", help="also stream IR camera during calibration")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="SO-101 automatic site calibration (2 cameras + work-surface height)")
    add_arguments(ap)
    return ap.parse_args(argv)


def validate_gate(args):
    if args.mode == "real":
        return validate_live_hardware_gate(
            args.confirm_live,
            args.robot_cal or default_robot_cal(),
            confirm_error="--mode real requires --confirm-live; refusing to open the hardware",
        )
    return None


def _output_path(path):
    out = Path(path).resolve()
    if out.is_dir() or any(parent.exists() and not parent.is_dir() for parent in out.parents):
        raise ValueError(f"invalid output path: {path}")
    return out


def _preflight(args):
    if args.mode not in ("real", "mujoco"):
        raise ValueError(f"unsupported calibration mode: {args.mode}")
    touch = getattr(args, "floor_touch", False)
    floor_z = getattr(args, "floor_z", None)
    if (touch or floor_z is not None) and not args.floor_only:
        raise ValueError("--floor-touch and --floor-z require --floor-only")
    if touch and (args.mode != "real" or args.gui or floor_z is not None):
        raise ValueError("--floor-touch requires the real-mode console")
    if floor_z is not None and (not math.isfinite(floor_z) or not -0.10 <= floor_z <= 0.10):
        raise ValueError("--floor-z must be between -0.10 and +0.10 metres")
    err = validate_gate(args) if floor_z is None else None
    if err is not None:
        raise SystemExit(err)
    for label, value, maximum in (
        ("v-max", args.v_max, HARD_MAX_VEL_DEG_S),
        ("a-max", args.a_max, HARD_MAX_ACCEL_DEG_S2),
        ("step-deg", args.step_deg, math.inf),
        ("max-reproj-px", args.max_reproj_px, math.inf),
        ("max-triang-mm", args.max_triang_mm, math.inf),
    ):
        if not math.isfinite(value) or not 0 < value <= maximum:
            raise ValueError(f"invalid --{label}: {value}")
    if not 1 <= args.torque_limit <= 1000:
        raise ValueError("invalid --torque-limit")
    backend = args.backend.upper() if args.mode == "real" else "MUJOCO"
    if args.mode == "real" and backend not in ("DSHOW", "MSMF"):
        raise ValueError(f"unsupported camera backend: {backend}")
    if min(args.cam_width, args.cam_height, args.cam1_width, args.cam1_height) <= 0:
        raise ValueError("camera dimensions must be positive")
    if any(index is not None and index < 0 for index in (args.cam0_index, args.cam1_index)):
        raise ValueError("camera indices must be non-negative")
    robot = None if floor_z is not None else args.robot_cal or (default_robot_cal() if args.mode == "real" else None)
    if robot is not None:
        load_robot_calibration(robot)
    default = default_site_cal() if args.mode == "real" else Path(DEFAULT_MUJOCO_SITE_CAL)
    path = _output_path(args.site_cal or default)
    if args.mode == "mujoco" and args.site_cal and path == (Path.home() / ".cache" / "so101_site_cal.json").resolve():
        raise ValueError("MuJoCo calibration requires a separate site file")
    if robot is not None and Path(robot).resolve() == path:
        raise ValueError("robot and site calibration paths must differ")
    if args.verify_png:
        png = _output_path(args.verify_png)
        if png.suffix.lower() != ".png" or png == path or (robot and png == Path(robot).resolve()):
            raise ValueError("--verify-png requires a separate PNG path")
    cams = _parse_cams(args.mujoco_cams) if args.mode == "mujoco" else None
    if cams and cams[0] == cams[1]:
        raise ValueError("stereo cameras must be distinct")
    if args.floor_only and (args.no_probe_floor or args.verify_png or not path.is_file()):
        raise ValueError("--floor-only requires an existing site file and cannot be combined with --skip-floor or --verify-png")
    site = SiteCalibration.load(path) if path.is_file() else None
    if site is not None and site.dual_cam is not None and site.dual_cam.backend.upper() != backend:
        saved_sim = site.dual_cam.backend.upper() == "MUJOCO"
        if args.floor_only or saved_sim != (args.mode == "mujoco"):
            raise ValueError(f"site backend {site.dual_cam.backend} does not match {backend}")
    if args.floor_only and (site is None or site.dual_cam is None):
        raise ValueError("--floor-only requires a dual camera calibration")
    target = TargetSpec.parse(args.target)
    if target.kind == "xyz" and not all(math.isfinite(v) for v in target.xyz_m):
        raise ValueError("target coordinates must be finite")
    return robot, path, target, backend, cams, site


def run_calibration(args, logger=print, on_rig=None, on_camera=None, cancel_event=None, on_report=None,
                    camera_lifetime=None):
    normalize_dual_uvc(args)
    cancel_event = cancel_event if cancel_event is not None else threading.Event()

    def check_cancelled():
        if cancel_event.is_set():
            raise RuntimeError("ESTOP: calibration cancelled")

    check_cancelled()
    if getattr(args, "export_marker_sheet", None):
        from vision.joint_markers import generate_joint_marker_sheet

        out = generate_joint_marker_sheet(args.export_marker_sheet)
        return {"ok": True, "marker_sheet": str(out)}
    if getattr(args, "eeprom_cal_out", None):
        from hardware.win_bus import read_eeprom_calibration

        if args.mode != "real" or not args.confirm_live:
            raise ValueError("EEPROM read requires --mode real --confirm-live")
        out = _output_path(args.eeprom_cal_out)
        data = read_eeprom_calibration(port=args.port)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return {"ok": True, "eeprom_cal": str(out), "joints": sorted(data)}
    robot_cal, site_path, target, backend, cams, site = _preflight(args)
    if args.floor_only:
        from vision.calibration_types import validate_calibration

        validate_calibration(replace(site.dual_cam))
    if getattr(args, "robot_model", None):
        from domain.robot_model import load_robot_model

        robot_model = load_robot_model(args.robot_model)
    else:
        robot_model = None
    if site is not None and site.dual_cam is not None:
        robot_model = kinematic_model_from_calibration(site.dual_cam, base=robot_model)
    touch = getattr(args, "floor_touch", False)
    floor_z = getattr(args, "floor_z", None)
    if touch or floor_z is not None:
        from safety.clearance import build_clearance_config, clearance_config_to_dict

        probe_joints = []
        if touch:
            read_rig = ArmRig.create_real(robot_cal, port=args.port, enable_torque=False)
            try:
                floor = measure_floor_without_torque(read_rig, robot_model, prompt=input, check_cancelled=check_cancelled,
                                                    probes=probe_joints)
            finally:
                read_rig.close()
        else:
            floor = FloorEstimate(floor_z, 0.002, source="manual_override")
        site.floor = floor.to_dict()
        site.clearance = clearance_config_to_dict(build_clearance_config(floor))
        if site.version == 2:
            site.floor_probe_joints_deg = probe_joints
            site.floor_robot_digest = (robot_calibration_digest(load_robot_calibration(robot_cal), robot_model)
                                       if touch else site.robot_digest)
        check_cancelled()
        site.save(site_path)
        return {"ok": True, "floor_only": True, "site_cal": str(site_path), "floor": site.floor,
                "dual_cam_preserved": True, "torque_enabled": False, "parked_rest": False,
                "live_grasp_ready": site.live_grasp_ready}
    existing_site = site
    calibration_records = load_robot_calibration(robot_cal) if robot_cal is not None else None
    env = camera = ir_source = ir_capture = rig = calibrator = None
    motion_status = {"torque_enabled": False, "parked_rest": False}
    result = None
    handlers = {}

    def halt():
        cancel_event.set()
        if rig is not None:
            rig.request_estop()

    try:
        if threading.current_thread() is threading.main_thread():
            for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
                sig = getattr(signal, name, None)
                if sig is not None:
                    handlers[sig] = signal.getsignal(sig)
            install_windows_signal_handlers(halt, halt)
        if args.mode == "mujoco":
            from sim.mujoco_sim import MuJoCoSimEnv

            env = MuJoCoSimEnv(robot_model=robot_model)
            env.camera_matrices(cams[0])
            env.camera_matrices(cams[1])
            cal = load_robot_calibration(robot_cal) if robot_cal is not None else None
            rig = ArmRig.create_mujoco(env, v_max=args.v_max, a_max=args.a_max, robot_cal=cal, robot_model=robot_model)
            if on_rig is not None:
                on_rig(rig)

            def capture():
                frames = env.render_multicam(cams)
                return frames[cams[0]], frames[cams[1]]

            cam0_name, cam1_name = cams
            cam0_index, cam1_index = 0, 1
            cam0_stable_id, cam1_stable_id = f"mujoco:{cams[0]}", f"mujoco:{cams[1]}"
            backend = "MUJOCO"
        else:
            from vision.camera_binding import (
                verify_calibrated_camera_pair,
                verify_ordered_camera_ids,
            )
            from vision.camera_devices import BoundDualCamera

            cam0_stable_id, cam1_stable_id = "", ""
            saved = site.dual_cam if site is not None else None
            verify_ordered_camera_ids(saved, (args.cam0_id, args.cam1_id))
            if not args.floor_only or target.kind != "xyz" or getattr(args, "gui", False):
                camera = BoundDualCamera(
                    side_index=args.cam0_index, top_index=args.cam1_index,
                    side_name="HD Webcam" if args.cam0_name is None else args.cam0_name,
                    top_name="HanChen" if args.cam1_name is None else args.cam1_name, backend=args.backend,
                    side_id=args.cam0_id or getattr(saved, "cam0_stable_id", None),
                    top_id=args.cam1_id or getattr(saved, "cam1_stable_id", None),
                    width=int(getattr(args, "cam_width", 1280)), height=int(getattr(args, "cam_height", 720)),
                    side_width=int(getattr(args, "cam_width", 1280)), side_height=int(getattr(args, "cam_height", 720)),
                    top_width=int(getattr(args, "cam1_width", 1920)), top_height=int(getattr(args, "cam1_height", 1080)),
                    max_frame_age_s=0.6, max_pair_skew_s=0.25,
                )
                camera.open()
                if camera_lifetime is not None:
                    camera_lifetime.callback(camera.close)
                if getattr(args, "dual_uvc", False):
                    verify_calibrated_camera_pair(camera.resolved, (args.cam_width, args.cam_height),
                                                  (args.cam1_width, args.cam1_height),
                                                  getattr(saved, "cam0_stable_id", None) or getattr(args, "expected_cam0_id", None),
                                                  getattr(saved, "cam1_stable_id", None) or getattr(args, "expected_cam1_id", None))
                if saved is not None:
                    verify_calibrated_camera_pair(camera.resolved, saved.cam0_size, saved.cam1_size,
                                                  saved.cam0_stable_id, saved.cam1_stable_id, backend=saved.backend)
                if on_camera is not None:
                    on_camera(camera)
                cam0, cam1 = camera.resolved["cam0"], camera.resolved["cam1"]
                cam0_name, cam1_name = cam0["device_name"], cam1["device_name"]
                cam0_index, cam1_index = cam0["device_index"], cam1["device_index"]
                cam0_stable_id, cam1_stable_id = cam0.get("stable_id", ""), cam1.get("stable_id", "")
                backend = cam0["backend"]
                verify_calibrated_camera_pair(camera.resolved, (cam0["width"], cam0["height"]),
                                              (cam1["width"], cam1["height"]), args.cam0_id, args.cam1_id,
                                              backend=args.backend)
                if args.dual_uvc and (not cam0_stable_id or not cam1_stable_id):
                    raise ValueError("dual-UVC calibration requires both stable camera IDs")
                if not args.floor_only:
                    check_camera_observability(camera.read_pair, check_cancelled, marker_mode="aruco")
            check_cancelled()
            rig = ArmRig.create_real(
                robot_cal, port=args.port, v_max=args.v_max, a_max=args.a_max,
                torque_limit=args.torque_limit, enable_torque=False,
            )
            if on_rig is not None:
                on_rig(rig)
            check_cancelled()
            capture = camera.read_pair if camera is not None else None
            if not args.floor_only and getattr(args, "enable_ir", False):
                from vision.ir import IRObservationSource

                ir_source = IRObservationSource()
                ir_source.start()
            last_ir_time = None

            def ir_capture():
                nonlocal last_ir_time
                frame = ir_source.latest_frame()
                if frame is None or frame.get("age_s", math.inf) > camera.max_pair_skew_s:
                    return None
                timestamp = frame.get("t_mono")
                if timestamp is None or timestamp == last_ir_time:
                    return None
                last_ir_time = timestamp
                return frame.get("gray")

        desk_ceiling = None
        if args.mode == "real" and existing_site is not None and existing_site.floor:
            previous_floor = FloorEstimate.from_dict(existing_site.floor)
            if previous_floor.calibrated:
                desk_ceiling = previous_floor.z_m + previous_floor.uncertainty_m
        calibrator = AutoCalibrator(
            rig, capture, mode=args.mode, step_deg=args.step_deg, max_reproj_px=args.max_reproj_px,
            max_triang_mm=args.max_triang_mm, logger=logger,
            ir_capture=ir_capture if ir_source is not None else None, robot_model=robot_model,
            desk_ceiling_m=desk_ceiling,
        )
        if args.mode == "real":
            if not args.floor_only:
                calibrator.preflight_sweep()
            check_cancelled()
            with rig.io_lock:
                check_cancelled()
                if rig.estopped or rig.governor.operator_hold or not rig.arm.power_on():
                    raise RuntimeError("calibration could not enable torque safely")
            check_cancelled()
        if args.floor_only:
            from safety.clearance import build_clearance_config, clearance_config_to_dict

            avoid = target.xyz_m[:2] if target.kind == "xyz" else None
            if avoid is None:
                target_obs = _observe_target_once(rig, capture, target, site.dual_cam, calibrator.robot_model, logger)
                avoid = None if target_obs is None else target_obs.xyz_m[:2]
            floor = calibrator.probe_floor(avoid_xy=avoid)
            site.floor = floor.to_dict()
            site.clearance = clearance_config_to_dict(build_clearance_config(floor))
            if site.version == 2:
                site.floor_robot_digest = robot_calibration_digest(calibration_records, calibrator.robot_model)
                site.floor_probe_joints_deg = calibrator.floor_probe_joints_deg
            check_cancelled()
            site.save(site_path)
            result = {"ok": True, "floor_only": True, "site_cal": str(site_path), "floor": floor.to_dict(),
                      "dual_cam_preserved": True, "live_grasp_ready": site.live_grasp_ready}
            return result

        def observe_target(dual):
            return _observe_target_once(rig, capture, target, dual, calibrator.robot_model, logger)

        site = calibrator.run(
            cam0_index=cam0_index, cam0_name=cam0_name, cam1_index=cam1_index, cam1_name=cam1_name,
            backend=backend, cam0_stable_id=cam0_stable_id, cam1_stable_id=cam1_stable_id,
            target=target if target.kind == "xyz" else None, probe_floor=not args.no_probe_floor,
            observe_target=observe_target if target.kind != "xyz" else None,
        )
        fitted_model = kinematic_model_from_calibration(site.dual_cam, base=robot_model or SO101Kinematics.model)
        site.version = 2
        site.robot_digest = robot_calibration_digest(calibration_records, fitted_model)
        site.camera_digest = camera_calibration_digest(site.dual_cam)
        if site.floor is not None:
            site.floor_robot_digest = site.robot_digest
            site.floor_probe_joints_deg = calibrator.floor_probe_joints_deg
        elif (args.no_probe_floor and existing_site is not None
              and existing_site.floor_robot_digest == site.robot_digest):
            site.floor = existing_site.floor
            site.clearance = existing_site.clearance
            site.floor_robot_digest = existing_site.floor_robot_digest
            site.floor_probe_joints_deg = existing_site.floor_probe_joints_deg
        check_cancelled()
        verify_png = None
        if getattr(args, "verify_png", None) and site.dual_cam is not None and calibrator.last_frames is not None:
            from vision.calibration_site import render_calibration_overlay_multijoint

            f0, f1 = calibrator.last_frames
            img = render_calibration_overlay_multijoint(
                f0, f1, site.dual_cam, calibrator.last_samples or [], diagnostics=calibrator.placement_report,
            )
            out_png = Path(args.verify_png)
            out_png.parent.mkdir(parents=True, exist_ok=True)
            import cv2

            if not cv2.imwrite(str(out_png), img):
                raise RuntimeError(f"could not write verification image: {out_png}")
            verify_png = str(out_png)
        if args.verify_png and verify_png is None:
            raise RuntimeError("no camera frames for verification image")
        check_cancelled()
        site.save(site_path)
        result = {"ok": True, "site_cal": str(site_path), "site": site.to_dict(),
                  "camera_calibrated": bool(site.dual_cam and site.dual_cam.holdout_verified),
                  "floor_calibrated": bool(site.floor and site.floor.get("calibrated")),
                  "live_grasp_ready": site.live_grasp_ready}
        if verify_png:
            result["verify_png"] = verify_png
        if calibrator.placement_report is not None:
            result["placement_report"] = calibrator.placement_report
        if calibrator.diagnostic_overlay_path:
            result["diagnostic_overlay"] = calibrator.diagnostic_overlay_path
        return result
    except Exception as exc:
        if rig is None:
            raise
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "live_grasp_ready": False}
        if calibrator is not None and calibrator.placement_report is not None:
            result["placement_report"] = calibrator.placement_report
        return result
    finally:
        try:
            if rig is not None:
                if cancel_event.is_set():
                    rig.estop()
                if (calibrator is not None and rig.arm.state == "on" and not rig.estopped
                        and not rig.governor.operator_hold):
                    calibrator.park()
                try:
                    present = rig.present_deg()
                    rest_target = calibrator._rest_goal() if calibrator is not None else REST_JOINT_DEG
                    motion_status["parked_rest"] = all(abs(present[j] - rest_target[j]) <= 3.0 for j in BODY_JOINTS)
                except Exception:
                    pass
                if (motion_status["parked_rest"] or args.mode == "mujoco") and not rig.governor.operator_hold and not rig.estopped:
                    rig.power_off("calibration closed at rest")
        except Exception:
            pass
        finally:
            if rig is not None:
                try:
                    torques = rig.bus.sync_read("Torque_Enable", list(JOINTS), normalize=False, num_retry=2)
                    motion_status["torque_enabled"] = (any(torques[j] for j in JOINTS)
                                                       if all(torques.get(j) in (0, 1) for j in JOINTS) else None)
                except Exception:
                    motion_status["torque_enabled"] = None
                try:
                    rig.close(park_rest=False, manage_torque=False)
                except Exception:
                    pass
            if result is not None:
                result.update(motion_status)
        if camera is not None and camera_lifetime is None:
            try:
                camera.close()
            except Exception:
                pass
        if ir_source is not None:
            try:
                ir_source.close()
            except Exception:
                pass
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        if on_report is not None and calibrator is not None and calibrator.placement_report is not None:
            on_report(calibrator.placement_report)


def _observe_target_once(rig, capture, target, dual, robot_model, logger):
    from vision.geometry import ensure_projection_matrix
    from vision.targets import resolve_target
    from vision.tracking import DualCamVisionTracker

    try:
        from vision.overlays import normalize_for_vision

        frame0, frame1 = capture()
        frame0, _ = normalize_for_vision(frame0)
        frame1, _ = normalize_for_vision(frame1)
        q_deg = rig.present_deg()
        p0 = ensure_projection_matrix(dual.p_cam0)
        p1 = ensure_projection_matrix(dual.p_cam1)
        tracker = DualCamVisionTracker(p0, p1)
        obs = tracker.observe(frame0, frame1, joint_deg=q_deg, marker_mode="markerless", robot_model=robot_model)
        detector = None
        if target.kind == "object":
            from vision.object_detector import YoloObjectDetector
            detector = YoloObjectDetector(conf_default=0.35)
        resolved, _info = resolve_target(target, obs, (frame0, frame1), p0, p1, detector=detector, clock=time.monotonic)
        return resolved
    except Exception as exc:
        logger(f"target observation skipped: {type(exc).__name__}: {exc}")
        return None


def main(argv=None):
    return run(parse_args(argv))


from app.dual_preview import DISPLAY_SIZE, PREVIEW_INTERVAL_MS, DualPreview, configure_tcl_tk, encode_preview
GUI_CLOSE_DELAY_MS = 2500


def make_display_png(frame_bgr, size=DISPLAY_SIZE, *, camera=None, report=None, label=None):
    import cv2
    import numpy as np

    from vision.joint_markers import detect_aruco_joint_markers
    from vision.overlays import draw_normalized_grid, normalize_for_vision

    source, _ = normalize_for_vision(frame_bgr)
    view = draw_normalized_grid(source)
    if camera is not None:
        tags = detect_aruco_joint_markers(frame_bgr)
        for tag in tags.values():
            corners = np.rint(tag["corners"]).astype(np.int32)
            cv2.polylines(view, [corners], True, (85, 226, 85), 2, cv2.LINE_AA)
            cv2.putText(view, str(tag["id"]), tuple(corners[0]), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (85, 226, 85), 2, cv2.LINE_AA)
        report = report or {}
        problems = report.get("cameras", {}).get(camera, {}).get("problems") or ()
        pair_bad = report.get("ok") is False and not any(
            details.get("problems") for details in report.get("cameras", {}).values()
        )
        healthy = not problems and not pair_bad and bool(tags)
        color = (70, 200, 65) if healthy else (40, 45, 245)
        h, w = view.shape[:2]
        cv2.rectangle(view, (0, 0), (w - 1, h - 1), color, max(6, w // 100))
        tag_text = f"{label or camera}  ArUco: {len(tags)}/6"
        cv2.rectangle(view, (4, 4), (min(w - 6, 360), 43), (16, 24, 32), -1)
        cv2.putText(view, tag_text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (255, 255, 255), 2, cv2.LINE_AA)
    return encode_preview(view, size)


def calibration_guidance(ok, payload):
    report = (payload.get("placement_report") or {}) if isinstance(payload, dict) else {}
    accepted = ok and report.get("ok") is not False
    if accepted:
        return True, ["사이트 캘리브레이션 저장됨"]
    if report:
        instructions = [*(report.get("problems") or ()), *(report.get("guidance") or ())]
        return False, instructions or ["카메라 배치를 확인할 수 없습니다."]
    return False, [str(payload), "카메라 화면에서 태그가 가려지거나 흐릿한지 확인하세요."]


def _run_with_gui(args):
    import queue
    import threading
    import tkinter as tk

    configure_tcl_tk()
    root = tk.Tk()
    root.title("SO-101 자동 캘리브레이션 — 비상정지 + 카메라")
    font = ("Malgun Gothic", 14)
    small = ("Malgun Gothic", 11)
    holder = {"rig": None, "camera": None, "estopped": False, "finished": False}
    lines = []
    updates = queue.SimpleQueue()
    display_ready = threading.Event()
    display_stop = threading.Event()
    cancel_event = threading.Event()
    camera_lifetime = ExitStack()
    display_job = display_png = last_shown = None

    stop_btn = tk.Label(root, text="■  비상정지 (현재 위치 유지)  —  스페이스", bg="#c62828", fg="white",
                        font=("Malgun Gothic", 20, "bold"), pady=14)
    stop_btn.pack(fill="x", padx=10, pady=(10, 4))
    stop_btn.bind("<Button-1>", lambda _e: estop())
    root.bind_all("<space>", lambda _e: estop())

    preview = DualPreview(tk, root)
    state_label = tk.Label(root, text="시작 중…", font=font, justify="left")
    state_label.pack(fill="x", padx=10, pady=(4, 2))
    guidance = tk.Label(root, text="", font=font, justify="left", anchor="w", fg="white", bg="#283746")
    guidance.pack(fill="x", padx=10, pady=4, ipadx=8, ipady=6)
    guidance.bind("<Configure>", lambda event: guidance.config(wraplength=max(180, event.width - 18)))
    log_label = tk.Label(root, text="", font=small, wraplength=1000, justify="left", anchor="w", fg="#333333")
    log_label.pack(fill="x", padx=10, pady=(0, 8))
    tk.Button(root, text="Close", command=lambda: on_close()).pack(anchor="e", padx=10, pady=6)

    def log(msg):
        lines.append(str(msg))
        del lines[:-8]
        log_label.config(text="\n".join(lines))

    def estop():
        cancel_event.set()
        holder["estopped"] = True
        rig = holder["rig"]
        if rig is not None:
            rig.request_estop()
            threading.Thread(target=rig.estop, daemon=True).start()
        state_label.config(text="ESTOP — 현재 위치 유지 (힘 유지). 창을 닫으면 종료합니다.", fg="#c62828")
        log("비상정지 눌림: 그 자리에서 정지 (토크 유지)")

    def display_worker():
        nonlocal display_png
        while True:
            display_ready.wait()
            display_ready.clear()
            if display_stop.is_set():
                return
            frames, size, report, labels = display_job
            try:
                display_png = {key: make_display_png(frame, size, camera=key, report=report, label=labels.get(key))
                               for key, frame in zip(("cam0", "cam1"), frames) if frame is not None}
            except Exception as exc:
                updates.put(("log", f"Camera preview: {exc}"))

    def update_frames():
        nonlocal display_job, last_shown
        pending = display_png
        if pending is not None and pending is not last_shown:
            preview.show(pending)
            last_shown = pending
        while not updates.empty():
            event, payload = updates.get()
            if event == "log":
                log(payload)
            elif event == "report":
                holder["report"] = payload
            else:
                finish(event == "success", payload)
        camera = holder["camera"]
        if camera is not None:
            resolved = getattr(camera, "resolved", None) or {}
            labels = {
                k: (f"{k} [idx {resolved[k]['device_index']}]" if k in resolved and "device_index" in resolved[k] else k)
                for k in ("cam0", "cam1")
            }
            display_job = camera.latest_frames(), preview.size, holder.get("report"), labels
            display_ready.set()
        root.after(PREVIEW_INTERVAL_MS, update_frames)

    def finish(ok, payload):
        holder["finished"] = True
        if isinstance(payload, dict) and payload.get("placement_report") is not None:
            holder["report"] = payload["placement_report"]
        accepted, instructions = calibration_guidance(ok, payload)
        if not accepted and holder.get("report") is not None and not isinstance(payload, dict):
            _, placement = calibration_guidance(False, {"placement_report": holder["report"]})
            instructions = [str(payload), *placement]
        rig = holder["rig"]
        if rig is not None and rig.mode == "real" and rig.arm.state != "off":
            accepted = False
            instructions.append(f"모터 토크 유지 중 · {rig.arm.message}")
        holder["ok"] = accepted
        if not accepted and not holder.get("report"):
            holder["report"] = {"ok": False}
        print(json.dumps({"ok": bool(ok), "result": payload}, ensure_ascii=False, default=str), flush=True)
        if holder["estopped"]:
            return
        color = "#20663b" if accepted else "#8a2421"
        guidance.config(text="\n".join(instructions), bg=color)
        state_label.config(text="완료" if accepted else "실패 — 창 자동 종료", fg=color)
        root.after(GUI_CLOSE_DELAY_MS, on_close)

    def emit(msg):
        text = str(msg)
        print(text, flush=True)
        updates.put(("log", text))

    def register_rig(rig):
        holder["rig"] = rig
        if cancel_event.is_set():
            rig.estop()
            raise RuntimeError("ESTOP: calibration cancelled")

    def worker():
        try:
            result = run_calibration(args, logger=emit,
                                     on_rig=register_rig, cancel_event=cancel_event,
                                     on_camera=lambda cam: holder.__setitem__("camera", cam),
                                     on_report=lambda report: updates.put(("report", report)),
                                     camera_lifetime=camera_lifetime)
            updates.put(("success" if result.get("ok") else "failure", result))
        except BaseException as exc:
            updates.put(("failure", f"{type(exc).__name__}: {exc}"))

    def on_close():
        display_stop.set()
        if not holder["finished"] and not holder["estopped"]:
            estop()
        try:
            root.destroy()
        except Exception:
            pass

    root.protocol("WM_DELETE_WINDOW", on_close)
    handlers = {getattr(signal, name): signal.getsignal(getattr(signal, name))
                for name in ("SIGINT", "SIGTERM", "SIGBREAK") if hasattr(signal, name)}
    def signal_stop():
        cancel_event.set()
        rig = holder.get("rig")
        if rig is not None:
            rig.request_estop()

    install_windows_signal_handlers(signal_stop, signal_stop)
    calibration_thread = threading.Thread(target=worker)
    try:
        calibration_thread.start()
        threading.Thread(target=display_worker, daemon=True).start()
        root.after(0, update_frames)
        root.mainloop()
    finally:
        display_stop.set()
        display_ready.set()
        try:
            if calibration_thread.is_alive():
                signal_stop()
                calibration_thread.join()
        finally:
            try:
                camera_lifetime.close()
            finally:
                for sig, handler in handlers.items():
                    signal.signal(sig, handler)
    return 0 if holder.get("ok") else 1

def run(args):
    if getattr(args, "gui", False):
        return _run_with_gui(args)
    result = run_calibration(args)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if result.get("ok") else 1

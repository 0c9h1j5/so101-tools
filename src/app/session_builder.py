from contextlib import ExitStack
import os
from pathlib import Path
import time

from app.camera_args import matches_dual_uvc_calibration
from app.cli_common import parse_mujoco_cams, parse_mujoco_pen_pose
from control.rig import ArmRig, load_robot_calibration
from control.session import GraspSession
from domain.config import DEFAULT_MUJOCO_SITE_CAL, default_robot_cal, default_site_cal
from domain.types import FloorEstimate, TargetSpec
from policy.jev import JevPolicy, MockGraspPolicy
from policy.llm import VlmHttpTransport, VlmPolicy
from safety.clearance import FloorGuard, build_clearance_config, clearance_config_from_dict, synchronize_floor_clearance
from safety.governor import CsvTelemetryLogger
from vision.calibration_site import SiteCalibration
from vision.calibration_types import (
    camera_calibration_digest,
    kinematic_model_from_calibration,
    robot_calibration_digest,
    validate_calibration,
)
from vision.kinematics_math import compute_ray_angle_deg
from vision.geometry import ensure_projection_matrix
from vision.jev_client import JevClient
from vision.tracking import DualCamVisionTracker


def resolve_policy_name(args):
    if args.mock_jev:
        return "mock"
    if args.policy:
        return args.policy
    return "jev" if args.mode == "real" else "mock"


def _tracker_from_dual_cal(cal, max_reproj_px=10.5):
    p0 = ensure_projection_matrix(cal.p_cam0)
    p1 = ensure_projection_matrix(cal.p_cam1)
    tracker = DualCamVisionTracker(p0, p1, max_reproj_px=max_reproj_px)
    metrics = {
        "reproj_err_px": round(max(float(cal.mean_reproj_err_px_cam0), float(cal.mean_reproj_err_px_cam1)), 2),
        "triang_err_mm": round(float(cal.mean_triang_err_mm), 2),
        "ray_angle_deg": round(float(getattr(cal, "ray_angle_deg", 0.0) or compute_ray_angle_deg(p0, p1)), 1),
    }
    return p0, p1, tracker, metrics


def _policy_budget_s(args, policy_name, mode):
    if policy_name == "jev":
        return float(args.jev_timeout)
    if policy_name == "llm":
        return float(args.llm_timeout)
    return 20.0 if mode == "real" else 6.0


def _make_policy(args, policy_name, budget_s=None):
    if policy_name == "mock":
        return MockGraspPolicy()
    if policy_name == "jev":
        timeout_s = float(args.jev_timeout) if budget_s is None else float(budget_s)
        client = JevClient.from_env(
            env_path=args.env_file, timeout=timeout_s, total_timeout=timeout_s, max_retries=2,
        )
        return JevPolicy(client)
    timeout_s = float(args.llm_timeout) if budget_s is None else float(budget_s)
    transport = VlmHttpTransport(args.llm_endpoint, args.llm_model, args.llm_api_key)
    return VlmPolicy(transport, timeout=timeout_s)


def _camera_selection(args, dual, slot, fallback=None):
    calibrated_name = getattr(dual, f"{slot}_name", None)
    requested_name = getattr(args, f"{slot}_name", None)
    requested_id = getattr(args, f"{slot}_id", None)
    calibrated_id = getattr(dual, f"{slot}_stable_id", None) or None
    name = requested_name or calibrated_name or fallback
    same_name = str(name).strip().casefold() == str(calibrated_name).strip().casefold()
    if args.mode == "real":
        return name, requested_id or calibrated_id, calibrated_id
    dual_uvc = getattr(args, "dual_uvc", False)
    matching_uvc = dual_uvc and getattr(args, "site_cal", None) and matches_dual_uvc_calibration(dual)
    requested_index = getattr(args, f"{slot}_index", None)
    keep_saved_id = (not requested_name or same_name) and (matching_uvc or (not dual_uvc and requested_index is None))
    if requested_id or not keep_saved_id:
        calibrated_id = None
    return name, requested_id or calibrated_id, calibrated_id


def _load_and_verify_site(args, mode, live_dry_run, robot_cal, model, log):
    site_path = Path(args.site_cal) if args.site_cal else (
        Path(default_site_cal()) if (mode == "real" or live_dry_run) else Path(DEFAULT_MUJOCO_SITE_CAL)
    )
    if mode != "real" and not live_dry_run and site_path.resolve() == (Path.home() / ".cache" / "so101_site_cal.json").resolve():
        raise ValueError("simulation requires a separate calibration file")
    site = SiteCalibration.load(site_path) if (mode == "real" or live_dry_run or args.site_cal) and site_path.is_file() else None
    if site and site.dual_cam is not None:
        expected = args.backend.upper() if (mode == "real" or live_dry_run) else "MUJOCO"
        if site.dual_cam.backend.upper() != expected:
            raise ValueError(f"site camera backend {site.dual_cam.backend} does not match {expected}")
    if mode == "real" and not args.calibrate and (site is None or site.dual_cam is None):
        raise ValueError("site camera calibration required; run --calibrate")
    if mode == "real" and not args.calibrate and site.floor is None:
        raise ValueError("floor calibration required before enabling torque; run --floor-only --floor-touch or --calibrate")

    if args.calibrate:
        from app.calibrate import parse_args as parse_cal_args, run_calibration

        cal_args = parse_cal_args([])
        for key in ("mode", "confirm_live", "cam0_index", "cam1_index", "backend", "cam_width",
                    "cam_height", "cam1_width", "cam1_height", "mujoco_cams", "target", "robot_model",
                    "v_max", "a_max", "step_deg", "torque_limit", "no_probe_floor"):
            setattr(cal_args, key, getattr(args, key))
        cal_args.dual_uvc = getattr(args, "dual_uvc", False)
        cal_args.robot_cal, cal_args.site_cal, cal_args.port = robot_cal, str(site_path), args.port
        dual = site.dual_cam if site else None
        cal_args.cam0_name, cal_args.cam0_id, cal_args.expected_cam0_id = _camera_selection(args, dual, "cam0", "HD Webcam")
        cal_args.cam1_name, cal_args.cam1_id, cal_args.expected_cam1_id = _camera_selection(args, dual, "cam1", "HanChen")
        result = run_calibration(cal_args, logger=log)
        if not result.get("ok"):
            raise ValueError(f"site calibration failed: {result}")
        site = SiteCalibration.load(site_path)

    p0 = p1 = p_ir = tracker = floor = clearance = frame_sizes = None
    metrics = {}
    custom_live_cams = live_dry_run and bool(
        args.cam0_name or args.cam1_name or getattr(args, "cam0_id", None) or getattr(args, "cam1_id", None)
    )
    if site is not None:
        if site.dual_cam is not None and not custom_live_cams:
            if mode == "real":
                validate_calibration(site.dual_cam)
            p0, p1, tracker, metrics = _tracker_from_dual_cal(site.dual_cam, max_reproj_px=10.5)
            model = kinematic_model_from_calibration(site.dual_cam, base=model)
            if mode == "real" and site.dual_cam.cam0_size and site.dual_cam.cam1_size:
                frame_sizes = {"cam0": tuple(site.dual_cam.cam0_size), "cam1": tuple(site.dual_cam.cam1_size)}
        if site.ir and site.ir.get("accepted") is True and site.ir.get("p_ir") is not None:
            p_ir = ensure_projection_matrix(site.ir["p_ir"])
        if site.floor is not None:
            floor = FloorEstimate.from_dict(site.floor)
        if site.clearance is not None:
            clearance = clearance_config_from_dict(site.clearance)
    if mode == "real" and (floor is None or not floor.calibrated):
        raise ValueError("floor calibration required before enabling torque; run --floor-only --floor-touch or --calibrate")
    if mode == "real":
        from vision.camera_binding import verify_ordered_camera_ids

        verify_ordered_camera_ids(site.dual_cam, (args.cam0_id, args.cam1_id))
        digest = robot_calibration_digest(load_robot_calibration(robot_cal), model)
        cam_digest = camera_calibration_digest(site.dual_cam)
        if (digest != site.robot_digest or digest != site.floor_robot_digest
                or cam_digest != site.camera_digest or not site.live_grasp_ready):
            raise ValueError("site calibration is not verified for this robot and floor; run --calibrate")
    clearance = synchronize_floor_clearance(floor, clearance)
    return site, model, p0, p1, p_ir, tracker, floor, clearance, frame_sizes, metrics, custom_live_cams


def _open_runtime_devices(
    args, mode, live_dry_run, custom_live_cams, target, model, site, robot_cal,
    port, cams, telemetry, tracker, p0, p1, metrics, floor, log, startup,
):
    env = camera = ir_source = None
    if mode == "mujoco":
        from sim.mujoco_sim import MuJoCoSimEnv
        from control.calibrate import AutoCalibrator

        shape = "standing" if target.kind == "object" and target.label.casefold() == "eraser" else None
        env = MuJoCoSimEnv(robot_model=model, eraser_orientation=shape)
        startup.callback(env.close)
        x, y, yaw = parse_mujoco_pen_pose(args.mujoco_pen_pose)
        env.set_pen_pose(x, y, yaw_deg=yaw)
        native = tuple(ensure_projection_matrix(env.camera_matrices(name)) for name in cams)
        if tracker is None:
            p0, p1 = native
            tracker = DualCamVisionTracker(p0, p1)
            metrics = {"reproj_err_px": 0.0, "triang_err_mm": 0.0,
                       "ray_angle_deg": compute_ray_angle_deg(p0, p1)}
        rig = ArmRig.create_mujoco(env, v_max=args.v_max, a_max=args.a_max, logger=telemetry, robot_model=model,
                                   strict_feedback=shape == "standing")
        startup.callback(lambda: rig.close(park_rest=False))
        if floor is None:
            try:
                floor = AutoCalibrator(rig, None, mode=mode, logger=log, robot_model=model).probe_floor()
            except RuntimeError as exc:
                log(f"floor probe failed: {exc}")
    elif mode == "real":
        from vision.camera_binding import verify_calibrated_camera_pair
        from vision.camera_devices import bound_dual_camera_from_args
        from vision.ir import IRObservationSource

        dual = site.dual_cam
        cam0_name, cam0_id, expected_id0 = _camera_selection(args, dual, "cam0")
        cam1_name, cam1_id, expected_id1 = _camera_selection(args, dual, "cam1")
        camera = bound_dual_camera_from_args(
            args, cam0_name=cam0_name, cam1_name=cam1_name, cam0_id=cam0_id, cam1_id=cam1_id,
        )
        startup.callback(camera.close)
        camera.open()
        verify_calibrated_camera_pair(camera.resolved, dual.cam0_size, dual.cam1_size, expected_id0, expected_id1,
                                      backend=dual.backend if site.version == 2 else None)
        if getattr(args, "dual_uvc", False):
            verify_calibrated_camera_pair(camera.resolved, (args.cam_width, args.cam_height),
                                          (args.cam1_width, args.cam1_height))
        rig = ArmRig.create_real(robot_cal, port=port, v_max=args.v_max, a_max=args.a_max,
                                 torque_limit=args.torque_limit, enable_torque=True, logger=telemetry)
        startup.callback(lambda: rig.close(park_rest=False))
        if args.require_ir:
            ir_source = IRObservationSource()
            startup.callback(ir_source.close)
            ir_source.start()
    else:
        if live_dry_run:
            from vision.camera_binding import verify_calibrated_camera_pair
            from vision.camera_devices import bound_dual_camera_from_args

            c0_name = args.cam0_name or (None if getattr(args, "cam0_id", None) else (site.dual_cam.cam0_name if site and site.dual_cam else "HD Webcam"))
            c1_name = args.cam1_name or (None if getattr(args, "cam1_id", None) else (site.dual_cam.cam1_name if site and site.dual_cam else "HanChen"))
            c0_id = getattr(args, "cam0_id", None) or (None if custom_live_cams else (getattr(site.dual_cam, "cam0_stable_id", None) if site and site.dual_cam else None))
            c1_id = getattr(args, "cam1_id", None) or (None if custom_live_cams else (getattr(site.dual_cam, "cam1_stable_id", None) if site and site.dual_cam else None))
            dual_uvc = getattr(args, "dual_uvc", False)
            if dual_uvc:
                dual = site.dual_cam if site else None
                c0_name, c0_id, expected_id0 = _camera_selection(args, dual, "cam0")
                c1_name, c1_id, expected_id1 = _camera_selection(args, dual, "cam1")
            camera = bound_dual_camera_from_args(
                args, cam0_name=c0_name, cam1_name=c1_name, cam0_id=c0_id, cam1_id=c1_id,
            )
            startup.callback(camera.close)
            camera.open()
            if dual_uvc:
                verify_calibrated_camera_pair(camera.resolved, (args.cam_width, args.cam_height),
                                              (args.cam1_width, args.cam1_height), expected_id0, expected_id1)
        rig = ArmRig.create_dry_run(v_max=args.v_max, a_max=args.a_max, torque_limit=args.torque_limit,
                                    logger=telemetry)
        startup.callback(lambda: rig.close(park_rest=False))
        if floor is None:
            floor = FloorEstimate(z_m=0.0, uncertainty_m=0.002, source="dry_run_default")
    return rig, env, camera, ir_source, tracker, p0, p1, metrics, floor


def build_session(args, logger=None, *, gate_validator=None):
    from domain.robot_model import DEFAULT_ROBOT_MODEL, load_robot_model
    from hardware.win_bus import find_so101_port

    if gate_validator is not None:
        failure = gate_validator(args)
        if failure:
            raise ValueError(failure)
    mode = "dry_run" if args.mode == "dry-run" else args.mode
    policy_name = resolve_policy_name(args)
    policy_budget_s = _policy_budget_s(args, policy_name, mode)
    policy = _make_policy(args, policy_name, budget_s=policy_budget_s)
    target = TargetSpec.parse(args.target)
    model = load_robot_model(args.robot_model) if args.robot_model else DEFAULT_ROBOT_MODEL
    log = logger or (lambda msg: None)
    live_dry_run = mode == "dry_run" and bool(getattr(args, "live_cameras", False))
    robot_cal = args.robot_cal or (default_robot_cal() if mode == "real" else None)

    detector = None
    if target.kind == "object" and (target.label.casefold() != "eraser" or args.yolo_model):
        from vision.object_detector import YoloObjectDetector

        detector = YoloObjectDetector(args.yolo_model, conf_default=0.35)

    site, model, p0, p1, p_ir, tracker, floor, clearance, frame_sizes, metrics, custom_live_cams = (
        _load_and_verify_site(args, mode, live_dry_run, robot_cal, model, log)
    )
    port = args.port or (find_so101_port() if mode == "real" else None)
    cams = parse_mujoco_cams(args.mujoco_cams)
    os.makedirs(args.out_dir, exist_ok=True)
    with ExitStack() as startup:
        telemetry = CsvTelemetryLogger(os.path.join(args.out_dir, "telemetry.csv"))
        startup.callback(telemetry.close)
        rig, env, camera, ir_source, tracker, p0, p1, metrics, floor = _open_runtime_devices(
            args, mode, live_dry_run, custom_live_cams, target, model, site, robot_cal,
            port, cams, telemetry, tracker, p0, p1, metrics, floor, log, startup,
        )
        if env is not None:
            env.begin_grasp_trial()
        if clearance is None and floor is not None and floor.calibrated:
            clearance = build_clearance_config(floor)
        default_max_steps = 64 if getattr(args, "place_after_lift", False) else 16
        max_steps = int(args.max_steps) if args.max_steps is not None else default_max_steps
        if site is not None and site.dual_cam is not None and site.dual_cam.cam0_size and site.dual_cam.cam1_size:
            max_cam_w = max(int(site.dual_cam.cam0_size[0]), int(site.dual_cam.cam1_size[0]))
        else:
            max_cam_w = max(int(getattr(args, "cam_width", 1280)), int(getattr(args, "cam1_width", 1280)))
        default_drift_px = round(max(15.0, 15.0 * max_cam_w / 1280.0), 1) if mode == "real" else 15.0
        drift_px = float(args.max_joint_drift_px) if args.max_joint_drift_px is not None else default_drift_px
        raw_offset = getattr(args, "place_offset_xy", "0.0,0.0") or "0.0,0.0"
        parts = [float(x.strip()) for x in str(raw_offset).split(",")]
        if len(parts) != 2 or any(abs(v) > 0.15 for v in parts):
            raise ValueError(f"invalid --place-offset-xy: {raw_offset!r}")
        session = GraspSession(
            rig, mode=mode, target_spec=target, policy=policy, policy_name=policy_name, tracker=tracker,
            p_cam0=p0, p_cam1=p1, p_ir=p_ir, ir_calibration_accepted=p_ir is not None,
            floor_guard=FloorGuard(floor), clearance_config=clearance,
            camera=camera, ir_source=ir_source, require_ir=bool(args.require_ir), mujoco_env=env, mujoco_cams=cams,
            detector=detector, out_dir=args.out_dir, max_steps=max_steps, step_deg=args.step_deg,
            max_joint_drift_px=drift_px, marker_mode=args.marker_mode,
            allow_image_upload=bool(args.allow_image_upload or policy_name == "llm"), calibration_metrics=metrics,
            expected_frame_sizes=frame_sizes, robot_model=model,
            place_after_lift=bool(getattr(args, "place_after_lift", False)),
            place_offset_xy_m=(parts[0], parts[1]),
            clock=time.monotonic,
            policy_timeout_s=policy_budget_s,
            drag_max_age_s=300.0 if mode in ("real", "mujoco") or live_dry_run else 30.0,
            droop_reserve_deg=0.5 if mode == "real" else 2.4,
        )
        startup.pop_all()
        return session

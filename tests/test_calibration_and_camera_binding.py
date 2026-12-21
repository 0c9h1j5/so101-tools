from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from app.calibrate import (
    parse_args as parse_cal_args,
    run_calibration,
    validate_gate as validate_cal_gate,
)
from control.calibrate import AutoCalibrator
from domain.robot_model import DEFAULT_ROBOT_MODEL
from domain.types import FloorEstimate, REST_JOINT_DEG
from harness import (
    PerturbedDualCamera,
    build_faulty_mujoco_rig,
    make_dual_uvc_device_table,
    mujoco_projection_matrix,
)
from sim.mujoco_sim import MuJoCoSimEnv
from vision.calibration_site import SiteCalibration
from vision.calibration_types import (
    DualCamCalibration,
    robot_calibration_digest,
    validate_calibration,
)
from vision.camera_binding import verify_ordered_camera_ids
from vision.camera_devices import bind_camera_slots


def _make_dual_cal(
    p0,
    p1,
    *,
    max_reproj0=2.5,
    max_reproj1=2.8,
    max_triang=4.5,
    p90_reproj0=1.8,
    p90_reproj1=1.9,
    p90_triang=3.0,
    holdout_verified=True,
    cam0_stable_id="USB\\VID_1B3F&PID_2247&MI_00\\6&AAA111&0&0000",
    cam1_stable_id="USB\\VID_1B3F&PID_2247&MI_00\\6&BBB222&0&0000",
):
    return DualCamCalibration(
        cam0_index=0,
        cam0_name="GENERAL - UVC",
        cam1_index=1,
        cam1_name="GENERAL - UVC",
        backend="DSHOW",
        p_cam0=np.asarray(p0, dtype=float).tolist(),
        p_cam1=np.asarray(p1, dtype=float).tolist(),
        mean_reproj_err_px_cam0=1.2,
        max_reproj_err_px_cam0=max_reproj0,
        mean_reproj_err_px_cam1=1.3,
        max_reproj_err_px_cam1=max_reproj1,
        mean_triang_err_mm=2.1,
        max_triang_err_mm=max_triang,
        num_samples=24,
        used_samples=22,
        desk_z_m=0.0,
        created_at_iso="2026-12-20T00:00:00Z",
        ray_angle_deg=45.0,
        observation_counts={"cam0": 24, "cam1": 24},
        inlier_counts={"cam0": 22, "cam1": 22},
        shared_observations=22,
        cam0_size=[640, 480],
        cam1_size=[640, 480],
        cam0_stable_id=cam0_stable_id,
        cam1_stable_id=cam1_stable_id,
        baseline_m=0.35,
        wrist_m=0.03,
        p90_reproj_err_px_cam0=p90_reproj0,
        p90_reproj_err_px_cam1=p90_reproj1,
        p90_triang_err_mm=p90_triang,
        holdout_verified=holdout_verified,
    )


def test_dual_uvc_identical_name_instance_id_binding_and_swap_duplicate_rejection():
    table = make_dual_uvc_device_table()
    enum_devices = lambda _backend: dict(table)

    id0 = table[0]["stable_id"]
    id1 = table[1]["stable_id"]

    s0, s1 = bind_camera_slots(
        None, "GENERAL - UVC", None, "GENERAL - UVC",
        backend_name="DSHOW", stable_id0=id0, stable_id1=id1,
        device_enumerator=enum_devices,
    )
    assert s0.binding is not None and s1.binding is not None
    assert s0.stable_id == id0
    assert s1.stable_id == id1
    assert s0.device_index != s1.device_index

    d0, d1 = bind_camera_slots(
        None, "GENERAL - UVC", None, "GENERAL - UVC",
        backend_name="DSHOW", stable_id0=id0, stable_id1=id0,
        device_enumerator=enum_devices,
    )
    assert d0.binding is not None
    assert d1.binding is None
    assert "duplicate" in (d1.error or "").lower()

    i0, i1 = bind_camera_slots(
        0, "GENERAL - UVC", 0, "GENERAL - UVC",
        backend_name="DSHOW",
        device_enumerator=enum_devices,
    )
    assert i0.binding is not None
    assert i1.binding is None
    assert i1.status == "missing"
    assert "duplicate" in (i1.error or "").lower()

    env = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        cal = _make_dual_cal(
            mujoco_projection_matrix(env, "side_cam"),
            mujoco_projection_matrix(env, "top_cam"),
            cam0_stable_id=id0,
            cam1_stable_id=id1,
        )
    finally:
        env.close()

    verify_ordered_camera_ids(cal, (id0, id1))
    with pytest.raises(ValueError):
        verify_ordered_camera_ids(cal, (id1, id0))
    with pytest.raises(ValueError):
        verify_ordered_camera_ids(cal, (id0, id0))


@pytest.mark.parametrize(
    "deadband",
    [
        {"shoulder_lift": 3.2},
        {"shoulder_pan": 1.0, "shoulder_lift": 3.0, "elbow_flex": 4.5, "wrist_flex": 3.0},
    ],
)
def test_floor_probe_in_free_air_under_deadband_lag_never_falsely_calibrates(deadband):
    env = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        rig, bus, clock = build_faulty_mujoco_rig(
            env,
            v_max=8.0,
            a_max=25.0,
            mode="mujoco",
            bus_kwargs={"deadband_deg": deadband, "quantize_ticks": True},
        )
        cam = PerturbedDualCamera(env, clock=clock)
        calibrator = AutoCalibrator(rig, cam.read_pair, mode="mujoco")
        with pytest.raises(RuntimeError):
            calibrator.probe_floor(
                xy_m=(0.22, 0.0),
                hover_z_m=0.14,
                step_z_m=0.008,
                max_descent_m=0.04,
            )
    finally:
        env.close()


def test_intermediate_sweep_clearance_dip_refused_before_torque_motion():
    env = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        rig, bus, clock = build_faulty_mujoco_rig(env, v_max=8.0, a_max=25.0, mode="mujoco")
        cam = PerturbedDualCamera(env, clock=clock)
        bad_mid = dict(REST_JOINT_DEG)
        bad_mid["shoulder_lift"] = 72.0
        bad_mid["elbow_flex"] = 35.0
        bad_mid["wrist_flex"] = 45.0
        calibrator = AutoCalibrator(
            rig,
            cam.read_pair,
            mode="mujoco",
            waypoints=[dict(REST_JOINT_DEG), bad_mid, dict(REST_JOINT_DEG)],
            desk_ceiling_m=0.0,
        )
        bus.reset_counters()
        with pytest.raises(RuntimeError):
            calibrator.preflight_sweep()
        goal_writes = [w for w in bus.write_log if w[0] == "Goal_Position"]
        assert goal_writes == []
    finally:
        env.close()


def test_outlier_and_sparse_calibration_rejected_at_validation_and_disk_load(tmp_path):
    env = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        p0 = mujoco_projection_matrix(env, "side_cam")
        p1 = mujoco_projection_matrix(env, "top_cam")
    finally:
        env.close()

    good = _make_dual_cal(p0, p1)
    validate_calibration(good)

    outlier_reproj = _make_dual_cal(p0, p1, max_reproj0=200.0, p90_reproj0=25.0)
    with pytest.raises(ValueError):
        validate_calibration(outlier_reproj)

    outlier_triang = _make_dual_cal(p0, p1, max_triang=900.0, p90_triang=50.0)
    with pytest.raises(ValueError):
        validate_calibration(outlier_triang)

    unverified_holdout = _make_dual_cal(p0, p1, holdout_verified=False)
    site_unverified = SiteCalibration(
        dual_cam=unverified_holdout,
        floor=FloorEstimate(z_m=0.0, uncertainty_m=0.002, source="probe", calibrated=True).to_dict(),
        clearance=None,
    )
    cal_path = tmp_path / "site_cal.json"
    site_unverified.save(cal_path)
    loaded = SiteCalibration.load(cal_path)
    assert loaded.live_grasp_ready is False

    site_bad = SiteCalibration(
        dual_cam=outlier_triang,
        floor=FloorEstimate(z_m=0.0, uncertainty_m=0.002, source="probe", calibrated=True).to_dict(),
        clearance=None,
    )
    bad_path = tmp_path / "site_cal_bad.json"
    site_bad.save(bad_path)
    with pytest.raises(ValueError):
        SiteCalibration.load(bad_path)


def test_robot_model_digest_change_invalidates_reused_floor_calibration():
    env = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        p0 = mujoco_projection_matrix(env, "side_cam")
        p1 = mujoco_projection_matrix(env, "top_cam")
    finally:
        env.close()

    cal_a = _make_dual_cal(p0, p1)
    from sim.mujoco_sim import simulated_calibration

    rcal = simulated_calibration()
    digest_a = robot_calibration_digest(rcal, DEFAULT_ROBOT_MODEL)
    model_b = replace(DEFAULT_ROBOT_MODEL, joint_offset_deg={"shoulder_lift": 5.0})
    digest_b = robot_calibration_digest(rcal, model_b)
    assert digest_a != digest_b

    site = SiteCalibration(
        dual_cam=cal_a,
        floor=FloorEstimate(z_m=0.0, uncertainty_m=0.002, source="probe", calibrated=True).to_dict(),
        clearance=None,
        robot_digest=digest_b,
        floor_robot_digest=digest_a,
    )
    assert site.live_grasp_ready is False


def test_atomic_site_cal_save_preserves_prior_file_on_write_failure(tmp_path, monkeypatch):
    env = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        p0 = mujoco_projection_matrix(env, "side_cam")
        p1 = mujoco_projection_matrix(env, "top_cam")
    finally:
        env.close()

    cal_path = tmp_path / "site_cal.json"
    original = SiteCalibration(
        dual_cam=_make_dual_cal(p0, p1),
        floor=FloorEstimate(z_m=0.001, uncertainty_m=0.002, source="probe", calibrated=True).to_dict(),
        clearance=None,
        created_at="2026-12-20T00:00:00Z",
    )
    original.save(cal_path)
    before = cal_path.read_text(encoding="utf-8")

    def boom_replace(_src, _dst):
        raise OSError("disk full")

    monkeypatch.setattr("os.replace", boom_replace)
    updated = SiteCalibration(
        dual_cam=_make_dual_cal(p0, p1),
        floor=FloorEstimate(z_m=0.050, uncertainty_m=0.002, source="probe", calibrated=True).to_dict(),
        clearance=None,
        created_at="2026-12-20T01:00:00Z",
    )
    with pytest.raises(OSError):
        updated.save(cal_path)
    assert cal_path.read_text(encoding="utf-8") == before


def test_calibrate_cli_gate_requires_confirm_live_for_real_mode():
    args = parse_cal_args(["--mode", "real"])
    err = validate_cal_gate(args)
    assert err is not None and "confirm-live" in err


def test_mujoco_default_sweep_preflight_and_end_to_end_calibration(tmp_path):
    env = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        rig, _bus, clock = build_faulty_mujoco_rig(env, v_max=8.0, a_max=25.0, mode="mujoco")
        cam = PerturbedDualCamera(env, clock=clock)
        calibrator = AutoCalibrator(rig, cam.read_pair, mode="mujoco")
        calibrator.preflight_sweep()
    finally:
        env.close()

    site_path = tmp_path / "mujoco_site_cal.json"
    cal_args = parse_cal_args(["--mode", "mujoco", "--site-cal", str(site_path)])
    result = run_calibration(cal_args)
    assert result["ok"] is True
    assert result["live_grasp_ready"] is True
    loaded = SiteCalibration.load(site_path)
    assert loaded.dual_cam is not None
    assert loaded.dual_cam.holdout_verified is True
    assert loaded.live_grasp_ready is True


def test_site_calibration_tamper_swap_zero_baseline_and_strict_schema(tmp_path):
    from sim.mujoco_sim import simulated_calibration

    env = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        p0 = mujoco_projection_matrix(env, "side_cam")
        p1 = mujoco_projection_matrix(env, "top_cam")
    finally:
        env.close()

    rcal = simulated_calibration()
    digest = robot_calibration_digest(rcal, DEFAULT_ROBOT_MODEL)
    site = SiteCalibration(
        dual_cam=_make_dual_cal(p0, p1, holdout_verified=True),
        floor=FloorEstimate(z_m=0.0, uncertainty_m=0.002, source="probe", calibrated=True).to_dict(),
        clearance=None,
        version=2,
        robot_digest=digest,
        floor_robot_digest=digest,
    )
    cal_path = tmp_path / "valid_v2_site_cal.json"
    site.save(cal_path)
    loaded = SiteCalibration.load(cal_path)
    assert loaded.live_grasp_ready is True

    raw = json.loads(cal_path.read_text(encoding="utf-8"))
    swapped = json.loads(json.dumps(raw))
    swapped["dual_cam"]["p_cam0"], swapped["dual_cam"]["p_cam1"] = (
        swapped["dual_cam"]["p_cam1"],
        swapped["dual_cam"]["p_cam0"],
    )
    swapped_path = tmp_path / "swapped_site_cal.json"
    swapped_path.write_text(json.dumps(swapped), encoding="utf-8")
    with pytest.raises(ValueError):
        SiteCalibration.load(swapped_path)

    zero_bl = json.loads(json.dumps(raw))
    zero_bl["dual_cam"]["p_cam1"] = zero_bl["dual_cam"]["p_cam0"]
    zero_bl_path = tmp_path / "zero_bl_site_cal.json"
    zero_bl_path.write_text(json.dumps(zero_bl), encoding="utf-8")
    with pytest.raises(ValueError):
        SiteCalibration.load(zero_bl_path)

    in_mem_zero = SiteCalibration(
        dual_cam=_make_dual_cal(p0, p0, holdout_verified=True),
        floor=FloorEstimate(z_m=0.0, uncertainty_m=0.002, source="probe", calibrated=True).to_dict(),
        clearance=None,
        version=2,
        robot_digest=digest,
        floor_robot_digest=digest,
    )
    assert in_mem_zero.live_grasp_ready is False

    for bad_ver in (True, 2.0, "2"):
        bad_schema = json.loads(json.dumps(raw))
        bad_schema["version"] = bad_ver
        with pytest.raises(ValueError):
            SiteCalibration.from_dict(bad_schema)

    bad_offset = json.loads(json.dumps(raw["dual_cam"]))
    bad_offset["joint_offset_deg"] = {"shoulder_lift": True}
    with pytest.raises(ValueError):
        DualCamCalibration.from_dict(bad_offset)

    bad_num = json.loads(json.dumps(raw["dual_cam"]))
    bad_num["mean_reproj_err_px_cam0"] = True
    with pytest.raises(ValueError):
        DualCamCalibration.from_dict(bad_num)


def test_site_calibration_strict_floor_and_complete_dual_cam_digest(tmp_path):
    from sim.mujoco_sim import simulated_calibration

    env = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        p0 = mujoco_projection_matrix(env, "side_cam")
        p1 = mujoco_projection_matrix(env, "top_cam")
    finally:
        env.close()

    rcal = simulated_calibration()
    digest = robot_calibration_digest(rcal, DEFAULT_ROBOT_MODEL)
    cal = _make_dual_cal(p0, p1, holdout_verified=True)
    cal.wrist_m = 0.045
    cal.marker_frames = {"marker_wrist": "wr"}
    cal.model_marker_offsets_m = {"marker_wrist": [0.0, 0.0, 0.0]}
    cal.desk_z_m = 0.0
    site = SiteCalibration(
        dual_cam=cal,
        floor=FloorEstimate(z_m=0.0, uncertainty_m=0.002, source="probe", calibrated=True).to_dict(),
        clearance=None,
        version=2,
        robot_digest=digest,
        floor_robot_digest=digest,
    )
    cal_path = tmp_path / "strict_v2.json"
    site.save(cal_path)
    loaded = SiteCalibration.load(cal_path)
    assert loaded.live_grasp_ready is True

    raw = json.loads(cal_path.read_text(encoding="utf-8"))

    bad_floors = [
        {"calibrated": True, "z_m": float("nan"), "uncertainty_m": 0.002, "source": "probe", "frame": "robot_base"},
        {"calibrated": True, "z_m": 0.0, "uncertainty_m": float("inf"), "source": "probe", "frame": "robot_base"},
        {"calibrated": True, "z_m": 0.0, "uncertainty_m": -1.0, "source": "probe", "frame": "robot_base"},
        {"calibrated": True, "uncertainty_m": 0.002, "source": "probe", "frame": "robot_base"},
        {"calibrated": "false", "z_m": 0.0, "uncertainty_m": 0.002, "source": "probe", "frame": "robot_base"},
        {"calibrated": True, "z_m": 0.0, "uncertainty_m": 0.002, "source": "probe", "frame": "robot_base", "extra": 1},
        {"calibrated": True, "z_m": 0.0, "uncertainty_m": 0.002, "source": "probe", "frame": "world"},
    ]
    for idx, bad_floor in enumerate(bad_floors):
        tampered = json.loads(json.dumps(raw))
        tampered["floor"] = bad_floor
        with pytest.raises(ValueError):
            SiteCalibration.from_dict(tampered)
        bad_path = tmp_path / f"bad_floor_{idx}.json"
        bad_path.write_text(json.dumps(tampered, allow_nan=True), encoding="utf-8")
        with pytest.raises(ValueError):
            SiteCalibration.load(bad_path)
        in_mem = SiteCalibration(
            dual_cam=cal,
            floor=bad_floor,
            clearance=None,
            version=2,
            robot_digest=digest,
            floor_robot_digest=digest,
            camera_digest=loaded.camera_digest,
        )
        assert in_mem.live_grasp_ready is False

    tamper_fields = {
        "wrist_m": 0.08,
        "marker_frames": {"marker_wrist": "base"},
        "model_marker_offsets_m": {"marker_wrist": [0.1, 0.1, 0.1]},
        "desk_z_m": 0.02,
    }
    for field_name, field_value in tamper_fields.items():
        tampered = json.loads(json.dumps(raw))
        tampered["dual_cam"][field_name] = field_value
        t_path = tmp_path / f"tamper_{field_name}.json"
        t_path.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(ValueError):
            SiteCalibration.load(t_path)

    for bad_size in ([True, 480], ["640", "480"], [640, 0], [640, -1], [640]):
        bad_cam = json.loads(json.dumps(raw["dual_cam"]))
        bad_cam["cam0_size"] = bad_size
        with pytest.raises(ValueError):
            DualCamCalibration.from_dict(bad_cam)
    bad_frames = json.loads(json.dumps(raw["dual_cam"]))
    bad_frames["marker_frames"] = {"marker_wrist": 123}
    with pytest.raises(ValueError):
        DualCamCalibration.from_dict(bad_frames)
    bad_offsets = json.loads(json.dumps(raw["dual_cam"]))
    bad_offsets["model_marker_offsets_m"] = {"marker_wrist": [True, 0.0, 0.0]}
    with pytest.raises(ValueError):
        DualCamCalibration.from_dict(bad_offsets)

    for count_key in ("observation_counts", "inlier_counts"):
        for bad_counts in ("evil", [1, 2], {"cam0": True}, {"cam0": -1}, {"cam0": 1.5}):
            bad_cam = json.loads(json.dumps(raw["dual_cam"]))
            bad_cam[count_key] = bad_counts
            with pytest.raises(ValueError):
                DualCamCalibration.from_dict(bad_cam)

    bad_site_cases = [
        {"clearance": {"garbage": True}},
        {"clearance": {"limits": {"margin_m": float("nan")}}},
        {"clearance": {"limits": {"margin_m": 0.01}, "extra": 1}},
        {"ir": {"accepted": True, "p_ir": "bad"}},
        {"ir": {"accepted": False, "extra": 1}},
        {"ir": {"accepted": "true", "p_ir": None}},
        {"floor_probe_joints_deg": "evil"},
        {"floor_probe_joints_deg": [float("nan"), 1.0]},
        {"robot_digest": 123, "floor_robot_digest": 123},
        {"created_at": 123},
    ]
    for idx, updates in enumerate(bad_site_cases):
        tampered = json.loads(json.dumps(raw))
        tampered.update(updates)
        with pytest.raises(ValueError):
            SiteCalibration.from_dict(tampered)
        bad_path = tmp_path / f"bad_site_a12r_{idx}.json"
        bad_path.write_text(json.dumps(tampered, allow_nan=True), encoding="utf-8")
        with pytest.raises(ValueError):
            SiteCalibration.load(bad_path)
        in_mem_kwargs = dict(
            dual_cam=cal,
            floor=raw["floor"],
            clearance=None,
            ir=None,
            created_at="",
            version=2,
            robot_digest=digest,
            floor_robot_digest=digest,
            floor_probe_joints_deg=None,
            camera_digest=loaded.camera_digest,
        )
        in_mem_kwargs.update(updates)
        in_mem = SiteCalibration(**in_mem_kwargs)
        assert in_mem.live_grasp_ready is False


def test_camera_binding_rejects_non_int_indices_and_win_bus_rejects_bool():
    from hardware.win_bus import deg_s2_to_sts3215_accel, deg_s_to_sts3215_speed_steps
    from vision.camera_binding import resolve_camera_binding

    table = make_dual_uvc_device_table()
    enum_devices = lambda _backend: dict(table)

    for bad_idx in (float("nan"), float("inf"), float("-inf"), "abc", 1.9, True, False, -1):
        assert resolve_camera_binding(bad_idx, None, backend_name="DSHOW", device_enumerator=enum_devices) is None
        s0, s1 = bind_camera_slots(
            bad_idx, None, 0, None, backend_name="DSHOW", device_enumerator=enum_devices,
        )
        assert s0.binding is None
        assert s0.status == "missing"
        assert s1.binding is not None

        s0b, s1b = bind_camera_slots(
            0, None, bad_idx, None, backend_name="DSHOW", device_enumerator=enum_devices,
        )
        assert s0b.binding is not None
        assert s1b.binding is None
        assert s1b.status == "missing"

    for bad_bool in (True, False):
        with pytest.raises(ValueError):
            deg_s_to_sts3215_speed_steps(bad_bool)
        with pytest.raises(ValueError):
            deg_s2_to_sts3215_accel(bad_bool)


def test_site_and_dual_cam_huge_ints_and_corrupt_in_memory_live_grasp_ready(tmp_path):
    import copy
    from safety.clearance import build_clearance_config, clearance_config_to_dict
    from sim.mujoco_sim import simulated_calibration

    huge = 10 ** 400
    env = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        p0 = mujoco_projection_matrix(env, "side_cam")
        p1 = mujoco_projection_matrix(env, "top_cam")
    finally:
        env.close()

    digest = robot_calibration_digest(simulated_calibration(), DEFAULT_ROBOT_MODEL)
    cal = _make_dual_cal(p0, p1)
    floor_est = FloorEstimate(z_m=0.0, uncertainty_m=0.002, source="probe", calibrated=True)
    clearance = clearance_config_to_dict(build_clearance_config(floor_est))
    ir = {
        "p_ir": np.asarray(p0, dtype=float).tolist(),
        "h_rgb_to_ir": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "source": "synthetic",
        "match": 0.9,
        "init_match": 0.8,
        "iou": 0.85,
        "accepted": True,
    }
    probes = [dict(REST_JOINT_DEG)]
    site = SiteCalibration(
        dual_cam=cal,
        floor=floor_est.to_dict(),
        clearance=clearance,
        ir=ir,
        floor_probe_joints_deg=probes,
        version=2,
        robot_digest=digest,
        floor_robot_digest=digest,
    )
    cal_path = tmp_path / "site_huge.json"
    site.save(cal_path)
    raw = json.loads(cal_path.read_text(encoding="utf-8"))
    loaded = SiteCalibration.load(cal_path)
    assert loaded.live_grasp_ready is True

    dual_huge_updates = [
        {"num_samples": huge},
        {"used_samples": huge},
        {"shared_observations": huge},
        {"cam0_index": huge},
        {"cam1_index": huge},
        {"cam0_size": [huge, 480]},
        {"cam1_size": [640, huge]},
        {"observation_counts": {"cam0": huge}},
        {"inlier_counts": {"cam0": huge}},
        {"desk_z_m": huge},
        {"wrist_m": huge},
        {"ray_angle_deg": huge},
        {"baseline_m": huge},
        {"mean_reproj_err_px_cam0": huge},
        {"p_cam0": [[huge, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]},
        {"marker_offsets_m": {"marker_wrist": [huge, 0.0, 0.0]}},
        {"model_marker_offsets_m": {"marker_wrist": [huge, 0.0, 0.0]}},
        {"joint_offset_deg": {"shoulder_pan": huge}},
        {"joint_sign": {"shoulder_pan": huge}},
    ]
    for upd in dual_huge_updates:
        bad_dual = copy.deepcopy(raw["dual_cam"])
        bad_dual.update(upd)
        with pytest.raises(ValueError):
            DualCamCalibration.from_dict(bad_dual)

    site_huge_updates = [
        {"floor": dict(raw["floor"], z_m=huge)},
        {"floor": dict(raw["floor"], uncertainty_m=huge)},
        {"clearance": dict(raw["clearance"], limits=dict(raw["clearance"]["limits"], margin_m=huge))},
        {"ir": dict(raw["ir"], p_ir=[[huge, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])},
        {"ir": dict(raw["ir"], h_rgb_to_ir=[[huge, 0, 0], [0, 1, 0], [0, 0, 1]])},
        {"ir": dict(raw["ir"], match=huge)},
        {"floor_probe_joints_deg": [dict(REST_JOINT_DEG, gripper=huge)]},
    ]
    for upd in site_huge_updates:
        bad_site = copy.deepcopy(raw)
        bad_site.update(upd)
        with pytest.raises(ValueError):
            SiteCalibration.from_dict(bad_site)

    in_mem_site_muts = [
        {"floor": dict(loaded.floor, z_m=huge)},
        {"clearance": dict(loaded.clearance, limits=dict(loaded.clearance["limits"], margin_m=huge))},
        {"ir": dict(loaded.ir, match=huge)},
        {"floor_probe_joints_deg": [dict(REST_JOINT_DEG, gripper=huge)]},
    ]
    for mut in in_mem_site_muts:
        bad_mem = replace(loaded, **mut)
        assert bad_mem.live_grasp_ready is False

    corrupt_dual_muts = [
        {"p_cam0": None},
        {"p_cam1": [[float("nan"), 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]},
        {"desk_z_m": float("nan")},
        {"marker_offsets_m": {"marker_wrist": [float("nan"), 0.0, 0.0]}},
        {"wrist_m": "bad"},
        {"cam0_size": [None, 480]},
        {"p_cam0": [[huge, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]},
        {"wrist_m": huge},
        {"desk_z_m": huge},
        {"mean_reproj_err_px_cam0": huge},
    ]
    for mut in corrupt_dual_muts:
        bad_dual_obj = copy.deepcopy(loaded.dual_cam)
        for k, v in mut.items():
            setattr(bad_dual_obj, k, v)
        bad_mem = replace(loaded, dual_cam=bad_dual_obj)
        assert bad_mem.live_grasp_ready is False

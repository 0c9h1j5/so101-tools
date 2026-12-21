from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from control.cartesian import clearance_with_droop, solve_ik_6dof
from domain.robot_model import DEFAULT_ROBOT_MODEL
from domain.types import FloorEstimate, JOINT_LIMITS_DEG, JOINTS, REST_JOINT_DEG
from safety.clearance import (
    FloorGuard,
    NearFloorPolicy,
    build_clearance_config,
    check_path,
    clearance_config_from_dict,
    clearance_config_to_dict,
)
from safety.surface_clearance import ClearanceLimits, SurfacePlane, check_surface_clearance
from sim.mujoco_sim import MuJoCoSimEnv
from harness import mujoco_projection_matrix
from vision.calibration_types import SO101Kinematics
from vision.geometry import project_point, triangulate_dlt


def _verified_limits(margin_m=0.005):
    return ClearanceLimits(
        margin_m=margin_m,
        margin_verified=True,
        margin_uncertainty_m=0.001,
        kinematic_uncertainty_m=0.001,
        link_inflation_m=0.002,
        link_inflation_verified=True,
        source="test_verified",
    )


def _plane(z_m=0.0, calibrated=True, uncertainty_m=0.001):
    return SurfacePlane(
        point_m=(0.0, 0.0, float(z_m)),
        normal_xyz=(0.0, 0.0, 1.0),
        uncertainty_m=float(uncertainty_m),
        calibrated=calibrated,
        source="test_plane",
    )


@pytest.mark.parametrize(
    "offsets",
    [
        {},
        {"shoulder_pan": 4.5, "shoulder_lift": -3.2, "elbow_flex": 2.8, "wrist_flex": -1.9, "wrist_roll": 6.0},
        {"shoulder_pan": -6.0, "shoulder_lift": 2.5, "elbow_flex": -4.0, "wrist_flex": 3.5, "wrist_roll": -8.0},
    ],
)
def test_fk_ik_roundtrip_property_across_120_poses_and_offsets(offsets):
    model = replace(DEFAULT_ROBOT_MODEL, joint_offset_deg=dict(offsets)) if offsets else DEFAULT_ROBOT_MODEL
    rng = np.random.default_rng(2026)
    tested = 0
    for _ in range(120):
        xyz = np.array([
            float(rng.uniform(0.17, 0.25)),
            float(rng.uniform(-0.08, 0.08)),
            float(rng.uniform(0.02, 0.10)),
        ])
        yaw = float(rng.uniform(-60.0, 60.0))
        sol = solve_ik_6dof(xyz, yaw_deg=yaw, seed_deg=dict(REST_JOINT_DEG), robot_model=model)
        if sol is None:
            continue
        tested += 1
        reached = model.fk_pinch_center(sol)
        err_m = float(np.linalg.norm(np.asarray(reached) - xyz))
        assert err_m <= 0.008
        sol2 = solve_ik_6dof(reached, yaw_deg=yaw, seed_deg=sol, robot_model=model)
        assert sol2 is not None
        reached2 = model.fk_pinch_center(sol2)
        assert float(np.linalg.norm(np.asarray(reached2) - np.asarray(reached))) <= 0.008
        for j in JOINTS:
            lo, hi = model.servo_limits_for(j, *JOINT_LIMITS_DEG[j])
            assert lo - 1e-6 <= sol[j] <= hi + 1e-6
    assert tested >= 40


def test_ik_rejects_unreachable_targets_outside_workspace():
    for far_xyz in ((0.95, 0.0, 0.10), (-0.80, 0.50, 0.20), (0.20, 0.0, 0.90)):
        sol = solve_ik_6dof(far_xyz, seed_deg=dict(REST_JOINT_DEG), robot_model=DEFAULT_ROBOT_MODEL)
        if sol is not None:
            reached = DEFAULT_ROBOT_MODEL.fk_pinch_center(sol)
            assert float(np.linalg.norm(np.asarray(reached) - np.asarray(far_xyz))) > 0.05


def test_stereo_dlt_triangulation_invariants_under_noise_and_outliers():
    env = MuJoCoSimEnv(eraser_orientation="standing")
    try:
        p0 = mujoco_projection_matrix(env, "side_cam")
        p1 = mujoco_projection_matrix(env, "top_cam")
    finally:
        env.close()

    rng = np.random.default_rng(77)
    clean_errs = []
    noisy_errs = []
    for _ in range(100):
        pt = np.array([
            rng.uniform(0.15, 0.30),
            rng.uniform(-0.12, 0.12),
            rng.uniform(0.01, 0.14),
        ])
        uv0 = project_point(p0, pt)
        uv1 = project_point(p1, pt)
        assert uv0 is not None and uv1 is not None
        tri, reproj = triangulate_dlt(p0, uv0, p1, uv1)
        assert tri is not None
        clean_errs.append(float(np.linalg.norm(tri - pt)))
        assert reproj < 1e-3

        n_uv0 = (uv0[0] + float(rng.normal(0.0, 0.7)), uv0[1] + float(rng.normal(0.0, 0.7)))
        n_uv1 = (uv1[0] + float(rng.normal(0.0, 0.7)), uv1[1] + float(rng.normal(0.0, 0.7)))
        tri_n, reproj_n = triangulate_dlt(p0, n_uv0, p1, n_uv1)
        assert tri_n is not None
        noisy_errs.append(float(np.linalg.norm(tri_n - pt)))
        assert math.isfinite(reproj_n)

    assert max(clean_errs) < 1e-4
    assert float(np.median(noisy_errs)) < 0.005

    pt0 = np.array([0.23, 0.0, 0.04])
    uv0 = project_point(p0, pt0)
    uv1 = project_point(p1, pt0)
    bad_uv1 = (uv1[0] + 120.0, uv1[1] - 90.0)
    _tri_bad, reproj_bad = triangulate_dlt(p0, uv0, p1, bad_uv1)
    assert reproj_bad > 15.0


def test_clearance_is_monotonically_non_increasing_under_increasing_droop():
    floor = FloorEstimate(z_m=0.0, uncertainty_m=0.001, source="calibrated", calibrated=True)
    cfg = build_clearance_config(floor)
    rng = np.random.default_rng(909)
    checked = 0
    for _ in range(100):
        q = {
            "shoulder_pan": float(rng.uniform(-40.0, 40.0)),
            "shoulder_lift": float(rng.uniform(-20.0, 30.0)),
            "elbow_flex": float(rng.uniform(-20.0, 40.0)),
            "wrist_flex": float(rng.uniform(-45.0, 45.0)),
            "wrist_roll": float(rng.uniform(-90.0, 90.0)),
            "gripper": float(rng.uniform(0.0, 45.0)),
        }
        cfg0 = clearance_with_droop(cfg, [q], DEFAULT_ROBOT_MODEL, "real", droop_deg=0.0)
        cfg1 = clearance_with_droop(cfg, [q], DEFAULT_ROBOT_MODEL, "real", droop_deg=2.0)
        cfg2 = clearance_with_droop(cfg, [q], DEFAULT_ROBOT_MODEL, "real", droop_deg=4.5)
        v0 = check_path([q], cfg0, robot_model=DEFAULT_ROBOT_MODEL)
        v1 = check_path([q], cfg1, robot_model=DEFAULT_ROBOT_MODEL)
        v2 = check_path([q], cfg2, robot_model=DEFAULT_ROBOT_MODEL)
        c0 = v0.min_swept_clearance_m
        c1 = v1.min_swept_clearance_m
        c2 = v2.min_swept_clearance_m
        if c0 is None or c1 is None or c2 is None:
            continue
        checked += 1
        assert v1.required_clearance_m >= v0.required_clearance_m - 1e-9
        assert v2.required_clearance_m >= v1.required_clearance_m - 1e-9
        m0 = c0 - v0.required_clearance_m
        m1 = c1 - v1.required_clearance_m
        m2 = c2 - v2.required_clearance_m
        assert m1 <= m0 + 1e-6
        assert m2 <= m1 + 1e-6
        if not v0.ok:
            assert not v1.ok
        if not v1.ok:
            assert not v2.ok
    assert checked >= 80


@pytest.mark.parametrize("wrist_len_m", [0.030, 0.060])
@pytest.mark.parametrize("wrist_roll_deg", [-90.0, 0.0, 90.0])
def test_intermediate_sweep_dip_refused_between_safe_endpoints(wrist_len_m, wrist_roll_deg):
    model = replace(DEFAULT_ROBOT_MODEL, wrist_m=wrist_len_m)
    floor_z = 0.0
    desk = _plane(z_m=floor_z)
    floor = _plane(z_m=floor_z)
    limits = _verified_limits(margin_m=0.005)

    q_a = dict(REST_JOINT_DEG)
    q_a["shoulder_lift"] = 50.0
    q_a["elbow_flex"] = -80.0
    q_a["wrist_flex"] = -80.0
    q_a["wrist_roll"] = wrist_roll_deg
    q_b = dict(REST_JOINT_DEG)
    q_b["shoulder_lift"] = 50.0
    q_b["elbow_flex"] = 80.0
    q_b["wrist_flex"] = 80.0
    q_b["wrist_roll"] = wrist_roll_deg

    SO101Kinematics.set_model(model)
    try:
        v_start = check_surface_clearance([q_a], desk_plane=desk, floor_plane=floor, limits=limits)
        v_end = check_surface_clearance([q_b], desk_plane=desk, floor_plane=floor, limits=limits)
        assert v_start.ok is True
        assert v_end.ok is True
        v_dip = check_surface_clearance([q_a, q_b], desk_plane=desk, floor_plane=floor, limits=limits)
        assert v_dip.ok is False
        assert v_dip.min_swept_clearance_m is not None
        assert v_dip.min_swept_clearance_m < v_dip.required_clearance_m
    finally:
        SO101Kinematics.reset_model()


def test_missing_or_unverified_floor_and_limits_are_refused():
    q = dict(REST_JOINT_DEG)
    limits = _verified_limits()
    verdict_missing = check_surface_clearance([q], desk_plane=None, floor_plane=_plane(0.0), limits=limits)
    assert verdict_missing.ok is False
    assert any("desk_plane_missing" in r for r in verdict_missing.reasons)

    verdict_uncal = check_surface_clearance([q], desk_plane=_plane(0.0, calibrated=False), floor_plane=_plane(0.0), limits=limits)
    assert verdict_uncal.ok is False
    assert any("not_calibrated" in r for r in verdict_uncal.reasons)

    unverified_limits = ClearanceLimits(
        margin_m=0.005,
        margin_verified=False,
        margin_uncertainty_m=0.001,
        kinematic_uncertainty_m=0.001,
        link_inflation_m=0.002,
        link_inflation_verified=False,
    )
    verdict_lim = check_surface_clearance([q], desk_plane=_plane(0.0), floor_plane=_plane(0.0), limits=unverified_limits)
    assert verdict_lim.ok is False

    unverified_floor = FloorEstimate(z_m=0.0, uncertainty_m=0.001, source="guess", calibrated=False)
    fg = FloorGuard(unverified_floor, NearFloorPolicy())
    assert fg.ready is False
    assert fg.distance_m(q) is None
    assert fg.step_limit_deg(q) == fg.policy.min_step_deg


def test_clearance_config_from_dict_rejects_coerced_bools_and_malformed_values():
    floor = FloorEstimate(z_m=0.0, uncertainty_m=0.001, source="calibrated", calibrated=True)
    valid = clearance_config_to_dict(build_clearance_config(floor))
    parsed = clearance_config_from_dict(valid)
    assert check_path([dict(REST_JOINT_DEG)], parsed, robot_model=DEFAULT_ROBOT_MODEL).ok is True

    bad_cases = []
    for key in ("desk_plane", "floor_plane"):
        d = clearance_config_to_dict(build_clearance_config(floor))
        d[key]["calibrated"] = "false"
        bad_cases.append(d)
        d2 = clearance_config_to_dict(build_clearance_config(floor))
        d2[key]["calibrated"] = 1
        bad_cases.append(d2)
        d3 = clearance_config_to_dict(build_clearance_config(floor))
        d3[key]["uncertainty_m"] = -0.001
        bad_cases.append(d3)
        d4 = clearance_config_to_dict(build_clearance_config(floor))
        d4[key]["normal_xyz"] = [0.0, 0.0, 0.0]
        bad_cases.append(d4)
        d5 = clearance_config_to_dict(build_clearance_config(floor))
        d5[key]["normal_xyz"] = [1.0, 1.0, 0.0]
        bad_cases.append(d5)
    for field in ("margin_verified", "link_inflation_verified"):
        d = clearance_config_to_dict(build_clearance_config(floor))
        d["limits"][field] = "false"
        bad_cases.append(d)
    d_bool_num = clearance_config_to_dict(build_clearance_config(floor))
    d_bool_num["limits"]["margin_m"] = True
    bad_cases.append(d_bool_num)
    d_nan = clearance_config_to_dict(build_clearance_config(floor))
    d_nan["limits"]["kinematic_uncertainty_m"] = float("nan")
    bad_cases.append(d_nan)

    for bad in bad_cases:
        with pytest.raises(ValueError):
            clearance_config_from_dict(bad)


def test_floor_estimate_and_clearance_config_strict_schema():
    valid_floor = FloorEstimate(z_m=0.0, uncertainty_m=0.002, source="probe", calibrated=True, frame="robot_base")
    parsed_floor = FloorEstimate.from_dict(valid_floor.to_dict())
    assert parsed_floor == valid_floor

    bad_floors = [
        "not_a_dict",
        {"uncertainty_m": 0.002, "source": "probe", "calibrated": True, "frame": "robot_base"},
        {"z_m": 0.0, "source": "probe", "calibrated": True, "frame": "robot_base"},
        {"z_m": 0.0, "uncertainty_m": 0.002, "calibrated": True, "frame": "robot_base"},
        {"z_m": 0.0, "uncertainty_m": 0.002, "source": "probe", "frame": "robot_base"},
        {"z_m": 0.0, "uncertainty_m": 0.002, "source": "probe", "calibrated": True},
        {"z_m": 0.0, "uncertainty_m": 0.002, "source": "probe", "calibrated": "false", "frame": "robot_base"},
        {"z_m": 0.0, "uncertainty_m": 0.002, "source": "probe", "calibrated": "no", "frame": "robot_base"},
        {"z_m": 0.0, "uncertainty_m": 0.002, "source": "probe", "calibrated": 1, "frame": "robot_base"},
        {"z_m": float("nan"), "uncertainty_m": 0.002, "source": "probe", "calibrated": True, "frame": "robot_base"},
        {"z_m": True, "uncertainty_m": 0.002, "source": "probe", "calibrated": True, "frame": "robot_base"},
        {"z_m": 0.0, "uncertainty_m": -5.0, "source": "probe", "calibrated": True, "frame": "robot_base"},
        {"z_m": 0.0, "uncertainty_m": float("inf"), "source": "probe", "calibrated": True, "frame": "robot_base"},
        {"z_m": 0.0, "uncertainty_m": 0.002, "source": "", "calibrated": True, "frame": "robot_base"},
        {"z_m": 0.0, "uncertainty_m": 0.002, "source": None, "calibrated": True, "frame": "robot_base"},
        {"z_m": 0.0, "uncertainty_m": 0.002, "source": "probe", "calibrated": True, "frame": "world"},
        {"z_m": 0.0, "uncertainty_m": 0.002, "source": "probe", "calibrated": True, "frame": "robot_base", "extra": 1},
    ]
    for bad in bad_floors:
        with pytest.raises(ValueError):
            FloorEstimate.from_dict(bad)

    base_cfg = clearance_config_to_dict(build_clearance_config(valid_floor))

    def clone_cfg():
        import copy
        return copy.deepcopy(base_cfg)

    bad_cfgs = []
    c = clone_cfg()
    c["extra_top"] = 1
    bad_cfgs.append(c)

    c = clone_cfg()
    c["limits"]["extra_lim"] = 1
    bad_cfgs.append(c)

    c = clone_cfg()
    c["desk_plane"]["extra_plane"] = 1
    bad_cfgs.append(c)

    c = clone_cfg()
    del c["limits"]["margin_m"]
    bad_cfgs.append(c)

    c = clone_cfg()
    del c["desk_plane"]["point_m"]
    bad_cfgs.append(c)

    for bad_src in (None, "", "   ", 123):
        c = clone_cfg()
        c["desk_plane"]["source"] = bad_src
        bad_cfgs.append(c)
        c2 = clone_cfg()
        c2["limits"]["source"] = bad_src
        bad_cfgs.append(c2)

    c = clone_cfg()
    c["joint_limits_deg"]["shoulder_pan"] = [True, True]
    bad_cfgs.append(c)

    c = clone_cfg()
    c["joint_limits_deg"]["shoulder_pan"] = ["-111", "111"]
    bad_cfgs.append(c)

    c = clone_cfg()
    c["plane_frame"] = "world"
    bad_cfgs.append(c)

    for bad_plane in ("evil", [], 123):
        c = clone_cfg()
        c["desk_plane"] = bad_plane
        bad_cfgs.append(c)
        c2 = clone_cfg()
        c2["floor_plane"] = bad_plane
        bad_cfgs.append(c2)

    c = clone_cfg()
    c["joint_limits_deg"]["evil_joint"] = [0.0, 10.0]
    bad_cfgs.append(c)

    c = clone_cfg()
    del c["joint_limits_deg"]["gripper"]
    bad_cfgs.append(c)

    c = clone_cfg()
    c["joint_limits_deg"]["shoulder_pan"] = [10.0, -10.0]
    bad_cfgs.append(c)

    c = clone_cfg()
    c["joint_limits_deg"]["shoulder_pan"] = [10.0, 10.0]
    bad_cfgs.append(c)

    c = clone_cfg()
    c["joint_limits_frame"] = "evil"
    bad_cfgs.append(c)

    for bad in bad_cfgs:
        with pytest.raises(ValueError):
            clearance_config_from_dict(bad)

    from vision.kinematics_math import require_finite

    assert require_finite(5, "x") == 5.0
    assert require_finite(5.5, "x") == 5.5
    for bad_val in ("5.0", " 5.0 ", None, True, False, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            require_finite(bad_val, "x")


def test_huge_integers_raise_value_error_never_overflow():
    import copy
    from vision.kinematics_math import require_finite

    huge = 10 ** 400
    for val in (huge, -huge):
        with pytest.raises(ValueError):
            require_finite(val, "x")

    valid_floor = FloorEstimate(z_m=0.0, uncertainty_m=0.002, source="probe", calibrated=True, frame="robot_base")
    for field in ("z_m", "uncertainty_m"):
        bad_floor = valid_floor.to_dict()
        bad_floor[field] = huge
        with pytest.raises(ValueError):
            FloorEstimate.from_dict(bad_floor)

    base_cfg = clearance_config_to_dict(build_clearance_config(valid_floor))
    huge_cfgs = []
    c1 = copy.deepcopy(base_cfg)
    c1["limits"]["margin_m"] = huge
    huge_cfgs.append(c1)

    c2 = copy.deepcopy(base_cfg)
    c2["desk_plane"]["point_m"] = [huge, 0.0, 0.0]
    huge_cfgs.append(c2)

    c3 = copy.deepcopy(base_cfg)
    c3["joint_limits_deg"]["shoulder_pan"] = [-111.0, huge]
    huge_cfgs.append(c3)

    for bad_cfg in huge_cfgs:
        with pytest.raises(ValueError):
            clearance_config_from_dict(bad_cfg)


def test_clearance_config_roundtrip_with_and_without_joint_limits_deg():
    valid_floor = FloorEstimate(z_m=0.0, uncertainty_m=0.002, source="probe", calibrated=True, frame="robot_base")
    base = clearance_config_to_dict(build_clearance_config(valid_floor))

    populated = clearance_config_from_dict(clearance_config_to_dict(clearance_config_from_dict(base)))
    assert populated["joint_limits_deg"] is not None

    no_jl = {k: v for k, v in base.items() if k != "joint_limits_deg"}
    parsed_no_jl = clearance_config_from_dict(no_jl)
    assert parsed_no_jl["joint_limits_deg"] is None
    serialized_no_jl = clearance_config_to_dict(parsed_no_jl)
    assert serialized_no_jl["joint_limits_deg"] is None
    reparsed_no_jl = clearance_config_from_dict(serialized_no_jl)
    assert reparsed_no_jl["joint_limits_deg"] is None

    none_jl = dict(base, joint_limits_deg=None)
    parsed_none_jl = clearance_config_from_dict(none_jl)
    serialized_none_jl = clearance_config_to_dict(parsed_none_jl)
    assert serialized_none_jl["joint_limits_deg"] is None
    reparsed_none_jl = clearance_config_from_dict(serialized_none_jl)
    assert reparsed_none_jl["joint_limits_deg"] is None


def test_surface_clearance_huge_int_and_invalid_params_refused_without_crash():
    import json

    mega = 10 ** 5000
    q = dict(REST_JOINT_DEG)
    plane = _plane(0.0)
    limits = _verified_limits()

    refused_cases = [
        check_surface_clearance([q], desk_plane=plane, floor_plane=plane, limits=limits, sampling_bound_m=mega),
        check_surface_clearance([q], desk_plane=plane, floor_plane=plane, limits=limits, sampling_bound_m=[mega]),
        check_surface_clearance([q], desk_plane=plane, floor_plane=plane, limits=limits, max_depth=-mega),
        check_surface_clearance([q], desk_plane=plane, floor_plane=plane, limits=limits, max_depth=mega),
        check_surface_clearance([q], desk_plane=plane, floor_plane=plane, limits=limits, max_depth=True),
        check_surface_clearance([{**q, mega: 0.0}], desk_plane=plane, floor_plane=plane, limits=limits),
        check_surface_clearance([{**q, mega: 0.0, "extra_joint": 0.0}], desk_plane=plane, floor_plane=plane, limits=limits),
        check_surface_clearance(
            [q],
            desk_plane=SurfacePlane(
                point_m=(mega, 0.0, 0.0),
                normal_xyz=(0.0, 0.0, 1.0),
                uncertainty_m=0.001,
                calibrated=True,
                source="test",
            ),
            floor_plane=plane,
            limits=limits,
        ),
        check_surface_clearance(
            [q],
            desk_plane=plane,
            floor_plane=plane,
            limits=ClearanceLimits(
                margin_m=mega,
                margin_verified=True,
                margin_uncertainty_m=0.001,
                kinematic_uncertainty_m=0.001,
                link_inflation_m=0.002,
                link_inflation_verified=True,
                source="test",
            ),
        ),
        check_surface_clearance(
            [q],
            desk_plane=plane,
            floor_plane=plane,
            limits=limits,
            joint_limits_deg={**JOINT_LIMITS_DEG, "shoulder_pan": (-110.0, mega), mega: (0.0, 1.0)},
        ),
    ]

    for verdict in refused_cases:
        assert verdict.status == "REFUSED"
        assert verdict.ok is False
        assert len(verdict.reasons) >= 1
        assert json.dumps(verdict.to_dict(), allow_nan=False)

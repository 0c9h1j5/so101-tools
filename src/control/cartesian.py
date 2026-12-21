from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

import so101_gui as g
from control.rig import SETTLE_TOL_DEG, TARGET_EPS_DEG
from domain.types import JOINTS, REST_JOINT_DEG, finite_vec3
from safety.clearance import check_path, clearance_limits_to_servo, synchronize_floor_clearance
from safety.surface_clearance import DEFAULT_SAMPLING_BOUND_M, required_surface_clearance
from vision.calibration_types import SO101Kinematics

DEFAULT_PITCH_DEG = 180.0
MAX_IK_POSITION_ERROR_M = 0.008

def effective_joint_limits_deg(arm, rig=None, robot_model=None):
    model = robot_model or SO101Kinematics.model
    arm_limits = getattr(arm, "limits", None) or {}
    cfg = rig.governor.cfg if rig is not None else None
    anchor = rig._anchor_deg() if cfg is not None else {}
    limits = {}
    for joint in JOINTS:
        cal = arm.cal[joint]
        lo_ticks, hi_ticks = arm_limits.get(joint, (cal["range_min"], cal["range_max"]))
        lo, hi = model.servo_limits_for(joint, *model.joint_limits_deg[joint])
        lo = max(lo, REST_JOINT_DEG[joint] + (max(lo_ticks, cal["range_min"]) - g.REST[joint]) / g.TPD)
        hi = min(hi, REST_JOINT_DEG[joint] + (min(hi_ticks, cal["range_max"]) - g.REST[joint]) / g.TPD)
        if cfg is not None:
            window = cfg.workspace_window_deg.get(joint, (-cfg.test_limit_deg, cfg.test_limit_deg))
            lo = max(lo, anchor[joint] + max(-cfg.test_limit_deg, window[0]))
            hi = min(hi, anchor[joint] + min(cfg.test_limit_deg, window[1]))
        if lo > hi:
            raise ValueError(f"no shared limits for {joint}")
        limits[joint] = (lo, hi)
    return limits

def solve_ik_6dof(target_xyz_m, yaw_deg=None, pitch_deg=DEFAULT_PITCH_DEG, seed_deg=None, robot_model=None):
    model = robot_model or SO101Kinematics.model
    return model.solve_ik_6dof(target_xyz_m, yaw_deg=yaw_deg, pitch_deg=pitch_deg, seed_deg=seed_deg)

def _vec3(value):
    return finite_vec3(value)

def path_samples(path):
    yield path[0]
    for start, end in zip(path, path[1:]):
        steps = max(1, math.ceil(max(abs(end[j] - start[j]) for j in start)))
        for i in range(1, steps):
            yield {j: start[j] + (end[j] - start[j]) * i / steps for j in start}
        yield end

def clearance_with_droop(config, path, robot_model, mode, jaw_range=None, droop_deg=2.4, *, vertical=False):
    if config is None or mode != "real" or not path:
        return config

    droop_m = 0.0
    for q in path_samples(path):
        if vertical:
            plane = config["floor_plane"]
            nominal = robot_model.tool_plane_lower_bound_m(q, plane, {}, jaw_range)
            bound = robot_model.tool_plane_lower_bound_m(q, plane, {}, jaw_range, droop_deg)
            error = nominal - bound
        else:
            error = float(robot_model.tool_vertical_error_m(q, droop_deg, jaw_range))
        if not math.isfinite(error) or error < 0:
            raise ValueError("invalid vertical error bound")
        droop_m = max(droop_m, error)
    limits = config["limits"]
    return dict(config, limits=replace(limits, margin_m=float(limits.margin_m) + droop_m))

def real_tips_clear_of_floor(q_deg, config, model, margin_m=0.002):
    if config is None or "floor_plane" not in config:
        return True
    floor_z = float(config["floor_plane"].point_m[2])
    tips = model.fk_jaw_tips(q_deg)
    return min(float(tips["fixed_tip"][2]), float(tips["moving_tip"][2])) >= floor_z + float(margin_m)


def tick_clearance_guard(rig, config, model, droop_deg, *, vertical_xy=None, vertical_limit_m=None):
    if rig.mode != "real" or config is None:
        return None

    def allows(measured, commanded, braking):
        return real_tips_clear_of_floor(measured, config, model, 0.002)

    return allows

def cartesian_move(rig, target_xyz_m, *, yaw_deg=None, pitch_deg=None, gripper=None,
                   floor_guard=None, clearance_config=None, guard=None, step_deg=3.0,
                   max_shrink=6, robot_model=None, guard_step=None, prepare_step=None, droop_deg=2.4,
                   directional_droop=False, vertical_xy=None, vertical_limit_m=None, minimum_path_z=None,
                   measured_guard=None):
    from control.gripper import floor_safe_gripper_deg

    req = _vec3(target_xyz_m)
    if req is None:
        return {"ok": False, "outcome": "invalid_target"}
    model = robot_model or SO101Kinematics.model
    q_now = rig.present_deg()
    cur = model.fk_pinch_center(q_now)
    try:
        bounds = effective_joint_limits_deg(rig.arm, rig, model)
    except ValueError:
        return {"ok": False, "outcome": "joint_limit"}
    ik_model = replace(model, joint_limits_deg={
        joint: model.physical_limits_for(joint, *pair)
        for joint, pair in bounds.items()
    })
    close_deg, open_deg = bounds["gripper"]
    current_g = float(q_now["gripper"])
    target_g = {"open": open_deg, "close": close_deg}.get(gripper, float(np.clip(current_g, close_deg, open_deg)))
    jaw_range = (min(close_deg, current_g, target_g), max(current_g, target_g))
    floor_ready = floor_guard is not None and floor_guard.ready
    config = clearance_limits_to_servo(clearance_config, model)
    if floor_ready:
        try:
            config = clearance_limits_to_servo(synchronize_floor_clearance(floor_guard.floor, config), model)
        except ValueError:
            return {"ok": False, "outcome": "floor_clearance_mismatch"}

    tick_guard = tick_clearance_guard(rig, config, model, droop_deg,
                                      vertical_xy=vertical_xy, vertical_limit_m=vertical_limit_m)
    if minimum_path_z is not None or measured_guard is not None:
        surface_tick_guard = tick_guard

        def tick_guard(measured, commanded, braking):
            return ((measured_guard is None or measured_guard(measured))
                    and (minimum_path_z is None or all(
                        model.fk_pinch_center(pose)[2] >= minimum_path_z for pose in (measured, commanded, braking)
                    ))
                    and (surface_tick_guard is None or surface_tick_guard(measured, commanded, braking)))

    def lateral_path_ok(path):
        check_xy = vertical_xy is not None and rig.mode != "real"
        if not check_xy and minimum_path_z is None:
            return True
        for q in path_samples(path):
            pinch = model.fk_pinch_center(q)
            if ((check_xy and np.linalg.norm(pinch[:2] - vertical_xy) > vertical_limit_m)
                    or (minimum_path_z is not None and pinch[2] < minimum_path_z)):
                return False
        return True

    synchronized = (rig.mode == "real" and config is not None) or vertical_xy is not None or minimum_path_z is not None

    def verify_step(deltas):
        if config is not None:
            path = rig.simulate_path(relative_deltas=deltas, synchronized=synchronized)
            if path is None or not lateral_path_ok(path):
                return False
            if rig.mode == "real":
                if not all(real_tips_clear_of_floor(q, config, model, 0.002) for q in path_samples(path)):
                    return False
            else:
                eff = clearance_with_droop(config, path, model, rig.mode, jaw_range,
                                           droop_deg=droop_deg, vertical=directional_droop)
                if not check_path(path, eff, robot_model=model).ok:
                    return False
        return guard_step is None or guard_step(deltas)

    pitch = DEFAULT_PITCH_DEG if pitch_deg is None else float(pitch_deg)
    goal = np.array(req, dtype=float)
    if floor_ready:
        min_z = floor_guard.min_pinch_z_m(clearance_config)
        if min_z is not None:
            goal[2] = max(goal[2], min_z)
    moving_up = float(goal[2]) > float(cur[2]) + 0.002 and float(np.linalg.norm(goal[:2] - cur[:2])) <= 0.005
    moving_down = float(goal[2]) < float(cur[2]) - 0.002 and float(np.linalg.norm(goal[:2] - cur[:2])) <= 0.015
    droop_lag = rig.feedback_error_deg() > SETTLE_TOL_DEG
    step_cap = (
        max(0.030 if rig.mode == "real" else 0.012, floor_guard.step_limit_m(q_now))
        if (moving_up and (rig.mode == "real" or droop_lag))
        else max(0.025 if float(cur[2]) - float(goal[2]) > 0.020 else 0.015, floor_guard.step_limit_m(q_now))
        if (rig.mode == "real" and moving_down)
        else floor_guard.step_limit_m(q_now)
    ) if floor_ready else None
    last_reason = "unreachable"
    for attempt in range(int(max_shrink) + 1):
        tgt = goal.copy()
        step_capped = False
        z_clamped = False
        if step_cap is not None:
            d = tgt - cur
            dist = float(np.linalg.norm(d))
            cap = step_cap * (0.5 ** attempt)
            if dist > cap and dist > 1e-9:
                step_capped = True
                tgt = cur + d * (cap / dist)
        pitch_used = pitch
        q_goal = solve_ik_6dof(tgt, yaw_deg=yaw_deg, pitch_deg=pitch_used, seed_deg=q_now, robot_model=ik_model)
        if (step_capped and pitch_deg is None and vertical_xy is None and minimum_path_z is None
                and float(np.linalg.norm(model.fk_pinch_center(q_goal) - tgt)) > MAX_IK_POSITION_ERROR_M):
            cur_pitch = float(model.pitch_deg(q_now))
            interp_pitch = cur_pitch + (pitch - cur_pitch) * (cap / dist)
            q_alt = solve_ik_6dof(tgt, yaw_deg=yaw_deg, pitch_deg=interp_pitch, seed_deg=q_now, robot_model=ik_model)
            if float(np.linalg.norm(model.fk_pinch_center(q_alt) - tgt)) <= MAX_IK_POSITION_ERROR_M:
                pitch_used = interp_pitch
                q_goal = q_alt
        if floor_ready:
            if rig.mode == "real":
                minimum = floor_guard.min_pinch_z_m(clearance_config, q_goal, model, jaw_range) + 0.005
            else:
                reserve_deg = max(TARGET_EPS_DEG, float(droop_deg) if rig.mode == "real" else TARGET_EPS_DEG)
                if directional_droop and rig.mode == "real":
                    plane = config["floor_plane"]
                    error = (model.tool_plane_lower_bound_m(q_goal, plane, {}, jaw_range)
                             - model.tool_plane_lower_bound_m(q_goal, plane, {}, jaw_range, reserve_deg))
                else:
                    error = model.tool_vertical_error_m(q_goal, reserve_deg, jaw_range)
                reserve = DEFAULT_SAMPLING_BOUND_M + error + (0.001 if rig.mode == "real" else 0.0)
                minimum = floor_guard.min_pinch_z_m(clearance_config, q_goal, model, jaw_range) + reserve
            z_clamped = (tgt[2] <= minimum and req[2] < minimum
                         or not step_capped and goal[2] > req[2])
            if tgt[2] < minimum:
                tgt[2] = minimum
                q_goal = solve_ik_6dof(tgt, yaw_deg=yaw_deg, pitch_deg=pitch_used, seed_deg=q_now, robot_model=ik_model)
            if model.fk_pinch_center(q_goal)[2] < floor_guard.min_pinch_z_m(
                clearance_config, q_goal, model, jaw_range
            ):
                last_reason = "clearance_refused"
                continue
        achieved = model.fk_pinch_center(q_goal)
        pos_err = float(np.linalg.norm(achieved - tgt))
        if pos_err > MAX_IK_POSITION_ERROR_M:
            last_reason = "unreachable"
            continue
        safe_g = floor_safe_gripper_deg(rig, q_goal, target_g, floor_guard, model, clearance_config)
        if safe_g is None:
            last_reason = "clearance_refused"
            continue
        q_goal["gripper"] = safe_g
        if config is not None:
            if not lateral_path_ok([q_now, q_goal]):
                last_reason = "vertical_lateral_refused"
                continue
            if rig.mode == "real":
                if not all(real_tips_clear_of_floor(q, config, model, 0.002) for q in path_samples([q_now, q_goal])):
                    last_reason = "clearance_refused"
                    continue
            else:
                eff_path_cfg = clearance_with_droop(config, [q_now, q_goal], model, rig.mode, jaw_range,
                                                    droop_deg=droop_deg, vertical=directional_droop)
                if not check_path([q_now, q_goal], eff_path_cfg, robot_model=model).ok:
                    last_reason = "clearance_refused"
                    continue
        if guard is not None:
            try:
                ok_guard = guard(q_goal)
            except Exception:
                ok_guard = False
            if not ok_guard:
                last_reason = "clearance_refused"
                continue
        limiter = None if (rig.mode == "real" and float(step_deg) > 3.0) else (floor_guard.step_limit_deg if floor_ready else None)
        targets = q_goal if gripper in ("open", "close") else {j: q_goal[j] for j in JOINTS if j != "gripper"}
        ok = rig.move_abs_deg(targets, step_deg=step_deg, step_limiter=limiter,
                              guard_step=verify_step if config is not None or guard_step is not None else None,
                              prepare_step=prepare_step, tick_guard=tick_guard, synchronized=synchronized)
        joint_converged = bool(ok)
        measured = rig.present_deg()
        after = model.fk_pinch_center(measured)
        failure = rig.last_move_failure or {}
        outcome = "moved" if ok else "move_failed"
        if not ok and failure.get("stage") in ("step_clearance_refused", "tick_clearance_refused"):
            outcome = "step_clearance_refused"
        if not ok and failure.get("stage") == "motion_cancelled":
            outcome = "motion_cancelled"
        if not lateral_path_ok([measured]):
            ok, outcome = False, "vertical_lateral_refused"
        if ok and floor_ready:
            if rig.mode == "real":
                if not real_tips_clear_of_floor(measured, config, model, 0.0):
                    ok, outcome = False, "clearance_refused"
            elif (
                floor_safe_gripper_deg(rig, measured, bounds["gripper"][0], floor_guard, model, clearance_config) is None
                or (config is not None and not check_path([measured], config, robot_model=model).ok)
            ):
                ok, outcome = False, "clearance_refused"
        return {
            "ok": bool(ok),
            "outcome": outcome,
            "joint_converged": joint_converged,
            "requested_xyz_m": [float(v) for v in req],
            "commanded_xyz_m": [round(float(tgt[0]), 5), round(float(tgt[1]), 5), round(float(tgt[2]), 5)],
            "reached_xyz_m": [round(float(after[0]), 5), round(float(after[1]), 5), round(float(after[2]), 5)],
            "position_error_mm": round(float(np.linalg.norm(after - tgt)) * 1000.0, 1),
            "attempts": attempt + 1,
            "step_distance_capped": step_capped,
            "z_clamped_at_floor_limit": bool(z_clamped),
            "ik_shrunk": attempt > 0,
        }
    return {"ok": False, "outcome": last_reason, "requested_xyz_m": [float(v) for v in req],
            "attempts": int(max_shrink) + 1}

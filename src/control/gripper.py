from __future__ import annotations


import numpy as np

import so101_gui as g
from control.arm_filter import gripper_torque_loaded
from control.rig import GRIP_UNLOADED_ERROR_DEG
from domain.types import JOINTS
from safety.clearance import build_clearance_config, check_path, clearance_limits_to_servo, synchronize_floor_clearance
from vision.calibration_types import SO101Kinematics

DEFAULT_PITCH_DEG = 180.0
MAX_IK_POSITION_ERROR_M = 0.008

from control.cartesian import (
    clearance_with_droop,
    effective_joint_limits_deg,
    real_tips_clear_of_floor,
    tick_clearance_guard,
)

def gripper_limits_deg(arm, rig=None, robot_model=None):
    return effective_joint_limits_deg(arm, rig, robot_model)["gripper"]

def floor_safe_gripper_deg(rig, q_deg, target_deg, floor_guard, robot_model=None, clearance_config=None):
    if floor_guard is None or not floor_guard.ready:
        return float(target_deg)
    model = robot_model or SO101Kinematics.model
    config = clearance_limits_to_servo(clearance_config or build_clearance_config(floor_guard.floor), model)
    q_test = dict(q_deg, gripper=float(target_deg))
    if rig is not None and rig.mode == "real":
        if not real_tips_clear_of_floor(q_test, config, model, 0.002):
            return None
        return float(target_deg)
    if not check_path([q_deg, q_test], config, robot_model=model).ok:
        return None
    return float(target_deg)

def gripper_state(gripper_deg, close_deg, open_deg):
    span = max(1e-6, float(open_deg) - float(close_deg))
    frac = (float(gripper_deg) - float(close_deg)) / span
    if frac >= 0.45:
        return "open"
    if frac <= 0.15:
        return "closed"
    return "mid"

def gripper_move(rig, state, *, floor_guard=None, clearance_config=None, guard=None, step_deg=3.0, settle_ticks=15,
                 robot_model=None, guard_step=None, prepare_step=None, opening_deg=None, contact_limited=False,
                 min_contact_force_n=0.0, object_width_m=None, droop_deg=2.4):
    if state not in ("open", "close"):
        return {"ok": False, "outcome": "invalid_gripper_state"}
    try:
        close_deg, open_deg = gripper_limits_deg(rig.arm, rig, robot_model)
    except ValueError:
        return {"ok": False, "outcome": "joint_limit"}
    target = open_deg if state == "open" else close_deg
    if state == "open" and opening_deg is not None:
        target = float(np.clip(opening_deg, close_deg, open_deg))
    if not rig.settle():
        return {"ok": False, "outcome": "settle_failed"}
    q_now = rig.present_deg()
    if prepare_step is not None and not prepare_step(None):
        outcome = "place_not_ready" if state == "open" else "close_target_unconfirmed"
        return {"ok": False, "outcome": outcome}
    model = robot_model or SO101Kinematics.model
    if floor_guard is not None and floor_guard.ready:
        try:
            clearance_config = synchronize_floor_clearance(floor_guard.floor, clearance_config)
        except ValueError:
            return {"ok": False, "outcome": "floor_clearance_mismatch"}
    config = clearance_limits_to_servo(clearance_config, model)
    jaw_range = (close_deg, open_deg)
    tick_guard = tick_clearance_guard(rig, config, model, droop_deg)

    def verify_step(deltas):
        if config is not None:
            path = rig.simulate_path(relative_deltas=deltas)
            if path is None:
                return False
            if rig.mode == "real":
                if not all(real_tips_clear_of_floor(q, config, model, 0.002) for q in path):
                    return False
            else:
                eff = clearance_with_droop(config, path, model, rig.mode, jaw_range, droop_deg=droop_deg, vertical=True)
                if not check_path(path, eff, robot_model=model).ok:
                    return False
        return guard_step is None or guard_step(deltas)

    target = floor_safe_gripper_deg(rig, q_now, target, floor_guard, model, config)
    if target is None or (rig.mode == "real" and state == "open" and prepare_step is not None
                          and target <= float(q_now["gripper"])):
        return {"ok": False, "outcome": "clearance_refused"}
    targets = {"gripper": target}
    if guard is not None:
        try:
            if not guard(targets):
                return {"ok": False, "outcome": "clearance_refused"}
        except Exception:
            return {"ok": False, "outcome": "clearance_refused"}
    env = getattr(rig.bus, "env", None)
    contact_feedback = getattr(env, "both_jaws_object_contact", None)
    if contact_limited and state == "close" and contact_feedback is not None:
        fine_step = min(0.75 if min_contact_force_n > 0.0 else 0.25, float(step_deg))
        capture_angle = open_deg if object_width_m is None else model.gripper_angle_for_width(
            float(object_width_m) + 0.012, close_deg, open_deg,
        )
        grip = float(q_now["gripper"])
        force = getattr(env, "jaw_contact_forces_n", None)
        jaw_clearances = getattr(env, "object_jaw_clearances_m", None)
        first_contact = None
        grip_floor = target
        ok = False
        while grip > grip_floor and not rig.estopped:
            step = fine_step
            if first_contact is None and grip > capture_angle + fine_step:
                step = min(float(step_deg), grip - capture_angle)
            elif first_contact is None and force is not None and max(force()) <= 0.0:
                free_travel_deg = 1.0
                if min_contact_force_n > 0.0 and jaw_clearances is not None and jaw_clearances(0.010)[1] > 0.003:
                    free_travel_deg = 2.0
                step = min(free_travel_deg, float(step_deg))
            grip = max(grip_floor, grip - step)
            arrived = rig.move_abs_deg({"gripper": grip}, step_deg=step, guard_step=verify_step,
                                       prepare_step=prepare_step, tick_guard=tick_guard)
            for _ in range(3):
                rig.tick()
            if contact_feedback():
                if first_contact is None:
                    first_contact = grip
                    grip_travel = 4.0 if force is not None and min_contact_force_n > 0.0 else 3.0
                    grip_floor = max(target, first_contact - grip_travel)
                stage = (rig.last_move_failure or {}).get("stage")
                if not arrived and stage not in ("stalled", "arrival_error"):
                    break
                rig.gripper_contact = True
                if force is None or min(force()) >= min_contact_force_n:
                    ok = True
                    break
            elif not arrived:
                break
    else:
        limit = min(step_deg, 3.0 if rig.mode == "real" else 0.5) if contact_limited and state == "close" else step_deg
        if rig.mode == "real" and contact_limited and state == "close":
            max_lead = float(rig.contact_error_deg)
            limit = max(0.5, min(limit, float(rig.governor.cfg.max_cmd_delta_deg), max_lead - 2.5 - 1.0 / g.TPD, 2.5))
        ok = True
        if rig.mode == "real" and state == "open" and prepare_step is not None:
            measured = float(q_now["gripper"])
            governed = rig.governor.telemetry().governed_deg["gripper"]
            measured_relative = rig.governor_target_deg({"gripper": measured})["gripper"]
            if measured_relative - governed > 1.5:
                ok = rig.move_abs_deg({"gripper": measured}, step_deg=float(rig.governor.cfg.max_cmd_delta_deg),
                                      guard_step=verify_step, prepare_step=prepare_step, tick_guard=tick_guard)
        if ok:
            ok = rig.move_abs_deg(targets, step_deg=limit, guard_step=verify_step, prepare_step=prepare_step,
                                  tick_guard=tick_guard)
    candidate_contact = (
        not ok
        and state == "close"
        and (getattr(rig, "last_move_failure", None) or {}).get("stage") in ("stalled", "arrival_error")
    )
    stalled = rig.present_deg() if candidate_contact else None
    stalled_err_deg = 0.0
    if candidate_contact:
        fail_map = (getattr(rig, "last_move_failure", None) or {}).get("cmd_minus_present_deg") or {}
        if "gripper" in fail_map:
            stalled_err_deg = max(0.0, -float(fail_map["gripper"]))
    torque_pre = None
    if rig.mode == "real" and state == "close" and hasattr(rig.arm, "read_gripper_torque"):
        with rig.io_lock:
            torque_pre = rig.arm.read_gripper_torque()
    for _ in range(int(settle_ticks)):
        rig.tick()
    torque = None
    if rig.mode == "real" and state == "close" and hasattr(rig.arm, "read_gripper_torque"):
        with rig.io_lock:
            torque = rig.arm.read_gripper_torque()
    if torque_pre is not None and torque is not None:
        torque = (max(float(torque_pre[0]), float(torque[0])), max(float(torque_pre[1]), float(torque[1])))
    elif torque is None:
        torque = torque_pre
    torque_loaded = gripper_torque_loaded(torque)
    present_after = rig.present_deg()
    grip_command = (round(rig.arm.cmd["gripper"]) if rig.mode == "real"
                    else rig.arm.goal.get("gripper", 0.0))
    grip_err_deg = (rig.arm.present.get("gripper", 0.0) - grip_command) / float(g.TPD)
    if stalled is not None:
        present = present_after
        tolerance = rig.arrival_tolerance_deg
        tick_deg = 1.0 / g.TPD
        body_tol = max(tolerance, 3.0) if rig.mode == "real" else tolerance
        settle_tol = 1.5 if rig.mode == "real" else tick_deg
        min_travel = 1.0 if rig.mode == "real" else tick_deg
        env = getattr(rig.bus, "env", None)
        grip_load_ok = (env is not None) or torque_loaded or (
            max(grip_err_deg, stalled_err_deg) > (2.0 if rig.mode == "real" else 1.5)
        )
        pos_stopped_short = torque_loaded or (present["gripper"] > target + tolerance)
        ok = (
            rig.governor.state == "READY" and not rig.estopped and rig.contact_guard_joint is None
            and all(abs(present[j] - q_now[j]) <= body_tol for j in JOINTS if j != "gripper")
            and present["gripper"] < q_now["gripper"] - min_travel
            and pos_stopped_short
            and abs(stalled["gripper"] - present["gripper"]) <= settle_tol
            and grip_load_ok
            and (env is None or env.gripper_object_contact())
        )
        if ok:
            rig.gripper_contact = True
    elif (ok and state == "close" and contact_limited and rig.mode == "real"
          and getattr(rig.bus, "env", None) is None and not rig.gripper_contact
          and (torque_loaded or grip_err_deg > 2.0)):
        if (rig.governor.state == "READY" and not rig.estopped and rig.contact_guard_joint is None
                and present_after["gripper"] < q_now["gripper"] - 1.0):
            rig.gripper_contact = True
    if contact_limited and state == "close":
        if contact_feedback is not None:
            loads = getattr(env, "jaw_contact_forces_n", None)
            rig.gripper_contact = (rig.gripper_contact and contact_feedback()
                                   and (loads is None or min(loads()) >= min_contact_force_n))
        ok = ok and rig.gripper_contact
    ok = ok and not rig.estopped and rig.contact_guard_joint is None
    if ok and state == "close" and rig.mode == "real" and rig.gripper_contact and grip_err_deg < 2.0:
        with rig.io_lock:
            present_ticks = float(rig.arm.present.get("gripper", 0.0))
            lo_ticks = float(rig.arm.limits["gripper"][0]) if "gripper" in getattr(rig.arm, "limits", {}) else float(rig.arm.cal["gripper"]["range_min"])
            bite_ticks = max(lo_ticks, present_ticks - 3.5 * g.TPD)
            rig.arm.cmd["gripper"] = rig.arm.goal["gripper"] = bite_ticks
            rig.governor.anchor_to_command()
            try:
                rig.bus.write("Goal_Position", "gripper", int(round(bite_ticks)), normalize=False, num_retry=2)
            except Exception:
                pass
            grip_err_deg = (present_ticks - round(bite_ticks)) / float(g.TPD)
    result = {"ok": bool(ok), "outcome": ("gripper_open" if state == "open" else "gripper_close") if ok else "gripper_failed"}
    if state == "close" and rig.mode == "real":
        result["grip_pos_deg"] = round(float(present_after["gripper"]), 2)
        result["grip_err_deg"] = round(float(grip_err_deg), 2)
        if torque is not None:
            result["grip_load"] = round(float(torque[0]), 1)
            result["grip_current"] = round(float(torque[1]), 1)
    if state == "close" and env is not None and hasattr(env, "jaw_contact_forces_n"):
        result["jaw_load_n"] = [round(value, 3) for value in env.jaw_contact_forces_n()]
    if not ok and rig.last_move_failure is not None:
        result["motion_failure"] = dict(rig.last_move_failure)
    return result

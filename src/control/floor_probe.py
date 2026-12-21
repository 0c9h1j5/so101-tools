from __future__ import annotations

import itertools
import math
from contextlib import contextmanager
from dataclasses import replace

import numpy as np

from control.cartesian import effective_joint_limits_deg
from control.gripper import gripper_limits_deg
from control.rig import SETTLE_TOL_DEG, g
from domain.types import BODY_JOINTS, FloorEstimate, JOINTS

FLOOR_PROBE_IK_TOL_M = 0.003
PROBE_STEP_DEG = 0.5
PROBE_TORQUE_LIMIT = 450
UNMEASURED_DESK_CEILING_M = 0.025
_PROBE_JOINTS = ("shoulder_lift", "elbow_flex", "wrist_flex")


def measure_floor_without_torque(rig, model, prompt=input, check_cancelled=lambda: None, probes=None):
    if rig.arm.state != "off" or not rig.power_off("Manual floor touch: torque off"):
        raise RuntimeError("manual floor measurement requires confirmed torque off")

    def verify_torque_off():
        torques = rig.bus.sync_read("Torque_Enable", list(JOINTS), normalize=False, num_retry=2)
        if any(torques.get(joint) != 0 for joint in JOINTS):
            raise RuntimeError("servo torque is enabled or its state is unknown")

    heights = []
    while len(heights) < 3:
        check_cancelled()
        with rig.io_lock:
            verify_torque_off()
        answer = prompt("책상 윗면(무지 흰 A4 위)에 집게 끝을 살짝 대고 Enter를 누르세요 (2~3회 반복, q 입력 시 완료) ")
        check_cancelled()
        if answer.strip().lower() == "q":
            break
        if answer.strip():
            continue
        with rig.io_lock:
            verify_torque_off()
            q = rig.present_deg()
        if any(joint not in q or not math.isfinite(q[joint]) for joint in JOINTS):
            raise RuntimeError("incomplete or invalid encoder sample")
        heights.append(min(float(point[2]) for _, point in model.tool_points(q)))
        if probes is not None:
            probes.append(dict(q))
    if len(heights) < 2:
        raise ValueError("바닥 보정에는 두 번 이상의 측정이 필요합니다.")
    return FloorEstimate(float(np.mean(heights)), max(0.002, max(heights) - min(heights)),
                         source="manual_torque_off")

class FloorProbeMixin:
    def _probe_contact(self, model, before, goal, present):
        joint = self.rig.contact_guard_joint
        env = getattr(self.rig.bus, "env", None)
        tool_contact = env is not None and env.get_ground_truth_metrics()["desk_tool_contact_now"]
        if joint is None and not tool_contact:
            return False
        if self.mode != "real" and model.fk_pinch_center(present)[2] >= model.fk_pinch_center(before)[2]:
            raise RuntimeError("floor contact without measured downward progress")
        if self.mode == "real" and model.fk_pinch_center(present)[2] > model.fk_pinch_center(before)[2] + 0.004:
            raise RuntimeError("floor contact without measured downward progress")
        if joint is not None:
            delta = goal[joint] - before[joint]
            sign = self.rig.last_contact_sign
            if joint not in _PROBE_JOINTS or sign not in (-1, 1) or delta * sign <= 0.0:
                raise RuntimeError(f"floor contact on an unrelated joint or direction: {joint}")
            isolated = dict(before, **{joint: goal[joint]})
            if model.fk_pinch_center(isolated)[2] >= model.fk_pinch_center(before)[2]:
                raise RuntimeError(f"floor contact on an upward-moving joint: {joint}")
            if env is not None and not tool_contact:
                raise RuntimeError("contact outside the probing tool")
        return True

    @contextmanager
    def _probe_torque(self):
        from hardware.win_bus import write_ram_register

        def set_limits(values):
            with self.rig.io_lock:
                for joint, value in values.items():
                    write_ram_register(self.rig.bus, "Torque_Limit", joint, value)
                readback = self.rig.bus.sync_read("Torque_Limit", list(values), normalize=False, num_retry=2)
                if readback != values:
                    raise RuntimeError("probe torque limits failed readback")

        with self.rig.io_lock:
            previous = self.rig.bus.sync_read("Torque_Limit", list(JOINTS), normalize=False, num_retry=2)
        previous_error = self.rig.contact_error_deg
        previous_joints = getattr(self.rig, "contact_guard_joints", None)
        restored = False
        probe_state = {"contact_active": False}

        def restore_limits():
            nonlocal restored
            if restored:
                return
            set_limits(previous)
            restored = True

        self.rig.record_probe_contact = True
        self.rig.last_tool_contact_q = None
        try:
            set_limits({joint: min(value, PROBE_TORQUE_LIMIT) for joint, value in previous.items()})
            if self.mode == "real":
                self.rig.contact_error_deg = 2.5 if self.rig.mode == "real" else SETTLE_TOL_DEG
                self.rig.contact_guard_joints = _PROBE_JOINTS
            yield restore_limits, probe_state
        finally:
            self.rig.record_probe_contact = False
            self.rig.contact_error_deg = previous_error
            self.rig.contact_guard_joints = previous_joints
            env = getattr(self.rig.bus, "env", None)
            tool_contact = env is not None and env.desk_tool_contact()
            with self.rig.io_lock:
                in_contact = probe_state["contact_active"] or self.rig.contact_guard_joint is not None or tool_contact
                if not self.rig.estopped and in_contact:
                    self.rig.governor.hold("probe_contact_unretracted")
                    self.rig.governor.step(0.0)
                    if not self.rig.arm.stop_hold():
                        raise RuntimeError("probe aborted in contact and position hold could not be confirmed")
                if not restored and not in_contact and (not self.rig.estopped or self.rig.arm.state == "held"):
                    restore_limits()

    def _probe_effective_model(self):
        model = self.robot_model
        servo = effective_joint_limits_deg(self.rig.arm, self.rig, model)
        return replace(model, joint_limits_deg={
            joint: model.physical_limits_for(joint, *pair)
            for joint, pair in servo.items()
        })

    def _probe_joint_margin(self, model, q_list):
        limits = model.joint_limits_deg
        joints = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
        worst = None
        for q in q_list:
            for j in joints:
                a = model.physical_deg_of(j, q.get(j, 0.0))
                lo, hi = limits[j]
                margin = min(a - float(lo), float(hi) - a)
                worst = margin if worst is None else min(worst, margin)
        return 0.0 if worst is None else float(worst)

    def _probe_plan(self, model, *, xy_m=None, avoid_xy=None, hover_z_m=0.06, step_z_m=0.004,
                    max_descent_m=0.10, tolerance_m=FLOOR_PROBE_IK_TOL_M, seed_deg=None):
        plan = self._search_probe_plan(model, xy_m=xy_m, avoid_xy=avoid_xy, hover_z_m=hover_z_m,
                                       step_z_m=step_z_m, max_descent_m=max_descent_m,
                                       tolerance_m=tolerance_m, seed_deg=seed_deg, use_fallback=False)
        if plan is not None:
            return plan
        plan = self._search_probe_plan(model, xy_m=xy_m, avoid_xy=avoid_xy, hover_z_m=hover_z_m,
                                       step_z_m=step_z_m, max_descent_m=max_descent_m,
                                       tolerance_m=tolerance_m, seed_deg=seed_deg, use_fallback=True)
        if plan is None:
            raise RuntimeError("floor probe found no reachable hover-to-desk trajectory within the calibrated workspace")
        return plan

    def _search_probe_plan(self, model, *, xy_m=None, avoid_xy=None, hover_z_m=0.06, step_z_m=0.004,
                           max_descent_m=0.10, tolerance_m=FLOOR_PROBE_IK_TOL_M, seed_deg=None,
                           use_fallback=False):
        reach = float(model.upper_arm_m + model.forearm_m + model.wrist_m
                      + math.hypot(model.pinch_local_m[0], model.pinch_local_m[2]))
        pan_lo, pan_hi = model.joint_limits_deg["shoulder_pan"]
        front_lo = max(float(pan_lo), -50.0)
        front_hi = min(float(pan_hi), 50.0)
        if front_lo > front_hi or float(hover_z_m) < 0.05:
            return None
        candidates = []
        if xy_m is not None:
            candidates.append((float(xy_m[0]), float(xy_m[1])))
        else:
            radii = np.linspace(0.14, max(0.14, 0.85 * reach), 7)
            if front_hi > front_lo:
                angles = np.linspace(math.radians(front_lo), math.radians(front_hi), 7)
            else:
                angles = [math.radians(front_lo)]
            for r in radii:
                for a in angles:
                    candidates.append((float(r * math.cos(a)), float(r * math.sin(a))))
        best = None
        for x, y in candidates:
            bearing = math.degrees(math.atan2(y, x))
            if math.hypot(x, y) < 0.14 - 1e-9 or x < 0.12 or not front_lo <= bearing <= front_hi:
                continue
            dist_avoid = 0.0
            if avoid_xy is not None:
                dist_avoid = math.hypot(x - float(avoid_xy[0]), y - float(avoid_xy[1]))
            z = float(hover_z_m)
            z_min = 0.05
            hover = None
            while z >= z_min - 1e-9:
                q = model.solve_ik_6dof((x, y, z), pitch_deg=180.0, seed_deg=seed_deg, use_fallback=use_fallback)
                err = model.ik_position_error_m((x, y, z), q)
                if err <= float(tolerance_m):
                    hover = (z, q, err)
                    break
                z -= float(step_z_m)
            if hover is None:
                continue
            hover_z, hover_q, hover_err = hover
            if model.fk_pinch_center(hover_q)[2] < 0.05:
                continue
            steps = []
            prev_q = hover_q
            z = hover_z - float(step_z_m)
            while z >= hover_z - float(max_descent_m) - 1e-9:
                q = model.solve_ik_6dof((x, y, z), pitch_deg=180.0, seed_deg=prev_q, use_fallback=use_fallback)
                err = model.ik_position_error_m((x, y, z), q)
                if err > float(tolerance_m):
                    break
                steps.append((float(z), q, float(err)))
                prev_q = q
                z -= float(step_z_m)
            if len(steps) < 2:
                continue
            max_err = max([hover_err] + [s[2] for s in steps])
            margin = self._probe_joint_margin(model, [hover_q] + [s[1] for s in steps])
            if avoid_xy is not None:
                score = (len(steps), round(dist_avoid, 4), round(margin, 2), -round(max_err * 1000.0, 2))
            else:
                score = (len(steps), round(margin, 2), -round(max_err * 1000.0, 2), 0.0)
            if best is None or score > best["score"]:
                best = {"score": score, "xy_m": (x, y), "hover_z_m": hover_z, "hover_q": hover_q,
                        "steps": steps, "max_error_m": max_err, "avoid_distance_m": dist_avoid}
        return best

    @staticmethod
    def _probe_height(model, q):
        return min(float(point[2]) for _, point in model.tool_points(q))

    def _check_unloaded_tracking(self, model, goal, present, tolerance_m):
        error = max(abs(float(goal[j]) - float(present[j])) for j in BODY_JOINTS)
        if error + 0.5 / g.TPD >= self.rig.contact_error_deg:
            raise RuntimeError(f"unloaded tracking error overlaps probe contact threshold ({error:.2f} deg)")
        height_error = abs(self._probe_height(model, goal) - self._probe_height(model, present))
        if (height_error > tolerance_m or np.linalg.norm(model.fk_pinch_center(goal)[:2]
                                                         - model.fk_pinch_center(present)[:2]) > tolerance_m):
            raise RuntimeError("unloaded tool displacement disagrees with the probe path")
        return height_error

    def _qualify_probe_tracking(self, model, hover, tolerance_m):
        start = self.rig.present_deg()
        free_error = self._check_unloaded_tracking(model, hover, start, tolerance_m)
        excursion = 2.0 * self.rig.contact_error_deg
        limits = effective_joint_limits_deg(self.rig.arm, self.rig, self.robot_model)
        ranges = [[hover[j] + d for d in (-excursion, excursion) if limits[j][0] <= hover[j] + d <= limits[j][1]]
                  for j in _PROBE_JOINTS]
        candidates = [dict(hover, **dict(zip(_PROBE_JOINTS, angles))) for angles in itertools.product(*ranges)]
        raised = None
        for goal in sorted(candidates, key=lambda q: self._probe_height(model, q), reverse=True):
            path = self.rig.simulate_path(targets_deg=goal, synchronized=True)
            if path is not None and self._clearance_guard(*path):
                raised = goal
                break
        if raised is None:
            raise RuntimeError("no clear unloaded tracking qualification path")
        for goal in (raised, hover):
            if not self._guarded_move(goal, "unloaded tracking qualification", synchronized=True):
                raise RuntimeError("unloaded tracking could not be verified")
            present = self.rig.present_deg()
            free_error = max(free_error, self._check_unloaded_tracking(model, goal, present, tolerance_m))
            if any((present[j] - start[j]) * (goal[j] - start[j]) <= 0.0 for j in _PROBE_JOINTS):
                raise RuntimeError("unloaded probe joints did not move in the commanded direction")
            start = present
        return free_error

    def _touch_probe_plan(self, model, plan, step_z_m, tolerance_m):
        close_deg, limit_deg = gripper_limits_deg(self.rig.arm, self.rig, self.robot_model)
        open_deg = limit_deg - min(SETTLE_TOL_DEG, 0.5 * (limit_deg - close_deg))
        hover = dict(plan["hover_q"], gripper=open_deg)
        x, y = plan["xy_m"]
        self.logger(f"floor probe plan: xy=({x:.3f},{y:.3f}) hover_z={plan['hover_z_m']:.4f} "
                    f"steps={len(plan['steps'])} max_ik_err_mm={plan['max_error_m'] * 1000.0:.2f}")
        if not self._guarded_move(hover, "floor probe hover", synchronized=True):
            raise RuntimeError("floor probe could not reach the hover pose")
        with self._probe_torque() as (_, state):
            free_error = self._qualify_probe_tracking(model, hover, tolerance_m)
            self.rig.last_tool_contact_q = None
            descent = [dict(self.rig.present_deg(), gripper=open_deg)]
            for z, q_goal, _ in plan["steps"]:
                before = self.rig.present_deg()
                goal = dict(q_goal, gripper=open_deg)
                ok = self.rig.move_abs_deg(goal, step_deg=PROBE_STEP_DEG)
                self._check_estop()
                present = self.rig.present_deg()
                if self._probe_contact(model, before, goal, present):
                    state["contact_active"] = True
                    tool_contact = self.rig.last_tool_contact_q
                    onset = dict(tool_contact or self.rig.last_contact_onset_q or present)
                    contact_z = self._probe_height(model, onset)
                    pressed_z = self._probe_height(model, present)
                    target_z = self._probe_height(model, goal)
                    if not self.rig.recover_probe_contact():
                        raise RuntimeError("floor probe could not retract")
                    for wp in reversed(descent):
                        if not self.rig.move_abs_deg(wp, step_deg=PROBE_STEP_DEG):
                            raise RuntimeError("floor probe could not retract")
                        self._check_estop()
                    lifted = self.rig.present_deg()
                    env = getattr(self.rig.bus, "env", None)
                    if (self.rig.contact_guard_joint is not None or self.rig.estopped
                            or (env is not None and env.desk_tool_contact())
                            or self._probe_height(model, lifted) - contact_z < step_z_m):
                        raise RuntimeError("floor probe could not verify separation")
                    self._check_unloaded_tracking(model, hover, lifted, tolerance_m)
                    state["contact_active"] = False
                    arrest_m = pressed_z - target_z
                    if (contact_z > self.desk_ceiling_m + tolerance_m
                            or (tool_contact is None and arrest_m <= free_error)
                            or abs(pressed_z - contact_z) > step_z_m
                            or pressed_z > self._probe_height(model, before) + free_error):
                        raise RuntimeError(f"floor probe did not measure a tool arrest at the desk "
                                           f"(contact={contact_z:.4f} m, residual={arrest_m:.4f} m, free={free_error:.4f} m)")
                    return onset, contact_z, abs(contact_z - pressed_z)
                if not ok:
                    raise RuntimeError(f"floor probe descent failed at z={z:.3f} m")
                free_error = max(free_error, self._check_unloaded_tracking(model, goal, present, tolerance_m))
                if self._probe_height(model, before) - self._probe_height(model, present) < step_z_m - tolerance_m:
                    raise RuntimeError("floor probe command did not produce consistent downward tool displacement")
                descent.append(dict(present, gripper=open_deg))
        raise RuntimeError(f"floor probe found no verified contact at xy=({x:.3f},{y:.3f})")

    def probe_floor(self, xy_m=None, hover_z_m=0.06, step_z_m=0.004, max_descent_m=0.10,
                    contact_uncertainty_m=0.002, avoid_xy=None, tolerance_m=FLOOR_PROBE_IK_TOL_M):
        self._check_estop()
        self.floor_probe_joints_deg = []
        if not all(math.isfinite(v) and v > 0 for v in (step_z_m, max_descent_m, tolerance_m, contact_uncertainty_m)):
            raise ValueError("probe travel, step, tolerance and uncertainty must be positive")
        model = self._probe_effective_model()
        plan_options = dict(hover_z_m=hover_z_m, step_z_m=step_z_m, max_descent_m=max_descent_m,
                            tolerance_m=tolerance_m)
        first = self._probe_plan(model, xy_m=xy_m, avoid_xy=avoid_xy, **plan_options)
        x, y = first["xy_m"]
        radius = math.hypot(x, y)
        bearing = math.atan2(y, x)
        tool_xy = [point[:2] for _, point in model.tool_points(first["hover_q"])]
        spacing = max(2.0 * max(step_z_m, tolerance_m), float(np.linalg.norm(np.ptp(tool_xy, axis=0))))
        rotation = 2.0 * math.asin(min(1.0, spacing / (2.0 * radius)))
        candidates = [(radius * math.cos(a), radius * math.sin(a)) for a in (bearing - rotation, bearing + rotation)]
        candidates.sort(key=lambda point: math.dist(point, avoid_xy or (radius, 0.0)), reverse=avoid_xy is not None)
        second = None
        for point in candidates:
            try:
                second = self._probe_plan(model, xy_m=point, **plan_options)
                break
            except RuntimeError:
                continue
        if second is None:
            raise RuntimeError("floor probe needs distinct reachable contact points")
        a, b = (self._touch_probe_plan(model, plan, step_z_m, tolerance_m)
                for plan in (first, second))
        bounds = [max(float(contact_uncertainty_m), float(step_z_m) + result[2]) for result in (a, b)]
        if abs(a[1] - b[1]) > max(bounds):
            raise RuntimeError("floor touches did not agree on a flat desk surface")
        if not self.park():
            self._check_estop()
            raise RuntimeError("floor probe measured contact but could not return to the rest pose")
        self.floor_probe_joints_deg = [a[0], b[0]]
        return FloorEstimate(z_m=a[1], uncertainty_m=max(bounds[0], abs(a[1] - b[1]) + bounds[1]),
                             source="touch_probe", calibrated=True)

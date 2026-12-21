from __future__ import annotations

import math

from vision.calibration_types import SO101Kinematics, point_errors_mm, target_errors_mm
from domain.types import PolicyDecision, finite_vec3, jsonable, strict_finite_float
from vision.jev_client import Choice, Noul, Score


def build_policy_state(
    step_idx,
    max_steps,
    target,
    q_deg,
    flags,
    history,
    *,
    gripper_state,
    lift_visual_mm=0.0,
    visible_cams=(),
    lock_source="",
    floor=None,
    markerless=None,
    safety=None,
    extra=None,
    robot_model=None,
):
    model = robot_model or SO101Kinematics.model
    grip_xyz = model.fk_pinch_center(q_deg)
    grip_mm = {
        "x": round(float(grip_xyz[0]) * 1000.0, 1),
        "y": round(float(grip_xyz[1]) * 1000.0, 1),
        "z": round(float(grip_xyz[2]) * 1000.0, 1),
    }
    floor_z = None if floor is None else float(getattr(floor, "z_m", 0.0))
    height_above_floor_mm = None if floor_z is None else round((float(grip_xyz[2]) - floor_z) * 1000.0, 1)
    g_deg = round(float(q_deg["gripper"]), 1)
    yaw = round(float(model.world_yaw_deg(q_deg)), 1)
    pitch = round(float(model.pitch_deg(q_deg)), 1)
    task_mode = (extra or {}).get("task_mode", "pick_and_lift")
    task_text = (
        "Grasp the target on the work surface, lift it clear, lower it back upright, release, retract vertically, and finish safely."
        if task_mode == "pick_and_place"
        else "Grasp the target on the work surface, lift it clear of the surface, and finish safely."
    )
    state = {
        "task": task_text,
        "step": f"{step_idx}/{max_steps}",
        "coordinate_frame": "robot base: x forward, y left, z up; metres (error_mm in millimetres)",
        "target": None if target is None else target.to_dict(),
        "target_visible_cams": list(visible_cams),
        "target_lock_source": lock_source,
        "gripper_3d_mm": grip_mm,
        "gripper_orientation_deg": {"yaw": yaw, "pitch": pitch},
        "error_mm": None if target is None else target_errors_mm(target, q_deg, model),
        "grasp_error_mm": None if target is None or getattr(target, "grasp_point_m", None) is None
        else point_errors_mm(target.grasp_point_m, q_deg, model),
        "gripper_deg": g_deg,
        "gripper_state": gripper_state,
        "target_lift_visual_mm": round(float(lift_visual_mm), 1),
        "gripper_height_above_floor_mm": height_above_floor_mm,
        "flags": flags.to_dict() if hasattr(flags, "to_dict") else dict(flags or {}),
        "recent_history": list(history[-5:]),
        "floor": None if floor is None else floor.to_dict(),
        "markerless": markerless or {},
        "safety": safety or {},
    }
    if extra:
        state.update(extra)
    return jsonable(state)


def build_jev_questions(task_mode="pick_and_lift", mode="mujoco"):
    pick_place = task_mode == "pick_and_place"
    real_mode = mode == "real"
    xy_phrase = "within 12 mm (real servo deadband)" if real_mode else "within about 1 mm"
    close_z_phrase = "the controller reports can_close=true; z_clamped_at_floor_limit is diagnostic"
    if pick_place:
        next_instructions = (
            "You control a SO-101 robot arm with a parallel gripper performing pick-and-place: grasp the target, lift it "
            "clear of the work surface, then lower it back upright onto the surface, open the gripper, retract vertically, "
            "and finish. Check these rules IN ORDER (when safety.state is READY and calibration_valid is true, IGNORE "
            "target==null, observation_valid==false, and hold_reasons==['target_missing'] in rules 1-5 because the jaws "
            "hide the object up close): "
            "(1) When place_verified is true -> ALWAYS choose done. "
            "(2) When flags.placed is true and place_verified is false, choose hold if flags.retracted is true; otherwise choose raise to withdraw straight up clear of the object. "
            "(3) When place_ready is true and flags.picked is true and flags.closed is true -> ALWAYS choose open_gripper now to release the object upright on the desk. "
            "(4) When flags.picked is true and flags.closed is true and place_ready is false -> ALWAYS choose lower to descend straight down onto place_target_mm. "
            "(5) When contact_retract_available is true -> ALWAYS choose lift and answer holding_target true. "
            "When flags.closed is true, flags.picked is false, and neither contact_retract_available nor lift_verified is true, choose hold. "
            "(6) Phase 1 (flags.picked is false): if flags.closed is false and gripper_state is not 'open', ALWAYS choose "
            "open_gripper FIRST before approaching or lowering. Once gripper_state is 'open', align with move_toward_target "
            f"to target.grasp_point_m, lower when aligned in xy ({xy_phrase}), choose close_gripper (and answer grasp_ready true) "
            f"when grasp_error_mm xy_dist is {xy_phrase} and {close_z_phrase}, then lift until flags.picked is true. "
            "Only choose hold when safety is not READY, calibration_valid is false, or in Phase 1 when target is missing or uncertain."
        )
        lower_crit = (
            "ONLY when EITHER: (a) gripper_state is 'open' and flags.closed is false and aligned over the target in xy "
            "well above it (Phase 1 — NEVER lower with closed/mid jaws while flags.closed is false), OR (b) flags.picked "
            "and flags.closed are true and place_ready is false so the held object descends straight onto place_target_mm (Phase 2, even if target is null)."
        )
        open_crit = (
            "EITHER: (a) flags.closed is false and gripper_state is 'closed' or 'mid' (Phase 1: MUST open before lowering "
            "or closing), OR (b) flags.picked and flags.closed are true AND place_ready is true so the object is resting "
            "on the desk and must be released now (Phase 2, even if target is null or observation_valid is false)."
        )
        raise_crit = (
            "With open jaws and no held target: either the gripper is too close to the work surface, OR flags.placed is "
            "true and flags.retracted is false and place_verified is false so the open gripper must withdraw straight up clear of the standing object (Phase 3, even if target is null)."
        )
        done_crit = "Choose done only when place_verified is true after lifting, lowering, releasing upright, and retracting clear."
        hold_crit = (
            "Wait without moving ONLY when safety is not READY, calibration_valid is false, or in Phase 1 "
            "(flags.picked is false and contact_retract_available is false) when target is missing or uncertain. "
            "Choose hold when flags.placed and flags.retracted are true and place_verified is false. Do NOT choose hold when place_ready is true, when flags.picked and flags.closed are true, or when contact_retract_available is true."
        )
    else:
        next_instructions = (
            "You control a SO-101 robot arm with a parallel gripper. The state is computed from two calibrated cameras "
            "(plus IR): target 3D position, its grasp point (target.grasp_point_m, computed from the jaw geometry), "
            "gripper pinch-centre 3D position, error_mm (target minus gripper), grasp_error_mm (grasp point minus "
            "gripper), gripper_state, z_clamped_at_floor_limit, target_lift_visual_mm, flags, floor clearance and safety. "
            "Analyze the state and choose the single next move. Choose done only when lift_verified is true. "
            "While holding_target and flags.closed are true but lift_verified is false, choose lift, not done. "
            "When contact_retract_available is true, choose lift "
            "and answer holding_target true even if the eraser is temporarily hidden by the jaws. "
            "Otherwise choose hold whenever the target is missing, "
            "calibration/observation is invalid, or safety is not READY. When gripper_state is not open and flags.closed "
            "is false, open the gripper first. Use move_toward_target to align the open gripper to target.grasp_point_m "
            f"(grasp_error_mm). When gripper_state is open, grasp_error_mm xy_dist is {xy_phrase}, and {close_z_phrase}, "
            "choose close_gripper."
        )
        lower_crit = "The open gripper is already aligned over the target in xy (grasp_error_mm xy_dist is small) and well above it without z_clamped_at_floor_limit."
        open_crit = "The gripper is not open (gripper_state is 'closed' or 'mid') and not holding the target; open it before approaching or closing."
        raise_crit = "Only with open jaws and no held target: the gripper is too close to the work surface and should rise."
        done_crit = (
            "Choose done only when lift_verified is true, backed by target_lift_visual_mm and sufficient "
            "gripper_height_above_floor_mm. If the eraser is rising with the jaws but lift_verified is false, "
            "keep choosing lift."
        )
        hold_crit = "Wait without moving: uncertain observation, invalid calibration, or safety is not READY."
    return {
        "next_move": Choice(
            instructions=next_instructions + " Choose only actions listed in state.allowed_actions. "
            "lift maps to raise, fine_adjust maps to move_delta, and move_toward_target maps to move_to. "
            "If clear_view is allowed after retraction, choose clear_view to reveal the placement spot. "
            "Read z_clamped_at_floor_limit as context for the requested motion. Closing requires can_close=true.",
            criteria={
                "move_toward_target": "The open gripper is not yet at target.grasp_point_m (see grasp_error_mm for xy_dist and z_above_target); move toward target.grasp_point_m to align position and yaw.",
                "close_gripper": f"The gripper is open (gripper_state is 'open'), grasp_error_mm xy_dist is {xy_phrase}, and {close_z_phrase}, so closing now will grasp the target.",
                "open_gripper": open_crit,
                "lift": "If contact_retract_available is true, the jaws are in confirmed contact but hide the eraser; choose lift to withdraw vertically and reveal it. Otherwise the closed jaws hold the target (flags.closed is true and flags.picked is false); keep lifting until gripper_height_above_floor_mm is near full lift height high above the desk and target_lift_visual_mm confirms the target rose high off the surface.",
                "lower": lower_crit,
                "raise": raise_crit,
                "clear_view": "The completed vertical retract left a camera view obstructed. Request the guarded view-clear move.",
                "fine_adjust": "A small correction is needed (for example after a missed grasp or when the jaws are not straddling the target): choose the direction in the fine_adjust answer.",
                "hold": hold_crit,
                "done": done_crit,
            },
        ),
        "fine_adjust": Choice(
            instructions=(
                "If next_move is fine_adjust, choose the world-axis direction that moves the open gripper a small bounded "
                "step toward a better grasp (left=+y, right=-y, forward=+x, back=-x, up=+z, down=-z). Choose none otherwise."
            ),
            criteria={
                "left": "Move the gripper toward +y.",
                "right": "Move the gripper toward -y.",
                "forward": "Move the gripper toward +x.",
                "back": "Move the gripper toward -x.",
                "up": "Move the gripper toward +z.",
                "down": "Move the gripper toward -z.",
                "none": "No fine adjustment.",
            },
        ),
        "grasp_ready": Noul(
            "Are the open gripper jaws positioned around the target and does the controller report can_close=true?"
        ),
        "holding_target": Noul(
            "Is the target currently held between the closed gripper jaws (when flags.closed is true and grasp_error_mm xy_dist is small, closing the jaws may raise the wrist slightly before lifting, so answer true unless the target was knocked far away) or lifted off the work surface?"
        ),
        "alignment": Score(
            "How well is the gripper pinch centre aligned with the target for grasping?",
            [
                "Far away: the pinch centre is clearly far from the target.",
                "Slightly off: the pinch centre is near the target but visibly offset.",
                "Near: the pinch centre is close to the target in position.",
                "Close: the pinch centre is at the target but the height or jaw side is not right.",
                "Aligned: the open jaws straddle the target body at the right height to close.",
            ],
        ),
    }


def _truthy(answer):
    if answer is None:
        return False
    value = getattr(answer, "value", None)
    if isinstance(answer, dict):
        value = answer.get("value", answer.get("noul", answer.get("bool", answer.get("answer"))))
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        try:
            fval = float(value)
        except OverflowError:
            return False
        return math.isfinite(fval) and fval >= 0.5
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1")
    return False


class JevPolicy:

    def __init__(self, client, confidence_min=0.0):
        self.client = client
        if isinstance(confidence_min, bool) or not isinstance(confidence_min, (int, float)):
            raise ValueError("confidence_min must be a finite number in [0.0, 1.0]")
        try:
            cmin = float(confidence_min)
        except OverflowError as exc:
            raise ValueError("confidence_min must be a finite number in [0.0, 1.0]") from exc
        if not math.isfinite(cmin) or not (0.0 <= cmin <= 1.0):
            raise ValueError("confidence_min must be a finite number in [0.0, 1.0]")
        self.confidence_min = cmin

    def _hold(self, reason, oid, conf=0.0):
        return PolicyDecision("hold", conf, reason, oid)

    def decide(self, state, images=None):
        oid = state.get("observation_id")
        task_mode = state.get("task_mode", "pick_and_lift")
        flags = state.get("flags") or {}
        allowed = state.get("allowed_actions")
        if allowed is not None:
            if "clear_view" in allowed:
                if (state.get("phase") == "clear_placement_view" and flags.get("placed") is True
                        and flags.get("retracted") is True and flags.get("closed") is False
                        and state.get("gripper_state") == "open" and state.get("contact_estimated") is False):
                    return PolicyDecision("clear_view", 1.0, "placement_view_obstructed", oid)
                return self._hold("phase_action_refused", oid, 1.0)
            if "done" in allowed:
                verified = state.get("place_verified") if task_mode == "pick_and_place" else state.get("lift_verified")
                if verified is True:
                    return PolicyDecision("done", 1.0, "verified_completion", oid)
                return self._hold("verification_required", oid, 1.0)
            if allowed == ["hold"]:
                return self._hold(state.get("next_recovery") or "phase_blocked", oid, 1.0)
        if state.get("retract_stalled"):
            return self._hold("retract_no_progress", oid)
        if state.get("lower_block_reason") and not state.get("place_ready"):
            return self._hold(state["lower_block_reason"], oid)
        try:
            questions = build_jev_questions(task_mode, mode=state.get("mode", "mujoco"))
            if allowed is not None:
                mapped = {"lift": "raise", "fine_adjust": "move_delta", "move_toward_target": "move_to"}
                criteria = questions["next_move"]["criteria"]
                questions["next_move"]["criteria"] = {
                    choice: text for choice, text in criteria.items() if mapped.get(choice, choice) in allowed
                }
            answers, raw = self.client.ask(state, questions)
            nm = answers["next_move"]
        except Exception as exc:
            return self._hold(f"jev_error:{type(exc).__name__}", oid)
        raw_conf = nm.confidence
        conf = strict_finite_float(raw_conf)
        if conf is None or not (0.0 <= conf <= 1.0) or conf < self.confidence_min:
            return self._hold("low_confidence", oid, conf if conf is not None and 0.0 <= conf <= 1.0 else 0.0)
        raw_choice = nm.choice if nm.choice is not None else nm.value
        if not isinstance(raw_choice, str):
            return self._hold("invalid_action", oid, conf)
        choice = raw_choice.strip()
        action = {"lift": "raise", "fine_adjust": "move_delta", "move_toward_target": "move_to"}.get(choice, choice)
        if allowed is not None and action not in allowed:
            return self._hold(state.get("next_recovery") or "phase_action_refused", oid, conf)
        reason = ""
        if isinstance(raw, dict):
            raw_reason = raw.get("reason")
            reason = raw_reason if isinstance(raw_reason, str) else ""
        target = state.get("target") or {}
        if allowed is not None and (
            (flags.get("placed") and action in ("move_to", "move_delta", "lower", "close_gripper"))
            or (flags.get("closed") and action in ("move_to", "move_delta", "close_gripper"))
        ):
            return self._hold("phase_action_refused", oid, conf)
        if task_mode == "pick_and_place":
            if state.get("place_verified") is True and (state.get("floor") or {}).get("calibrated"):
                return PolicyDecision("done", conf, f"jev:{choice}:place_verified", oid)
            if flags.get("placed") and flags.get("retracted") and not state.get("place_verified"):
                return self._hold("place_verification_failed", oid, conf)
        elif (state.get("lift_verified") is True and state.get("holding_target") is True
                and flags.get("lifted") and (state.get("floor") or {}).get("calibrated")):
            return PolicyDecision("done", conf, f"jev:{choice}:lift_verified", oid)
        if (flags.get("closed") and not flags.get("picked")
                and state.get("contact_retract_available") is False and state.get("lift_verified") is False
                and state.get("holding_target") is not True):
            return self._hold(state.get("lift_block_reason") or "lift_unconfirmed", oid, conf)
        holding = bool(flags.get("closed") or (flags.get("picked") and not flags.get("placed")))
        if choice == "move_toward_target":
            if holding:
                return self._hold("grasped_motion_refused", oid, conf)
            gp = target.get("grasp_point_m")
            point = finite_vec3(target.get("xyz_m") if gp is None else gp)
            if point is None:
                return self._hold("target_missing", oid, conf)
            raw_yaw = target.get("yaw_deg")
            yaw_val = None if raw_yaw is None else strict_finite_float(raw_yaw)
            return PolicyDecision("move_to", conf, reason or "jev:move_toward_target", oid,
                                  xyz_m=point, yaw_deg=yaw_val)
        if choice == "fine_adjust":
            if holding:
                return self._hold("grasped_motion_refused", oid, conf)
            direction = answers.get("fine_adjust")
            axis = {"left": (0.0, 1.0, 0.0), "right": (0.0, -1.0, 0.0),
                    "forward": (1.0, 0.0, 0.0), "back": (-1.0, 0.0, 0.0),
                    "up": (0.0, 0.0, 1.0), "down": (0.0, 0.0, -1.0)}
            raw_dir = direction.choice if direction is not None else None
            chosen = raw_dir.strip() if isinstance(raw_dir, str) else ""
            if chosen not in axis:
                return self._hold("fine_adjust_direction_missing", oid, conf)
            clearance = state.get("clearance") or {}
            step_val = strict_finite_float(clearance.get("fine_step_m"))
            if step_val is None or step_val <= 0:
                return self._hold("fine_step_unavailable", oid, conf)
            dx, dy, dz = axis[chosen]
            return PolicyDecision("move_delta", conf, reason or f"jev:fine_adjust:{chosen}", oid,
                                  delta_m=(dx * step_val, dy * step_val, dz * step_val))
        if choice == "lower":
            return PolicyDecision("lower", conf, reason or "jev:lower", oid)
        if choice == "raise":
            if flags.get("closed"):
                if state.get("contact_retract_available") is True:
                    return PolicyDecision("raise", conf, reason or "jev:raise:contact_retract", oid)
                if state.get("holding_target") is False or not _truthy(answers.get("holding_target")):
                    return self._hold("jev_holding_target_false", oid, conf)
            return PolicyDecision("raise", conf, reason or "jev:raise", oid)
        if choice == "close_gripper":
            if state.get("can_close") is False or not _truthy(answers.get("grasp_ready")):
                return self._hold("jev_grasp_ready_false", oid, conf)
            return PolicyDecision("gripper", conf, reason or "jev:close_gripper", oid, gripper="close")
        if choice == "open_gripper":
            if task_mode == "pick_and_place" and flags.get("picked") and flags.get("closed") and not state.get("place_ready"):
                return self._hold("place_not_ready", oid, conf)
            return PolicyDecision("gripper", conf, reason or "jev:open_gripper", oid, gripper="open")
        if choice == "lift":
            if state.get("contact_retract_available") is True:
                return PolicyDecision("raise", conf, reason or "jev:lift:contact_retract", oid)
            if state.get("holding_target") is False or not _truthy(answers.get("holding_target")):
                return self._hold("jev_holding_target_false", oid, conf)
            return PolicyDecision("raise", conf, reason or "jev:lift", oid)
        if choice == "done":
            if task_mode == "pick_and_place":
                if not (state.get("floor") or {}).get("calibrated") or not state.get("place_verified"):
                    return self._hold("place_unverified", oid, conf)
            elif not (state.get("floor") or {}).get("calibrated") or not state.get("lift_verified"):
                return self._hold("lift_unverified", oid, conf)
            return PolicyDecision("done", conf, reason or "jev:done", oid)
        if choice == "hold":
            return PolicyDecision("hold", conf, reason or "jev:hold", oid)
        return self._hold(f"invalid_action:{choice!r}", oid, conf)


class MockGraspPolicy:

    def __init__(self, tolerance_mm=2.0, lift_height_mm=65.0, lift_done_mm=25.0, max_retries=2):
        self.tolerance_mm = float(tolerance_mm)
        self.lift_height_mm = float(lift_height_mm)
        self.lift_done_mm = float(lift_done_mm)
        self.max_retries = int(max_retries)
        self.calls = 0
        self._retries = 0
        self._last_xy_err = None
        self._stalled = 0

    def decide(self, state, images=None):
        self.calls += 1
        oid = state.get("observation_id")
        allowed = state.get("allowed_actions")
        if allowed is not None:
            if "done" in allowed:
                return PolicyDecision("done", 1.0, "verified_completion", oid)
            if "open_gripper" in allowed:
                return PolicyDecision("gripper", 0.9, state["phase"], oid, gripper="open")
            if "close_gripper" in allowed:
                return PolicyDecision("gripper", 0.9, "can_close", oid, gripper="close")
            if state.get("mode") == "dry_run" and "move_toward_target" in allowed:
                return PolicyDecision("move_toward_target", 0.9, state["phase"], oid)
            for action in ("raise", "clear_view", "move_toward_target", "lower"):
                if action in allowed:
                    return PolicyDecision(action, 0.9, state["phase"], oid)
            return PolicyDecision("hold", 0.9, state.get("next_recovery") or "phase_blocked", oid)
        if state.get("retract_stalled"):
            return PolicyDecision("hold", 1.0, "retract_no_progress", oid)
        if state.get("lower_block_reason") and not state.get("place_ready"):
            return PolicyDecision("hold", 1.0, state["lower_block_reason"], oid)
        target = state.get("target")
        err = state.get("error_mm")
        flags = state.get("flags") or {}
        if state.get("task_mode") == "pick_and_place" and flags.get("picked"):
            if flags.get("placed") and not flags.get("closed"):
                if state.get("place_verified") and (state.get("floor") or {}).get("calibrated"):
                    return PolicyDecision("done", 0.95, "target placed upright and cleared", oid)
                if flags.get("retracted"):
                    return PolicyDecision("hold", 0.9, "place_unverified", oid)
                return PolicyDecision("raise", 0.9, "retract vertically after placement", oid)
            if flags.get("closed"):
                if state.get("place_ready"):
                    return PolicyDecision("gripper", 0.9, "open gripper to release object upright", oid, gripper="open")
                return PolicyDecision("lower", 0.9, "lower held object back onto work surface", oid)
        if state.get("contact_retract_available"):
            return PolicyDecision("raise", 0.9, "retract vertically with confirmed jaw contact", oid)
        if target is None or err is None:
            return PolicyDecision("hold", 0.9, "no target", oid)
        gs = state.get("gripper_state")
        lift_visual = float(state.get("target_lift_visual_mm", 0.0) or 0.0)
        if flags.get("lifted"):
            height = state.get("gripper_height_above_floor_mm") or 0.0
            if float(height) < self.lift_height_mm:
                return PolicyDecision("raise", 0.9, "continue lifting", oid)
            kind = (target or {}).get("kind")
            if kind in ("pen", "object"):
                lifted_ok = lift_visual >= self.lift_done_mm
            else:
                lifted_ok = float((err or {}).get("z_above_target", 0.0) or 0.0) >= self.lift_done_mm
            if lifted_ok and state.get("lift_verified") and (state.get("floor") or {}).get("calibrated"):
                return PolicyDecision("done", 0.95, "target lifted clear of the surface", oid)
            if state.get("holding_target") and float(height) < self.lift_height_mm + 20.0:
                return PolicyDecision("raise", 0.9, "continue lifting while verifying contact", oid)
            if self._retries >= self.max_retries:
                return PolicyDecision("hold", 0.9, "target not lifted after retries", oid)
            self._retries += 1
            return PolicyDecision("gripper", 0.9, "grasp missed; open and retry", oid, gripper="open")
        if flags.get("closed"):
            return PolicyDecision("raise", 0.9, "lift the grasped target", oid)
        if gs != "open":
            return PolicyDecision("gripper", 0.9, "open gripper before approach", oid, gripper="open")
        gp = target.get("grasp_point_m")
        point = target.get("xyz_m") if gp is None else gp
        gerr = state.get("grasp_error_mm") or err
        xy_ok = abs(float(gerr.get("xy_dist", 0.0))) <= self.tolerance_mm
        z_ok = abs(float(gerr.get("z_above_target", 0.0))) <= self.tolerance_mm
        last = state.get("last_command") or {}
        res = last.get("result") or {}
        if res.get("outcome") == "unreachable" or (
            res.get("position_error_mm") is not None
            and float(res.get("position_error_mm")) > 3.0 * self.tolerance_mm
        ):
            return PolicyDecision("hold", 0.9, "target unreachable from the current pose", oid)
        xy_err = abs(float(gerr.get("xy_dist", 0.0)))
        if xy_err > self.tolerance_mm and self._last_xy_err is not None:
            self._stalled = self._stalled + 1 if (self._last_xy_err - xy_err) < 0.2 else 0
        else:
            self._stalled = 0
        self._last_xy_err = xy_err
        if self._stalled >= 3:
            return PolicyDecision("hold", 0.9, "no progress toward target", oid)
        clamped = bool(state.get("z_clamped_at_floor_limit"))
        if not xy_ok or (not z_ok and not clamped):
            return PolicyDecision("move_toward_target", 0.9, "move toward target grasp point", oid)
        return PolicyDecision("gripper", 0.9, "jaws around target; close", oid, gripper="close")

from __future__ import annotations

import copy
import math

import numpy as np

import so101_gui as g
from domain.types import JOINTS, REST_JOINT_DEG
from safety.governor import STOPPED_STATES, cruise_limit_deg_s

CONTACT_ERR_DEG = 3.0
CONTACT_DURATION_S = 0.8
CONTACT_WINDOW_S = 2.0
CONTACT_DURATION_SIM_S = 0.5
CONTACT_WINDOW_SIM_S = 0.5
CONTACT_PROGRESS_DEG = 0.1
STALL_TICKS = 20
SETTLE_TOL_DEG = 0.35
TARGET_EPS_DEG = 0.05
GRIP_UNLOADED_ERROR_DEG = math.ceil(2.5 * g.TPD) / g.TPD
TICK_S = 0.02


class RigSimMixin:
    def simulate_path(self, *, relative_deltas=None, targets_deg=None, max_ticks=None, synchronized=False,
                      start_deg=None):
        with self.io_lock:
            if self.estopped or self.governor.operator_hold or (start_deg is None and not self.arm.anchor):
                return None
            try:
                start_state = dict(start_deg) if start_deg is not None else self.present_deg()
            except Exception:
                return None
            live = self.governor
            arm = self.arm
            clone_arm = copy.copy(arm)
            for name in ("anchor", "present", "cmd", "goal", "speed", "limits", "temps"):
                setattr(clone_arm, name, dict(getattr(arm, name) or {}))
            clone_arm.bus = None
            clone_arm.power_off = lambda *a, **k: True
            now = [float(live.clock())]
            gov = copy.deepcopy(live, {id(arm): clone_arm, id(live.clock): lambda: now[0]})
            if not clone_arm.anchor or start_deg is not None:
                goal_ticks = {j: g.REST[j] + (start_state[j] - REST_JOINT_DEG[j]) * g.TPD for j in JOINTS}
                if not clone_arm.anchor:
                    clone_arm.anchor = dict(arm.present)
                    clone_arm._compute_limits()
                clone_arm.state = "on"
                clone_arm.present = dict(goal_ticks)
                clone_arm.cmd = dict(goal_ticks)
                clone_arm.goal = dict(goal_ticks)
                gov._initialized = False
            anchor_deg = self.ticks_to_deg(clone_arm.anchor)
        path = [dict(start_state)]
        if relative_deltas is not None:
            ok = gov.request_relative_step_deg(dict(relative_deltas), reject_saturation=True)
        else:
            requested = {j: float(value) - anchor_deg[j] for j, value in (targets_deg or {}).items() if j in JOINTS}
            ok = gov.request_targets_deg(requested, reject_saturation=True)
            if ok and any(not math.isclose(gov._target[j], want, abs_tol=0.5 / g.TPD)
                          for j, want in requested.items()):
                return None
        if not ok:
            return None
        if synchronized:
            gov.coordinate_targets()
        dt = self.sim_dt
        ordered_joints = tuple(JOINTS)
        path_coords = [np.asarray([start_state[j] for j in ordered_joints])]
        if max_ticks is None:
            cfg = gov.cfg
            cruise = min(cfg.max_step_deg / dt, cruise_limit_deg_s(cfg))
            travel = max(abs(gov._target[j] - gov._cmd[j]) for j in cfg.active_joints)
            ramp_time = 2.0 * cruise / cfg.a_max_deg_s2
            max_ticks = math.ceil((travel / cruise + ramp_time) / dt) + math.ceil(1.0 / dt)
        for _ in range(int(max_ticks)):
            if self.estopped:
                return None
            now[0] += dt
            if gov._camera_ok is not None:
                gov._camera_at = now[0]
            tel = gov.step(dt)
            if tel.state in STOPPED_STATES or tel.state == "SHUTDOWN":
                return None
            for j in JOINTS:
                pos = float(clone_arm.anchor[j]) + float(tel.governed_deg.get(j, 0.0)) * g.TPD
                clone_arm.present[j] = pos
                clone_arm.cmd[j] = pos
            state = {j: anchor_deg[j] + float(tel.governed_deg.get(j, 0.0)) for j in JOINTS}
            if any(not math.isfinite(v) for v in state.values()):
                return None
            coords = np.asarray([state[j] for j in ordered_joints])
            if len(path_coords) >= 2:
                a, b = path_coords[-2:]
                segment = coords - a
                longest = int(np.argmax(np.abs(segment)))
                if abs(segment[longest]) > 0.0:
                    ratio = (b[longest] - a[longest]) / segment[longest]
                    if 0.0 <= ratio <= 1.0 and np.max(np.abs(a + ratio * segment - b)) <= 1e-10:
                        path[-1], path_coords[-1] = state, coords
                    else:
                        path.append(state)
                        path_coords.append(coords)
            else:
                path.append(state)
                path_coords.append(coords)
            if tel.state == "READY" and all(
                abs(float(tel.target_deg.get(j, 0.0)) - float(tel.governed_deg.get(j, 0.0))) <= 1e-6
                for j in JOINTS
            ):
                return path
        return None

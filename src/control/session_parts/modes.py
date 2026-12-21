from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from control.rig import GRIP_UNLOADED_ERROR_DEG

OBSERVATION_MAX_AGE_S = 1.0
REAL_RETRACT_MAX_M = 0.070


@dataclass(frozen=True)
class SessionMode:
    name: str
    is_real: bool = False
    is_mujoco: bool = False
    is_dry_run: bool = False
    obs_max_age_s: float = OBSERVATION_MAX_AGE_S
    policy_max_wait_s: float = 6.0
    retract_max_m: float = 0.060
    eraser_min_grasp_h_m: float = 0.012
    eraser_close_margin_m: float = 0.022
    pose_tol_deg: float = 0.25
    xy_tol_default_m: float = 0.003

    def xy_tol_m(self, rectangular):
        return 0.002 if rectangular else self.xy_tol_default_m

    def grip_load_unreadable_default(self):
        return False

    def grip_load_threshold(self, gripper_contact):
        return 1.5

    def allows_unloaded_open(self, session):
        return False

    def sensorless_real(self, session):
        return False

    def place_ready(self, session, obs):
        return False

    def verify_place(self, session, obs):
        return False


class RealSessionMode(SessionMode):
    def __init__(self):
        super().__init__(
            name="real",
            is_real=True,
            obs_max_age_s=3.5,
            policy_max_wait_s=20.0,
            retract_max_m=REAL_RETRACT_MAX_M,
            eraser_min_grasp_h_m=0.018,
            eraser_close_margin_m=0.036,
            pose_tol_deg=0.5,
            xy_tol_default_m=0.012,
        )

    def xy_tol_m(self, rectangular):
        return self.xy_tol_default_m

    def grip_load_unreadable_default(self):
        return True

    def grip_load_threshold(self, gripper_contact):
        return 1.5 if gripper_contact else GRIP_UNLOADED_ERROR_DEG

    def allows_unloaded_open(self, session):
        return session._grip_load_readable() and not session._has_encoder_grip_load()

    def sensorless_real(self, session):
        return session.support_reader is None

    def place_ready(self, session, obs):
        if session.support_reader is None and obs.support is None:
            return session._real_sensorless_place_ready(obs)
        if not session._at_place_pose(obs.q_deg, sensorless=False):
            return False
        return session._real_place_supported(obs, 0.005)

    def verify_place(self, session, obs):
        if session._has_encoder_grip_load():
            return False
        has_support = session.support_reader is not None or obs.support is not None
        if (session._drag_consumed or not has_support) and not session._real_frame_fresh_for_place(obs):
            return False
        if not has_support and session._place_offset_active():
            if session._pickup_orig_boxes:
                spot = session._inspect_pickup_desk_spot()
                if spot is not None and spot["still_on_desk"]:
                    return False
            return True
        if session._pickup_orig_boxes or not has_support:
            spot = session._inspect_pickup_desk_spot()
            if spot is None:
                return False
            if not spot["upright"]:
                if has_support or not (spot["still_on_desk"] or spot["cam1"]["occupied"]):
                    return False
            label = session._picked_label or session.target_spec.label or ""
            if (not has_support and label.casefold() == "eraser"
                    and session._pickup_shape is not None and not spot["stereo_shape_verified"]):
                return False
        if has_support:
            return session._real_place_supported(obs, 0.008)
        if obs.target is not None:
            if (not session._target_geometry_valid(obs.target)
                    or session._pickup_pinch_xyz_m is None
                    or session._initial_object_z_m is None):
                return False
            if np.linalg.norm(np.asarray(obs.target.xyz_m[:2]) - session._pickup_pinch_xyz_m[:2]) > 0.025:
                return False
            if float(obs.target.xyz_m[2]) > float(session._initial_object_z_m) + 0.010:
                return False
        return True


class MujocoSessionMode(SessionMode):
    def __init__(self):
        super().__init__(
            name="mujoco",
            is_mujoco=True,
        )

    def allows_unloaded_open(self, session):
        return not session._has_encoder_grip_load()

    def place_ready(self, session, obs):
        if not session._at_place_pose(obs.q_deg, sensorless=False):
            return False
        if (session.support_reader is not None or obs.support is not None) and not session._real_place_supported(obs, 0.005):
            return False
        if session.mujoco_env is not None:
            return session._sim_place_supported(session.mujoco_env.metrics(), 0.004)
        return False

    def verify_place(self, session, obs):
        if session.mujoco_env is None:
            return False
        if (session.support_reader is not None or obs.support is not None) and not session._real_place_supported(obs, 0.008):
            return False
        metrics = session.mujoco_env.metrics()
        spot = session._inspect_pickup_desk_spot()
        return bool(
            spot and spot["upright"] and not session.mujoco_env.gripper_object_contact()
            and session._sim_place_supported(metrics, 0.005)
        )


class DryRunSessionMode(SessionMode):
    def __init__(self):
        super().__init__(
            name="dry_run",
            is_dry_run=True,
        )

    def place_ready(self, session, obs):
        if not session._at_place_pose(obs.q_deg, sensorless=False):
            return False
        if (session.support_reader is not None or obs.support is not None) and not session._real_place_supported(obs, 0.005):
            return False
        return True


def make_session_mode(mode):
    if mode == "real":
        return RealSessionMode()
    if mode == "mujoco":
        return MujocoSessionMode()
    return DryRunSessionMode()

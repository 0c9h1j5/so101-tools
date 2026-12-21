from __future__ import annotations

from dataclasses import replace
import math
import os
import threading
import time

import numpy as np

from control.rig import ArmRig, SETTLE_TOL_DEG
from control.session_parts.modes import make_session_mode
from domain.config import DEFAULT_OUT_DIR
from domain.types import FloorEstimate, GraspFlags, TargetSpec
from safety.clearance import FloorGuard, synchronize_floor_clearance, clearance_limits_to_servo
from vision.joint_markers import OnlineExtrinsicRefiner, validate_joint_drift_px
from vision.calibration_types import SO101Kinematics
from vision.markerless import MarkerlessArmTracker
from vision.geometry import ensure_projection_matrix

SAFE_TEMP_MAX = 55.0
RELEASE_LOAD_LIMIT_N = 0.02
MAX_TARGET_REPROJ_PX = 12.0
MAX_DRIFT_PX = 15.0
CLOSE_ENCLOSURE_MARGIN_M = 0.004
CLOSE_SQUEEZE_MAX_AGE_S = 5.0
CLOSE_SQUEEZE_MAX_TRAVEL_DEG = 7.0

from control.session_parts import (
    SessionCommandsMixin,
    SessionDragMixin,
    SessionEvidenceMixin,
    SessionObservationMixin,
    SessionPlacementMixin,
    SessionPolicyFlowMixin,
    SessionRecoveryMixin,
    SessionViewsMixin,
)

class GraspSession(
    SessionObservationMixin,
    SessionEvidenceMixin,
    SessionDragMixin,
    SessionViewsMixin,
    SessionPlacementMixin,
    SessionPolicyFlowMixin,
    SessionCommandsMixin,
    SessionRecoveryMixin,
):
    def __init__(
        self,
        rig: ArmRig,
        *,
        mode,
        target_spec=None,
        policy=None,
        policy_name="none",
        tracker=None,
        p_cam0=None,
        p_cam1=None,
        p_ir=None,
        ir_calibration_accepted=False,
        floor_guard=None,
        clearance_config=None,
        camera=None,
        ir_source=None,
        require_ir=False,
        mujoco_env=None,
        mujoco_cams=("side_cam", "top_cam"),
        detector=None,
        out_dir=None,
        clock=time.monotonic,
        max_steps=16,
        step_deg=3.0,
        max_joint_drift_px=MAX_DRIFT_PX,
        marker_mode="markerless",
        auto_floor_from_target=False,
        allow_image_upload=False,
        min_confidence=0.0,
        calibration_metrics=None,
        expected_frame_sizes=None,
        robot_model=None,
        joint_zero_offsets_deg=None,
        place_after_lift=False,
        place_offset_xy_m=(0.0, 0.0),
        logger=None,
        support_reader=None,
        policy_timeout_s=None,
        drag_max_age_s=None,
        droop_reserve_deg=2.4,
    ):
        self.rig = rig
        self.mode = mode
        self.target_spec = target_spec or TargetSpec()
        self.policy = policy
        self.policy_name = policy_name
        self.tracker = tracker
        self.p_cam0 = ensure_projection_matrix(p_cam0) if p_cam0 is not None else None
        self.p_cam1 = ensure_projection_matrix(p_cam1) if p_cam1 is not None else None
        self.p_ir = ensure_projection_matrix(p_ir) if p_ir is not None else None
        self.ir_calibration_accepted = ir_calibration_accepted is True
        self.floor_guard = floor_guard if floor_guard is not None else FloorGuard(None)
        self.clearance_config = clearance_config
        self.camera = camera
        self.ir_source = ir_source
        self.require_ir = bool(require_ir)
        self.mujoco_env = mujoco_env
        self.mujoco_cams = tuple(mujoco_cams)
        self.detector = detector
        self.out_dir = os.fspath(out_dir or DEFAULT_OUT_DIR)
        self.clock = time.monotonic if clock is None else clock
        self.max_steps = int(max_steps)
        self.step_deg = float(step_deg)
        self.max_joint_drift_px = validate_joint_drift_px(max_joint_drift_px)
        self.marker_mode = str(marker_mode)
        self.auto_floor_from_target = bool(auto_floor_from_target)
        self.allow_image_upload = bool(allow_image_upload)
        self.min_confidence = float(min_confidence)
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence must be finite and in [0, 1]")
        self.calibration_metrics = dict(calibration_metrics or {})
        self.expected_frame_sizes = {k: tuple(int(x) for x in v) for k, v in (expected_frame_sizes or {}).items()}
        self.robot_model = robot_model or SO101Kinematics.model
        if joint_zero_offsets_deg:
            self.robot_model = replace(self.robot_model, joint_offset_deg=dict(joint_zero_offsets_deg))
        self.floor_guard = FloorGuard(self.floor_guard.floor, self.floor_guard.policy, robot_model=self.robot_model)
        self.place_after_lift = bool(place_after_lift)
        self.place_offset_xy_m = (float(place_offset_xy_m[0]), float(place_offset_xy_m[1]))
        self.logger = logger
        self.policy_timeout_s = None if policy_timeout_s is None else float(policy_timeout_s)
        self.drag_max_age_s = float(drag_max_age_s if drag_max_age_s is not None else (300.0 if mode == "mujoco" else 30.0))
        self.droop_reserve_deg = float(droop_reserve_deg)

        self.markerless = MarkerlessArmTracker()
        self._extrinsic_refiner = (
            OnlineExtrinsicRefiner(self.p_cam0, self.p_cam1)
            if self.p_cam0 is not None and self.p_cam1 is not None
            else None
        )
        self._online_refinement_mode = {}
        self.flags = GraspFlags()
        self.target_override = None
        self.operator_drag_target = None
        self._drag_boxes = {}
        self._drag_ref_sizes = {}
        self._live_track_boxes = {}
        self._live_track_misses = {"cam0": 0, "cam1": 0}
        self._live_track_target = None
        self._live_track_base_z_m = None
        self._live_shape_offset = np.zeros(3)
        self._live_track_lift_mm = 0.0
        self._pickup_orig_boxes = {}
        self._pickup_ref_info = {}
        self._last_desk_spot = None
        self._desk_spot_key = None
        self._desk_spot_frames = None
        self._last_desk_frames = None
        self._desk_frames_at = None
        self._desk_action_at = None
        self._desk_pickup_position = None
        self._pickup_shape = None
        self._desk_candidate = None
        self._standby_xy = None
        self._retracted_z_m = None
        self._retracted_xy = None
        self._view_clear_plan = None
        self._drag_desk_ref_info = {}
        self._drag_created_t_mono = None
        self._drag_frame_seq = None
        self._drag_pending = None
        self._drag_confirmed_at = None
        self._drag_generation = 0
        self._selection_id = 0
        self._calibration_version = 0
        self._drag_calibration_version = None
        self._tracked_pair = None
        self._drag_authorized = None
        self._drag_outlines = None
        self._drag_stereo_reference = None
        self._preview_pair_cache = {}
        self._pinned_preview_pair = None
        self._pose_snapshot = None
        self._drag_expired_latch = False
        self._consumed_drag_stamps = {}
        self._preview_seq = 0
        self._last_capture_pair = None
        self._last_observed_pair = None
        self._drag_consumed = False
        self._grasp_uncertain = False
        self._releasing_for_place = False
        self._picked_label = None
        self._pickup_id = None
        self.support_reader = support_reader
        self.history = []
        self._step_idx = 0
        self._obs_seq = 0
        self._done = False
        self._closed = False
        self._shutdown_requested = False
        self._shutdown_in_progress = False
        self._tick_thread = None
        self._tick_stop = threading.Event()
        self.lock = threading.RLock()
        self._stop_lock = threading.Lock()
        self._observe_lock = threading.Lock()
        self._motion_lock = threading.RLock()
        self._stop_epoch = 0
        self._last_obs = None
        self._obs_view_cache = {}
        self._last_tracker_obs = None
        self._last_frames = None
        self._last_frames_t = None
        self._captured_frames = None
        self._last_frames_seq = 0
        self._last_lift_visual_mm = 0.0
        self._last_drift_err_px = None
        self._last_markerless_pair = None
        self._last_ir_frame = None
        self._last_target_info = {}
        self._target_radius = None
        self._target_opening_deg = None
        self._held_offset = None
        self._close_pinch_z_m = None
        self._pickup_pinch_xyz_m = None
        self._pickup_yaw_deg = None
        self._place_release_xyz_m = None
        self._place_release_yaw_deg = None
        self._lift_stalled_steps = 0
        self._lower_stalled_steps = 0
        self._vertical_block = None
        self._pickup_pitch_deg = None
        self._place_release_pitch_deg = None
        self._retract_stalled_steps = 0
        self._retract_stalled = False
        self._initial_object_z_m = None
        self._obs_log_path = os.path.join(self.out_dir, "observations.jsonl")
        self._last_decision = None
        self._last_outcome = None
        self._last_command = None
        self.last_clearance_verdict = None
        self.last_error = None
        self._last_tick_t = None

        self.clearance_config = self._floor_clearance(self.floor_guard.floor, self.clearance_config)
        self._mode_strategy = make_session_mode(self.mode)

    def _floor_clearance(self, floor, config):
        coherent = synchronize_floor_clearance(floor, config, joint_limits_deg=self._servo_joint_limits())
        return clearance_limits_to_servo(coherent, self.robot_model)

    def _obs_max_age_s(self):
        return self._mode_strategy.obs_max_age_s

    def _policy_max_wait_s(self):
        if self.policy_timeout_s is not None and math.isfinite(self.policy_timeout_s) and self.policy_timeout_s > 0.0:
            return float(self.policy_timeout_s)
        return self._mode_strategy.policy_max_wait_s

    def bump_epoch(self):
        with self.rig._cancel_lock:
            self._stop_epoch += 1
            return self._stop_epoch

    def request_auto_stop(self):
        with self.rig._cancel_lock:
            self._stop_epoch += 1
            gov = self.rig.governor
            if (self.rig.arm.state == "on" and (gov.state == "TRACKING" or gov.has_pending_target
                                                or self.rig.feedback_error_deg() > SETTLE_TOL_DEG)):
                self.rig._request_motion_stop_locked(True)

    def _servo_joint_limits(self):
        return {
            j: self.robot_model.servo_limits_for(j, float(lo), float(hi))
            for j, (lo, hi) in self.robot_model.joint_limits_deg.items()
        }

    @property
    def calibration_valid(self):
        if self.target_spec.kind == "xyz":
            return True
        return self.p_cam0 is not None and self.p_cam1 is not None and self.tracker is not None

    def set_floor(self, floor: FloorEstimate | None, clearance_config=None):
        with self._motion_lock, self.lock:
            previous = self.clearance_config
            if clearance_config is None and previous is not None and floor is not None and floor.calibrated:
                old_floor = previous["floor_plane"]
                desk = previous["desk_plane"]
                clearance_config = dict(previous, floor_plane=None, desk_plane=None if desk == old_floor else desk)
            validated = self._floor_clearance(floor, clearance_config)
            self.bump_epoch()
            self.floor_guard = FloorGuard(floor, self.floor_guard.policy, robot_model=self.robot_model)
            self.clearance_config = validated

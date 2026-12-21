from __future__ import annotations

from datetime import datetime, timezone


from safety.clearance import build_clearance_config, clearance_config_to_dict
from vision.calibration_site import SiteCalibration
from vision.calibration_types import SO101Kinematics, kinematic_model_from_calibration

FLOOR_PROBE_IK_TOL_M = 0.003
PROBE_STEP_DEG = 0.5
PROBE_TORQUE_LIMIT = 450
UNMEASURED_DESK_CEILING_M = 0.025
_PROBE_JOINTS = ("shoulder_lift", "elbow_flex", "wrist_flex")


from control.camera_sweep import (
    AUTO_SWEEP_WAYPOINTS_M,
    REAL_SWEEP_JOINT_POSES_DEG,
    CameraSweepMixin,
)
from control.floor_probe import (
    FLOOR_PROBE_IK_TOL_M,
    PROBE_STEP_DEG,
    PROBE_TORQUE_LIMIT,
    UNMEASURED_DESK_CEILING_M,
    FloorProbeMixin,
    _PROBE_JOINTS,
)

class AutoCalibrator(CameraSweepMixin, FloorProbeMixin):
    def __init__(self, rig, capture_frames, *, mode, waypoints=None, step_deg=3.0,
                 max_reproj_px=8.0, max_triang_mm=12.0, logger=None, ir_capture=None,
                 include_start_pose=True, marker_frames=3, marker_frame_interval_s=0.12, marker_stable_px=2.0,
                 robot_model=None, desk_ceiling_m=None, marker_mode=None):
        self.rig = rig
        self.robot_model = robot_model or SO101Kinematics.model
        self._has_seed = robot_model is not None or mode == "mujoco"
        self.capture_frames = capture_frames
        self.ir_capture = ir_capture
        self.ir_calibration = None
        self.last_frames = None
        self.last_samples = None
        self.mode = mode
        self.marker_mode = ("aruco" if self.mode == "real" else "auto") if marker_mode is None else str(marker_mode)
        default_ceiling = UNMEASURED_DESK_CEILING_M if mode == "real" else 0.0
        self.desk_ceiling_m = default_ceiling if desk_ceiling_m is None else max(default_ceiling, desk_ceiling_m)
        self.floor_probe_joints_deg = []
        self.waypoints = list(waypoints or (REAL_SWEEP_JOINT_POSES_DEG if self.mode == "real" else AUTO_SWEEP_WAYPOINTS_M))
        self.step_deg = float(step_deg)
        self.max_reproj_px = float(max_reproj_px)
        self.max_triang_mm = float(max_triang_mm)
        self.logger = logger or (lambda msg: None)
        self.include_start_pose = bool(include_start_pose)
        self.marker_frames = max(1, int(marker_frames))
        self.marker_frame_interval_s = float(marker_frame_interval_s)
        self.marker_stable_px = float(marker_stable_px)
        self.capture_shapes = None
        self.reached_waypoints = 0
        self.skipped_waypoints = []
        self.marker_filter_report = None
        self.holdout_report = None
        self.placement_report = None
        self.diagnostic_overlay_path = None

    def _check_estop(self):
        if getattr(self.rig, "estopped", False):
            raise RuntimeError("ESTOP: calibration cancelled")
        if self.rig.governor.operator_hold:
            raise RuntimeError("operator HOLD: calibration paused")

    def park(self):
        rest = self._rest_goal()
        try:
            if self._guarded_move(rest, "park", synchronized=True):
                return True
        except Exception:
            pass
        try:
            present = self.rig.present_deg()
            mid = dict(present)
            mid["shoulder_pan"] = rest["shoulder_pan"]
            mid["wrist_roll"] = rest["wrist_roll"]
            self._guarded_move(mid, "park_center_pan", synchronized=True)
            return bool(self._guarded_move(rest, "park_finish", synchronized=True))
        except Exception:
            return False

    def run(self, *, cam0_index=0, cam0_name="cam0", cam1_index=1, cam1_name="cam1", backend="DSHOW",
            cam0_stable_id="", cam1_stable_id="",
            target=None, probe_floor=True, probe_xy_m=None, observe_target=None):
        dual = self.sweep_camera_calibration(
            cam0_index=cam0_index, cam0_name=cam0_name, cam1_index=cam1_index, cam1_name=cam1_name,
            backend=backend, cam0_stable_id=cam0_stable_id, cam1_stable_id=cam1_stable_id,
        )
        self._check_estop()
        self.robot_model = kinematic_model_from_calibration(dual, base=self.robot_model)
        if not self.park():
            self._check_estop()
            raise RuntimeError("calibration could not return to rest")
        floor = None
        if probe_floor:
            target = observe_target(dual) if observe_target is not None else target
            avoid = None if target is None else (float(target.xyz_m[0]), float(target.xyz_m[1]))
            floor = self.probe_floor(xy_m=probe_xy_m, avoid_xy=avoid)
        self._check_estop()
        clearance = None
        if floor is not None and floor.calibrated:
            clearance = clearance_config_to_dict(build_clearance_config(floor, joint_limits_frame="physical"))
        return SiteCalibration(
            dual_cam=dual,
            floor=None if floor is None else floor.to_dict(),
            clearance=clearance,
            ir=self.ir_calibration,
            created_at=datetime.now(timezone.utc).isoformat(),
        )

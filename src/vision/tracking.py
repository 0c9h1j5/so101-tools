from vision.geometry import ensure_projection_matrix
from vision.tracking_parts import DeskTrackerMixin, LiftTrackerMixin, ObserveTrackerMixin


class DualCamVisionTracker(DeskTrackerMixin, LiftTrackerMixin, ObserveTrackerMixin):
    def __init__(self, p_side, p_top, max_reproj_px=8.0):
        self.p_side = ensure_projection_matrix(p_side)
        self.p_top = ensure_projection_matrix(p_top)
        self.max_reproj_px = float(max_reproj_px)
        self.initial_pen_z_m = None
        self.locked_pen_3d_m = None
        self._last_stereo_t = None
        self._last_capture_t = None
        self._last_mono_t = None
        self._approach_stereo_t = None
        self._desk_anchor = None
        self._desk_anchor_t = None
        self._object_confirmed_t = None
        self._approach_stereo_error = None
        self._approach_outlines = None
        self._box_pose_confirmed = False
        self._box_dims_m = None
        self._box_ink_ratio = {}
        self._search_prior_3d_m = None
        self._relocation = None
        self.locked_pen_yaw_deg = 0.0
        self.locked_pen_width_m = 0.0
        self.locked_pen_length_m = 0.0

    def reset_lock(self):
        self.initial_pen_z_m = None
        self.locked_pen_3d_m = None
        self._last_stereo_t = None
        self._last_capture_t = None
        self._last_mono_t = None
        self._approach_stereo_t = None
        self._desk_anchor = None
        self._desk_anchor_t = None
        self._object_confirmed_t = None
        self._approach_stereo_error = None
        self._approach_outlines = None
        self._box_pose_confirmed = False
        self._box_dims_m = None
        self._box_ink_ratio = {}
        self._search_prior_3d_m = None
        self._relocation = None
        self.locked_pen_yaw_deg = 0.0
        self.locked_pen_width_m = 0.0
        self.locked_pen_length_m = 0.0

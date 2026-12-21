from __future__ import annotations

import json
import math
from functools import cached_property
from itertools import product
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np

from domain.types import JOINT_LIMITS_DEG, REST_JOINT_DEG


ZERO_JOINT_OFFSETS_DEG = {
    "shoulder_pan": 0.0,
    "shoulder_lift": 0.0,
    "elbow_flex": 0.0,
    "wrist_flex": 0.0,
    "wrist_roll": 0.0,
}

DEFAULT_JOINT_SIGNS = {
    "shoulder_pan": 1.0,
    "shoulder_lift": 1.0,
    "elbow_flex": 1.0,
    "wrist_flex": 1.0,
    "wrist_roll": 1.0,
}

JOINT_OFFSET_KEYS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)

LINK_MARKER_BOX_M = {
    "base": ((-0.08, -0.08, -0.06), (0.08, 0.08, 0.06)),
    "ua": ((-0.07, -0.07, -0.03), (0.07, 0.07, 0.145)),
    "fa": ((-0.07, -0.07, -0.03), (0.07, 0.07, 0.165)),
    "wr": ((-0.07, -0.07, -0.03), (0.07, 0.07, 0.06)),
    "roll": ((-0.06, -0.06, -0.03), (0.06, 0.06, 0.12)),
    "jaw": ((-0.06, -0.06, -0.03), (0.06, 0.06, 0.10)),
}


DEFAULT_MARKER_FRAMES = {
    "marker_shoulder": "ua",
    "marker_elbow": "fa",
    "marker_wrist": "wr",
    "marker_roll": "roll",
    "marker_fixed_jaw": "roll",
    "marker_moving_jaw": "jaw",
}

MARKER_ORDER = (
    "marker_shoulder",
    "marker_elbow",
    "marker_wrist",
    "marker_roll",
    "marker_fixed_jaw",
    "marker_moving_jaw",
)

IK_POSITION_TOL_M = 1e-4
IK_PITCH_TOL_DEG = 0.2
IK_PITCH_WEIGHT = 0.2
IK_MAX_ITERATIONS = 60
IK_GRID_STEPS = 25


def _wrap_deg(angle):
    return (float(angle) + 180.0) % 360.0 - 180.0


def _rz(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _ry(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


_BOX_SIGNS = np.array(list(product((-1.0, 1.0), repeat=3)))
_FIXED_PAD = _BOX_SIGNS * (0.0025, 0.009, 0.0185)
_MOVING_PAD = (_BOX_SIGNS * (0.0025, 0.009, 0.0205)) @ _ry(math.radians(5.0)).T


@dataclass(frozen=True)
class RobotModel:
    base_z_m: float = 0.032
    shoulder_x_m: float = 0.0
    shoulder_z_m: float = 0.053
    upper_arm_m: float = 0.115
    forearm_m: float = 0.135
    wrist_m: float = 0.030

    pinch_local_m: tuple = (-0.001, 0.0, 0.051)
    tip_local_m: tuple = (0.001, 0.0, 0.057)
    yellow_tip_local_m: tuple = (-0.0075, 0.0, 0.046)
    jaw_pivot_local_m: tuple = (-0.014, 0.0, 0.010)
    fixed_jaw_tip_local_m: tuple = (0.0055, 0.0, 0.054)
    fixed_pad_inner_local_m: tuple = (0.002, 0.0, 0.0365)
    moving_pad_inner_local_m: tuple = (0.004, 0.0, 0.0285)

    moving_jaw_tip_local_m: tuple = (0.0085, 0.0, 0.044)
    yellow_jaw_center_local_m: tuple = (0.006, 0.0, 0.030)

    marker_shoulder_local_m: tuple = (0.0, -0.031, 0.006)
    marker_elbow_local_m: tuple = (0.0, -0.025, 0.006)
    marker_wrist_local_m: tuple = (0.0, -0.021, 0.006)
    marker_roll_local_m: tuple = (0.0, -0.018, 0.006)
    marker_fixed_jaw_local_m: tuple = (0.011, -0.009, 0.048)
    marker_moving_jaw_local_m: tuple = (0.0065, -0.009, 0.038)

    joint_limits_deg: dict = None
    rest_joint_deg: dict = None
    joint_offset_deg: dict = None
    joint_sign: dict = None
    marker_frames: dict = None

    def __post_init__(self):
        offsets = dict(ZERO_JOINT_OFFSETS_DEG)
        offsets.update({k: float(v) for k, v in (self.joint_offset_deg or {}).items()})
        object.__setattr__(self, "joint_offset_deg", offsets)
        signs = dict(DEFAULT_JOINT_SIGNS)
        signs.update({k: (-1.0 if float(v) < 0.0 else 1.0) for k, v in (self.joint_sign or {}).items()})
        object.__setattr__(self, "joint_sign", signs)
        frames = dict(DEFAULT_MARKER_FRAMES)
        frames.update(self.marker_frames or {})
        object.__setattr__(self, "marker_frames", frames)
        if self.joint_limits_deg is None:
            object.__setattr__(self, "joint_limits_deg", dict(JOINT_LIMITS_DEG))
        if self.rest_joint_deg is None:
            object.__setattr__(self, "rest_joint_deg", dict(REST_JOINT_DEG))

    def physical_deg_of(self, joint, servo_val):
        s = float(self.joint_sign.get(joint, 1.0))
        o = float(self.joint_offset_deg.get(joint, 0.0))
        return s * float(servo_val) + o

    def servo_deg_of(self, joint, phys_val):
        s = float(self.joint_sign.get(joint, 1.0))
        o = float(self.joint_offset_deg.get(joint, 0.0))
        return (float(phys_val) - o) * s

    def servo_limits_for(self, joint, lo_phys, hi_phys):
        a = self.servo_deg_of(joint, lo_phys)
        b = self.servo_deg_of(joint, hi_phys)
        return (min(a, b), max(a, b))

    def physical_limits_for(self, joint, lo_servo, hi_servo):
        a = self.physical_deg_of(joint, lo_servo)
        b = self.physical_deg_of(joint, hi_servo)
        return (min(a, b), max(a, b))

    def link_frames(self, q_deg):
        def angle(key):
            return math.radians(self.physical_deg_of(key, q_deg.get(key, 0.0)))

        q0, q1, q2, q3, q4 = (angle(k) for k in JOINT_OFFSET_KEYS)
        q5 = math.radians(float(q_deg.get("gripper", 0.0)))
        p_base = np.array([0.0, 0.0, self.base_z_m], dtype=float)
        r = _rz(q0)
        p = p_base + r @ np.array([self.shoulder_x_m, 0.0, self.shoulder_z_m], dtype=float)
        r = r @ _ry(q1)
        p_ua, r_ua = p, r
        p = p + r @ np.array([0.0, 0.0, self.upper_arm_m], dtype=float)
        r = r @ _ry(math.pi / 2.0 + q2)
        p_fa, r_fa = p, r
        p = p + r @ np.array([0.0, 0.0, self.forearm_m], dtype=float)
        r = r @ _ry(q3)
        p_wr, r_wr = p, r
        p = p + r @ np.array([0.0, 0.0, self.wrist_m], dtype=float)
        r = r @ _rz(q4)
        p_roll, r_roll = p, r
        p_jaw = p_roll + r_roll @ np.asarray(self.jaw_pivot_local_m, dtype=float)
        r_jaw = r_roll @ _ry(-q5)
        return {
            "base": (p_base, np.eye(3)),
            "ua": (p_ua, r_ua),
            "fa": (p_fa, r_fa),
            "wr": (p_wr, r_wr),
            "roll": (p_roll, r_roll),
            "jaw": (p_jaw, r_jaw),
        }

    def _point(self, q_deg, local_key, frame="roll"):
        frames = self.link_frames(q_deg)
        p, r = frames[frame]
        local = np.asarray(getattr(self, local_key), dtype=float)
        return p + r @ local

    def fk_pinch_center(self, q_deg):
        return self._point(q_deg, "pinch_local_m")

    def fk_yellow_tip(self, q_deg):
        return self._point(q_deg, "yellow_tip_local_m")

    def fk_gripper_tip(self, q_deg):
        return self._point(q_deg, "tip_local_m")

    def fk_yellow_jaw_center(self, q_deg):
        return self._point(q_deg, "yellow_jaw_center_local_m", frame="jaw")

    def fk_gripper_axis(self, q_deg):
        frames = self.link_frames(q_deg)
        axis = frames["roll"][1] @ np.array([0.0, 1.0, 0.0], dtype=float)
        norm = float(np.linalg.norm(axis))
        return axis / norm if norm > 1e-9 else np.array([0.0, 1.0, 0.0], dtype=float)

    def fk_jaw_tips(self, q_deg):
        return {
            "fixed_tip": self._point(q_deg, "fixed_jaw_tip_local_m"),
            "moving_tip": self._point(q_deg, "moving_jaw_tip_local_m", frame="jaw"),
        }

    def tool_points(self, q_deg, *, full_jaw_sweep=False, jaw_range_deg=None, normal_xyz=(0.0, 0.0, 1.0)):
        frames = self.link_frames(q_deg)
        p, r = frames["roll"]
        pivot, jaw = frames["jaw"]
        yield "pinch_center", p + r @ self.pinch_local_m
        yield "yellow_tip", p + r @ self.yellow_tip_local_m
        yield "gripper_tip", p + r @ self.tip_local_m
        yield "fixed_tip", p + r @ self.fixed_jaw_tip_local_m
        yield "moving_tip", pivot + jaw @ self.moving_jaw_tip_local_m
        fixed = _FIXED_PAD + self.fixed_pad_inner_local_m + (0.0025, 0.0, 0.0)
        moving = _MOVING_PAD + self.moving_pad_inner_local_m + (0.0025, 0.0, 0.0)
        for point in fixed @ r.T + p:
            yield "fixed_pad", point
        for point in moving @ jaw.T + pivot:
            yield "moving_pad", point
        if full_jaw_sweep or jaw_range_deg is not None:
            corners = np.vstack((moving, self.moving_jaw_tip_local_m))
            normal = np.asarray(normal_xyz, dtype=float)
            nx, ny, nz = normal @ r
            lo, hi = sorted(math.radians(v) for v in (jaw_range_deg or (0.0, 360.0)))
            for x, y, z in corners:
                a, b = nx * x + nz * z, nz * x - nx * z
                minimum_angle = math.atan2(b, a) + math.pi
                candidate = minimum_angle + math.tau * math.ceil((lo - minimum_angle) / math.tau)
                if candidate <= hi:
                    yield "moving_pad", pivot + r @ _ry(-candidate) @ (x, y, z)
            for q5 in (lo, hi):
                for point in corners @ (r @ _ry(-q5)).T + pivot:
                    yield "moving_pad", point

    def tool_vertical_error_m(self, q_deg, joint_error_deg, jaw_range_deg):
        frames = self.link_frames(q_deg)
        vertical = np.array([0.0, 0.0, 1.0])
        slope = 0.0
        for frame, axis in (("ua", 1), ("fa", 1), ("wr", 1), ("roll", 2)):
            origin, rotation = frames[frame]
            normal = np.cross(vertical, rotation[:, axis])
            slope += max(
                abs(float(normal @ (point - origin)))
                for direction in (normal, -normal)
                for _, point in self.tool_points(q_deg, jaw_range_deg=jaw_range_deg, normal_xyz=direction)
            )
        reach = (self.upper_arm_m + self.forearm_m + self.wrist_m + math.hypot(*self.jaw_pivot_local_m)
                 + max(math.hypot(*p) for _, p in self.tool_points(q_deg)))
        error = math.radians(float(joint_error_deg))
        return slope * error + reach * (4.0 * error) ** 2 / 2.0

    def tool_plane_lower_bound_m(self, q_deg, plane, joint_offsets_deg, jaw_range_deg, shoulder_reserve_deg=0.0):
        frames = self.link_frames(q_deg)
        normal = np.asarray(plane.normal_xyz)
        points = np.asarray([point for _, point in self.tool_points(q_deg, jaw_range_deg=jaw_range_deg,
                                                                   normal_xyz=normal)])
        lower = (points - plane.point_m) @ normal
        total = 0.0
        for joint, frame, axis in (("shoulder_pan", "base", 2), ("shoulder_lift", "ua", 1),
                                   ("elbow_flex", "fa", 1), ("wrist_flex", "wr", 1),
                                   ("wrist_roll", "roll", 2)):
            origin, rotation = frames[frame]
            derivative = (points - origin) @ np.cross(normal, rotation[:, axis]) * self.joint_sign[joint]
            lo, hi = (math.radians(v) for v in joint_offsets_deg.get(joint, (0.0, 0.0)))
            reserve = math.radians(shoulder_reserve_deg) if joint == "shoulder_lift" else 0.0
            lower -= abs(derivative) * reserve
            lower += np.minimum(derivative * lo, derivative * hi)
            total += max(abs(lo), abs(hi)) + reserve
        reach = (self.upper_arm_m + self.forearm_m + self.wrist_m + math.hypot(self.shoulder_x_m, self.shoulder_z_m)
                 + math.hypot(*self.jaw_pivot_local_m) + float(np.linalg.norm(points - frames["roll"][0], axis=1).max()))
        coupling = 0.0
        if jaw_range_deg is not None:
            jaw_reach = float(np.linalg.norm(points - frames["jaw"][0], axis=1).max())
            coupling = jaw_reach * math.radians(abs(jaw_range_deg[1] - jaw_range_deg[0])) * total
        return float(lower.min()) - reach * total ** 2 / 2.0 - coupling

    def marker_local_bounds(self, name, frame):
        bounds = np.asarray(LINK_MARKER_BOX_M[frame], dtype=float)
        if name not in ("marker_fixed_jaw", "marker_moving_jaw"):
            return bounds
        if (self.wrist_m > DEFAULT_ROBOT_MODEL.wrist_m + 0.005
                or abs(self.shoulder_x_m - DEFAULT_ROBOT_MODEL.shoulder_x_m) > 1e-6
                or self.fixed_jaw_tip_local_m != DEFAULT_ROBOT_MODEL.fixed_jaw_tip_local_m):
            return bounds[0].copy(), bounds[1].copy()
        nominal = DEFAULT_ROBOT_MODEL
        frames = nominal.link_frames(REST_JOINT_DEG)
        housing = DEFAULT_MARKER_FRAMES[name]
        origin, axes = frames[frame]
        housing_origin, rotation = frames[housing]
        center = axes.T @ (housing_origin + rotation @ getattr(nominal, name + "_local_m") - origin)
        tip = nominal.fixed_jaw_tip_local_m if name == "marker_fixed_jaw" else nominal.moving_jaw_tip_local_m
        housing_limit = np.array([tip[0], tip[1], tip[2] + 0.005])
        distal = axes.T @ (housing_origin + rotation @ housing_limit - origin)
        lower = np.maximum(bounds[0], center - 0.012)
        upper = np.minimum(bounds[1], center + 0.012)
        lower[1] = max(bounds[0][1], -0.040)
        upper[1] = min(bounds[1][1], 0.040)
        upper[2] = min(upper[2], distal[2])
        return lower, upper

    def marker_offset_plausible(self, name, frame, offset):
        if name not in DEFAULT_MARKER_FRAMES:
            return False
        try:
            lo, hi = self.marker_local_bounds(name, frame)
            local = np.asarray(offset, dtype=float)
        except (TypeError, ValueError, KeyError):
            return False
        return local.shape == (3,) and bool(np.all((lo <= local) & (local <= hi)))

    @cached_property
    def bounded_marker_names(self):
        return frozenset(name for name in MARKER_ORDER if self.marker_offset_plausible(
            name, self.marker_frames[name], getattr(self, name + "_local_m")
        ))

    def fk_markers(self, q_deg):
        frames = self.link_frames(q_deg)
        out = {}
        for name in MARKER_ORDER:
            p, r = frames[self.marker_frames[name]]
            out[name] = p + r @ np.asarray(getattr(self, name + "_local_m"), dtype=float)
        return out

    def jaw_gap_m(self, angle_deg):
        fixed_x = float(self.fixed_pad_inner_local_m[0])
        pivot_x = float(self.jaw_pivot_local_m[0])
        x, _, z = self.moving_pad_inner_local_m
        angle = math.radians(angle_deg)
        return fixed_x - pivot_x - x * math.cos(angle) + z * math.sin(angle)

    def gripper_angle_for_width(self, width_m, close_deg, open_deg):
        lo, hi = float(close_deg), float(open_deg)
        if self.jaw_gap_m(lo) >= width_m:
            return lo
        if self.jaw_gap_m(hi) <= width_m:
            return hi
        for _ in range(32):
            mid = (lo + hi) / 2.0
            if self.jaw_gap_m(mid) < width_m:
                lo = mid
            else:
                hi = mid
        return hi

    def fk_grasp_offset(self, q_deg, object_radius_m, close_deg=None, open_deg=None):
        if close_deg is None:
            close_deg = float(self.joint_limits_deg["gripper"][0])
        if open_deg is None:
            open_deg = float(self.joint_limits_deg["gripper"][1])
        frames = self.link_frames(q_deg)
        r_gr = frames["roll"][1]
        fixed_inner = np.asarray(self.fixed_pad_inner_local_m, dtype=float)
        pivot = np.asarray(self.jaw_pivot_local_m, dtype=float)
        pad_inner = np.asarray(self.moving_pad_inner_local_m, dtype=float)

        def moving_inner(q5_deg):
            a = math.radians(q5_deg)
            c, sn = math.cos(a), math.sin(a)
            x = pad_inner[0] * c - pad_inner[2] * sn
            z = pad_inner[0] * sn + pad_inner[2] * c
            return pivot + np.array([x, 0.0, z], dtype=float)

        q5 = self.gripper_angle_for_width(2.0 * float(object_radius_m), close_deg, open_deg)
        axis = moving_inner(q5) - fixed_inner
        norm = float(np.linalg.norm(axis))
        axis = axis / norm if norm > 1e-9 else np.array([-1.0, 0.0, 0.0], dtype=float)
        center_local = fixed_inner + float(object_radius_m) * axis
        pinch_local = np.asarray(self.pinch_local_m, dtype=float)
        return r_gr @ (center_local - pinch_local)

    def pitch_deg(self, q_deg):
        pan = self.physical_deg_of("shoulder_pan", q_deg.get("shoulder_pan", 0.0))
        frames = self.link_frames(q_deg)
        axis = frames["roll"][1] @ np.array([0.0, 0.0, 1.0], dtype=float)
        pa = math.radians(pan)
        radial = axis[0] * math.cos(pa) + axis[1] * math.sin(pa)
        return math.degrees(math.atan2(float(radial), float(axis[2])))

    def world_yaw_deg(self, q_deg):
        axis = self.fk_gripper_axis(q_deg)
        if math.hypot(float(axis[0]), float(axis[1])) > 1e-6:
            return math.degrees(math.atan2(-float(axis[0]), float(axis[1])))
        pan = self.physical_deg_of("shoulder_pan", q_deg.get("shoulder_pan", 0.0))
        roll = self.physical_deg_of("wrist_roll", q_deg.get("wrist_roll", 0.0))
        return _wrap_deg(pan - roll)

    def physical_model(self):
        if (all(abs(float(self.joint_offset_deg.get(k, 0.0))) < 1e-12 for k in JOINT_OFFSET_KEYS)
                and all(float(self.joint_sign.get(k, 1.0)) > 0.0 for k in JOINT_OFFSET_KEYS)):
            return self
        return replace(self, joint_offset_deg=dict(ZERO_JOINT_OFFSETS_DEG), joint_sign=dict(DEFAULT_JOINT_SIGNS))

    def fk_grasp_offset_physical(self, q_physical_deg, object_radius_m, close_deg=None, open_deg=None):
        return self.physical_model().fk_grasp_offset(
            q_physical_deg, object_radius_m, close_deg=close_deg, open_deg=open_deg
        )

    def to_physical_deg(self, q_servo_deg):
        return {j: self.physical_deg_of(j, v) for j, v in q_servo_deg.items()}

    def to_servo_deg(self, q_physical_deg):
        return {j: self.servo_deg_of(j, v) for j, v in q_physical_deg.items()}

    def ik_position_error_m(self, target_xyz_m, q_deg):
        p = self.fk_pinch_center(q_deg)
        t = np.asarray([float(v) for v in target_xyz_m], dtype=float)
        return float(np.linalg.norm(p - t))

    def _planar_pinch(self, pan_deg, a1, a2, a3, a4=0.0):
        a1r, a12r = math.radians(a1), math.radians(a1 + a2)
        pitch = a1 + 90.0 + a2 + a3
        pr = math.radians(pitch)
        px, _, pz = self.pinch_local_m
        x_local = float(px) * math.cos(math.radians(a4))
        r = (self.shoulder_x_m
             + self.upper_arm_m * math.sin(a1r)
             + self.forearm_m * math.cos(a12r)
             + self.wrist_m * math.sin(pr)
             + x_local * math.cos(pr) + float(pz) * math.sin(pr))
        z = (self.base_z_m + self.shoulder_z_m
             + self.upper_arm_m * math.cos(a1r)
             - self.forearm_m * math.sin(a12r)
             + self.wrist_m * math.cos(pr)
             - x_local * math.sin(pr) + float(pz) * math.cos(pr))
        return r, z, pitch

    def _solve_body(self, target_r, target_z, pitch_deg, a_init, lo, hi, a4=0.0):
        a = np.clip(np.asarray(a_init, dtype=float), lo, hi)
        target_pitch = float(pitch_deg)
        tool_r, tool_z, _ = self._planar_pinch(0.0, 0.0, 0.0, target_pitch - 90.0, a4)
        r = float(target_r) - tool_r + self.forearm_m
        z = float(target_z) - tool_z + self.upper_arm_m
        l1, l2 = self.upper_arm_m, self.forearm_m
        cosine = (r * r + z * z - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
        exact = []
        if abs(cosine) <= 1.0:
            for elbow in (math.acos(cosine), -math.acos(cosine)):
                shoulder = math.atan2(r, z) - math.atan2(l2 * math.sin(elbow), l1 + l2 * cosine)
                body = np.array([
                    _wrap_deg(math.degrees(shoulder)),
                    _wrap_deg(math.degrees(elbow) - 90.0),
                    0.0,
                ])
                body[2] = _wrap_deg(target_pitch - 90.0 - body[0] - body[1])
                if np.all(body >= lo - 1e-9) and np.all(body <= hi + 1e-9):
                    exact.append(np.clip(body, lo, hi))
        if exact:
            a = min(exact, key=lambda body: np.linalg.norm(body - a))
            r, z, pitch = self._planar_pinch(0.0, *a, a4)
            return a, math.hypot(target_r - r, target_z - z), abs(_wrap_deg(target_pitch - pitch))
        eps = 0.1
        for _ in range(IK_MAX_ITERATIONS):
            r, z, pitch = self._planar_pinch(0.0, float(a[0]), float(a[1]), float(a[2]), a4)
            err_r = float(target_r) - r
            err_z = float(target_z) - z
            pitch_err = _wrap_deg(target_pitch - pitch)
            if math.hypot(err_r, err_z) < 1e-4 and abs(pitch_err) < 0.1:
                break
            err = np.array([err_r, err_z, math.radians(pitch_err) * IK_PITCH_WEIGHT], dtype=float)
            jac = np.zeros((3, 3), dtype=float)
            for k in range(3):
                ap = a.copy()
                step = eps
                if ap[k] + step <= hi[k]:
                    ap[k] += step
                else:
                    step = -eps
                    ap[k] += step
                rp, zp, pp = self._planar_pinch(0.0, float(ap[0]), float(ap[1]), float(ap[2]), a4)
                jac[0, k] = (rp - r) / step
                jac[1, k] = (zp - z) / step
                jac[2, k] = math.radians(_wrap_deg(pp - pitch)) / step * IK_PITCH_WEIGHT
            try:
                dq = jac.T @ np.linalg.solve(jac @ jac.T + (1e-6) * np.eye(3), err)
            except np.linalg.LinAlgError:
                break
            step = np.clip(dq, -30.0, 30.0)
            a = np.clip(a + step, lo, hi)
            if float(np.linalg.norm(step)) < 1e-4 and math.hypot(err_r, err_z) > 1e-3:
                break
        r, z, pitch = self._planar_pinch(0.0, float(a[0]), float(a[1]), float(a[2]), a4)
        pos_err = math.hypot(float(target_r) - r, float(target_z) - z)
        pitch_err = abs(_wrap_deg(target_pitch - pitch))
        return a, pos_err, pitch_err

    def _grid_seeds(self, target_r, target_z, pitch_deg, lo, hi, a4=0.0):
        best = None
        g1 = np.linspace(float(lo[0]), float(hi[0]), IK_GRID_STEPS)
        g2 = np.linspace(float(lo[1]), float(hi[1]), IK_GRID_STEPS)
        for a1 in g1:
            for a2 in g2:
                a3 = float(pitch_deg) - 90.0 - float(a1) - float(a2)
                if a3 < float(lo[2]) - 1e-9 or a3 > float(hi[2]) + 1e-9:
                    continue
                r, z, _ = self._planar_pinch(0.0, float(a1), float(a2), a3, a4)
                err = math.hypot(float(target_r) - r, float(target_z) - z)
                if best is None or err < best[0]:
                    best = (err, np.array([float(a1), float(a2), a3], dtype=float))
        return best

    def solve_ik_6dof(self, target_xyz_m, yaw_deg=None, pitch_deg=180.0, seed_deg=None, use_fallback=True):
        tx, ty, tz = (float(target_xyz_m[0]), float(target_xyz_m[1]), float(target_xyz_m[2]))
        q = dict(self.rest_joint_deg)
        if seed_deg is not None:
            for key in q:
                if key in seed_deg:
                    q[key] = float(seed_deg[key])
        limits = self.joint_limits_deg
        pan = math.degrees(math.atan2(ty, tx))
        pan_actual = float(np.clip(pan, *limits["shoulder_pan"]))
        q["shoulder_pan"] = self.servo_deg_of("shoulder_pan", pan_actual)
        seed_roll = self.physical_deg_of("wrist_roll", q.get("wrist_roll", 0.0))
        if yaw_deg is None:
            roll_actual = float(np.clip(seed_roll, *limits["wrist_roll"]))
        else:
            base = _wrap_deg(pan_actual - float(yaw_deg))
            candidates = [base + 180.0 * k for k in (-2, -1, 0, 1, 2)]
            candidates = [c for c in candidates if limits["wrist_roll"][0] - 1e-9 <= c <= limits["wrist_roll"][1] + 1e-9]
            if candidates:
                roll_actual = float(min(candidates, key=lambda c: (abs(c - seed_roll), abs(c))))
            else:
                roll_actual = float(np.clip(base, *limits["wrist_roll"]))
        q["wrist_roll"] = self.servo_deg_of("wrist_roll", roll_actual)
        joints = ("shoulder_lift", "elbow_flex", "wrist_flex")
        lo = np.array([float(limits[j][0]) for j in joints], dtype=float)
        hi = np.array([float(limits[j][1]) for j in joints], dtype=float)
        a_init = np.array([self.physical_deg_of(j, q[j]) for j in joints], dtype=float)
        target_r = tx * math.cos(math.radians(pan_actual)) + ty * math.sin(math.radians(pan_actual))
        a, pos_err, pitch_err = self._solve_body(target_r, tz, pitch_deg, a_init, lo, hi, roll_actual)
        if use_fallback and (pos_err > IK_POSITION_TOL_M or pitch_err > IK_PITCH_TOL_DEG):
            best = self._grid_seeds(target_r, tz, pitch_deg, lo, hi, roll_actual)
            seeds = [a_init]
            if best is not None:
                seeds.append(best[1])
            seeds.append(lo + 0.25 * (hi - lo))
            seeds.append(lo + 0.75 * (hi - lo))
            best_result = (pos_err + math.radians(pitch_err) * IK_PITCH_WEIGHT, a, pos_err, pitch_err)
            for seed in seeds:
                cand_a, cand_pos, cand_pitch = self._solve_body(target_r, tz, pitch_deg, seed, lo, hi, roll_actual)
                score = cand_pos + math.radians(cand_pitch) * IK_PITCH_WEIGHT
                if score < best_result[0]:
                    best_result = (score, cand_a, cand_pos, cand_pitch)
                if cand_pos < IK_POSITION_TOL_M and cand_pitch < IK_PITCH_TOL_DEG:
                    break
            _, a, _, _ = best_result
        for k, j in enumerate(joints):
            q[j] = self.servo_deg_of(j, float(a[k]))
        return q

    def is_reachable(self, target_xyz_m, yaw_deg=None, pitch_deg=180.0, tolerance_m=0.003, seed_deg=None,
                     use_fallback=True):
        q = self.solve_ik_6dof(target_xyz_m, yaw_deg=yaw_deg, pitch_deg=pitch_deg, seed_deg=seed_deg,
                               use_fallback=use_fallback)
        err = self.ik_position_error_m(target_xyz_m, q)
        pitch_err = abs(_wrap_deg(float(pitch_deg) - self.pitch_deg(q)))
        return bool(err <= float(tolerance_m) and pitch_err <= IK_PITCH_TOL_DEG), err, q


DEFAULT_ROBOT_MODEL = RobotModel()


def load_robot_model(path=None) -> RobotModel:
    if path is None:
        return DEFAULT_ROBOT_MODEL
    in_path = Path(path).expanduser()
    if not in_path.is_file():
        raise FileNotFoundError(f"robot model file not found: {in_path}")
    try:
        data = json.loads(in_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise ValueError(f"robot model unreadable: {in_path} ({exc})") from exc
    if not isinstance(data, dict):
        raise ValueError(f"robot model must be a JSON object: {in_path}")
    known = {f.name for f in fields(RobotModel)}
    overrides = {}
    for key, value in data.items():
        if key == "inherits":
            continue
        if key not in known:
            raise ValueError(f"robot model unknown field: {key}")
        if key.endswith("_local_m"):
            if not (isinstance(value, (list, tuple)) and len(value) == 3):
                raise ValueError(f"robot model field {key} must be [x, y, z]")
            overrides[key] = tuple(float(v) for v in value)
        elif key.endswith("_m"):
            overrides[key] = float(value)
        else:
            overrides[key] = value
    return replace(DEFAULT_ROBOT_MODEL, **overrides)

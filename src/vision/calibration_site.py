import json
import os
import tempfile
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from domain.types import FloorEstimate, JOINTS, is_finite_number
from safety.clearance import clearance_config_from_dict
from vision.calibration_types import (
    MIN_OBS_PER_CAMERA,
    MIN_POSES_PER_CAMERA,
    PLACEMENT_MAX_MEAN_REPROJ_PX,
    PLACEMENT_MAX_RAY_ANGLE_DEG,
    PLACEMENT_MAX_TAG_ASPECT,
    PLACEMENT_MIN_RAY_ANGLE_DEG,
    PLACEMENT_MIN_TAG_AREA_RATIO,
    PLACEMENT_MIN_TAG_SIDE_FRAC,
    DualCamCalibration,
    SO101Kinematics,
    _extract_uv,
    camera_calibration_digest,
    marker_world_points,
    validate_calibration,
)
from vision.geometry import ensure_projection_matrix, project_point


def _tag_foreshortening(entry):
    corners = entry.get("corners") if isinstance(entry, dict) else None
    if isinstance(corners, (list, tuple)) and len(corners) == 4:
        pts = np.asarray(corners, dtype=float)
        sides = [float(np.linalg.norm(pts[(k + 1) % 4] - pts[k])) for k in range(4)]
        short = min(sides)
        long = max(sides)
        if short > 1e-6:
            aspect = long / short
            x = pts[:, 0]
            y = pts[:, 1]
            area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
            mean_side = float(np.mean(sides))
            area_ratio = area / max(mean_side * mean_side, 1e-9)
            return aspect > PLACEMENT_MAX_TAG_ASPECT or area_ratio < PLACEMENT_MIN_TAG_AREA_RATIO
    return False


def placement_diagnostics(cal=None, samples=None, camera_sizes=None, errors_px=None, inlier_counts=None,
                          observation_counts=None):
    cameras = {}
    problems = []
    guidance = []
    sizes = camera_sizes or {}
    for cam in ("cam0", "cam1"):
        key = "markers_cam0" if cam == "cam0" else "markers_cam1"
        obs = 0
        poses = set()
        markers = set()
        edge_on = 0
        tiny = 0
        width = None
        if isinstance(sizes.get(cam), (list, tuple)) and len(sizes[cam]) >= 1:
            width = float(sizes[cam][0])
        if samples:
            for idx, item in enumerate(samples):
                entries = item.get(key) or {}
                for name, entry in entries.items():
                    if isinstance(entry, dict) and entry.get("uv") is not None:
                        obs += 1
                        poses.add(idx)
                        markers.add(name)
                        if _tag_foreshortening(entry):
                            edge_on += 1
                        side = entry.get("side_px")
                        if width and isinstance(side, (int, float)) and float(side) < PLACEMENT_MIN_TAG_SIDE_FRAC * width:
                            tiny += 1
        if observation_counts and cam in observation_counts:
            obs = int(observation_counts[cam])
        inlier = None
        if inlier_counts and cam in inlier_counts:
            inlier = int(inlier_counts[cam])
        elif cal is not None and getattr(cal, "inlier_counts", None):
            inlier = int((cal.inlier_counts or {}).get(cam, 0))
        mean_reproj = None
        if cal is not None:
            mean_reproj = float(getattr(cal, f"mean_reproj_err_px_{cam}", 0.0) or 0.0)
        elif errors_px and cam in errors_px and errors_px[cam]:
            mean_reproj = float(np.mean(errors_px[cam]))
        cam_problems = []
        cam_advice = []
        if obs < MIN_OBS_PER_CAMERA or len(poses) < MIN_POSES_PER_CAMERA or len(markers) < 2:
            msg = (f"{cam}: too few tag observations ({obs} observations over {len(poses)} poses, "
                   f"{len(markers)} distinct tags; need at least {MIN_OBS_PER_CAMERA} observations over "
                   f"{MIN_POSES_PER_CAMERA}+ poses and 2+ tags)")
            cam_problems.append(msg)
            cam_advice.append(f"Reposition {cam} so the arm and its tags stay fully in frame and visible "
                              f"through the sweep; move it closer or aim it at the workspace.")
        if edge_on > 0:
            cam_problems.append(f"{cam}: {edge_on} tag observations are strongly foreshortened (viewed edge-on)")
            cam_advice.append(f"Rotate or move {cam} so the tag faces are seen more front-on instead of at a grazing angle.")
        if tiny > 0:
            cam_problems.append(f"{cam}: {tiny} tag observations are too small in the frame")
            cam_advice.append(f"Move {cam} closer to the arm so the tags are large and sharp enough to detect reliably.")
        if inlier is not None and obs > 0 and inlier < max(MIN_OBS_PER_CAMERA, int(0.75 * obs)):
            cam_problems.append(f"{cam}: only {inlier}/{obs} tag observations fit the camera model")
            cam_advice.append(f"Reposition {cam} to reduce motion blur, occlusion and glare; keep every tag sharp and visible.")
        if mean_reproj is not None and mean_reproj > PLACEMENT_MAX_MEAN_REPROJ_PX:
            cam_problems.append(f"{cam}: mean reprojection error {mean_reproj:.1f}px is too high")
            cam_advice.append(f"Re-aim {cam} and avoid occlusion or reflective glare on the tags.")
        cameras[cam] = {
            "observations": obs,
            "poses": len(poses),
            "markers": len(markers),
            "inlier_count": inlier,
            "mean_reproj_px": mean_reproj,
            "edge_on_tags": edge_on,
            "tiny_tags": tiny,
            "problems": cam_problems,
            "advice": cam_advice,
        }
        problems.extend(cam_problems)
        guidance.extend(cam_advice)
    ray_angle = None if cal is None else float(getattr(cal, "ray_angle_deg", 0.0) or 0.0)
    geometry_warnings = []
    if ray_angle is not None and ray_angle > 0.0:
        findings = problems if not 15.0 <= ray_angle <= 165.0 else geometry_warnings
        if ray_angle < PLACEMENT_MIN_RAY_ANGLE_DEG:
            msg = (f"stereo ray angle {ray_angle:.1f} deg is too narrow: cam0 and cam1 view the workspace "
                   f"from nearly the same direction, so depth triangulation is weak")
            findings.append(msg)
            guidance.append("Move cam0 and cam1 farther apart around the workspace (roughly opposing or 60-120 deg "
                            "apart) so their viewing rays meet at a healthy angle.")
        elif ray_angle > PLACEMENT_MAX_RAY_ANGLE_DEG:
            msg = (f"stereo ray angle {ray_angle:.1f} deg is nearly collinear/opposite: cam0 and cam1 face each "
                   f"other too directly, so depth triangulation is weak")
            findings.append(msg)
            guidance.append("Bring cam0 and cam1 to a less opposed placement (roughly 60-120 deg apart) so both "
                            "cameras see the workspace from distinct useful directions.")
    return {
        "ok": not problems,
        "problems": problems,
        "warnings": geometry_warnings,
        "guidance": guidance,
        "cameras": cameras,
        "ray_angle_deg": ray_angle,
    }


def _diagnostic_hud_lines(cal, diagnostics):
    lines = []
    if cal is not None:
        lines.append(
            f"Multi-Joint Cal | used={cal.used_samples}/{cal.num_samples} | "
            f"cam0 reproj={cal.mean_reproj_err_px_cam0:.2f}px (max {cal.max_reproj_err_px_cam0:.2f}) | "
            f"cam1 reproj={cal.mean_reproj_err_px_cam1:.2f}px (max {cal.max_reproj_err_px_cam1:.2f})"
        )
        lines.append(
            f"3D triang err={cal.mean_triang_err_mm:.2f}mm (max {cal.max_triang_err_mm:.2f}mm) | "
            f"ray angle={float(getattr(cal, 'ray_angle_deg', 0.0) or 0.0):.1f} deg | green=detected red+=reprojected"
        )
    if diagnostics:
        for line in (diagnostics.get("guidance") or [])[:5]:
            lines.append("PLACEMENT: " + str(line))
        if not diagnostics.get("guidance"):
            lines.append("PLACEMENT: OK (cameras see enough front-on tags with a healthy stereo ray angle)")
    return lines


def _pad_to_height(img, height):
    if img.shape[0] == height:
        return img
    return cv2.copyMakeBorder(img, 0, height - img.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def _compose_with_hud(img0, img1, lines):
    height = max(img0.shape[0], img1.shape[0])
    combo = np.hstack([_pad_to_height(img0, height), _pad_to_height(img1, height)])
    bar_h = max(44, 18 * len(lines) + 10)
    cv2.rectangle(combo, (0, 0), (combo.shape[1], bar_h), (18, 22, 28), -1)
    for idx, text in enumerate(lines):
        y = 17 + idx * 18
        cv2.putText(combo, text[:180], (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (140, 255, 180) if idx < 2 else (255, 220, 120),
                    1, cv2.LINE_AA)
    return combo


def _draw_calibration_points(img0, img1, cal, waypoint_samples):
    p0 = ensure_projection_matrix(cal.p_cam0)
    p1 = ensure_projection_matrix(cal.p_cam1)
    for item in waypoint_samples or []:
        if getattr(cal, "marker_offsets_m", None):
            fk_map = marker_world_points(
                item["joint_deg"], cal.marker_offsets_m, cal.marker_frames, cal.joint_offset_deg, cal.joint_sign,
            )
        else:
            fk_map = item.get("markers_3d_m") or SO101Kinematics.fk_markers(item["joint_deg"])
        m0 = item.get("markers_cam0") or {}
        m1 = item.get("markers_cam1") or {}
        for img, p_mat, markers in ((img0, p0, m0), (img1, p1, m1)):
            for name, xyz in fk_map.items():
                uv = _extract_uv(markers.get(name))
                if uv is None:
                    continue
                du, dv = int(round(uv[0])), int(round(uv[1]))
                cv2.circle(img, (du, dv), 5, (0, 220, 0), 2)
                proj = project_point(p_mat, xyz)
                if proj is not None:
                    pu, pv = int(round(proj[0])), int(round(proj[1]))
                    cv2.drawMarker(img, (pu, pv), (0, 0, 255), cv2.MARKER_CROSS, 10, 1)
                    cv2.line(img, (du, dv), (pu, pv), (0, 200, 255), 1)


def render_calibration_overlay_multijoint(bgr_cam0, bgr_cam1, cal, waypoint_samples, diagnostics=None):
    img0 = np.asarray(bgr_cam0).copy()
    img1 = np.asarray(bgr_cam1).copy()
    _draw_calibration_points(img0, img1, cal, waypoint_samples)
    lines = _diagnostic_hud_lines(cal, diagnostics)
    return _compose_with_hud(img0, img1, lines)


def render_placement_diagnostic_overlay(bgr_cam0, bgr_cam1, diagnostics=None, cal=None, waypoint_samples=None):
    img0 = np.asarray(bgr_cam0).copy()
    img1 = np.asarray(bgr_cam1).copy()
    if cal is not None and waypoint_samples:
        _draw_calibration_points(img0, img1, cal, waypoint_samples)
    else:
        for item in (waypoint_samples or [])[-1:]:
            for img, key in ((img0, "markers_cam0"), (img1, "markers_cam1")):
                for name, entry in (item.get(key) or {}).items():
                    if isinstance(entry, dict) and entry.get("uv") is not None:
                        u, v = int(round(entry["uv"][0])), int(round(entry["uv"][1]))
                        cv2.circle(img, (u, v), 5, (0, 220, 0), 2)
    lines = _diagnostic_hud_lines(cal, diagnostics)
    return _compose_with_hud(img0, img1, lines)


def _validate_finite_matrix(mat, shape, label):
    if not isinstance(mat, (list, tuple)) or len(mat) != shape[0]:
        raise ValueError(f"{label} must be a finite {shape[0]}x{shape[1]} matrix")
    for row in mat:
        if not isinstance(row, (list, tuple)) or len(row) != shape[1]:
            raise ValueError(f"{label} must be a finite {shape[0]}x{shape[1]} matrix")
        for x in row:
            if not is_finite_number(x):
                raise ValueError(f"{label} must be a finite {shape[0]}x{shape[1]} matrix")


def _validate_ir_calibration(ir):
    if ir is None:
        return
    if not isinstance(ir, dict):
        raise ValueError("ir must be an object")
    allowed = {"p_ir", "h_rgb_to_ir", "source", "match", "init_match", "iou", "accepted"}
    unknown = ir.keys() - allowed
    if unknown:
        raise ValueError(f"unsupported ir fields: {sorted(unknown)}")
    if "accepted" not in ir or type(ir["accepted"]) is not bool:
        raise ValueError("ir.accepted must be a boolean")
    if "source" in ir:
        src = ir["source"]
        if not isinstance(src, str) or not src.strip():
            raise ValueError("ir.source must be a non-empty string")
    if ir["accepted"]:
        if ir.get("p_ir") is None:
            raise ValueError("ir.p_ir is required when ir.accepted is True")
        _validate_finite_matrix(ir["p_ir"], (3, 4), "ir.p_ir")
    elif ir.get("p_ir") is not None:
        _validate_finite_matrix(ir["p_ir"], (3, 4), "ir.p_ir")
    if ir.get("h_rgb_to_ir") is not None:
        _validate_finite_matrix(ir["h_rgb_to_ir"], (3, 3), "ir.h_rgb_to_ir")
    for key in ("match", "init_match", "iou"):
        if ir.get(key) is not None and not is_finite_number(ir[key]):
            raise ValueError(f"ir.{key} must be a finite number")


def _validate_floor_probe_joints(probes):
    if probes is None:
        return
    if not isinstance(probes, list):
        raise ValueError("floor_probe_joints_deg must be a list of joint angle objects")
    expected = set(JOINTS)
    for idx, item in enumerate(probes):
        if not isinstance(item, dict) or item.keys() != expected:
            raise ValueError(f"floor_probe_joints_deg[{idx}] must contain all joints")
        for j, v in item.items():
            if not is_finite_number(v):
                raise ValueError(f"floor_probe_joints_deg[{idx}][{j}] must be a finite number")


def _validate_optional_str(value, label):
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{label} must be a string or null")


@dataclass
class SiteCalibration:
    dual_cam: DualCamCalibration | None
    floor: dict | None
    clearance: dict | None
    ir: dict | None = None
    created_at: str = ""
    version: int = 1
    robot_digest: str | None = None
    floor_robot_digest: str | None = None
    floor_probe_joints_deg: list | None = None
    camera_digest: str | None = None

    def to_dict(self):
        data = {
            "version": self.version,
            "created_at": self.created_at or datetime.now(timezone.utc).isoformat(),
            "dual_cam": None if self.dual_cam is None else self.dual_cam.to_dict(),
            "floor": self.floor,
            "clearance": self.clearance,
            "ir": self.ir,
        }
        if self.version == 2:
            data.update(robot_digest=self.robot_digest, floor_robot_digest=self.floor_robot_digest,
                        floor_probe_joints_deg=self.floor_probe_joints_deg,
                        camera_digest=self.camera_digest)
        return data

    @property
    def live_grasp_ready(self):
        try:
            if not (
                type(self.version) is int and self.version == 2
                and self.dual_cam is not None and self.dual_cam.holdout_verified is True
                and self.dual_cam.cam0_stable_id and self.dual_cam.cam1_stable_id
                and self.dual_cam.cam0_size and self.dual_cam.cam1_size
                and isinstance(self.robot_digest, str) and bool(self.robot_digest)
                and isinstance(self.floor_robot_digest, str)
                and self.robot_digest == self.floor_robot_digest
                and isinstance(self.camera_digest, str) and bool(self.camera_digest)
                and isinstance(self.created_at, str)
                and isinstance(self.floor, dict)
            ):
                return False
            floor_est = FloorEstimate.from_dict(self.floor)
            if self.clearance is not None:
                clearance_config_from_dict(self.clearance)
            _validate_ir_calibration(self.ir)
            _validate_floor_probe_joints(self.floor_probe_joints_deg)
            if not floor_est.calibrated:
                return False
            if self.camera_digest != camera_calibration_digest(self.dual_cam):
                return False
            validate_calibration(self.dual_cam)
            return True
        except (ValueError, TypeError, OverflowError, KeyError, AttributeError):
            return False

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("site calibration must be an object")
        if "dual_cam" not in data and "p_cam0" in data:
            return cls(dual_cam=DualCamCalibration.from_dict(data), floor=None, clearance=None)
        version = data.get("version", 1)
        if "dual_cam" not in data or type(version) is not int or version not in (1, 2):
            raise ValueError("unsupported site calibration schema")
        unknown = data.keys() - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unsupported site calibration fields: {sorted(unknown)}")
        for key in ("floor", "clearance", "ir"):
            if data.get(key) is not None and not isinstance(data[key], dict):
                raise ValueError(f"{key} must be an object")
        if data.get("floor") is not None:
            FloorEstimate.from_dict(data["floor"])
        if data.get("clearance") is not None:
            clearance_config_from_dict(data["clearance"])
        _validate_ir_calibration(data.get("ir"))
        _validate_floor_probe_joints(data.get("floor_probe_joints_deg"))
        for str_key in ("robot_digest", "floor_robot_digest", "camera_digest", "created_at"):
            _validate_optional_str(data.get(str_key), str_key)
        dual = data.get("dual_cam")
        return cls(
            dual_cam=None if dual is None else DualCamCalibration.from_dict(dual),
            floor=data.get("floor"),
            clearance=data.get("clearance"),
            ir=data.get("ir"),
            created_at=data.get("created_at") or "",
            version=version,
            robot_digest=data.get("robot_digest"),
            floor_robot_digest=data.get("floor_robot_digest"),
            floor_probe_joints_deg=data.get("floor_probe_joints_deg"),
            camera_digest=data.get("camera_digest"),
        )

    def save(self, path):
        out = Path(path)
        if self.version == 2 and self.dual_cam is not None and not self.camera_digest:
            self.camera_digest = camera_calibration_digest(self.dual_cam)
        payload = json.dumps(self.to_dict(), indent=2, ensure_ascii=False, allow_nan=False)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=out.parent,
                                             prefix=f".{out.name}.", delete=False) as stream:
                tmp = Path(stream.name)
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, out)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
        return out

    @classmethod
    def load(cls, path):
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except RecursionError as exc:
            raise ValueError("site calibration JSON nesting too deep") from exc
        site = cls.from_dict(data)
        if site.dual_cam is not None:
            if site.camera_digest is not None and site.camera_digest != camera_calibration_digest(site.dual_cam):
                raise ValueError("camera calibration integrity digest mismatch")
            validate_calibration(site.dual_cam)
        elif site.camera_digest is not None:
            raise ValueError("camera calibration integrity digest mismatch")
        return site

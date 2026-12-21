from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import cv2
import numpy as np

import so101_gui as g
from control.rig import ArmRig, FilteredArm, SimClock
from control.session import GraspSession
from domain.types import FloorEstimate, JOINTS, STANDING_ERASER_SIZE_M, TargetSpec
from policy.jev import MockGraspPolicy
from safety.clearance import FloorGuard
from safety.governor import GovernorConfig, SafetyGovernor
from sim.mujoco_sim import MuJoCoBus, MuJoCoSimEnv, simulated_calibration
from vision.kinematics_math import compute_ray_angle_deg
from vision.camera_devices import CapturedFrame
from vision.geometry import ensure_projection_matrix, project_point
from vision.tracking import DualCamVisionTracker

TPD = g.TPD


class FaultyServoBus:

    def __init__(
        self,
        inner,
        *,
        deadband_deg=0.0,
        droop_deg=None,
        quantize_ticks=False,
        latency_s=0.0,
        write_fail_counts=None,
        write_refuse_mode="raise",
        read_fail_counts=None,
        temp_overrides=None,
        status_overrides=None,
        freeze_ticks=None,
        step_on_write_s=0.0,
    ):
        self.inner = inner
        self.deadband_deg = deadband_deg
        self.droop_deg = dict(droop_deg or {})
        self.quantize_ticks = bool(quantize_ticks)
        self.latency_s = float(latency_s)
        self.write_fail_counts = dict(write_fail_counts or {})
        self.write_refuse_mode = str(write_refuse_mode)
        self.read_fail_counts = dict(read_fail_counts or {})
        self.temp_overrides = dict(temp_overrides or {})
        self.status_overrides = dict(status_overrides or {})
        self.freeze_ticks = None if freeze_ticks is None else dict(freeze_ticks)
        self.step_on_write_s = float(step_on_write_s)
        self.read_count = 0
        self.write_count = 0
        self.read_log = []
        self.write_log = []
        self.on_read_hook = None
        self.on_write_hook = None
        self._lock = threading.RLock()
        self._applied_goal = {}

    @property
    def env(self):
        return self.inner.env

    @property
    def joints(self):
        return self.inner.joints

    @property
    def calibration(self):
        return self.inner.calibration

    @property
    def connected(self):
        return self.inner.connected

    @property
    def is_connected(self):
        return self.inner.is_connected

    @property
    def torque(self):
        return self.inner.torque

    def reset_counters(self):
        with self._lock:
            self.read_count = 0
            self.write_count = 0
            self.read_log.clear()
            self.write_log.clear()

    def _joint_deadband_ticks(self, motor):
        if isinstance(self.deadband_deg, dict):
            deg = float(self.deadband_deg.get(motor, 0.0))
        else:
            deg = float(self.deadband_deg)
        return max(0.0, deg * TPD)

    def _consume_fail(self, table, name):
        rem = table.get(name, 0)
        if rem is True:
            return True
        if isinstance(rem, int) and rem > 0:
            table[name] = rem - 1
            return True
        rem_all = table.get("*", 0)
        if rem_all is True:
            return True
        if isinstance(rem_all, int) and rem_all > 0:
            table["*"] = rem_all - 1
            return True
        return False

    def step(self, dt):
        self.inner.step(dt)

    def sync_read(self, name, motors=None, **kw):
        if self.latency_s > 0.0:
            time.sleep(self.latency_s)
        hook = self.on_read_hook
        if hook is not None:
            hook(name, motors)
        with self._lock:
            self.read_count += 1
            self.read_log.append((name, motors))
            if self._consume_fail(self.read_fail_counts, name):
                raise OSError(f"injected read failure on {name}")
            data = self.inner.sync_read(name, motors=motors, **kw)
            out = dict(data)
            if name == "Present_Position":
                for j in list(out):
                    if self.freeze_ticks is not None and j in self.freeze_ticks:
                        out[j] = int(self.freeze_ticks[j])
                        continue
                    val = float(out[j])
                    if self.torque and j in self.droop_deg:
                        val += float(self.droop_deg[j]) * TPD
                    if self.quantize_ticks:
                        val = float(int(round(val)))
                    out[j] = int(round(val))
            elif name == "Present_Temperature":
                for j, t in self.temp_overrides.items():
                    if j in out:
                        out[j] = int(t)
            elif name == "Status":
                for j, s in self.status_overrides.items():
                    if j in out:
                        out[j] = int(s)
            return out

    def read(self, name, motor, **kw):
        return self.sync_read(name, motor, **kw)[motor]

    def write(self, name, motor, value, **kw):
        if self.latency_s > 0.0:
            time.sleep(self.latency_s)
        hook = self.on_write_hook
        if hook is not None:
            hook(name, motor, value)
        with self._lock:
            self.write_count += 1
            self.write_log.append((name, motor, value))
            if self._consume_fail(self.write_fail_counts, name):
                if self.write_refuse_mode == "false":
                    return False
                raise OSError(f"injected write failure on {name}:{motor}")
            eff = value
            if name == "Goal_Position":
                eff_val = int(round(float(value))) if self.quantize_ticks else value
                db_ticks = self._joint_deadband_ticks(motor)
                if db_ticks > 0.0:
                    prev = self._applied_goal.get(motor)
                    if prev is None:
                        prev = float(self.inner.sync_read("Present_Position", motors=motor)[motor])
                    if abs(float(eff_val) - float(prev)) < db_ticks:
                        return True
                self._applied_goal[motor] = float(eff_val)
                eff = eff_val
            return self.inner.write(name, motor, eff, **kw)

    def sync_write(self, name, values, **kw):
        if self.latency_s > 0.0:
            time.sleep(self.latency_s)
        with self._lock:
            if self._consume_fail(self.write_fail_counts, name):
                self.write_count += 1
                self.write_log.append((name, "*", values))
                if self.write_refuse_mode == "false":
                    return False
                raise OSError(f"injected sync_write failure on {name}")
        items = values.items() if isinstance(values, dict) else ((j, values) for j in self.joints)
        ok = True
        for motor, value in items:
            res = self.write(name, motor, value, **kw)
            if res is False:
                ok = False
        if ok and name == "Goal_Position" and self.step_on_write_s > 0.0:
            self.inner.step(self.step_on_write_s)
        return ok

    def enable_torque(self, motors=None, **kw):
        with self._lock:
            if self._consume_fail(self.write_fail_counts, "Torque_Enable"):
                if self.write_refuse_mode == "false":
                    return False
                raise OSError("injected enable_torque failure")
            return self.inner.enable_torque(motors=motors, **kw)

    def disable_torque(self, motors=None, **kw):
        with self._lock:
            if self._consume_fail(self.write_fail_counts, "Disable_Torque"):
                raise OSError("injected disable_torque failure")
            return self.inner.disable_torque(motors=motors, **kw)

    def configure_motors(self, *args, **kw):
        return self.inner.configure_motors(*args, **kw)

    def read_calibration(self):
        return self.inner.read_calibration()

    def connect(self, *args, **kw):
        return self.inner.connect(*args, **kw)

    def disconnect(self, *args, **kw):
        return self.inner.disconnect(*args, **kw)

    def close(self):
        return self.inner.close()


class PerturbedDualCamera:

    def __init__(
        self,
        env,
        *,
        cams=("side_cam", "top_cam"),
        clock=time.monotonic,
        gamma=1.0,
        brightness_delta=0.0,
        noise_std=0.0,
        shadow_strength=0.0,
        distractors=None,
        resize_to=None,
        skew_s=0.0,
        stale_offset_s=0.0,
        drop_frames=0,
        single_cam_blank=None,
        camera_drift_px=None,
        seed=42,
    ):
        self.env = env
        self.cams = tuple(cams)
        self.clock = clock
        self.gamma = gamma
        self.brightness_delta = brightness_delta
        self.noise_std = float(noise_std)
        self.shadow_strength = float(shadow_strength)
        self.distractors = list(distractors or [])
        self.resize_to = dict(resize_to or {})
        self.skew_s = float(skew_s)
        self.stale_offset_s = float(stale_offset_s)
        self.drop_frames = drop_frames
        self.single_cam_blank = single_cam_blank
        self.camera_drift_px = dict(camera_drift_px or {})
        self.rng = np.random.default_rng(int(seed))
        self.healthy = True
        self.opened = True
        self.closed = False
        self._seq = 0
        self._last_samples = None
        self.slots = (
            SimpleNamespace(name="cam0", stable_id="SIM_CAM0", device_index=0, status="ready"),
            SimpleNamespace(name="cam1", stable_id="SIM_CAM1", device_index=1, status="ready"),
        )

    def open(self):
        self.opened = True
        return True

    def close(self):
        self.closed = True
        self.opened = False

    def is_healthy(self):
        return bool(self.healthy and self.opened and not self.closed)

    def _per_cam(self, value, idx):
        if isinstance(value, (tuple, list)) and len(value) == 2:
            return float(value[idx])
        return float(value)

    def _perturb(self, frame, idx):
        img = frame.copy()
        if self.single_cam_blank == idx:
            img[:] = 200
        if idx in self.camera_drift_px:
            dx, dy = self.camera_drift_px[idx]
            mat = np.float32([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]])
            img = cv2.warpAffine(img, mat, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        for cam_i, box, bgr in self.distractors:
            if int(cam_i) == idx:
                x1, y1, x2, y2 = [int(v) for v in box]
                cv2.rectangle(img, (x1, y1), (x2, y2), tuple(int(c) for c in bgr), -1)
        if self.shadow_strength > 0.0:
            h, w = img.shape[:2]
            grad = np.linspace(1.0 - self.shadow_strength, 1.0, w, dtype=np.float32)
            img = np.clip(img.astype(np.float32) * grad[None, :, None], 0.0, 255.0).astype(np.uint8)
        gam = self._per_cam(self.gamma, idx)
        if abs(gam - 1.0) > 1e-6:
            inv = 1.0 / max(0.05, gam)
            lut = np.array([min(255, max(0, int(round(((i / 255.0) ** inv) * 255.0)))) for i in range(256)], dtype=np.uint8)
            img = cv2.LUT(img, lut)
        bdelta = self._per_cam(self.brightness_delta, idx)
        if abs(bdelta) > 1e-6:
            img = np.clip(img.astype(np.float32) + bdelta, 0.0, 255.0).astype(np.uint8)
        if self.noise_std > 0.0:
            noise = self.rng.normal(0.0, self.noise_std, size=img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
        key = f"cam{idx}"
        if key in self.resize_to:
            rw, rh = self.resize_to[key]
            img = cv2.resize(img, (int(rw), int(rh)), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(img)

    def _capture(self):
        if isinstance(self.drop_frames, bool) and self.drop_frames:
            raise RuntimeError("injected frame drop")
        if isinstance(self.drop_frames, int) and self.drop_frames > 0:
            self.drop_frames -= 1
            raise RuntimeError("injected frame drop")
        raw = self.env.render_multicam(self.cams)
        f0 = self._perturb(raw[self.cams[0]], 0)
        f1 = self._perturb(raw[self.cams[1]], 1)
        self._seq += 1
        t0 = float(self.clock()) - self.stale_offset_s
        t1 = t0 + self.skew_s
        s0 = CapturedFrame(image=f0, captured_monotonic=t0, sequence=self._seq)
        s1 = CapturedFrame(image=f1, captured_monotonic=t1, sequence=self._seq)
        self._last_samples = (s0, s1)
        return s0, s1

    def read_captured_pair(self):
        return self._capture()

    def read_pair(self):
        s0, s1 = self._capture()
        return s0.image, s1.image

    def latest_captured_pair(self):
        if self._last_samples is None:
            return self._capture()
        return self._capture()

    def latest_frames(self):
        s0, s1 = self.latest_captured_pair()
        return (s0.image, s1.image)

    def latest_pair(self):
        return self.latest_frames()


class AdversarialJevServer:

    def __init__(self, handler_fn=None):
        self.handler_fn = handler_fn
        self.requests = []
        self._lock = threading.Lock()
        self._httpd = None
        self._thread = None
        self._release_events = []

    @property
    def url(self):
        host, port = self._httpd.server_address
        return f"http://{host}:{port}"

    def start(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except ValueError:
                    payload = {}
                with outer._lock:
                    idx = len(outer.requests)
                    outer.requests.append({"path": self.path, "payload": payload, "headers": dict(self.headers)})
                spec = outer.handler_fn(idx, payload, self.path) if outer.handler_fn is not None else {
                    "status": 200,
                    "body": {
                        "answers": {
                            "next_move": {"value": "hold", "confidence": 0.9, "type": "Choice"},
                            "fine_adjust": {"value": "none", "confidence": 0.9, "type": "Choice"},
                            "grasp_ready": {"value": False, "confidence": 0.9, "type": "Noul"},
                            "holding_target": {"value": False, "confidence": 0.9, "type": "Noul"},
                        }
                    },
                }
                delay = float(spec.get("delay_s", 0.0))
                wait_ev = spec.get("wait_event")
                if wait_ev is not None:
                    outer._release_events.append(wait_ev)
                    wait_ev.wait(timeout=max(0.1, delay if delay > 0 else 10.0))
                elif delay > 0.0:
                    time.sleep(delay)
                status = int(spec.get("status", 200))
                if "raw_bytes" in spec:
                    data = bytes(spec["raw_bytes"])
                else:
                    data = json.dumps(spec.get("body", {})).encode("utf-8")
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:
                    pass

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="AdversarialJevServer", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        for ev in list(self._release_events):
            ev.set()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None


def mujoco_projection_matrix(env, camera_name):
    return ensure_projection_matrix(env.camera_matrices(camera_name))


def build_faulty_mujoco_rig(
    env,
    *,
    v_max=10.0,
    a_max=30.0,
    max_cmd_delta_deg=3.0,
    max_step_deg=0.16,
    robot_model=None,
    contact_guard=True,
    strict_feedback=False,
    mode="mujoco",
    bus_kwargs=None,
    use_sim_clock=True,
):
    eff_model = robot_model if robot_model is not None else getattr(env, "robot_model", None)
    cal = simulated_calibration(robot_model=eff_model)
    base_bus = MuJoCoBus(env, calibration=cal, robot_model=eff_model)
    bus = FaultyServoBus(base_bus, **(bus_kwargs or {}))
    sim_clock = SimClock(1000.0)
    has_offsets = eff_model is not None and any(
        abs(float(v)) > 1e-9 for v in (eff_model.joint_offset_deg or {}).values()
    )
    arm = FilteredArm(bus, cal, clock=sim_clock, test_limit_deg=None if has_offsets else 110.0)
    if not arm.power_on():
        raise RuntimeError(arm.message)
    if has_offsets:
        windows = {}
        max_span = 110.0
        for j in JOINTS:
            lo_deg = min(0.0, (float(cal[j]["range_min"]) - float(arm.anchor[j])) / TPD) - 1.0
            hi_deg = max(0.0, (float(cal[j]["range_max"]) - float(arm.anchor[j])) / TPD) + 1.0
            windows[j] = (lo_deg, hi_deg)
            max_span = max(max_span, abs(lo_deg), abs(hi_deg))
        cfg = GovernorConfig(
            v_max_deg_s=float(v_max),
            a_max_deg_s2=float(a_max),
            max_step_deg=float(max_step_deg),
            max_cmd_delta_deg=float(max_cmd_delta_deg),
            test_limit_deg=float(max_span + 5.0),
            active_joints=tuple(JOINTS),
            workspace_window_deg=windows,
            require_deadman=False,
            allow_gripper=True,
        )
    else:
        cfg = GovernorConfig(
            v_max_deg_s=float(v_max),
            a_max_deg_s2=float(a_max),
            max_step_deg=float(max_step_deg),
            max_cmd_delta_deg=float(max_cmd_delta_deg),
            test_limit_deg=110.0,
            active_joints=tuple(JOINTS),
            workspace_window_deg={j: (-110.0, 110.0) for j in JOINTS},
            require_deadman=False,
            allow_gripper=True,
        )
    gov = SafetyGovernor(arm, cfg, clock=sim_clock)
    rig = ArmRig(
        arm,
        gov,
        bus,
        sim_clock,
        mode,
        sim_clock=sim_clock if use_sim_clock else None,
        real_sleep=False,
        contact_guard=contact_guard,
        strict_feedback=strict_feedback,
    )
    return rig, bus, sim_clock


def build_calibrated_mujoco_session(
    *,
    eraser_orientation="standing",
    pen_pose=None,
    mode="mujoco",
    policy=None,
    policy_name="mock",
    place_after_lift=False,
    max_steps=40,
    v_max=10.0,
    a_max=30.0,
    max_cmd_delta_deg=3.0,
    bus_kwargs=None,
    camera_kwargs=None,
    use_perturbed_camera=False,
    robot_model=None,
    out_dir=None,
    allow_image_upload=False,
    policy_timeout_s=None,
    floor_z_m=0.0,
    floor_verified=True,
    droop_reserve_deg=2.4,
    session_clock=None,
):
    env = MuJoCoSimEnv(eraser_orientation=eraser_orientation, robot_model=robot_model)
    if pen_pose is not None:
        env.set_pen_pose(*pen_pose)
    rig, bus, sim_clock = build_faulty_mujoco_rig(
        env,
        v_max=v_max,
        a_max=a_max,
        max_cmd_delta_deg=max_cmd_delta_deg,
        robot_model=robot_model,
        mode=mode,
        strict_feedback=(eraser_orientation == "standing" and mode == "mujoco"),
        bus_kwargs=bus_kwargs,
    )
    p0 = mujoco_projection_matrix(env, "side_cam")
    p1 = mujoco_projection_matrix(env, "top_cam")
    cam_clock = time.monotonic if session_clock is None else session_clock
    cam = PerturbedDualCamera(env, clock=cam_clock, **(camera_kwargs or {})) if (use_perturbed_camera or mode == "real") else None
    tracker = DualCamVisionTracker(p0, p1)
    floor = FloorEstimate(
        z_m=float(floor_z_m),
        uncertainty_m=0.001,
        source="mujoco_desk",
        calibrated=bool(floor_verified),
    )
    floor_guard = FloorGuard(floor, robot_model=robot_model)
    eff_policy = MockGraspPolicy() if policy is None else policy
    cal_metrics = {
        "reproj_err_px": 0.0,
        "triang_err_mm": 0.0,
        "ray_angle_deg": compute_ray_angle_deg(p0, p1),
    }
    session = GraspSession(
        rig,
        mode=mode,
        target_spec=TargetSpec(kind="object", label="eraser") if eraser_orientation == "standing" else TargetSpec(kind="pen"),
        policy=eff_policy,
        policy_name=policy_name,
        tracker=tracker,
        p_cam0=p0,
        p_cam1=p1,
        floor_guard=floor_guard,
        camera=cam,
        mujoco_env=env if mode == "mujoco" and not use_perturbed_camera else None,
        out_dir=out_dir,
        clock=cam_clock,
        max_steps=max_steps,
        marker_mode="auto",
        calibration_metrics=cal_metrics,
        robot_model=robot_model,
        place_after_lift=place_after_lift,
        allow_image_upload=allow_image_upload,
        policy_timeout_s=policy_timeout_s,
        expected_frame_sizes={"cam0": (640, 480), "cam1": (640, 480)},
        droop_reserve_deg=droop_reserve_deg,
    )
    return SimpleNamespace(
        env=env,
        rig=rig,
        bus=bus,
        clock=sim_clock,
        camera=cam,
        tracker=tracker,
        p_cam0=p0,
        p_cam1=p1,
        session=session,
    )


def project_eraser_drag_boxes(env, p_cam0, p_cam1, pad_px=4.0):
    center = env.body_position("pen")
    w, l, h = STANDING_ERASER_SIZE_M
    hx, hy, hz = w / 2.0, l / 2.0, h / 2.0
    corners = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                corners.append(center + np.array([sx * hx, sy * hy, sz * hz], dtype=float))
    boxes = {}
    for cid, pmat in (("cam0", p_cam0), ("cam1", p_cam1)):
        us, vs = [], []
        for pt in corners:
            uv = project_point(pmat, pt)
            if uv is not None:
                us.append(float(uv[0]))
                vs.append(float(uv[1]))
        x1 = max(0.0, min(us) - pad_px)
        y1 = max(0.0, min(vs) - pad_px)
        x2 = min(639.0, max(us) + pad_px)
        y2 = min(479.0, max(vs) + pad_px)
        boxes[cid] = (x1, y1, x2, y2)
    return boxes["cam0"], boxes["cam1"]


def make_dual_uvc_device_table():
    return {
        0: {"name": "GENERAL - UVC", "stable_id": "USB\\VID_1B3F&PID_2247&MI_00\\6&AAA111&0&0000"},
        1: {"name": "GENERAL - UVC", "stable_id": "USB\\VID_1B3F&PID_2247&MI_00\\6&BBB222&0&0000"},
        2: {"name": "Integrated Camera", "stable_id": "USB\\VID_04F2&PID_B711&MI_00\\6&CCC333&0&0000"},
    }

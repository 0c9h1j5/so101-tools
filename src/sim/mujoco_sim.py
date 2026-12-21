import math
import os
import queue
import threading
import time
import warnings
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np

import paths
import so101_gui as g

SCENE_PATH = paths.MODELS_DIR / "so101_pen_scene.xml"
TPD = g.TPD
JOINT_NAMES = tuple(g.JOINTS)
FRAME_WIDTH, FRAME_HEIGHT = 640, 480
PHYSICS_DT = 0.002
MAX_SUBSTEP_S = 0.005
MAX_TORQUE_REGISTER = 1000
TORQUE_OFF_DAMPING = 3.0
SETTLE_SECONDS = 0.6
SUPPORT_SETTLE_S = 0.050
GRIPPER_BODIES = ("gripper", "jaw")
ARM_BODIES = ("base", "shoulder", "upper_arm", "forearm", "wrist", "gripper", "jaw")
PROJECTION_BODIES = ("base", "shoulder", "upper_arm", "forearm", "wrist")

CAMERA_NAMES = ("side_cam", "top_cam", "front_cam")

from domain.types import REST_JOINT_DEG, STANDING_ERASER_SIZE_M
from domain.robot_model import DEFAULT_ROBOT_MODEL

MODEL_JOINT_RANGES_DEG = {
    "shoulder_pan": (-111.0, 111.0), "shoulder_lift": (-96.0, 96.0), "elbow_flex": (-93.0, 96.0),
    "wrist_flex": (-97.0, 97.0), "wrist_roll": (-177.0, 177.0), "gripper": (-8.0, 80.0),
}

def _offset_deg(robot_model, joint):
    if robot_model is None:
        return 0.0
    return float((getattr(robot_model, "joint_offset_deg", None) or {}).get(joint, 0.0))

def simulated_calibration(robot_model=None):
    out = {}
    for i, j in enumerate(JOINT_NAMES):
        lo, hi = MODEL_JOINT_RANGES_DEG[j]
        off = _offset_deg(robot_model, j)
        rmin = int(round(g.REST[j] + (lo - off - REST_JOINT_DEG[j]) * TPD))
        rmax = int(round(g.REST[j] + (hi - off - REST_JOINT_DEG[j]) * TPD))
        out[j] = {"id": i + 1, "drive_mode": 0, "homing_offset": 0,
                  "range_min": max(0, min(4095, rmin)), "range_max": max(0, min(4095, rmax))}
    return out

def _ticks_to_rad(joint, ticks, robot_model=None):
    if robot_model is None:
        return ticks_to_rad(joint, ticks)
    return math.radians(REST_JOINT_DEG[joint] + (ticks - g.REST[joint]) / TPD + _offset_deg(robot_model, joint))

def _rad_to_ticks(joint, rad, robot_model=None):
    if robot_model is None:
        return rad_to_ticks(joint, rad)
    return g.REST[joint] + (math.degrees(rad) - _offset_deg(robot_model, joint) - REST_JOINT_DEG[joint]) * TPD

def ticks_to_rad(joint, ticks, robot_model=None):
    return math.radians(REST_JOINT_DEG[joint] + (ticks - g.REST[joint]) / TPD + _offset_deg(robot_model, joint))

def rad_to_ticks(joint, rad, robot_model=None):
    return g.REST[joint] + (math.degrees(rad) - _offset_deg(robot_model, joint) - REST_JOINT_DEG[joint]) * TPD

class RenderWorker:
    def __init__(self, mj, model):
        self._mj, self._model = mj, model
        self._jobs = queue.Queue()
        self._ready = threading.Event()
        self._startup_error = None
        self._thread = threading.Thread(target=self._run, name="MuJoCoRender", daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._startup_error is not None:
            raise self._startup_error

    def _run(self):
        renderer = None
        try:
            renderer = self._mj.Renderer(self._model, height=FRAME_HEIGHT, width=FRAME_WIDTH)
        except BaseException as e:
            self._startup_error = e
        self._ready.set()
        if renderer is None:
            return
        while True:
            job = self._jobs.get()
            if job is None:
                break
            fn, box, done = job
            try:
                box.append(fn(renderer))
            except BaseException as e:
                box.append(e)
            done.set()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                renderer.close()
            except Exception:
                pass

    def call(self, fn):
        box, done = [], threading.Event()
        self._jobs.put((fn, box, done))
        done.wait()
        if isinstance(box[0], BaseException):
            raise box[0]
        return box[0]

    def stop(self):
        self._jobs.put(None)
        self._thread.join(timeout=10.0)

class MuJoCoSimEnv:
    def __init__(self, scene_path=None, render_hz=20.0, robot_model=None, eraser_orientation=None):
        import mujoco

        self._mj = mujoco
        self.robot_model = robot_model
        self.lock = threading.RLock()
        self._object_start_z = 0.0056
        if eraser_orientation is None:
            self.model = mujoco.MjModel.from_xml_path(os.fspath(scene_path or SCENE_PATH))
        else:
            if eraser_orientation not in ("standing", "lying"):
                raise ValueError("eraser orientation must be standing or lying")
            width, length, height = STANDING_ERASER_SIZE_M
            if eraser_orientation == "lying":
                width, height = height, width
            self._object_start_z = height / 2 + 0.0001
            root = ElementTree.parse(scene_path or SCENE_PATH).getroot()
            body = root.find("./worldbody/body[@name='pen']")
            body.set("pos", f"0.23 0 {self._object_start_z}")
            for geom in tuple(body.findall("geom")):
                body.remove(geom)
            ElementTree.SubElement(body, "geom", {
                "name": "pen_barrel", "class": "pen_col", "type": "box",
                "size": f"{width / 2} {length / 2} {height / 2}", "mass": "0.012", "rgba": "0.15 0.13 0.18 1",
            })
            for name, y in (("pen_tip", length / 2), ("pen_tail", -length / 2)):
                body.find(f"./site[@name='{name}']").set("pos", f"0 {y} 0")
            self.model = mujoco.MjModel.from_xml_string(ElementTree.tostring(root, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.render_period_s = 1.0 / render_hz
        self._render_worker = None
        self._listeners = []
        self._closed = False
        self._ids()
        self._base_actuator = {j: (float(self.model.actuator_gainprm[i, 0]), -float(self.model.actuator_biasprm[i, 2]),
                                   self.model.actuator_forcerange[i].copy())
                               for j, i in self._actuator_id.items()}
        self.reset()

    def _ids(self):
        mj, m = self._mj, self.model
        name2id = mj.mj_name2id
        self._joint_id = {j: name2id(m, mj.mjtObj.mjOBJ_JOINT, j) for j in JOINT_NAMES}
        self._actuator_id = {j: name2id(m, mj.mjtObj.mjOBJ_ACTUATOR, j) for j in JOINT_NAMES}
        self._qpos_adr = {j: int(m.jnt_qposadr[i]) for j, i in self._joint_id.items()}
        self._dof_adr = {j: int(m.jnt_dofadr[i]) for j, i in self._joint_id.items()}
        self._camera_ids = {c: name2id(m, mj.mjtObj.mjOBJ_CAMERA, c) for c in CAMERA_NAMES}
        self._camera_id = self._camera_ids["side_cam"]
        pen_body = name2id(m, mj.mjtObj.mjOBJ_BODY, "pen")
        self._pen_qpos = int(m.jnt_qposadr[name2id(m, mj.mjtObj.mjOBJ_JOINT, "pen_free")])
        self._pen_dof = int(m.jnt_dofadr[name2id(m, mj.mjtObj.mjOBJ_JOINT, "pen_free")])
        self._pen_body = pen_body
        self._desk_geom = name2id(m, mj.mjtObj.mjOBJ_GEOM, "desk")
        body_ids = {b: name2id(m, mj.mjtObj.mjOBJ_BODY, b) for b in ARM_BODIES}
        geoms_of = lambda ids: {int(i) for i in range(m.ngeom) if int(m.geom_bodyid[i]) in ids}
        self._arm_geoms = geoms_of(set(body_ids.values()))
        self._gripper_geoms = geoms_of({body_ids[b] for b in GRIPPER_BODIES})
        self._fixed_jaw_geom = name2id(m, mj.mjtObj.mjOBJ_GEOM, "finger_fixed_pad")
        self._moving_jaw_geom = name2id(m, mj.mjtObj.mjOBJ_GEOM, "jaw_finger")
        self._pen_geoms = geoms_of({pen_body})
        self._pen_barrel_geom = name2id(m, mj.mjtObj.mjOBJ_GEOM, "pen_barrel")
        self._tip_site = name2id(m, mj.mjtObj.mjOBJ_SITE, "gripper_tip")
        self._pinch_site = name2id(m, mj.mjtObj.mjOBJ_SITE, "pinch_center")
        self._pen_sites = {n: name2id(m, mj.mjtObj.mjOBJ_SITE, n) for n in ("pen_center", "pen_tip", "pen_tail")}

    def reset(self):
        with self.lock:
            mj, m, d = self._mj, self.model, self.data
            mj.mj_resetData(m, d)
            for j in JOINT_NAMES:
                d.qpos[self._qpos_adr[j]] = _ticks_to_rad(j, g.REST[j], self.robot_model)
            self.goal_ticks = {j: float(g.REST[j]) for j in JOINT_NAMES}
            self.speed_ticks_s = {j: 3400.0 for j in JOINT_NAMES}
            self.torque_limit = {j: MAX_TORQUE_REGISTER for j in JOINT_NAMES}
            self.torque_on = {j: False for j in JOINT_NAMES}
            self._servo_rad = {j: _ticks_to_rad(j, g.REST[j], self.robot_model) for j in JOINT_NAMES}
            for j in JOINT_NAMES:
                self._apply_actuator_mode(j)
            mj.mj_forward(m, d)
            self.pen_start = d.xpos[self._pen_body].copy()
            self._pen_start_local_up = d.xmat[self._pen_body].reshape(3, 3).T @ np.array([0.0, 0.0, 1.0])
            self.max_pen_lift_m = 0.0
            self.pen_held_in_air_s = 0.0
            self.min_tool_clearance_m = math.inf
            self._last_clearance_gripper_deg = None
            self._clear_contact_history()
            for _ in range(int(SETTLE_SECONDS / PHYSICS_DT)):
                self._physics_substep()
            d.qvel[:] = 0.0
            d.qacc[:] = 0.0
            d.time = 0.0
            mj.mj_forward(m, d)
            self._residual_s = 0.0
            self._last_render_s = -math.inf
            self.pen_start = d.xpos[self._pen_body].copy()
            self._pen_start_local_up = d.xmat[self._pen_body].reshape(3, 3).T @ np.array([0.0, 0.0, 1.0])
            self.min_distance_m = math.inf
            self.max_pen_lift_m = 0.0
            self.pen_held_in_air_s = 0.0
            self.min_tool_clearance_m = math.inf
            self._last_clearance_gripper_deg = None
            self._clear_contact_history()

    def begin_grasp_trial(self):
        with self.lock:
            self.pen_start = self.data.xpos[self._pen_body].copy()
            self._pen_start_local_up = self.data.xmat[self._pen_body].reshape(3, 3).T @ np.array([0.0, 0.0, 1.0])
            self.min_tool_clearance_m = math.inf
            self._last_clearance_gripper_deg = None
            self.max_pen_lift_m = 0.0
            self.pen_held_in_air_s = 0.0
            self._clear_contact_history()

    def _clear_contact_history(self):
        self.gripper_pen_contact_ever = False
        self.desk_arm_collision_ever = False
        self.contact_count = 0
        self._desk_tool_contact_now = False
        self._was_touching = False
        self._flags_now = (False, False)
        self._both_jaws_now = False
        self._jaw_contact_duration_s = 0.0
        self._support_duration_s = 0.0

    def set_pen_pose(self, x, y, yaw_deg=0.0):
        with self.lock:
            mj, m, d = self._mj, self.model, self.data
            half = math.radians(float(yaw_deg)) / 2.0
            q = self._pen_qpos
            v = self._pen_dof
            d.qpos[q : q + 7] = [float(x), float(y), self._object_start_z, math.cos(half), 0.0, 0.0, math.sin(half)]
            d.qvel[v : v + 6] = 0.0
            mj.mj_forward(m, d)
            self._support_duration_s = 0.0
            for _ in range(int(0.2 / PHYSICS_DT)):
                mj.mj_step(m, d)
                self._record_support()
            d.qvel[:] = 0.0
            d.qacc[:] = 0.0
            d.time = 0.0
            mj.mj_forward(m, d)
            self._residual_s = 0.0
            self._last_render_s = -math.inf
            self.pen_start = d.xpos[self._pen_body].copy()
            self._pen_start_local_up = d.xmat[self._pen_body].reshape(3, 3).T @ np.array([0.0, 0.0, 1.0])
            self.min_distance_m = math.inf
            self.max_pen_lift_m = 0.0
            self.pen_held_in_air_s = 0.0
            self.min_tool_clearance_m = math.inf
            self._last_clearance_gripper_deg = None
            settled_s = self._support_duration_s
            self._clear_contact_history()
            self._support_duration_s = settled_s

    def _apply_actuator_mode(self, joint):
        i = self._actuator_id[joint]
        kp, kv, forcerange = self._base_actuator[joint]
        m = self.model
        if self.torque_on[joint]:
            scale = self.torque_limit[joint] / MAX_TORQUE_REGISTER
            m.actuator_gainprm[i, 0] = kp
            m.actuator_biasprm[i, 1] = -kp
            m.actuator_biasprm[i, 2] = -kv
            m.actuator_forcerange[i] = forcerange * scale
        else:
            m.actuator_gainprm[i, 0] = 0.0
            m.actuator_biasprm[i, 1] = 0.0
            m.actuator_biasprm[i, 2] = -TORQUE_OFF_DAMPING
            m.actuator_forcerange[i] = forcerange

    def set_torque(self, joint, enabled):
        with self.lock:
            enabled = bool(enabled)
            if enabled and not self.torque_on[joint]:
                self._servo_rad[joint] = self.data.qpos[self._qpos_adr[joint]]
            self.torque_on[joint] = enabled
            self._apply_actuator_mode(joint)

    def set_torque_limit(self, joint, value):
        with self.lock:
            self.torque_limit[joint] = int(value)
            self._apply_actuator_mode(joint)

    def set_goal_ticks(self, joint, ticks):
        with self.lock:
            self.goal_ticks[joint] = float(ticks)

    def set_speed_ticks_s(self, joint, speed):
        with self.lock:
            self.speed_ticks_s[joint] = float(speed) if speed else 3400.0

    def present_ticks(self):
        with self.lock:
            return {
                j: int(round(_rad_to_ticks(j, self.data.qpos[self._qpos_adr[j]], self.robot_model)))
                for j in JOINT_NAMES
            }

    @property
    def sim_time_s(self):
        return float(self.data.time)

    def _physics_substep(self):
        d = self.data
        h = PHYSICS_DT
        for j in JOINT_NAMES:
            if self.torque_on[j]:
                goal = _ticks_to_rad(j, self.goal_ticks[j], self.robot_model)
                max_move = math.radians(self.speed_ticks_s[j] / TPD) * h
                err = goal - self._servo_rad[j]
                self._servo_rad[j] += max(-max_move, min(max_move, err))
            d.ctrl[self._actuator_id[j]] = self._servo_rad[j]
        self._mj.mj_step(self.model, d)
        self._scan_contacts()
        self._record_support()
        lift = float(d.xpos[self._pen_body][2] - self.pen_start[2])
        if lift > self.max_pen_lift_m:
            self.max_pen_lift_m = lift
        model = self.robot_model or DEFAULT_ROBOT_MODEL
        q = {j: math.degrees(d.qpos[self._qpos_adr[j]]) - _offset_deg(model, j) for j in JOINT_NAMES}
        grip = q["gripper"]
        previous = grip if self._last_clearance_gripper_deg is None else self._last_clearance_gripper_deg
        self._last_clearance_gripper_deg = grip
        surface_z = float(d.geom_xpos[self._desk_geom][2])
        clearance = min(float(point[2]) - surface_z for _, point in model.tool_points(q, jaw_range_deg=(previous, grip)))
        self.min_tool_clearance_m = min(self.min_tool_clearance_m, clearance)
        if lift >= 0.05 and self._both_jaws_now and not self._desk_tool_contact_now:
            self.pen_held_in_air_s += h
        else:
            self.pen_held_in_air_s = 0.0

    def _scan_contacts(self):
        d = self.data
        gripper_pen = desk_arm = desk_tool = fixed_hit = moving_hit = False
        for i in range(d.ncon):
            c = d.contact[i]
            a, b = int(c.geom1), int(c.geom2)
            pair = {a, b}
            if self._desk_geom in pair and pair & self._arm_geoms:
                desk_arm = True
                desk_tool |= bool(pair & self._gripper_geoms)
            if pair & self._pen_geoms and pair & self._gripper_geoms:
                gripper_pen = True
            if pair & self._pen_geoms:
                if self._fixed_jaw_geom in pair:
                    fixed_hit = True
                if self._moving_jaw_geom in pair:
                    moving_hit = True
        if gripper_pen and not self._was_touching:
            self.contact_count += 1
        self._was_touching = gripper_pen
        self.gripper_pen_contact_ever |= gripper_pen
        self.desk_arm_collision_ever |= desk_arm
        self._flags_now = (gripper_pen, desk_arm)
        self._desk_tool_contact_now = desk_tool
        self._both_jaws_now = fixed_hit and moving_hit
        self._jaw_contact_duration_s = self._jaw_contact_duration_s + PHYSICS_DT if self._both_jaws_now else 0.0

    def step(self, dt):
        with self.lock:
            if self._closed:
                return
            self._residual_s += max(0.0, float(dt))
            while self._residual_s >= PHYSICS_DT:
                self._physics_substep()
                self._residual_s -= PHYSICS_DT
            self.min_distance_m = min(self.min_distance_m, self._tip_pen_distance())
            if self._listeners and self.data.time - self._last_render_s >= self.render_period_s:
                self._last_render_s = float(self.data.time)
                frame = self.render_side_view_bgr()
                for listener in list(self._listeners):
                    listener(frame, time.monotonic())

    def add_frame_listener(self, listener):
        with self.lock:
            self._listeners.append(listener)

    def _resolve_camera_id(self, camera_name):
        if camera_name in self._camera_ids:
            return self._camera_ids[camera_name]
        cid = self._mj.mj_name2id(self.model, self._mj.mjtObj.mjOBJ_CAMERA, camera_name)
        if cid < 0:
            raise ValueError(f"unknown camera: {camera_name}")
        self._camera_ids[camera_name] = cid
        return cid

    def render_camera(self, camera_name="side_cam"):
        return self.render_multicam((camera_name,))[camera_name]

    def render_multicam(self, cameras=("side_cam", "top_cam")):
        cameras = tuple(cameras)
        if not cameras:
            return {}
        with self.lock:
            for camera in cameras:
                self._resolve_camera_id(camera)
            if self._render_worker is None:
                self._render_worker = RenderWorker(self._mj, self.model)

            def draw(renderer):
                frames = {}
                for camera in cameras:
                    renderer.update_scene(self.data, camera=camera)
                    frames[camera] = np.ascontiguousarray(renderer.render()[:, :, ::-1])
                return frames

            return self._render_worker.call(draw)

    def render_side_view_bgr(self):
        return self.render_camera("side_cam")

    def body_position(self, name):
        with self.lock:
            bid = self._mj.mj_name2id(self.model, self._mj.mjtObj.mjOBJ_BODY, name)
            return self.data.xpos[bid].copy()

    def site_position(self, name):
        with self.lock:
            sid = self._mj.mj_name2id(self.model, self._mj.mjtObj.mjOBJ_SITE, name)
            return self.data.site_xpos[sid].copy()

    def camera_matrices(self, camera_name):
        cid = self._resolve_camera_id(camera_name)
        with self.lock:
            m, d = self.model, self.data
            pos = d.cam_xpos[cid].copy()
            rot = d.cam_xmat[cid].reshape(3, 3).T.copy()
            focal = (FRAME_HEIGHT / 2) / math.tan(math.radians(m.cam_fovy[cid]) / 2)
            k = np.array([[focal, 0.0, FRAME_WIDTH / 2], [0.0, focal, FRAME_HEIGHT / 2], [0.0, 0.0, 1.0]], dtype=float)
            return {"K": k, "R": rot, "pos": pos, "width": FRAME_WIDTH, "height": FRAME_HEIGHT}

    def project_world_to_norm(self, camera_name, xyz):
        cam = self.camera_matrices(camera_name)
        p = cam["R"] @ (np.asarray(xyz, dtype=float) - cam["pos"])
        depth = -p[2]
        if depth <= 1e-9:
            return (math.nan, math.nan, False)
        k = cam["K"]
        u = k[0, 2] + k[0, 0] * p[0] / depth
        v = k[1, 2] - k[1, 1] * p[1] / depth
        w, h = cam["width"], cam["height"]
        return (float(u / w), float(v / h), bool(0 <= u < w and 0 <= v < h))

    def project_world_point(self, xyz):
        u_norm, v_norm, visible = self.project_world_to_norm("side_cam", xyz)
        if not visible and math.isnan(u_norm):
            return (math.nan, math.nan, False)
        return (float(u_norm * FRAME_WIDTH), float(v_norm * FRAME_HEIGHT), visible)

    def _tip_pen_distance(self):
        d = self.data
        tip = d.site_xpos[self._tip_site]
        a = d.site_xpos[self._pen_sites["pen_tail"]]
        b = d.site_xpos[self._pen_sites["pen_tip"]]
        ab = b - a
        t = float(np.clip(np.dot(tip - a, ab) / np.dot(ab, ab), 0.0, 1.0))
        radius = float(self.model.geom_size[self._pen_barrel_geom][0])
        return max(0.0, float(np.linalg.norm(tip - (a + t * ab))) - radius)

    def desk_tool_contact(self):
        with self.lock:
            return bool(self._desk_tool_contact_now)

    def gripper_object_contact(self):
        with self.lock:
            return bool(self._flags_now[0])

    def object_jaw_clearances_m(self, limit_m):
        with self.lock:
            return tuple(self._mj.mj_geomDistance(self.model, self.data, self._pen_barrel_geom, jaw, limit_m, None)
                         for jaw in (self._fixed_jaw_geom, self._moving_jaw_geom))

    def jaw_contact_forces_n(self):
        with self.lock:
            force = np.zeros(6, dtype=float)
            loads = [0.0, 0.0]
            jaws = (self._fixed_jaw_geom, self._moving_jaw_geom)
            for i in range(self.data.ncon):
                contact = self.data.contact[i]
                pair = {int(contact.geom1), int(contact.geom2)}
                if not pair.intersection(self._pen_geoms):
                    continue
                for slot, geom in enumerate(jaws):
                    if geom in pair:
                        self._mj.mj_contactForce(self.model, self.data, i, force)
                        loads[slot] += float(force[0])
            return tuple(loads)

    def jaw_contact_duration_s(self):
        with self.lock:
            return self._jaw_contact_duration_s

    def both_jaws_object_contact(self):
        with self.lock:
            return self._both_jaws_now

    def object_tilt_deg(self):
        with self.lock:
            rot = self.data.xmat[self._pen_body].reshape(3, 3)
            up = rot @ self._pen_start_local_up
            return float(math.degrees(math.acos(max(-1.0, min(1.0, float(up[2]))))))

    def _desk_support(self):
        d = self.data
        count = 0
        normal = 0.0
        force = np.empty(6)
        for i, c in enumerate(d.contact):
            if ((c.geom1 == self._desk_geom and c.geom2 in self._pen_geoms)
                    or (c.geom2 == self._desk_geom and c.geom1 in self._pen_geoms)):
                count += 1
                self._mj.mj_contactForce(self.model, d, i, force)
                normal += max(0.0, float(force[0]))
        velocity = d.qvel[self._pen_dof:self._pen_dof + 6]
        speed = math.hypot(*velocity[:3])
        spin = math.hypot(*velocity[3:])
        vz = float(velocity[2])
        stable = count > 0 and math.isfinite(normal) and normal >= 0.02 and speed <= 0.02 and abs(vz) <= 0.01 and spin <= 0.5
        return count, normal, speed, vz, spin, stable

    def _record_support(self):
        self._support_duration_s = self._support_duration_s + PHYSICS_DT if self._desk_support()[-1] else 0.0

    def object_desk_contact_count(self):
        with self.lock:
            return self._desk_support()[0]

    def get_ground_truth_metrics(self):
        with self.lock:
            d = self.data
            pen = d.xpos[self._pen_body].copy()
            tip = d.site_xpos[self._tip_site].copy()
            pinch = d.site_xpos[self._pinch_site].copy()
            distance = self._tip_pen_distance()
            touching_now, desk_now = self._flags_now
            pen_lift = float(pen[2] - self.pen_start[2])
            rot = d.xmat[self._pen_body].reshape(3, 3)
            tilt_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, float((rot @ self._pen_start_local_up)[2]))))))
            desk_obj_contacts, desk_obj_force_n, obj_speed_mps, obj_vz_mps, spin, supported = self._desk_support()
            if not supported:
                self._support_duration_s = 0.0
            return {
                "gripper_tip_pos": [float(x) for x in tip],
                "pinch_center_world_m": [float(x) for x in pinch],
                "pen_pos": [float(x) for x in pen],
                "pen_z_m": float(pen[2]),
                "pen_lift_m": pen_lift,
                "max_pen_lift_m": float(self.max_pen_lift_m),
                "object_tilt_deg": round(tilt_deg, 2),
                "object_desk_contact_count": int(desk_obj_contacts),
                "object_desk_normal_force_n": round(float(desk_obj_force_n), 5),
                "object_speed_mps": round(obj_speed_mps, 5),
                "object_vz_mps": round(obj_vz_mps, 5),
                "object_spin_rad_s": round(spin, 5),
                "object_support_duration_s": self._support_duration_s,
                "object_support_stable": bool(supported and self._support_duration_s >= SUPPORT_SETTLE_S),
                "both_jaws_pen_contact": bool(self._both_jaws_now),
                "desk_tool_contact_now": self._desk_tool_contact_now,
                "pen_held_in_air_s": float(self.pen_held_in_air_s),
                "pen_lifted_success": bool(pen_lift >= 0.05 and self._both_jaws_now and self.pen_held_in_air_s >= 0.8
                                           and not self.desk_arm_collision_ever),
                "min_tool_clearance_m": (self.min_tool_clearance_m
                                         if math.isfinite(self.min_tool_clearance_m) else None),
                "distance_m": float(distance),
                "min_distance_m": float(min(self.min_distance_m, distance)),
                "gripper_pen_contact": bool(self.gripper_pen_contact_ever),
                "gripper_pen_contact_now": bool(touching_now),
                "contact_count": int(self.contact_count),
                "pen_displacement_m": float(np.linalg.norm(pen - self.pen_start)),
                "desk_arm_collision": bool(self.desk_arm_collision_ever),
                "desk_arm_collision_now": bool(desk_now),
                "sim_time_s": float(d.time),
            }

    def metrics(self):
        return self.get_ground_truth_metrics()

    def close(self):
        with self.lock:
            if self._closed:
                return
            self._closed = True
            worker, self._render_worker = self._render_worker, None
        if worker is not None:
            worker.stop()

class MuJoCoBus:
    physical = True
    WRITABLE = ("Acceleration", "Goal_Velocity", "Torque_Limit", "Torque_Enable", "Goal_Position", "Lock")
    READABLE = WRITABLE + ("Present_Position", "Present_Temperature", "Status")

    def __init__(self, env, calibration=None, robot_model=None):
        self.env = env
        self.joints = list(JOINT_NAMES)
        env_model = getattr(env, "robot_model", None)
        if robot_model is not None:
            has_nonzero = any(abs(float(v)) > 1e-9 for v in (robot_model.joint_offset_deg or {}).values())
            if env_model is None and has_nonzero:
                raise ValueError("MuJoCoSimEnv has no robot_model for non-zero joint_offset_deg")
            if env_model is not None and dict(env_model.joint_offset_deg) != dict(robot_model.joint_offset_deg):
                raise ValueError("MuJoCoBus robot_model offsets do not match MuJoCoSimEnv robot_model")
        else:
            robot_model = env_model
        self.robot_model = robot_model
        self.calibration = calibration or simulated_calibration(robot_model=robot_model)
        self.connected = True
        self.write_log = []
        self.registers = {
            "Acceleration": {j: 0 for j in self.joints},
            "Goal_Velocity": {j: 0 for j in self.joints},
            "Torque_Limit": {j: MAX_TORQUE_REGISTER for j in self.joints},
            "Torque_Enable": {j: 0 for j in self.joints},
            "Goal_Position": {j: int(g.REST[j]) for j in self.joints},
            "Lock": {j: 1 for j in self.joints},
            "Present_Temperature": {j: 30 for j in self.joints},
            "Status": {j: 0 for j in self.joints},
        }

    @property
    def torque(self):
        return any(self.registers["Torque_Enable"].values())

    def step(self, dt):
        self.env.step(dt)

    def _names(self, motors):
        return self.joints if motors is None else ([motors] if isinstance(motors, str) else list(motors))

    def _get(self, name):
        if name == "Present_Position":
            return self.env.present_ticks()
        if name not in self.registers:
            raise ValueError(f"unknown register: {name}")
        return self.registers[name]

    def sync_read(self, name, motors=None, **_):
        data = self._get(name)
        return {j: data[j] for j in self._names(motors)}

    def read(self, name, motor, **_):
        return self.sync_read(name, motor)[motor]

    def write(self, name, motor, value, **_):
        if name not in self.WRITABLE:
            raise ValueError(f"register not writable on MuJoCoBus: {name}")
        self.write_log.append((name, motor, value))
        self.registers[name][motor] = value
        if name == "Goal_Position":
            self.env.set_goal_ticks(motor, value)
        elif name == "Goal_Velocity":
            self.env.set_speed_ticks_s(motor, value)
        elif name == "Torque_Enable":
            self.env.set_torque(motor, value)
        elif name == "Torque_Limit":
            self.env.set_torque_limit(motor, value)

    def sync_write(self, name, values, **kw):
        items = values.items() if isinstance(values, dict) else ((j, values) for j in self.joints)
        for motor, value in items:
            self.write(name, motor, value, **kw)

    def enable_torque(self, motors=None, **_):
        for j in self._names(motors):
            self.write("Lock", j, 1)
            self.write("Torque_Enable", j, 1)

    def disable_torque(self, motors=None, **_):
        for j in self._names(motors):
            self.write("Torque_Enable", j, 0)
            self.write("Lock", j, 0)

    def configure_motors(self, *_, **__):
        raise RuntimeError("configure_motors() is forbidden (EEPROM / Maximum_Acceleration)")

    def read_calibration(self):
        return {j: SimpleNamespace(range_min=c["range_min"], range_max=c["range_max"],
                                   homing_offset=c["homing_offset"]) for j, c in self.calibration.items()}

    def connect(self, *_, **__):
        self.connected = True

    def disconnect(self, *_, **__):
        self.connected = False

    @property
    def is_connected(self):
        return self.connected

    def close(self):
        self.env.close()

class MuJoCoCamera:
    HEALTH_TIMEOUT_S = 1.0

    def __init__(self, env):
        self.env = env
        self.info = SimpleNamespace(friendly_name="mujoco side_cam")
        self._lock = threading.Lock()
        self._latest = None
        self._seq = 0
        self._last_push = None
        self._started = False
        env.add_frame_listener(self._push)

    def open(self):
        return True

    def start(self):
        with self._lock:
            self._started = True
            self._last_push = time.monotonic()

    def _push(self, frame, ts):
        with self._lock:
            self._seq += 1
            self._latest = (frame, ts, self._seq)
            self._last_push = ts

    def get_latest(self):
        with self._lock:
            return self._latest

    def is_healthy(self, *_, **__):
        with self._lock:
            if not self._started or self._last_push is None:
                return False
            return time.monotonic() - self._last_push <= self.HEALTH_TIMEOUT_S

    def stop(self):
        with self._lock:
            self._started = False

class SimRecorder:
    def __init__(self, env, metrics_path=None, frames_dir=None, metrics_period_s=1.0, frame_period_s=2.0):
        self.env = env
        self.metrics_path = None if metrics_path is None else os.fspath(metrics_path)
        self.frames_dir = None if frames_dir is None else os.fspath(frames_dir)
        self.metrics_period_s = metrics_period_s
        self.frame_period_s = frame_period_s
        self.csv_path = None
        self._last_metrics_s = -math.inf
        self._last_frame_s = -math.inf
        self._seen_contacts = 0
        self._frame_n = 0
        if self.frames_dir:
            os.makedirs(self.frames_dir, exist_ok=True)
        env.add_frame_listener(self.on_frame)

    def on_frame(self, frame, _ts):
        t = self.env.sim_time_s
        contacts = self.env.contact_count
        if self.frames_dir and (t - self._last_frame_s >= self.frame_period_s or contacts != self._seen_contacts):
            kind = "contact" if contacts != self._seen_contacts else "periodic"
            self._save_frame(frame, kind)
            self._last_frame_s = t
        self._seen_contacts = contacts
        if self.metrics_path and t - self._last_metrics_s >= self.metrics_period_s:
            self.write_metrics()
            self._last_metrics_s = t

    def _save_frame(self, frame, kind):
        import cv2

        self._frame_n += 1
        cv2.imwrite(os.path.join(self.frames_dir, f"frame_{self._frame_n:05d}_{kind}.png"), frame)

    def write_metrics(self, final=False):
        if not self.metrics_path:
            return
        import json

        payload = dict(self.env.get_ground_truth_metrics())
        payload["telemetry_csv"] = self.csv_path
        payload["final"] = bool(final)
        os.makedirs(os.path.dirname(os.path.abspath(self.metrics_path)), exist_ok=True)
        tmp = self.metrics_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(tmp, self.metrics_path)

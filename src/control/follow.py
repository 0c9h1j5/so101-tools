from __future__ import annotations

import math
import os
import threading
import time

import so101_gui as g
from control.rig import FilteredArm, load_robot_calibration, synthetic_calibration
from control.server import BridgeError
from domain.types import BODY_JOINTS, jsonable, strict_finite_float
from safety.governor import (
    STOPPED_STATES,
    DryRunBus,
    GovernorConfig,
    SafetyGovernor,
    default_log_dir,
)
from vision.object_detector import ensure_ultralytics_config_dir, render_annotated_snapshot
from vision.object_follower import FollowerConfig, ObjectFollower

MUJOCO_DEFAULT_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
PHYSICAL_SETTLE_DWELL_S = 0.25
REST_TOL_DEG = 0.5
TPD = g.TPD
_UNSET = object()


def format_telemetry_for_overlay(tel, arm):
    joints = {}
    for j in tel.active_joints:
        if j in arm.present and arm.anchor and j in arm.anchor:
            current = (arm.present[j] - arm.anchor[j]) / TPD
        else:
            current = tel.cmd_deg.get(j)
        joints[j] = {"current_deg": current, "goal_deg": tel.target_deg.get(j),
                     "speed": tel.velocity_deg_s, "delta_deg": tel.last_tick_delta_deg}
    return {"state": tel.state, "joints": joints}

def detection_to_dict(d):
    return {"cls_id": d.cls_id, "cls_name": d.cls_name, "confidence": d.confidence,
            "bbox_xyxy": list(d.bbox_xyxy), "center_norm": list(d.center_norm), "area_norm": d.area_norm}

class _Vision:
    __slots__ = ("frame", "ts", "seq", "dets")

    def __init__(self, frame, ts, seq, dets):
        self.frame, self.ts, self.seq, self.dets = frame, ts, seq, dets


class FollowSession:
    def __init__(self, arm, governor, follower, bus=None, camera=None, detector=None, logger=None,
                 clock=time.monotonic, mode="dry_run", sync_vision=False, agent_enabled=False,
                 snapshot_dir=None, show_grid=True, min_conf=0.5, owns_camera=False, timer=None):
        self.arm, self.governor, self.follower, self.bus = arm, governor, follower, bus
        self.camera, self.detector, self.logger = camera, detector, logger
        self.clock, self.mode, self.sync_vision = clock, mode, sync_vision
        self.timer = timer or (time.perf_counter if clock is time.monotonic else clock)
        self.show_grid, self.min_conf, self.owns_camera = show_grid, min_conf, owns_camera
        self.snapshot_dir = os.fspath(snapshot_dir or os.path.join(default_log_dir(), "snapshots"))
        self.lock = threading.RLock()
        self._cond = threading.Condition(self.lock)
        self._detect_lock = threading.Lock()
        self._stop = threading.Event()
        self._threads = []
        self.agent_enabled = bool(agent_enabled)
        self.follow_enabled = False
        self.follow_update = None
        self.last_error = None
        self.vision_error = None
        self.vision_frames = 0
        self.detections_total = 0
        self.classes_seen = {}
        self._vision = None
        self._seen_seq = None
        self._followed_seq = None
        self._last_tick_t = None
        self._shutdown_requested = False
        self._rest_settled_since = None
        self._snap_n = 0
        self._closed = False

    @classmethod
    def create_dry_run(cls, cal=None, test_limit_deg=3.0, v_max=5.0, a_max=20.0, joints=("shoulder_pan",),
                       config=None, follower_config=None, target_class=None, min_conf=0.5, invert_x=False,
                       invert_y=False, require_deadman=True, camera=None, detector=None, logger=None,
                       clock=time.monotonic, sync_vision=False, snapshot_dir=None, show_grid=True,
                       agent_enabled=False, owns_camera=False, timer=None):
        cal = cal or synthetic_calibration()
        bus = DryRunBus(initial_ticks=g.REST, calibration=cal)
        cfg = config or GovernorConfig(v_max_deg_s=v_max, a_max_deg_s2=a_max, test_limit_deg=test_limit_deg,
                                       active_joints=tuple(joints), require_deadman=require_deadman)
        for j in g.JOINTS:
            bus.write("Goal_Velocity", j, max(1, round(cfg.v_max_deg_s * TPD)))
            bus.write("Acceleration", j, max(1, math.floor(cfg.a_max_deg_s2 * TPD / 100)))
        timer = timer or (time.perf_counter if clock is time.monotonic else clock)
        arm = FilteredArm(bus, cal, clock=timer, test_limit_deg=test_limit_deg)
        if not arm.power_on():
            raise RuntimeError(arm.message)
        fcfg = follower_config or FollowerConfig(target_class=target_class, min_conf=min_conf,
                                                 invert_x=invert_x, invert_y=invert_y)
        return cls(arm, SafetyGovernor(arm, cfg, clock=clock), ObjectFollower(fcfg), bus=bus, camera=camera,
                   detector=detector, logger=logger, clock=clock, mode="dry_run", sync_vision=sync_vision,
                   agent_enabled=agent_enabled, snapshot_dir=snapshot_dir, show_grid=show_grid,
                   min_conf=min_conf, owns_camera=owns_camera, timer=timer)

    @classmethod
    def create_mujoco(cls, env, test_limit_deg=60.0, v_max=5.0, a_max=20.0, joints=MUJOCO_DEFAULT_JOINTS,
                      follower_config=None, target_class=None, min_conf=0.5, invert_x=False, invert_y=False,
                      require_deadman=True, camera=None, detector=None, logger=None, snapshot_dir=None,
                      show_grid=True, agent_enabled=False, owns_camera=True, clock=time.monotonic):
        from sim.mujoco_sim import MuJoCoBus, MuJoCoCamera, simulated_calibration

        cal = simulated_calibration()
        bus = MuJoCoBus(env, calibration=cal)
        camera = camera or MuJoCoCamera(env)
        windows = {j: (-float(test_limit_deg), float(test_limit_deg)) for j in g.JOINTS}
        cfg = GovernorConfig(v_max_deg_s=v_max, a_max_deg_s2=a_max, test_limit_deg=test_limit_deg,
                             active_joints=tuple(joints), workspace_window_deg=windows,
                             require_deadman=require_deadman)
        for j in g.JOINTS:
            bus.write("Goal_Velocity", j, max(1, round(cfg.v_max_deg_s * TPD)))
            bus.write("Acceleration", j, max(1, math.floor(cfg.a_max_deg_s2 * TPD / 100)))
        timer = time.perf_counter if clock is time.monotonic else clock
        arm = FilteredArm(bus, cal, clock=timer, test_limit_deg=test_limit_deg)
        if not arm.power_on():
            raise RuntimeError(arm.message)
        fcfg = follower_config or FollowerConfig(target_class=target_class, min_conf=min_conf,
                                                 invert_x=invert_x, invert_y=invert_y)
        return cls(arm, SafetyGovernor(arm, cfg, clock=clock), ObjectFollower(fcfg), bus=bus, camera=camera,
                   detector=detector, logger=logger, clock=clock, mode="mujoco", agent_enabled=agent_enabled,
                   snapshot_dir=snapshot_dir, show_grid=show_grid, min_conf=min_conf, owns_camera=owns_camera,
                   timer=timer)

    @classmethod
    def create_real(cls, cal_path, confirm_live=False, test_limit_deg=3.0, v_max=5.0, a_max=20.0,
                    torque_limit=800, joints=("shoulder_pan",), target_class=None, min_conf=0.5,
                    invert_x=False, invert_y=False, camera=None, detector=None, logger=None,
                    snapshot_dir=None, show_grid=True, owns_camera=False):
        if not confirm_live:
            raise PermissionError("--real needs --confirm-live")
        if not os.path.isfile(cal_path):
            raise FileNotFoundError(f"calibration file not found: {cal_path}")
        from control.rig import load_robot_calibration

        cal = load_robot_calibration(cal_path)
        cfg = GovernorConfig(v_max_deg_s=v_max, a_max_deg_s2=a_max, test_limit_deg=test_limit_deg,
                             active_joints=tuple(joints), require_deadman=True)
        from hardware.win_bus import disable_and_verify_torque, open_windows_real_bus

        min_conf_val = strict_finite_float(min_conf)
        if min_conf_val is None or not 0.0 <= min_conf_val <= 1.0:
            raise ValueError("min_conf must be finite and in [0, 1]")
        follower = ObjectFollower(FollowerConfig(
            target_class=target_class, min_conf=min_conf, invert_x=invert_x, invert_y=invert_y,
        ))
        bus = open_windows_real_bus(
            cal,
            vel_deg_s=cfg.v_max_deg_s,
            accel_deg_s2=cfg.a_max_deg_s2,
            torque_limit=int(torque_limit),
        )
        torque_attempted = False
        try:
            arm = FilteredArm(bus, cal, clock=time.perf_counter, test_limit_deg=test_limit_deg)
            torque_attempted = True
            if not arm.power_on():
                raise RuntimeError(arm.message)
            return cls(arm, SafetyGovernor(arm, cfg), follower, bus=bus, camera=camera, detector=detector,
                       logger=logger, mode="real", snapshot_dir=snapshot_dir, show_grid=show_grid,
                       min_conf=min_conf, owns_camera=owns_camera)
        except BaseException as exc:
            if torque_attempted:
                disable_and_verify_torque(bus, g.JOINTS, exc)
            try:
                bus.disconnect(disable_torque=False)
            except Exception as disconnect_error:
                exc.add_note(f"servo disconnect failed: {disconnect_error}")
            raise

    def set_deadman(self, pressed):
        with self.lock:
            self.governor.set_deadman(pressed, self.clock())

    def _halt_agent(self):
        self.agent_enabled = False
        if self.follow_enabled:
            self.follow_enabled = False
            self.follower.reset()

    def key_hold(self):
        with self.lock:
            self.governor.hold("operator_hold", operator=True)
            self._halt_agent()

    def key_estop(self):
        with self.lock:
            try:
                self.governor.trigger_estop()
            finally:
                self._halt_agent()
            self.tick(0.0)

    def clear_deadman(self):
        with self.lock:
            self.governor.clear_deadman()

    def focus_lost(self):
        with self.lock:
            self.governor.set_focus(False)
            self.governor.clear_deadman()
            self._halt_agent()

    def focus_gained(self):
        with self.lock:
            self.governor.set_focus(True)

    def release_hold(self):
        with self.lock:
            self.governor.release_hold()
            if (
                not self.governor.estop_latched
                and getattr(self.arm, "state", None) == "held"
                and hasattr(self.arm, "resume_hold")
            ):
                self.arm.resume_hold()

    def _at_calibrated_rest(self):
        self.arm.read_present()
        return all(abs(float(self.arm.present[j]) - float(g.REST[j])) <= REST_TOL_DEG * TPD
                   for j in BODY_JOINTS)

    def request_safe_shutdown(self):
        with self.lock:
            self._halt_agent()
            if self.arm.state == "off":
                return True
            gov = self.governor
            if (gov.estop_latched or gov.operator_hold or self.arm.state != "on"
                    or (self.mode == "real" and gov._hold is not None)):
                return False
            if gov._shutdown:
                return True
            if self.mode != "real":
                self._shutdown_requested = gov.begin_safe_shutdown()
                return self._shutdown_requested
            if not self.arm.has_calibrated_rest:
                self.last_error = "calibrated_rest_unavailable"
                return False
            try:
                self.arm.read_present()
                for j in BODY_JOINTS:
                    if not self.arm.limits[j][0] <= g.REST[j] <= self.arm.limits[j][1]:
                        return False
                    if j not in gov.cfg.active_joints and abs(self.arm.present[j] - g.REST[j]) > REST_TOL_DEG * TPD:
                        return False
                targets = {j: (g.REST[j] - self.arm.anchor[j]) / TPD for j in gov.cfg.active_joints}
                self._shutdown_requested = gov.begin_safe_shutdown(targets)
                self.arm.protect_shutdown_feedback = self._shutdown_requested
            except Exception as exc:
                self.last_error = f"rest_feedback:{exc}"
            return self._shutdown_requested

    def shutdown(self):
        requested = self.request_safe_shutdown()
        if self.arm.state == "off":
            return {"ok": True, "state": "SHUTDOWN", "torque_enabled": False}
        if requested:
            return {"ok": True, "state": "SHUTDOWN_PENDING", "torque_enabled": True}
        return {"ok": False, "state": self.governor.state, "torque_enabled": True, "error": "rest_not_verified"}

    def force_off(self):
        if self.mode == "real":
            return self.request_safe_shutdown()
        with self.lock:
            self._halt_agent()
            return self.arm.power_off("강제 해제")

    def set_agent_enabled(self, enabled):
        with self.lock:
            if enabled and (self.governor.state == "ESTOP" or self._shutdown_requested or self.arm.state == "off"):
                return False
            if not enabled:
                self._halt_agent()
                self._freeze_target()
            self.agent_enabled = bool(enabled)
            return self.agent_enabled

    @property
    def finished(self):
        return self._shutdown_requested and (self.arm.state == "off" or self.governor.estop_latched)

    def set_follow(self, enabled, target_class=_UNSET, invert_x=None, invert_y=None):
        with self.lock:
            if target_class is not _UNSET:
                self.follower.set_target_class(target_class or None)
            self.follower.set_invert(invert_x, invert_y)
            enabled = bool(enabled) and self.governor.state != "ESTOP" and not self._shutdown_requested
            if enabled and not self.follow_enabled:
                self.follower.reset()
            if self.follow_enabled and not enabled:
                self.follower.reset()
                self._freeze_target()
            self.follow_enabled = enabled
            return self.follow_state()

    def follow_state(self):
        c = self.follower.config
        return {"enabled": self.follow_enabled, "target_class": c.target_class,
                "invert_x": c.invert_x, "invert_y": c.invert_y}

    def _freeze_target(self):
        tel = self.governor.telemetry()
        if not tel.governed_deg:
            return
        a = self.governor.cfg.a_max_deg_s2
        stop = {}
        for j, cmd in tel.governed_deg.items():
            d = tel.target_deg.get(j, cmd) - cmd
            sd = tel.velocity_deg_s ** 2 / (2 * a)
            stop[j] = cmd + math.copysign(min(abs(d), sd), d)
        self.governor.request_targets_deg(stop)

    def _detect(self, frame):
        with self._detect_lock:
            return self.detector.detect(frame, min_conf=self.min_conf)

    def _vision_step(self):
        if self.camera is None or self.detector is None:
            return False
        latest = self.camera.get_latest()
        if latest is None or latest[2] == self._seen_seq:
            return False
        frame, ts, seq = latest
        self._seen_seq = seq
        try:
            dets = self._detect(frame)
            self.vision_error = None
        except Exception as e:
            dets, self.vision_error = [], f"{type(e).__name__}: {e}"
        with self.lock:
            self._vision = _Vision(frame, ts, seq, dets)
            self.vision_frames += 1
            self.detections_total += len(dets)
            for d in dets:
                self.classes_seen[d.cls_name] = self.classes_seen.get(d.cls_name, 0) + 1
        return True

    def _follow_step(self, now):
        v = self._vision
        tel = self.governor.telemetry()
        if v is None or not tel.governed_deg:
            return
        stale_s = self.follower.config.stale_timeout_s
        fresh = v.seq != self._followed_seq
        if not fresh and now - v.ts <= stale_s:
            return
        self._followed_seq = v.seq
        anchor = dict(tel.governed_deg)
        upd = self.follower.update(v.dets if fresh else [], now, anchor, frame_ts=v.ts)
        self.follow_update = upd
        if upd.state == "HOLD":
            self._freeze_target()
        elif upd.changed and upd.goal_deg:
            goal = {j: upd.goal_deg[j] for j in self.governor.cfg.active_joints if j in upd.goal_deg}
            if goal:
                self.governor.request_targets_deg(goal)

    def tick(self, dt=None):
        with self.lock:
            now = self.clock()
            tnow = self.timer()
            if self.camera is not None:
                self.governor.mark_camera_healthy(bool(self.camera.is_healthy()), now)
            if self.sync_vision:
                self._vision_step()
            if self.follow_enabled:
                self._follow_step(now)
            gov = self.governor
            if gov.estop_latched and self.arm.state != "held":
                gov.retry_estop_hold()
            tel = gov.step(dt)
            self.arm.tick()
            if gov.estop_latched and self.arm.state == "held":
                gov.record_estop_hold(self.arm.hold_confirmed, self.arm.message)
                tel = gov.telemetry()
            if self.mode == "real" and tel.state == "SHUTDOWN" and self.arm.state == "on":
                try:
                    settled = not gov.has_pending_target and self._at_calibrated_rest()
                except Exception as exc:
                    settled = False
                    self.last_error = f"rest_feedback:{exc}"
                    self.arm.stop_hold(self.last_error)
                    gov.hold("rest_feedback_failed")
                if not settled:
                    self._rest_settled_since = None
                elif self._rest_settled_since is None:
                    self._rest_settled_since = tnow
                elif tnow - self._rest_settled_since >= PHYSICAL_SETTLE_DWELL_S:
                    self.arm.power_off("세션 종료: 쉬는 자세에서 힘 꺼짐")
            if hasattr(self.bus, "step"):
                eff = dt if dt is not None else (0.0 if self._last_tick_t is None else tnow - self._last_tick_t)
                self.bus.step(max(0.0, min(eff, 0.05)))
            self._last_tick_t = tnow
            if self.logger is not None:
                self.logger.log(tel, t=now)
            self._cond.notify_all()
            return tel

    def _loop(self, hz):
        period = 1.0 / hz
        nxt = last = self.timer()
        while not self._stop.is_set():
            now = self.timer()
            try:
                self.tick(period if self.mode == "mujoco" else now - last)
            except Exception as e:
                self.last_error = f"{type(e).__name__}: {e}"
                try:
                    self.governor.hold("internal_error")
                except Exception:
                    pass
            last = now
            nxt += period
            delay = nxt - self.timer()
            if delay < -0.1:
                nxt = self.timer()
            time.sleep(max(0.0, delay))

    def _vision_loop(self):
        while not self._stop.is_set():
            if not self._vision_step():
                time.sleep(0.005)

    def start_loop(self, hz=50.0):
        hz_val = strict_finite_float(hz)
        if hz_val is None or hz_val <= 0.0:
            raise ValueError("hz must be a positive finite number")
        self._spawn(self._loop, "SessionTick", hz_val)

    def start_vision(self):
        if self.camera is not None and self.detector is not None:
            self._spawn(self._vision_loop, "SessionVision")

    def _spawn(self, fn, name, *args):
        t = threading.Thread(target=fn, args=args, name=name, daemon=True)
        self._threads.append(t)
        t.start()

    @property
    def loop_running(self):
        return any(t.name == "SessionTick" and t.is_alive() for t in self._threads)

    def stop_loop(self):
        self._stop.set()
        alive = []
        for t in self._threads:
            t.join(timeout=3.0)
            if t.is_alive():
                alive.append(t)
        self._threads = alive
        if not alive:
            self._stop.clear()
        return not alive

    def _require_agent(self):
        if not self.agent_enabled:
            raise BridgeError(403, "agent_disabled", detail="human must enable the AI bridge switch")

    def _require_moving_allowed(self):
        tel = self.governor.telemetry()
        if tel.state in STOPPED_STATES:
            raise BridgeError(409, f"held:{tel.hold_reason or tel.state.lower()}", state=tel.state)

    def agent_step(self, deltas, wait=True, timeout_s=5.0, snapshot=False):
        timeout_val = strict_finite_float(timeout_s)
        if timeout_val is None or not 0.0 < timeout_val <= 60.0:
            raise BridgeError(400, "bad_request", detail="timeout_s must be in (0, 60]")
        if not isinstance(deltas, dict) or not deltas:
            raise BridgeError(400, "bad_request", detail="deltas must be a non-empty object")
        parsed_deltas = {}
        for k, v in deltas.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise BridgeError(400, "bad_request", detail=f"delta for {k} must be a number")
            parsed_deltas[k] = strict_finite_float(v)
        with self.lock:
            self._require_agent()
            if any(v is None for v in parsed_deltas.values()):
                raise BridgeError(422, "non_finite")
            allowed = self.governor.cfg.active_joints
            bad = [j for j in parsed_deltas if j not in allowed]
            if bad:
                raise BridgeError(422, "joint_not_allowed", joints=bad, allowed=list(allowed))
            if any(abs(v) > self.governor.cfg.max_cmd_delta_deg + 1e-12 for v in parsed_deltas.values()):
                raise BridgeError(422, "rejected", detail="step exceeds max_cmd_delta",
                                  max_cmd_delta_deg=self.governor.cfg.max_cmd_delta_deg)
            self._require_moving_allowed()
            before = dict(self.governor.telemetry().target_deg)
            tick0 = self.governor.telemetry().tick_count
            deltas = parsed_deltas
            if not self.governor.request_relative_step_deg(deltas):
                raise BridgeError(422, "rejected", detail="step exceeds max_cmd_delta or was refused",
                                  max_cmd_delta_deg=self.governor.cfg.max_cmd_delta_deg)
            after = self.governor.telemetry().target_deg
            clamped = {j: True for j, v in deltas.items()
                       if abs(after.get(j, 0.0) - before.get(j, 0.0) - v) > 1e-9}
        out = {"ok": True, "accepted": True, "settled": False, "timed_out": False, "clamped": clamped}
        if wait and self.loop_running:
            out["settled"], out["timed_out"] = self._wait_settled(tick0, timeout_val)
        tel = self.governor.telemetry()
        out["state"] = tel.state
        out["telemetry"] = tel.to_dict()
        if snapshot:
            out["snapshot_path"] = self.snapshot()["snapshot_path"]
        return out

    def _wait_settled(self, tick0, timeout_s):
        timeout_val = strict_finite_float(timeout_s)
        if timeout_val is None or timeout_val <= 0.0:
            raise BridgeError(400, "bad_request", detail="timeout_s must be in (0, 60]")
        end = time.monotonic() + timeout_val
        dwell = PHYSICAL_SETTLE_DWELL_S if getattr(self.bus, "physical", False) else 0.0
        ready_since = None
        with self._cond:
            while True:
                tel = self.governor.telemetry()
                if tel.tick_count > tick0:
                    if tel.state == "READY":
                        ready_since = ready_since if ready_since is not None else time.monotonic()
                        if time.monotonic() - ready_since >= dwell:
                            return True, False
                    else:
                        ready_since = None
                    if tel.state in STOPPED_STATES or tel.state == "SHUTDOWN":
                        return False, False
                left = end - time.monotonic()
                if left <= 0:
                    return False, True
                self._cond.wait(min(left, 0.1))

    def agent_follow(self, enabled, **kw):
        if enabled:
            with self.lock:
                self._require_agent()
                self._require_moving_allowed()
        return {"ok": True, "follow": self.set_follow(enabled, **kw)}

    def agent_rest(self):
        with self.lock:
            self._require_agent()
            self._require_moving_allowed()
            ok = self.governor.request_targets_deg({j: 0.0 for j in self.governor.cfg.active_joints})
        if not ok:
            raise BridgeError(422, "rejected")
        return {"ok": True, "accepted": True}

    def agent_hold(self):
        with self.lock:
            self.governor.hold("agent_hold")
        return {"ok": True, "state": "HOLD"}

    def agent_estop(self):
        self.key_estop()
        return {"ok": True, "state": "ESTOP"}

    def status(self):
        with self.lock:
            tel = self.governor.telemetry()
            cfg = self.governor.cfg
            return jsonable({
                "ok": True, "mode": self.mode, "state": tel.state, "hold_reason": tel.hold_reason,
                "agent_enabled": self.agent_enabled, "follow": self.follow_state(),
                "follow_state": None if self.follow_update is None else self.follow_update.state,
                "telemetry": tel.to_dict(), "allowed_joints": list(cfg.active_joints),
                "limits": {"v_max_deg_s": cfg.v_max_deg_s, "a_max_deg_s2": cfg.a_max_deg_s2,
                           "test_limit_deg": cfg.test_limit_deg, "max_cmd_delta_deg": cfg.max_cmd_delta_deg,
                           "max_step_deg": cfg.max_step_deg},
                "camera_healthy": None if self.camera is None else bool(self.camera.is_healthy()),
                "vision_error": self.vision_error,
            })

    def follower_overlay_info(self):
        c = self.follower.config
        info = {"deadband_norm": c.deadband_norm}
        ref = getattr(self.follower, "_ref", None)
        if ref is not None:
            info["ref_center"] = (ref[0], ref[1])
        upd = self.follow_update if self.follow_enabled else None
        if upd is not None:
            info.update(state=upd.state, acquire_progress=upd.acquire_progress,
                        filtered_center=upd.filtered_center, error_norm=upd.error_norm)
        return info

    def render_frame(self, allow_detect=True):
        latest = self.camera.get_latest() if self.camera is not None else None
        if latest is None:
            return None, []
        frame, _ts, seq = latest
        v = self._vision
        if v is not None and (v.seq == seq or not allow_detect):
            dets = v.dets
        else:
            dets = self._detect(frame) if allow_detect and self.detector else []
        upd = self.follow_update if self.follow_enabled else None
        img = render_annotated_snapshot(
            frame, dets, locked_det=None if upd is None else upd.locked_detection,
            follower_info=self.follower_overlay_info() if self.follow_enabled else None,
            telemetry_dict=format_telemetry_for_overlay(self.governor.telemetry(), self.arm),
            show_grid=self.show_grid)
        return img, dets

    def snapshot(self):
        import cv2
        img, dets = self.render_frame()
        if img is None:
            raise BridgeError(503, "no_frame", detail="camera has produced no frame yet")
        with self.lock:
            self._snap_n += 1
            n = self._snap_n
        os.makedirs(self.snapshot_dir, exist_ok=True)
        path = os.path.join(self.snapshot_dir, f"snapshot_{os.getpid()}_{int(time.time())}_{n:04d}.png")
        if not cv2.imwrite(path, img):
            raise BridgeError(500, "snapshot_write_failed")
        return jsonable({"ok": True, "snapshot_path": path, "detections": [detection_to_dict(d) for d in dets],
                         "telemetry": self.governor.telemetry().to_dict()})

    def close(self):
        if self._closed:
            return
        if not self.stop_loop():
            if self.owns_camera and self.camera is not None:
                self.camera.stop()
            if not self.stop_loop():
                return False
        self._closed = True
        with self.lock:
            if self.arm.state != "off" and self.request_safe_shutdown():
                deadline = time.monotonic() + 8.0
                while time.monotonic() < deadline and self.arm.state == "on":
                    tel = self.tick(0.02)
                    if tel.state in STOPPED_STATES:
                        break
                    time.sleep(0.02)
            if self.arm.state == "on":
                self.arm.stop_hold()
            if self.arm.state != "off":
                self.arm.message = "세션 종료: 쉬는 자세 미확인 — 힘 유지"
            if self.owns_camera and self.camera is not None:
                self.camera.stop()
            if self.logger is not None:
                self.logger.close()
            if self.mode == "real" and self.bus is not None:
                self.bus.disconnect(disable_torque=False)
            if self.mode == "mujoco" and self.bus is not None:
                self.bus.close()
            return self.arm.state == "off"


def build_default_detector(model_path, conf=0.5):
    ensure_ultralytics_config_dir()
    from vision.object_detector import YoloObjectDetector
    return YoloObjectDetector(model_path, conf_default=conf)


import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths

paths.ensure_import_paths()

import argparse
import base64
import json
import os
import shutil
import signal
import threading
import time

from app.cli_common import validate_live_hardware_gate
from bridge.ctl import default_session_file
from control.follow import FollowSession, build_default_detector
from control.server import SessionServer
from safety.governor import CsvTelemetryLogger, verify_telemetry_csv

HERE = str(paths.REPO_ROOT)
FORBIDDEN_MODULES = ("serial", "lerobot", "rustypot", "scservo_sdk", "hardware.win_bus")
MUJOCO_DEFAULT_TEST_LIMIT = 60.0
MUJOCO_MAX_TEST_LIMIT = 90.0
MUJOCO_DEFAULT_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
HEADLESS_POLL_S = 0.05
HEADLESS_OFF_GRACE_S = 1.5
HEADLESS_SHUTDOWN_TIMEOUT_S = 90.0
UI_FONT = ("Malgun Gothic", 11)
UI_FONT_BIG = ("Malgun Gothic", 22, "bold")
MONO_FONT = ("Consolas", 11)
ANY_CLASS = "(전체)"
COCO_FALLBACK = ["person", "bottle", "cup", "cell phone", "book", "laptop", "mouse", "keyboard", "apple",
                 "banana", "orange", "scissors", "remote", "chair", "backpack"]

def add_arguments(ap):
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="가짜 버스(기본). 시리얼 import 없음")
    mode.add_argument("--real", action="store_true", help="실물. --confirm-live 와 --cal 필요")
    mode.add_argument("--mujoco", action="store_true", help="MuJoCo 측면 카메라 시뮬레이션. 시리얼 import 없음")
    ap.add_argument("--confirm-live", action="store_true")
    ap.add_argument("--cal", default=None, help="캘리브레이션 JSON(실물 필수)")
    ap.add_argument("--v-max", type=float, default=5.0, help="최대 속도 °/s (상한 15)")
    ap.add_argument("--a-max", type=float, default=20.0, help="최대 가속 °/s² (상한 40)")
    ap.add_argument("--test-limit", type=float, default=None, help="시작 자세 ±도 (기본 3, --mujoco 는 60, --mujoco 최대 90)")
    ap.add_argument("--joints", default=None, help="쉼표로 구분한 활성 관절 (기본 shoulder_pan, --mujoco 는 gripper 제외 전부)")
    ap.add_argument("--target", default=None, help="추종할 클래스 이름(없으면 전체)")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--model", default=str(paths.DEFAULT_YOLO_MODEL))
    ap.add_argument("--camera-index", type=int, default=0)
    ap.add_argument("--invert-x", action="store_true")
    ap.add_argument("--invert-y", action="store_true")
    ap.add_argument("--no-grid", action="store_true")
    ap.add_argument("--serve", action="store_true", help="127.0.0.1 에이전트 브리지 시작")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--headless-smoke-seconds", type=float, default=None, help="창 없이 N초 실행(--dry-run 전용)")
    ap.add_argument("--snapshot-out", default=None)
    ap.add_argument("--allow-dry-run-no-deadman", action="store_true", help="Shift 없이 이동(--dry-run/--mujoco 전용)")
    ap.add_argument("--headless", action="store_true", help="Tk 창 없이 50 Hz 제어 루프만 실행(--dry-run/--mujoco 전용)")
    ap.add_argument("--agent-enabled", action="store_true", help="AI 브리지를 처음부터 허용(--headless 전용)")
    ap.add_argument("--token-file", default=None, help="브리지 세션(URL+토큰) JSON 경로")
    ap.add_argument("--telemetry-csv", default=None, help="텔레메트리 CSV 경로")
    ap.add_argument("--mujoco-metrics-out", default=None, help="MuJoCo 정답 지표 JSON 경로(--mujoco 전용)")
    ap.add_argument("--mujoco-frames-dir", default=None, help="MuJoCo 키프레임 PNG 폴더(--mujoco 전용)")


def finalize_args(args):
    if args.test_limit is None:
        args.test_limit = MUJOCO_DEFAULT_TEST_LIMIT if args.mujoco else 3.0
    if args.joints is None:
        args.joints = ",".join(MUJOCO_DEFAULT_JOINTS) if args.mujoco else "shoulder_pan"
    return args


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="SO-101 물체 추종 (기본: --dry-run)")
    add_arguments(ap)
    return finalize_args(ap.parse_args(argv))

def resolve_mode(args):
    if args.real:
        return "real"
    return "mujoco" if args.mujoco else "dry_run"

def validate_gate(args):
    if args.real:
        err = validate_live_hardware_gate(
            args.confirm_live,
            args.cal,
            confirm_error="--real 은 --confirm-live 가 필요합니다. 아무것도 열지 않았습니다.",
            cal_error_prefix="--real 은 존재하는 --cal <json> 이 필요합니다: ",
        )
        if err is not None:
            return err
        if args.allow_dry_run_no_deadman:
            return "--allow-dry-run-no-deadman 은 --dry-run 에서만 쓸 수 있습니다."
        if args.headless_smoke_seconds is not None:
            return "--headless-smoke-seconds 는 --dry-run 전용입니다."
        if args.headless or args.agent_enabled:
            return "--headless / --agent-enabled 는 --dry-run 또는 --mujoco 전용입니다."
    if args.agent_enabled and not args.headless:
        return "--agent-enabled 는 --headless 와 함께만 쓸 수 있습니다."
    if args.mujoco:
        if not 0 < args.test_limit <= MUJOCO_MAX_TEST_LIMIT:
            return f"--mujoco 의 --test-limit 은 0 초과 {MUJOCO_MAX_TEST_LIMIT:g} 이하여야 합니다: {args.test_limit}"
    elif args.mujoco_metrics_out or args.mujoco_frames_dir:
        return "--mujoco-metrics-out / --mujoco-frames-dir 는 --mujoco 전용입니다."
    return None

def _resolve_model(path):
    if os.path.isabs(path) or os.path.isfile(path):
        return path
    return os.path.join(HERE, path)

def default_camera(args):
    from vision.camera_devices import WinCamera
    return WinCamera(device_index=args.camera_index)

def default_detector(args):
    return build_default_detector(_resolve_model(args.model), conf=args.conf)

def build_session(args, camera, detector, sim=None, logger=None):
    joints = tuple(j.strip() for j in args.joints.split(",") if j.strip())
    common = dict(test_limit_deg=args.test_limit, v_max=args.v_max, a_max=args.a_max, joints=joints,
                  target_class=args.target, min_conf=args.conf, invert_x=args.invert_x, invert_y=args.invert_y,
                  camera=camera, detector=detector, show_grid=not args.no_grid, owns_camera=True)
    if args.real:
        return FollowSession.create_real(args.cal, confirm_live=args.confirm_live, **common)
    logger = logger or CsvTelemetryLogger(args.telemetry_csv)
    if args.mujoco:
        return FollowSession.create_mujoco(sim, require_deadman=not args.allow_dry_run_no_deadman,
                                               logger=logger, agent_enabled=args.agent_enabled, **common)
    if args.cal:
        from control.rig import load_robot_calibration

        cal = load_robot_calibration(args.cal)
    else:
        cal = None
    return FollowSession.create_dry_run(cal=cal, require_deadman=not args.allow_dry_run_no_deadman,
                                            logger=logger, agent_enabled=args.agent_enabled, **common)

def _loaded_forbidden():
    return [m for m in FORBIDDEN_MODULES if m in sys.modules]

def run_smoke(args, session, camera, server):
    seconds = args.headless_smoke_seconds
    out = {"mode": resolve_mode(args), "seconds": seconds, "error": None}
    try:
        camera.start()
    except Exception as e:
        out["error"] = f"camera start failed: {e}"
    session.start_vision()
    session.start_loop()
    end = time.monotonic() + 8.0
    while out["error"] is None and camera.get_latest() is None and time.monotonic() < end:
        time.sleep(0.05)
    if out["error"] is None and camera.get_latest() is None:
        out["error"] = "camera produced no frame"
    session.set_follow(True, target_class=args.target)
    time.sleep(seconds)
    snap_path = None
    if out["error"] is None:
        try:
            snap = session.snapshot()
            snap_path = snap["snapshot_path"]
            if args.snapshot_out:
                os.makedirs(os.path.dirname(os.path.abspath(args.snapshot_out)), exist_ok=True)
                shutil.copyfile(snap_path, args.snapshot_out)
                snap_path = args.snapshot_out
        except Exception as e:
            out["error"] = f"snapshot failed: {e}"
    session.request_safe_shutdown()
    end = time.monotonic() + 15.0
    while not session.finished and time.monotonic() < end:
        time.sleep(0.02)
    latest = camera.get_latest()
    info = getattr(camera, "info", None)
    csv_path = session.logger.path if session.logger is not None else None
    tel = session.governor.telemetry()
    session.close()
    out.update(
        camera=getattr(info, "friendly_name", None), frames_captured=0 if latest is None else latest[2],
        frames_processed=session.vision_frames, detections_total=session.detections_total,
        classes=session.classes_seen, yolo_device=getattr(session.detector, "device", None),
        vision_error=session.vision_error, follow_state=None if session.follow_update is None
        else session.follow_update.state, final_state=tel.state, shutdown_clean=session.finished,
        snapshot=snap_path, snapshot_bytes=os.path.getsize(snap_path) if snap_path and os.path.exists(snap_path) else 0,
        csv=csv_path, bridge=None if server is None else server.url)
    try:
        out["csv_verify"] = verify_telemetry_csv(csv_path) if csv_path else None
    except AssertionError as e:
        out["csv_verify"] = None
        out["error"] = out["error"] or f"csv verify failed: {e}"
    if out["shutdown_clean"] is False:
        out["error"] = out["error"] or "safe shutdown did not complete"
    out["forbidden_modules_loaded"] = _loaded_forbidden()
    print(json.dumps({"smoke": out}, ensure_ascii=False, default=str), flush=True)
    return 0 if out["error"] is None else 3

class ObjectApp:

    GUI_MS = 50

    def __init__(self, root, session, auto_loop=True, class_names=None):
        import tkinter as tk
        from tkinter import ttk

        self.tk, self.root, self.session = tk, root, session
        self.signals = 0
        self.closing = False
        self._photo = None
        self._shown_deadman = None
        root.title("SO-101 물체 추종 [" + {"real": "실물", "mujoco": "MUJOCO"}.get(session.mode, "DRY-RUN") + "]")
        root.configure(padx=8, pady=6)

        self.video = tk.Label(root, width=640, height=480, bg="black")
        self.video.pack()

        row = tk.Frame(root)
        row.pack(fill="x", pady=4)
        names = sorted(class_names or (session.detector.class_names.values() if session.detector is not None
                                       and hasattr(session.detector, "class_names") else COCO_FALLBACK))
        self.target_var = tk.StringVar(value=session.follower.config.target_class or ANY_CLASS)
        tk.Label(row, text="대상", font=UI_FONT).pack(side="left")
        self.target_box = ttk.Combobox(row, textvariable=self.target_var, values=[ANY_CLASS] + names,
                                       width=16, state="readonly", font=UI_FONT)
        self.target_box.pack(side="left", padx=4)
        self.target_box.bind("<<ComboboxSelected>>", lambda _e: self.apply_target())
        self.apply_button = tk.Button(row, text="적용", font=UI_FONT, takefocus=0, command=self.apply_target)
        self.apply_button.pack(side="left")
        self.follow_button = tk.Button(row, text="추종 시작", font=UI_FONT, takefocus=0, width=12,
                                       command=self.on_follow_toggle)
        self.follow_button.pack(side="left", padx=8)
        self.invert_x_var = tk.BooleanVar(value=session.follower.config.invert_x)
        self.invert_y_var = tk.BooleanVar(value=session.follower.config.invert_y)
        for text, var in (("Invert X", self.invert_x_var), ("Invert Y", self.invert_y_var)):
            tk.Checkbutton(row, text=text, variable=var, font=UI_FONT, takefocus=0,
                           command=self.on_invert).pack(side="left")
        self.agent_var = tk.BooleanVar(value=session.agent_enabled)
        tk.Checkbutton(row, text="AI 브리지 허용", variable=self.agent_var, font=UI_FONT, takefocus=0,
                       fg="#1565c0", command=self.on_agent_toggle).pack(side="right")

        self.deadman_label = tk.Label(root, text="", font=MONO_FONT, anchor="w")
        self.deadman_label.pack(fill="x")
        self.state_label = tk.Label(root, text="", font=MONO_FONT, anchor="w")
        self.state_label.pack(fill="x")

        self.estop_button = tk.Label(root, text="■  E-STOP (현재 위치 유지)  —  Space", bg="#c62828", fg="white",
                                     font=UI_FONT_BIG, pady=14)
        self.estop_button.pack(fill="x", pady=(8, 4))
        self.estop_button.bind("<Button-1>", lambda _e: self.on_estop())
        brow = tk.Frame(root)
        brow.pack(fill="x")
        tk.Button(brow, text="HOLD (Esc)", font=UI_FONT, takefocus=0, command=self.on_hold).pack(
            side="left", expand=True, fill="x")
        tk.Button(brow, text="재개", font=UI_FONT, takefocus=0, command=self.on_resume).pack(
            side="left", expand=True, fill="x")
        tk.Button(brow, text="안전 종료 (q)", font=UI_FONT, takefocus=0, command=self.on_quit).pack(
            side="left", expand=True, fill="x")
        tk.Label(root, text="Shift 누르는 동안만 이동 · Space 즉시 힘 끄기 · Esc 일시정지 · q 천천히 쉬는 자세 후 종료",
                 font=UI_FONT, fg="#555").pack()

        root.bind_all("<KeyPress-Shift_L>", lambda _e: self.on_shift(True))
        root.bind_all("<KeyPress-Shift_R>", lambda _e: self.on_shift(True))
        root.bind_all("<KeyRelease-Shift_L>", lambda _e: self.on_shift(False))
        root.bind_all("<KeyRelease-Shift_R>", lambda _e: self.on_shift(False))
        root.bind_all("<space>", lambda _e: self.on_estop() or "break")
        root.bind_all("<Escape>", lambda _e: self.on_hold())
        root.bind_all("<KeyPress-q>", lambda _e: self.on_quit())
        root.bind_all("<KeyPress-Q>", lambda _e: self.on_quit())
        root.bind("<FocusOut>", lambda _e: self.on_focus_out())
        root.bind("<FocusIn>", lambda _e: root.after(30, self._focus_check))
        root.bind("<Unmap>", lambda _e: self.on_unmap())
        root.protocol("WM_DELETE_WINDOW", self.on_quit)
        if auto_loop:
            root.focus_force()
            root.after(self.GUI_MS, self.loop)

    def on_shift(self, pressed):
        self.session.set_deadman(pressed)

    def on_estop(self):
        self.session.key_estop()
        self.agent_var.set(False)
        return "break"

    def on_hold(self):
        self.session.key_hold()
        self._sync_controls()

    def on_resume(self):
        self.session.release_hold()

    def on_quit(self):
        if self.closing or self.session.arm.state == "off":
            if self.session.governor.estop_latched:
                self.session.request_safe_shutdown()
                self.root.destroy()
                return
            self.session.force_off()
            self.session.request_safe_shutdown()
            self.root.destroy()
            return
        self.closing = True
        self.agent_var.set(False)
        self.session.request_safe_shutdown()

    def on_signal(self, *_):
        self.signals += 1

    def on_agent_toggle(self):
        self.agent_var.set(self.session.set_agent_enabled(self.agent_var.get()))
        self._sync_controls()

    def _sync_controls(self):
        self.follow_button.config(text="추종 일시정지" if self.session.follow_enabled else "추종 시작")
        self.agent_var.set(self.session.agent_enabled)

    def apply_target(self):
        name = self.target_var.get().strip()
        self.session.set_follow(self.session.follow_enabled, target_class=None if name in ("", ANY_CLASS) else name)
        self.root.focus_set()

    def on_follow_toggle(self):
        on = self.session.set_follow(not self.session.follow_enabled)["enabled"]
        self.follow_button.config(text="추종 일시정지" if on else "추종 시작")

    def on_invert(self):
        self.session.set_follow(self.session.follow_enabled, invert_x=self.invert_x_var.get(),
                                invert_y=self.invert_y_var.get())

    def on_focus_out(self):
        self.session.clear_deadman()
        self.root.after(30, self._focus_check)

    def on_unmap(self):
        self.session.focus_lost()
        self._sync_controls()

    def _focus_check(self):
        if self.root.focus_displayof() is None:
            self.session.focus_lost()
        else:
            self.session.focus_gained()
        self._sync_controls()

    def render(self):
        import cv2
        img, _dets = self.session.render_frame(allow_detect=False)
        if img is None:
            return False
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            return False
        self._photo = self.tk.PhotoImage(data=base64.b64encode(buf.tobytes()))
        self.video.config(image=self._photo)
        return True

    def refresh(self):
        s = self.session
        tel = s.governor.telemetry()
        if s.governor.cfg.require_deadman:
            dm = "Shift: 누르는 중 (이동 허용)" if tel.deadman_active else "Shift: 떼어짐 (정지)"
        else:
            dm = "Shift 데드맨 꺼짐 (--allow-dry-run-no-deadman)"
        self.deadman_label.config(text=dm, fg="#2e7d32" if tel.deadman_active else "#c62828")
        joints = " ".join(f"{j}={tel.governed_deg.get(j, 0.0):+.2f}°" for j in tel.active_joints)
        self.state_label.config(text=f"{tel.state} {tel.hold_reason}  {joints}  v={tel.velocity_deg_s:.1f}°/s  "
                                     f"AI={'허용' if s.agent_enabled else '차단'}  {s.arm.message}")

    def loop(self):
        if self.signals:
            if self.signals > 1:
                self.session.force_off()
                self.root.destroy()
                return
            if not self.closing:
                self.on_quit()
        if (self.closing or self.session._shutdown_requested) and self.session.finished:
            self.root.destroy()
            return
        self._sync_controls()
        self.refresh()
        self.render()
        self.root.after(self.GUI_MS, self.loop)

def run_gui(args, session, camera, server):
    import tkinter as tk

    camera.start()
    session.start_vision()
    session.start_loop()
    root = tk.Tk()
    app = ObjectApp(root, session)
    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is not None:
            signal.signal(sig, app.on_signal)
    if args.target:
        app.apply_target()
    try:
        root.mainloop()
    finally:
        if server is not None:
            server.stop()
        session.close()
    return 0

def run_headless(args, session, camera, server, recorder=None, stop_event=None):
    out = {"mode": resolve_mode(args), "error": None}
    interrupts = []
    if threading.current_thread() is threading.main_thread():
        for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
            sig = getattr(signal, name, None)
            if sig is not None:
                signal.signal(sig, lambda *_: interrupts.append(time.monotonic()))
    camera.start()
    session.start_vision()
    session.start_loop()
    started = time.monotonic()
    deadline = None if args.headless_smoke_seconds is None else started + args.headless_smoke_seconds
    shutdown_at = None
    off_since = None
    while True:
        now = time.monotonic()
        wants_stop = bool(interrupts) or (stop_event is not None and stop_event.is_set()) or (
            deadline is not None and now >= deadline)
        if len(interrupts) > 1:
            session.force_off()
            break
        if wants_stop and shutdown_at is None:
            shutdown_at = now
            session.request_safe_shutdown()
        if session.finished:
            break
        if shutdown_at is not None and now - shutdown_at > HEADLESS_SHUTDOWN_TIMEOUT_S:
            session.force_off()
            out["error"] = "safe shutdown timed out"
            break
        if session.arm.state == "off" or session.governor.state == "ESTOP":
            off_since = off_since if off_since is not None else now
            if now - off_since >= HEADLESS_OFF_GRACE_S:
                break
        else:
            off_since = None
        time.sleep(HEADLESS_POLL_S)
    tel = session.governor.telemetry()
    csv_path = session.logger.path if session.logger is not None else None
    final_state = tel.state
    if server is not None:
        server.stop()
    if recorder is not None:
        recorder.csv_path = csv_path
        recorder.write_metrics(final=True)
    session.close()
    out.update(final_state=final_state, arm_state=session.arm.state, csv=csv_path,
               metrics_file=None if recorder is None else recorder.metrics_path, last_error=session.last_error)
    try:
        out["csv_verify"] = verify_telemetry_csv(csv_path) if csv_path else None
    except AssertionError as e:
        out["csv_verify"] = None
        out["error"] = out["error"] or f"csv verify failed: {e}"
    out["forbidden_modules_loaded"] = _loaded_forbidden()
    print(json.dumps({"headless": out}, ensure_ascii=False, default=str), flush=True)
    return 0 if out["error"] is None else 3

def main(argv=None, camera_factory=None, detector_factory=None, stop_event=None):
    return run(parse_args(argv), camera_factory=camera_factory, detector_factory=detector_factory,
               stop_event=stop_event)


def run(args, camera_factory=None, detector_factory=None, stop_event=None):
    args = finalize_args(args)
    problem = validate_gate(args)
    if problem:
        print(problem, file=sys.stderr)
        return 2
    sim = recorder = None
    if args.mujoco:
        from sim.mujoco_sim import MuJoCoCamera, MuJoCoSimEnv, SimRecorder

        sim = MuJoCoSimEnv()
        camera = MuJoCoCamera(sim)
        if args.mujoco_metrics_out or args.mujoco_frames_dir:
            recorder = SimRecorder(sim, metrics_path=args.mujoco_metrics_out, frames_dir=args.mujoco_frames_dir)
    else:
        camera = (camera_factory or default_camera)(args)
    detector = (detector_factory or default_detector)(args)
    session = build_session(args, camera, detector, sim=sim)
    if recorder is not None:
        recorder.csv_path = session.logger.path
    server = None
    try:
        if args.serve:
            server = SessionServer(session, port=args.port,
                                   session_file=args.token_file or default_session_file())
            info = server.start()
            print(json.dumps({"bridge": {"url": info["url"], "session_file": server.session_file, "mode": info["mode"]}},
                             ensure_ascii=False), flush=True)
        if args.headless:
            return run_headless(args, session, camera, server, recorder, stop_event)
        if args.headless_smoke_seconds is not None:
            return run_smoke(args, session, camera, server)
        return run_gui(args, session, camera, server)
    finally:
        if server is not None:
            server.stop()
        if recorder is not None:
            recorder.write_metrics(final=True)
        session.close()

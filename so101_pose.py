#!/usr/bin/env python
"""SO-101 팔 포즈 따라 하기. 카메라 프레임은 메모리에서만 표시한다."""

import argparse
import runtime
from dataclasses import dataclass
import math
import os
import signal
import sys
import threading
import time

import so101_gui as g
from so101_hand import ACQUIRE, HERE, JUMP, NO_NET, STALE, TAU
from so101_hand import DemoHand, Hand, HandApp, camera_devices

from models import checked
ARMS = {"right": (12, 14, 16), "left": (11, 13, 15)}
LABELS = {"right": "오른팔", "left": "왼팔"}
CONFIDENCE = 0.45
GUIDE = "양쪽 어깨와 선택한 팔꿈치·손목이 화면에 들어오도록 조금 뒤로 물러나세요."
MAPPING = {
    "pan": ("shoulder_pan", 45.0),
    "lift": ("shoulder_lift", 0.8),
    "elbow": ("elbow_flex", 0.8),
    "wrist": ("wrist_flex", 0.65),
    "roll": ("wrist_roll", -1.0),
    "grip": ("gripper", 90.0),
}
HAND_KEYS = ("roll", "grip")


@dataclass
class Pose:
    # 영상 좌표는 비반전 (x, y, visibility, presence), world 좌표는 미터.
    image: list
    world: list
    aspect: float

    def visible(self, i):
        x, y, visibility, presence = self.image[i]
        return 0 <= x <= 1 and 0 <= y <= 1 and visibility >= CONFIDENCE and presence >= CONFIDENCE

    def features(self, side):
        shoulder, elbow, wrist = ARMS[side]
        if not all(self.visible(i) for i in (11, 12, elbow, wrist)):
            return None
        left, right = self.image[11:13]
        width = math.hypot(left[0] - right[0], (left[1] - right[1]) * self.aspect)
        if width < 0.03:
            return None
        s, e, w = (self.world[i] for i in (shoulder, elbow, wrist))
        upper = tuple(b - a for a, b in zip(s, e))
        fore = tuple(b - a for a, b in zip(e, w))
        scale = math.hypot(*upper) * math.hypot(*fore)
        if not math.isfinite(scale) or scale < 1e-6:
            return None
        dot = sum(a * b for a, b in zip(upper, fore)) / scale
        def elevation(vector):
            x, y, z = vector
            return math.degrees(math.atan2(-y, math.hypot(x, z)))

        sx, ex, wx = (self.image[i][0] for i in (shoulder, elbow, wrist))
        return {
            "pan": (sx - (ex + wx) / 2) / width,
            "lift": elevation(upper),
            "elbow": math.degrees(math.acos(max(-1, min(1, dot)))),
            "wrist": 0.7 * elevation(fore) + 0.3 * elevation(upper),
        }

    def matching_hand(self, side, hands):
        wrist = ARMS[side][-1]
        if not hands or not self.visible(wrist):
            return None
        x, y = self.image[wrist][:2]

        def distance(hand):
            hx, hy = hand.points[0]
            return math.hypot(x - hx, (y - hy) * self.aspect)

        hand = min(hands, key=distance)
        other = ARMS["left" if side == "right" else "right"][-1]
        # Reject a hand closer to the other visible wrist.
        if self.visible(other):
            ox, oy = self.image[other][:2]
            hx, hy = hand.points[0]
            if math.hypot(ox - hx, (oy - hy) * self.aspect) <= distance(hand):
                return None
        return hand if distance(hand) < 0.09 else None


class Follower:
    def __init__(self, arm, flip=()):
        self.arm = arm
        self.gains = {key: -gain if key in flip else gain for key, (_, gain) in MAPPING.items()}
        self.active = False
        self.status = "따라 하기 꺼짐"
        self._reset()

    def _reset(self):
        self.ref = {}
        self.base = {}
        self.smooth = {}
        self.previous = None
        self.last_t = None
        self.seen = 0
        self.hand_center = None

    def _hold(self):
        if self.arm.state == "on":
            for joint, value in self.arm.cmd.items():
                self.arm.set_goal(joint, value)

    def start(self, pose=None, hand=None, side="right", t=None):
        if self.arm.state != "on":
            return False
        self._reset()
        self.active = True
        self.stalls = self.arm.stalls
        self.grip_stalls = self.arm.grip_stalls
        self.grip_floor = None
        features = pose.features(side) if pose is not None else None
        if features is None:
            self.lose()
        else:
            self._prime(pose, side, features, hand, t)
        return True

    def stop(self, why="따라 하기 꺼짐"):
        if self.active:
            self._hold()
        self.active = False
        self.status = why
        self._reset()

    def lose(self, why=GUIDE):
        self._hold()
        self._reset()
        self.status = why

    def _set_reference(self, features):
        for key, value in features.items():
            joint, _ = MAPPING[key]
            self.ref[key] = self.smooth[key] = value
            self.base[key] = self.arm.goal[joint]

    def _prime(self, pose, side, features, hand, t):
        self._set_reference(features)
        self.previous = self._points(pose, side)
        self.last_t = t
        self._follow_hand(hand, 0)
        self.status = "따라 하는 중"

    @staticmethod
    def _points(pose, side):
        return [(pose.image[i][0], pose.image[i][1] * pose.aspect)
                for i in (11, 12, *ARMS[side][1:])]

    def update(self, pose, hand, side, t):
        if not self.active:
            return
        arm = self.arm
        if arm.state != "on" or arm.stalls != self.stalls:
            self.stop("힘 꺼짐 또는 막힘 → 따라 하기 꺼짐")
            return
        if arm.grip_stalls != self.grip_stalls:
            self.grip_stalls = arm.grip_stalls
            grip = arm.cmd["gripper"]
            side_of_stall = 1 if grip > arm.present["gripper"] else -1
            self.grip_floor = (side_of_stall, grip)
        features = pose.features(side) if pose is not None else None
        if features is None:
            self.lose()
            return
        points = self._points(pose, side)
        if self.previous and max(math.dist(a, b) for a, b in zip(points, self.previous)) > JUMP:
            self.lose("포즈가 갑자기 튐 → 기준점 다시 잡는 중")
            return
        self.previous = points
        if not self.ref:
            self.seen += 1
            if self.seen == ACQUIRE:
                self._prime(pose, side, features, hand, t)
            else:
                self.status = "기준점 잡는 중…"
            return
        alpha = 1 - math.exp(-max(0, t - self.last_t) / TAU)
        self.last_t = t
        for key, value in features.items():
            self._command(key, value, alpha)
        self._follow_hand(hand, alpha)
        self.status = "따라 하는 중" if self.hand_center is not None else "팔 추적 중 · 손목 돌림과 집게 목표 유지"

    def _follow_hand(self, hand, alpha):
        if hand is None:
            self.hand_center = None
            return
        values = hand.features()
        features = {"roll": values["roll"], "grip": values["pinch"]}
        center = (values["x"], values["y"])
        if not all(math.isfinite(v) for v in (*center, *features.values())):
            self.hand_center = None
            return
        if self.hand_center is None or math.dist(center, self.hand_center) > JUMP:
            self._set_reference(features)
        else:
            for key in HAND_KEYS:
                self._command(key, features[key], alpha)
        self.hand_center = center

    def _command(self, key, value, alpha):
        joint, _ = MAPPING[key]
        step = value - self.smooth[key]
        if key == "roll":
            step = (step + 180) % 360 - 180
        self.smooth[key] += alpha * step
        delta = (self.smooth[key] - self.ref[key]) * self.gains[key]
        if key == "wrist":
            delta = max(-30, min(30, delta))
        arm = self.arm
        per_unit = arm.to_raw(joint, 1) - arm.to_raw(joint, 0)
        raw = self.base[key] + delta * per_unit
        bounded = arm.clamp(joint, raw)
        if key == "grip":
            if self.grip_floor:
                direction, limit = self.grip_floor
                if direction * (bounded - limit) > 0:
                    bounded = limit
                elif direction * (limit - bounded) > 3 * g.TPD:
                    self.grip_floor = None
            self.base[key] += bounded - raw
        arm.set_goal(joint, bounded)


class Detector:
    def __init__(self):
        pose_model = checked("pose_landmarker_lite")
        hand_model = checked("hand_landmarker")
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        self.last_ts_ms = -1
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=pose_model), running_mode=vision.RunningMode.VIDEO,
            min_pose_detection_confidence=CONFIDENCE, min_pose_presence_confidence=CONFIDENCE,
            min_tracking_confidence=CONFIDENCE))
        try:
            self.hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=hand_model), running_mode=vision.RunningMode.VIDEO,
                num_hands=2, min_hand_detection_confidence=CONFIDENCE,
                min_hand_presence_confidence=CONFIDENCE, min_tracking_confidence=CONFIDENCE))
        except Exception:
            self.pose.close()
            raise

    def __call__(self, rgb, t):
        mp = self.mp
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = max(self.last_ts_ms + 1, int(t * 1000))
        self.last_ts_ms = ts_ms
        pose_r = self.pose.detect_for_video(image, ts_ms)
        hand_r = self.hand.detect_for_video(image, ts_ms)
        aspect = rgb.shape[0] / rgb.shape[1]
        pose = None
        if pose_r.pose_landmarks and pose_r.pose_world_landmarks:
            pose = Pose([(p.x, p.y, p.visibility or 0, p.presence or 0) for p in pose_r.pose_landmarks[0]],
                        [(p.x, p.y, p.z) for p in pose_r.pose_world_landmarks[0]], aspect)
        hands = [Hand([(p.x, p.y) for p in image_pts], [(p.x, p.y, p.z) for p in world_pts], aspect)
                 for image_pts, world_pts in zip(hand_r.hand_landmarks, hand_r.hand_world_landmarks)]
        return pose, hands

    def close(self):
        try:
            self.hand.close()
        finally:
            self.pose.close()


class Camera:
    def __init__(self, index):
        import cv2

        self.cv2 = cv2
        backend = cv2.CAP_AVFOUNDATION if runtime.MAC else None
        status, devices = camera_devices() if runtime.MAC else (3, [])
        if not runtime.MAC:
            index, backend = runtime.local_camera(index, cv2)
        denied = "시스템 설정 → 개인정보 보호 및 보안 → 카메라에서 실행 앱을 허용한 뒤 다시 켜세요."
        if status in (1, 2):
            sys.exit(denied)
        if index is None:
            index = next((i for i, (_, name) in enumerate(devices)
                          if "MacBook" in name or "FaceTime" in name), None)
            if index is None:
                sys.exit(f"맥 내장 카메라를 찾지 못했습니다. --camera 번호로 선택하세요: {devices}")
        self.label = devices[index][1] if index < len(devices) else f"카메라 {index}"
        self.cap = cv2.VideoCapture(index, backend)
        self.detector = None
        try:
            if status == 0:
                print("카메라 권한 창에서 '허용'을 눌러 주세요(최대 2분).", flush=True)
                deadline = time.monotonic() + 120
                while camera_devices()[0] == 0 and time.monotonic() < deadline:
                    time.sleep(0.5)
                if runtime.MAC and camera_devices()[0] != 3:
                    sys.exit(denied)
                if not self.cap.isOpened():
                    self.cap.release()
                    self.cap = cv2.VideoCapture(index, backend)
            if runtime.MAC and camera_devices()[0] != 3:
                sys.exit(denied)
            if not self.cap.isOpened():
                sys.exit(f"카메라를 열 수 없습니다: {self.label}")
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                ok, frame = self.cap.read()
                if ok and frame is not None:
                    break
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    time.sleep(min(0.05, remaining))
            else:
                sys.exit(f"카메라 첫 프레임을 읽을 수 없습니다: {self.label}")
            self.detector = Detector()
            self.lock = threading.Lock()
            self.sample = (0, time.monotonic(), None, None, [])
            self.error = None
            self.running = True
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
        except BaseException:
            self.cap.release()
            if self.detector is not None:
                self.detector.close()
            raise

    def _run(self):
        seq = 0
        try:
            while self.running:
                ok, frame = self.cap.read()
                if not ok:
                    time.sleep(0.02)
                    continue
                t = time.monotonic()
                small = self.cv2.resize(frame, (640, round(640 * frame.shape[0] / frame.shape[1])))
                rgb = self.cv2.cvtColor(small, self.cv2.COLOR_BGR2RGB)
                pose, hands = self.detector(rgb, t)
                seq += 1
                with self.lock:
                    self.sample = (seq, t, rgb, pose, hands)
        except Exception as e:
            self.error = f"카메라·인식 오류: {e}"
        finally:
            self.cap.release()
            self.detector.close()

    def begin(self):
        pass

    def latest(self):
        if self.error:
            raise RuntimeError(self.error)
        with self.lock:
            return self.sample

    def close(self):
        self.running = False
        self.thread.join(timeout=2)


class Demo:
    """양팔 포즈와 선택한 팔 가까이의 손을 합성한다."""

    label = "합성 포즈"

    def __init__(self):
        self.t0 = None

    def begin(self):
        self.t0 = time.monotonic()

    def latest(self):
        now = time.monotonic()
        elapsed = 0 if self.t0 is None else now - self.t0
        phase = max(0, elapsed - 1) % 12
        motion = math.sin(phase * math.pi / 3)
        aspect = DemoHand.ASPECT
        image = [(0, 0, 0, 0)] * 33
        world = [(0, 0, 0)] * 33
        hands = []
        for side, sign in (("right", -1), ("left", 1)):
            shoulder, elbow, wrist = ARMS[side]
            x = 0.5 + sign * 0.12
            points = [(x, 0.36), (x + sign * (0.08 + 0.025 * motion), 0.58 - 0.07 * motion),
                      (x + sign * (0.14 - 0.035 * motion), 0.70 - 0.15 * motion)]
            for i, (px, py) in zip((shoulder, elbow, wrist), points):
                seen = float(not 9 <= phase < 10)
                image[i] = (px, py, seen, seen)
                world[i] = (px, py * aspect, 0)
            if not 6 <= phase < 8:
                wx, wy = points[-1]
                hand = DemoHand.make(1 - wx, 0.28 - wy * aspect, 0, 20 * motion, 0.8 + 0.4 * motion)
                dx, dy = wx - hand.points[0][0], wy - hand.points[0][1]
                hand.points = [(hx + dx, hy + dy) for hx, hy in hand.points]
                hands.append(hand)
        return int(now * 30), now, None, Pose(image, world, aspect), hands

    def close(self):
        pass


class PoseApp(HandApp):
    W, H = 640, 360

    def __init__(self, root, arm, source, side, sim=False, flip=()):
        from PIL import Image, ImageOps, ImageTk

        self.Image, self.ImageOps, self.ImageTk = Image, ImageOps, ImageTk
        g.App.__init__(self, root, arm, sim=sim)
        self.source, self.side = source, side
        self.follower = Follower(arm, flip)
        self.sample = None
        self.seq = None
        self.photo = None
        tk = self.tk
        root.title(root.title() + " · 포즈 따라 하기")
        side_panel = tk.Frame(root, padx=8, pady=10)
        side_panel.pack(side="right", fill="y", before=root.pack_slaves()[0])
        self.canvas = tk.Canvas(side_panel, width=self.W, height=self.H, bg="#111111", highlightthickness=0)
        self.canvas.pack()
        choices = tk.Frame(side_panel)
        choices.pack(fill="x")
        self.selection = tk.StringVar(value=side)
        for value, label in LABELS.items():
            tk.Radiobutton(choices, text=label, value=value, variable=self.selection, takefocus=0,
                           command=self.select_arm).pack(side="left", expand=True, fill="x")
        self.follow_button = tk.Label(side_panel, fg="white", pady=8, font=(runtime.FONT, 18, "bold"))
        self.follow_button.pack(fill="x")
        self.follow_button.bind("<Button-1>", lambda _e: self.toggle())
        self.follow_status = tk.Label(side_panel, wraplength=self.W, pady=4)
        self.follow_status.pack()
        for key in ("f", "F"):
            root.bind_all(f"<KeyPress-{key}>", lambda _e: self.toggle())
        root.bind_all("<Escape>", lambda _e: self.unfollow())
        for key, direction in (("<Left>", -1), ("<Down>", -1), ("<Right>", 1), ("<Up>", 1)):
            root.bind_all(key, lambda _e, d=direction: self.key_nudge(d))
        self.show_follow()
        self.draw(None, None, None)

    def select_arm(self):
        side = self.selection.get()
        if side == self.side:
            return
        self.side = side
        self.seq = None
        if self.follower.active:
            self.follower.lose("팔 전환 · 새 기준점 잡는 중")
            self.show_follow()

    def toggle(self):
        if self.follower.active:
            self.unfollow()
        elif not self.closing and self.arm.state == "on":
            pose = hand = t = None
            if self.sample is not None:
                _, frame_t, _, candidate, hands = self.sample
                if time.monotonic() - frame_t <= STALE and candidate is not None:
                    pose, t = candidate, frame_t
                    hand = pose.matching_hand(self.side, hands)
            if self.follower.start(pose, hand, self.side, t):
                self.source.begin()
                self.arm.message = "포즈 따라 하기 켜짐"
        self.show_follow()

    def draw(self, rgb, pose, hand):
        c = self.canvas
        c.delete("all")
        c.create_rectangle(0, 0, self.W, self.H, fill="#111111", outline="")
        width, height = self.W, self.H
        if rgb is not None:
            image = self.ImageOps.mirror(self.Image.fromarray(rgb))
            image.thumbnail((self.W, self.H), self.Image.Resampling.BILINEAR)
            width, height = image.size
            self.photo = self.ImageTk.PhotoImage(image)
            c.create_image(self.W / 2, self.H / 2, image=self.photo)
        else:
            self.photo = None

        def point(x, y):
            return ((self.W - width) / 2 + (1 - x) * width,
                    (self.H - height) / 2 + y * height)

        tracked = pose is not None and pose.features(self.side) is not None
        if pose is not None and pose.visible(11) and pose.visible(12):
            c.create_line(*(coord for i in (11, 12) for coord in point(*pose.image[i][:2])),
                          fill="#eeeeee", width=3)
        if tracked:
            pts = [point(*pose.image[i][:2]) for i in ARMS[self.side]]
            c.create_line(*(coord for pt in pts for coord in pt), fill="#86CBEB", width=4)
            for x, y in pts:
                c.create_oval(x - 6, y - 6, x + 6, y + 6, fill="#FF8A1F", outline="#111111")
            if hand is not None:
                c.create_line(*point(*hand.points[4]), *point(*hand.points[8]), fill="#ffe066", width=4)
        banner = f"{LABELS[self.side]} 어깨·팔꿈치·손목 인식됨" if tracked else GUIDE
        if tracked and hand is not None:
            banner += " · 손 인식됨"
        c.create_rectangle(0, 0, self.W, 31, fill="#182129", outline="")
        c.create_text(10, 15, anchor="w", fill="white", font=(runtime.FONT, 13, "bold"),
                      text=f"{self.source.label} · {banner}")

    def follow_step(self):
        try:
            sample = self.source.latest()
        except RuntimeError as e:
            self.unfollow(str(e))
            if self.sample is not None:
                self.draw(None, None, None)
                self.sample = None
            return
        seq, t, rgb, pose, hands = sample
        if time.monotonic() - t > STALE:
            if self.sample is not None:
                self.draw(None, None, None)
                self.sample = None
            if self.follower.active:
                self.follower.lose("카메라 프레임 지연 → 멈춤")
        elif seq != self.seq:
            self.seq, self.sample = seq, sample
            hand = pose.matching_hand(self.side, hands) if pose is not None else None
            self.follower.update(pose, hand, self.side, t)
            self.draw(rgb, pose, hand)
        elif self.follower.active and self.arm.state != "on":
            self.follower.stop("힘 꺼짐 → 따라 하기 꺼짐")
        self.show_follow()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="SO-101 포즈 따라 하기")
    ap.add_argument("--sim", action="store_true", help="가짜 팔 사용")
    ap.add_argument("--demo", action="store_true", help="합성 포즈 사용 (--sim 필요)")
    ap.add_argument("--test-limit", type=float, metavar="도", help="시작 자세 ±도 범위로 제한")
    ap.add_argument("--camera", type=int, metavar="번호", help="macOS 기본 내장, 기타 OS 단일 카메라 탐지")
    ap.add_argument("--arm", choices=ARMS, default="right")
    ap.add_argument("--flip", default="", help=",".join(MAPPING) + " 중 방향을 뒤집을 관절")
    runtime.options(ap)
    args = ap.parse_args(argv)
    runtime.validate(args, ap)
    args.flip = set(filter(None, args.flip.split(",")))
    if args.flip - MAPPING.keys():
        ap.error("--flip 지원 값은 " + ",".join(MAPPING))
    if args.demo and not args.sim:
        ap.error("--demo 는 --sim 과 함께 사용하세요.")
    return args


def main(argv=None):
    args = parse_args(argv)
    import tkinter as tk

    source = Demo() if args.demo else Camera(args.camera)
    arm = bus = None
    try:
        cal = runtime.calibration(args, g.JOINTS)
        root = tk.Tk()
        bus = g.FakeBus() if args.sim else g.open_real_bus(cal, runtime.port(args.port))
        arm = g.Arm(bus, cal, test_limit_deg=args.test_limit)
        if not arm.power_on():
            sys.exit(arm.message)
        app = PoseApp(root, arm, source, args.arm, sim=args.sim, flip=args.flip)
        for sig in runtime.SIGNALS:
            signal.signal(sig, app.on_signal)
        root.mainloop()
    finally:
        try:
            if arm is not None and arm.anchor is not None:
                arm.power_off(arm.message)
            if bus is not None and not args.sim:
                bus.disconnect(disable_torque=False)
        finally:
            source.close()


if __name__ == "__main__":
    runtime.launch(main)

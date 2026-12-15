#!/usr/bin/env python
"""SO-101 팔로워 손 따라 하기 (로컬 카메라 + MediaPipe Hands). so101_gui 조작 창 위에 얹는다.

실행:  python so101_hand.py              (실물 + 카메라)
       python so101_hand.py --sim        (가짜 팔 + 카메라)
       python so101_hand.py --sim --demo (가짜 팔 + 합성 손, 카메라 없음)

팔 명령은 전부 so101_gui.Arm.set_goal 을 거친다(범위·속도 제한·정지 버튼 그대로).
미리보기는 메모리에서만 처리한다. 네트워크 제한은 README 참조.
"""

import argparse
import runtime
import math
import os
import signal
import sys
import threading
import time

import so101_gui as g

VERSION = "v2"
VERSION_TEXT = f"손 따라 하기 {VERSION} (로컬 카메라)"
HERE = os.path.dirname(os.path.abspath(__file__))
from models import checked
from runtime import NO_NET


TAU = 0.15          # 저역 필터 시간 상수(초)
ACQUIRE = 5         # 손이 이만큼 연속으로 보여야 기준점을 잡는다
STALE = 0.3         # 새 프레임이 이보다 오래 없으면 손이 안 보이는 것으로
JUMP = 0.15         # 한 프레임에 화면 너비의 이만큼 튀면 다른 손·오검출로 보고 다시 잡는다

# 손 특징 1 단위당 관절 이동량(도, 집게는 %). 방향이 반대면 --flip 으로 뒤집는다.
#   x: 거울 화면에서 오른쪽(+), 화면 너비 단위      y: 위(+), 화면 너비 단위
#   depth: 카메라에 가까워지면 +, ln(겉보기 크기)   roll: 반시계(+), 도    pinch: 벌리면 +, 손바닥 너비 단위
GAINS = {                 # 특징: ((관절, 이득), ...)
    "x": (("shoulder_pan", 120.0),),
    "depth": (("shoulder_lift", 70.0), ("elbow_flex", -70.0)),
    "y": (("elbow_flex", -100.0),),
    "roll": (("wrist_roll", -1.0),),
    "pinch": (("gripper", 90.0),),
}
FLIPS = {"pan": "x", "reach": "depth", "height": "y", "roll": "roll"}

PALM = ((0, 5), (0, 17), (5, 17))
BONES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20))


class Hand:
    """한 프레임의 손. points: 영상 좌표 0~1 (x, y) 21개, world: 미터 단위 (x, y, z) 21개."""

    def __init__(self, points, world, aspect):
        self.points, self.world, self.aspect = points, world, aspect   # aspect = 높이/너비

    def features(self):
        p = [(1 - x, -y * self.aspect) for x, y in self.points]     # 거울, y 는 위가 +
        w = self.world
        seen = sum(math.dist(p[a], p[b]) for a, b in PALM)
        # 같은 선분의 실제 길이를 화면에 투영한 값. 손을 기울여도 겉보기 크기가 거리만 따라가게 한다.
        flat = sum(math.dist(w[a][:2], w[b][:2]) for a, b in PALM)
        centre = [sum(p[i][k] for i in (0, 5, 9, 13, 17)) / 5 for k in (0, 1)]
        knuckle = (p[5][0] - p[17][0], p[5][1] - p[17][1])
        return {
            "x": centre[0],
            "y": centre[1],
            "depth": math.log(max(seen, 1e-6) / max(flat, 1e-6)),
            "roll": math.degrees(math.atan2(knuckle[1], knuckle[0])),
            "pinch": math.dist(w[4], w[8]) / max(math.dist(w[5], w[17]), 1e-6),
        }


class Follower:
    """손 특징 → 팔 목표. 시작(또는 손이 다시 보인) 순간을 기준으로 한 상대 이동."""

    def __init__(self, arm, flip=()):
        self.arm = arm
        self.gains = dict(GAINS)
        for name in flip:
            key = FLIPS[name]
            self.gains[key] = tuple((j, -k) for j, k in self.gains[key])
        self.active = False
        self.status = "따라 하기 꺼짐"
        self._reset()

    def _reset(self):
        self.ref = None           # (특징 기준, 관절 기준)
        self.smooth = None
        self.raw = None
        self.seen = 0
        self.last_t = None
        self.grip_floor = None    # 집게가 걸린 지점: (막힌 방향, 눈금)

    def hold(self):
        """지금 보내는 값에서 그대로 멈춤."""
        if self.arm.state == "on":
            self.arm.goal.update(self.arm.cmd)

    def start(self):
        if self.arm.state != "on":
            return False
        self._reset()
        self.hold()
        self.stalls, self.grip_stalls = self.arm.stalls, self.arm.grip_stalls
        self.active = True
        self.status = "손을 보여 주세요"
        return True

    def stop(self, why="따라 하기 꺼짐"):
        if self.active:
            self.active = False
            self.hold()
        self.status = why
        self._reset()

    def lose(self, why="손이 안 보임 → 멈춤"):
        if self.seen:
            self.hold()
            self._reset()
        self.status = why

    def update(self, hand, t):
        """카메라 프레임 하나마다 부른다. hand 가 None 이면 안 보이는 것."""
        if not self.active:
            return
        arm = self.arm
        if arm.state != "on":
            self.stop("힘이 꺼지거나 자세 이동 → 따라 하기 꺼짐")
            return
        if arm.stalls != self.stalls:
            self.stop("막힘 → 따라 하기 꺼짐")
            return
        if hand is None:
            self.lose()
            return
        f = hand.features()
        if self.raw and math.hypot(f["x"] - self.raw["x"], f["y"] - self.raw["y"]) > JUMP:
            self.lose("손이 갑자기 튐 → 기준점 다시 잡음")
        if self.smooth is None:
            self.smooth = dict(f)
        else:
            a = 1 - math.exp(-max(t - self.last_t, 0) / TAU)
            for k, v in f.items():
                step = v - self.smooth[k]
                if k == "roll":
                    step = (step + 180) % 360 - 180        # ±180° 넘어가도 이어지게
                self.smooth[k] += a * step
        self.raw, self.last_t = f, t
        self.seen += 1
        if self.seen < ACQUIRE:
            self.status = "기준점 잡는 중…"
            return
        if self.ref is None:
            self.hold()
            self.ref = (dict(self.smooth), dict(arm.cmd))
        self.status = "따라 하는 중"
        self._command()

    def _command(self):
        arm = self.arm
        feat, joint = self.ref
        if arm.grip_stalls != self.grip_stalls:            # 물건을 쥠: 더 조이지 않는다
            self.grip_stalls = arm.grip_stalls
            side = 1 if arm.cmd["gripper"] > arm.present["gripper"] else -1
            self.grip_floor = (side, arm.cmd["gripper"])
        move = dict.fromkeys(g.JOINTS, 0.0)
        for key, pairs in self.gains.items():
            for j, gain in pairs:
                move[j] += gain * (self.smooth[key] - feat[key])
        for j in {j for pairs in self.gains.values() for j, _k in pairs}:
            per_unit = arm.to_raw(j, 1) - arm.to_raw(j, 0)
            target = joint[j] + move[j] * per_unit
            bounded = arm.clamp(j, target)
            if j == "gripper" and self.grip_floor:
                side, limit = self.grip_floor
                if side * (bounded - limit) > 0:
                    bounded = limit
                elif side * (limit - bounded) > 3 * g.TPD:
                    self.grip_floor = None
            if j == "gripper":
                # 집게만 기준을 민다: 끝까지 쥐었다 벌리면 전부 벌어지게.
                # 다른 관절은 손을 기준점으로 되돌리면 팔도 시작 자리로 돌아온다
                joint[j] += bounded - target
            arm.set_goal(j, bounded)


# ── 손 입력 ─────────────────────────────────
class DemoHand:
    """합성 손. 카메라 없이 전 과정을 돌려 보는 대본."""

    # (이름, 초, x, y, depth, roll, pinch) 끝값. x=None 이면 손이 안 보임.
    SCRIPT = (
        ("가만히", 1.5, 0.50, 0.00, 0.0, 0, 1.0),
        ("오른쪽", 1.5, 0.62, 0.00, 0.0, 0, 1.0),
        ("가운데", 1.5, 0.50, 0.00, 0.0, 0, 1.0),
        ("위로", 1.5, 0.50, 0.10, 0.0, 0, 1.0),
        ("앞으로", 1.5, 0.50, 0.10, 0.15, 0, 1.0),
        ("비틀기", 1.5, 0.50, 0.10, 0.15, 30, 1.0),
        ("집기", 1.5, 0.50, 0.10, 0.15, 30, 0.2),
        ("벌리기", 1.5, 0.50, 0.10, 0.15, 30, 1.4),
        ("손 치움", 1.0, None, 0, 0, 0, 0),
        ("다른 곳에서 다시", 1.5, 0.30, -0.10, -0.1, -20, 0.6),
        ("왼쪽", 1.5, 0.18, -0.10, -0.1, -20, 0.6),
    )
    FPS = 30
    ASPECT = 0.5625
    # 손바닥이 카메라를 향한 기준 자세(미터). x 는 거울 화면의 오른쪽, y 는 위.
    SHAPE = {0: (0, -.045), 1: (-.025, -.03), 2: (-.045, -.01), 3: (-.055, .01), 5: (-.025, .04), 6: (-.027, .065),
             7: (-.028, .082), 9: (0, .045), 10: (0, .075), 11: (0, .095), 12: (0, .11), 13: (.02, .04),
             14: (.022, .068), 15: (.023, .086), 16: (.024, .1), 17: (.038, .03), 18: (.043, .05), 19: (.046, .064),
             20: (.048, .077), 4: (-.06, .03), 8: (-.029, .098)}

    @classmethod
    def make(cls, x, y, depth, roll, pinch):
        shape = dict(cls.SHAPE)
        gap = pinch * math.dist(shape[5], shape[17])
        mid = [(shape[4][k] + shape[8][k]) / 2 for k in (0, 1)]
        ux, uy = (shape[8][0] - shape[4][0], shape[8][1] - shape[4][1])
        n = math.hypot(ux, uy)
        shape[4] = (mid[0] - ux / n * gap / 2, mid[1] - uy / n * gap / 2)
        shape[8] = (mid[0] + ux / n * gap / 2, mid[1] + uy / n * gap / 2)
        # 기준 자세의 손가락뿌리 선 각도(약 171°)에 roll 만큼 더한다
        c, s = math.cos(math.radians(roll)), math.sin(math.radians(roll))
        cx = sum(shape[i][0] for i in (0, 5, 9, 13, 17)) / 5
        cy = sum(shape[i][1] for i in (0, 5, 9, 13, 17)) / 5
        scale = 2.0 * math.exp(depth)          # 화면 너비 / 미터
        points, world = [], []
        for i in range(21):
            dx, dy = shape[i][0] - cx, shape[i][1] - cy
            rx, ry = c * dx - s * dy, s * dx + c * dy
            points.append((1 - (x + rx * scale), -(y - 0.28 + ry * scale) / cls.ASPECT))
            world.append((-rx, -ry, 0.0))
        return Hand(points, world, cls.ASPECT)

    @classmethod
    def frames(cls):
        """(이름, Hand|None) 을 프레임 순서대로."""
        prev = cls.SCRIPT[0][2:]
        for name, seconds, *end in cls.SCRIPT:
            n = int(seconds * cls.FPS)
            if end[0] is None:
                yield from ((name, None) for _ in range(n))
                prev = None
                continue
            start = prev or tuple(end)
            for i in range(n):
                u = min(1.0, (i + 1) / (n * 0.6))          # 60 % 동안 움직이고 나머지는 멈춤
                yield name, cls.make(*(a + (b - a) * u for a, b in zip(start, end)))
            prev = tuple(end)

    def __init__(self, clock=time.monotonic, preview=True, aspect=None):
        self.clock = clock
        self.preview = preview
        self.aspect = aspect or self.ASPECT
        self._shown = (None, None)
        self.all = list(self.frames())
        self.t0 = None
        self.label = ""
        self.info = "합성 손(카메라 아님)"

    def begin(self):
        self.t0 = self.clock()

    def frame(self, hand, width=640):
        """합성 원본 프레임(거울 전, BGR): 비대칭 표식 + 손 점이 있는 자리에 색 점. 카메라 경로와 같은 make_preview 를 탄다."""
        import cv2
        import numpy as np

        h = round(width * self.aspect)
        img = np.full((h, width, 3), (60, 52, 44), np.uint8)
        cv2.rectangle(img, (0, 0), (width // 8, width // 8), (40, 40, 220), -1)      # 원본 왼쪽 위 빨간 표식
        if hand is not None:
            pts = [(round(x * width), round(y * h)) for x, y in hand.points]
            for a, b in BONES:
                cv2.line(img, pts[a], pts[b], (60, 160, 230), 7)
            for p in pts:
                cv2.circle(img, p, 6, (60, 200, 255), -1)
        return img

    def latest(self):
        """(프레임 번호, 시각, Hand|None, Preview|None). 시작 전에는 첫 자세로 가만히."""
        now = self.clock()
        n = 0 if self.t0 is None else int((now - self.t0) * self.FPS)
        seq = int(now * self.FPS)
        name, hand = self.all[min(n, len(self.all) - 1)]
        self.label = name
        preview = None
        if self.preview:
            if self._shown[0] is not hand:
                self._shown = (hand, make_preview(self.frame(hand)))
            preview = self._shown[1]
        return seq, now, hand, preview

    @property
    def done(self):
        return self.t0 is not None and self.clock() - self.t0 > len(self.all) / self.FPS

    def close(self):
        pass


class Preview:
    """창에 보여 줄 거울 영상 한 장(PPM 바이트). 손 점을 뽑은 프레임과 같은 프레임에서 만든다."""

    def __init__(self, width, height, ppm):
        self.width, self.height, self.ppm = width, height, ppm


def fit(aspect, box_w, box_h):
    """높이/너비 비율을 유지하며 상자에 맞춘 크기."""
    if aspect <= box_h / box_w:
        return box_w, max(1, round(box_w * aspect))
    return max(1, round(box_h / aspect)), box_h


def make_preview(bgr, box=(400, 225)):
    """BGR 프레임 → 상자에 비율 유지로 맞추고 좌우를 뒤집은 미리보기. 메모리에만 있고 저장하지 않는다."""
    import cv2

    w, h = fit(bgr.shape[0] / bgr.shape[1], *box)
    rgb = cv2.cvtColor(cv2.flip(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA), 1), cv2.COLOR_BGR2RGB)
    return Preview(w, h, b"P6 %d %d 255\n" % (w, h) + rgb.tobytes())


class Detector:
    """MediaPipe Hand Landmarker. 영상 프레임(RGB 배열) → Hand|None."""

    def __init__(self):
        model = checked("hand_landmarker")
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        self.det = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model),
            running_mode=vision.RunningMode.VIDEO, num_hands=1,
            min_hand_detection_confidence=0.6, min_hand_presence_confidence=0.6))

    def __call__(self, rgb, t):
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        r = self.det.detect_for_video(image, int(t * 1000))
        if not r.hand_landmarks:
            return None
        return Hand([(p.x, p.y) for p in r.hand_landmarks[0]],
                    [(p.x, p.y, p.z) for p in r.hand_world_landmarks[0]],
                    rgb.shape[0] / rgb.shape[1])

    def close(self):
        self.det.close()


def camera_devices():
    """(권한 상태, [(uniqueID, 이름)]). 권한 창을 띄우지 않고 읽기만 한다.
    상태: 0 아직 안 물어봄, 1 제한, 2 거절, 3 허용. AVFoundation 원본 순서가 OpenCV 인덱스와 같다."""
    import ctypes
    import ctypes.util

    objc = ctypes.CDLL(ctypes.util.find_library("objc"))
    ctypes.CDLL("/System/Library/Frameworks/AVFoundation.framework/AVFoundation")
    objc.objc_getClass.restype = objc.sel_registerName.restype = ctypes.c_void_p

    def msg(obj, sel, restype=ctypes.c_void_p, argtype=None, arg=None):
        types = [restype, ctypes.c_void_p, ctypes.c_void_p] + ([argtype] if argtype else [])
        f = ctypes.CFUNCTYPE(*types)(("objc_msgSend", objc))
        return f(obj, objc.sel_registerName(sel), *([arg] if argtype else []))

    video = msg(objc.objc_getClass(b"NSString"), b"stringWithUTF8String:", argtype=ctypes.c_char_p, arg=b"vide")
    cls = objc.objc_getClass(b"AVCaptureDevice")
    status = msg(cls, b"authorizationStatusForMediaType:", ctypes.c_long, ctypes.c_void_p, video)
    array = msg(cls, b"devicesWithMediaType:", argtype=ctypes.c_void_p, arg=video)
    found = []
    for i in range(msg(array, b"count", ctypes.c_ulong)):
        d = msg(array, b"objectAtIndex:", argtype=ctypes.c_ulong, arg=i)
        found.append(tuple(msg(msg(d, s), b"UTF8String", ctypes.c_char_p).decode()
                           for s in (b"uniqueID", b"localizedName")))
    return status, found


class Device:
    """AVFoundation 이 알려 주는 카메라 한 대의 신원(읽기만 한 값)."""

    def __init__(self, unique_id, name, model="", manufacturer="", transport="", kind="", continuity=False):
        self.unique_id, self.name, self.model = unique_id, name, model
        self.manufacturer, self.transport, self.kind, self.continuity = manufacturer, transport, kind, continuity

    @property
    def builtin(self):
        """맥에 붙은 내장 카메라: 연결 방식이 'bltn', 장치 종류가 내장 광각, 연속성 카메라(아이폰)가 아님.
        이름이나 번호로는 판정하지 않는다."""
        return self.transport == "bltn" and "BuiltIn" in self.kind and not self.continuity

    def describe(self):
        return f"{self.name} · {'내장' if self.builtin else '외장'}({self.transport or '?'}) · 모델 {self.model or '?'}"


def read_devices():
    """(권한 상태, [Device]). 장치 속성만 읽는다: 영상을 열지도 권한 창을 띄우지도 않는다."""
    import ctypes
    import ctypes.util

    objc = ctypes.CDLL(ctypes.util.find_library("objc"))
    ctypes.CDLL("/System/Library/Frameworks/AVFoundation.framework/AVFoundation")
    objc.objc_getClass.restype = objc.sel_registerName.restype = ctypes.c_void_p

    def msg(obj, sel, restype=ctypes.c_void_p, argtype=None, arg=None):
        types = [restype, ctypes.c_void_p, ctypes.c_void_p] + ([argtype] if argtype else [])
        f = ctypes.CFUNCTYPE(*types)(("objc_msgSend", objc))
        return f(obj, objc.sel_registerName(sel), *([arg] if argtype else []))

    def text(obj, sel):
        value = msg(obj, sel)
        return msg(value, b"UTF8String", ctypes.c_char_p).decode() if value else ""

    video = msg(objc.objc_getClass(b"NSString"), b"stringWithUTF8String:", argtype=ctypes.c_char_p, arg=b"vide")
    cls = objc.objc_getClass(b"AVCaptureDevice")
    status = msg(cls, b"authorizationStatusForMediaType:", ctypes.c_long, ctypes.c_void_p, video)
    array = msg(cls, b"devicesWithMediaType:", argtype=ctypes.c_void_p, arg=video)
    found = []
    for i in range(msg(array, b"count", ctypes.c_ulong)):
        d = msg(array, b"objectAtIndex:", argtype=ctypes.c_ulong, arg=i)

        def has(name):
            return msg(d, b"respondsToSelector:", ctypes.c_bool, ctypes.c_void_p, objc.sel_registerName(name))

        transport = msg(d, b"transportType", ctypes.c_int32) & 0xFFFFFFFF
        found.append(Device(
            text(d, b"uniqueID"), text(d, b"localizedName"), text(d, b"modelID"), text(d, b"manufacturer"),
            transport.to_bytes(4, "big").decode("ascii", "replace"),
            text(d, b"deviceType") if has(b"deviceType") else "",
            bool(msg(d, b"isContinuityCamera", ctypes.c_bool)) if has(b"isContinuityCamera") else False))
    return status, found


def camera_details():
    """(권한 상태, [Device]) — OpenCV 가 번호를 매기는 순서(uniqueID 순)로. 번호는 이 목록 안에서만 의미가 있다."""
    status, found = read_devices()
    return status, sorted(found, key=lambda d: d.unique_id)


def pick_builtin(devices, index=None):
    """내장 카메라 번호. 하나로 확정되지 않으면 SystemExit. 폰·외장으로 대신하지 않는다."""
    if index is not None:
        if not 0 <= index < len(devices):
            sys.exit(f"--camera {index} 번 카메라가 없습니다. 지금 장치: {[d.describe() for d in devices]}")
        if not devices[index].builtin:
            sys.exit(f"--camera {index} 번은 내장 카메라가 아닙니다({devices[index].describe()}). "
                     "이 프로그램은 맥 내장 카메라만 씁니다.")
        return index
    builtin = [i for i, d in enumerate(devices) if d.builtin]
    if len(builtin) != 1:
        why = "내장 카메라를 확인하지 못했습니다" if not builtin else "내장 카메라가 둘 이상이라 고를 수 없습니다"
        sys.exit(f"{why}. 시작하지 않았습니다(팔의 힘도 켜지 않음). 지금 장치: "
                 f"{[d.describe() for d in devices] or '없음'}")
    return builtin[0]


class Camera:
    """맥 내장 카메라를 별도 스레드에서 읽어 손 점만 남긴다. 프레임은 바로 버린다."""

    def __init__(self, index=None, preview=True):
        import cv2

        self.cv2 = cv2
        backend = cv2.CAP_AVFOUNDATION if runtime.MAC else None
        self.preview = preview
        status, devices = camera_details() if runtime.MAC else (3, [])
        denied = ("카메라 권한이 거절돼 있습니다. 시스템 설정 → 개인정보 보호 및 보안 → 카메라에서 "
                  "이 프로그램을 실행한 앱에 카메라 접근을 허용하고 앱을 다시 여세요.")
        if status in (1, 2):
            sys.exit(denied)
        # 영상을 여는 것은 아래 한 번뿐이다. 다른 장치를 시험 삼아 열거나 실패했다고 대신 열지 않는다
        if runtime.MAC:
            index = pick_builtin(devices, index)
            self.device = devices[index]
            self.info = self.device.describe()
        else:
            index, backend = runtime.local_camera(index, cv2)
            self.device = Device(str(index), f"카메라 {index}")
            self.info = self.device.name
        self.name = self.device.name
        self.cap = cv2.VideoCapture(index, backend)
        if status == 0 and not self.cap.isOpened():
            # OpenCV 는 권한 창을 띄우고 바로 실패한다. 사용자가 답할 때까지 기다린다
            print("카메라 권한 창에서 직접 '허용'을 눌러 주세요(2분 기다림).", flush=True)
            deadline = time.monotonic() + 120
            while camera_details()[0] == 0 and time.monotonic() < deadline:
                time.sleep(0.5)
            if camera_details()[0] == 0:
                sys.exit("카메라 권한 창에 답이 없어 끝냅니다. 팔의 힘은 켜지 않았습니다.")
            self.cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        if not self.cap.isOpened():
            sys.exit(denied if runtime.MAC and camera_details()[0] != 3 else f"카메라를 열 수 없습니다: {self.name} (다른 카메라로 대신하지 않음)")
        try:
            self.detector = Detector()
        except BaseException:
            self.cap.release()
            raise
        self.lock = threading.Lock()
        self.sample = (0, time.monotonic(), None, None)
        self.error = None
        self.label = self.name
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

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
                hand = self.detector(self.cv2.cvtColor(small, self.cv2.COLOR_BGR2RGB), t)
                shown = make_preview(small) if self.preview else None      # 같은 프레임. 바로 뒤에 버려진다
                seq += 1
                with self.lock:
                    self.sample = (seq, t, hand, shown)
        except Exception as e:
            self.error = f"카메라·손 인식 오류: {e}"

    def begin(self):
        pass

    def latest(self):
        if self.error:
            raise RuntimeError(self.error)
        with self.lock:
            return self.sample

    done = False

    def close(self):
        self.running = False
        self.thread.join(timeout=2)
        if not self.thread.is_alive():
            self.cap.release()
            self.detector.close()


# ── 창 ──────────────────────────────────────
class HandApp(g.App):
    W, H = 400, 225

    def __init__(self, root, arm, source, sim=False, flip=(), clock=time.monotonic):
        super().__init__(root, arm, sim=sim)
        tk = self.tk
        self.source, self.clock = source, clock
        self.follower = Follower(arm, flip)
        self.seq = None
        self.last = (None, None)      # 마지막 (Hand, Preview)
        self.pending = None           # 아직 안 그린 것
        self.stale = False
        self.photo = tk.PhotoImage()
        self.next_paint = 0.0
        root.title(f"{root.title()} · {VERSION_TEXT}")

        side = tk.Frame(root, padx=8, pady=12)
        side.pack(side="right", fill="y", before=root.pack_slaves()[0])
        self.canvas = tk.Canvas(side, width=self.W, height=self.H, bg="#111111", highlightthickness=0)
        self.canvas.pack()
        tk.Label(side, text=f"카메라: {getattr(source, 'info', source.label)}", font=(runtime.FONT, 12),
                 fg="#455a64", wraplength=self.W, justify="left").pack(anchor="w", pady=(4, 0))
        tk.Label(side, text=f"프로그램: {VERSION_TEXT}", font=(runtime.FONT, 11), fg="#78909c").pack(anchor="w")
        self.follow_button = tk.Label(side, text="", font=(runtime.FONT, 18, "bold"),
                                      fg="white", pady=10)
        self.follow_button.pack(fill="x", pady=8)
        self.follow_button.bind("<Button-1>", lambda _e: self.toggle())
        self.follow_status = tk.Label(side, text="", font=(runtime.FONT, 14), wraplength=self.W)
        self.follow_status.pack()
        tk.Label(side, justify="left", font=(runtime.FONT, 12), wraplength=self.W, text=(
            "F = 따라 하기 켜기/멈추기 · Esc = 멈추기 · 스페이스 = 힘 끄기\n"
            "좌우 → 밑동, 위아래·앞뒤 → 어깨·팔꿈치\n"
            "손바닥을 보인 채 돌리기 → 손목 돌림, 엄지·검지 → 집게\n"
            "카메라 영상은 이 창 안에서만 보이고 저장·전송하지 않습니다.\n"
            "(창을 화면 캡처하면 얼굴이 찍힙니다. 끄려면 --no-preview)"
        )).pack(pady=8)
        for key in ("f", "F"):
            root.bind_all(f"<KeyPress-{key}>", lambda _e: self.toggle())
        root.bind_all("<Escape>", lambda _e: self.unfollow())
        for key, d in (("<Left>", -1), ("<Down>", -1), ("<Right>", 1), ("<Up>", 1)):
            root.bind_all(key, lambda _e, d=d: self.key_nudge(d))
        self.draw(None)

    def toggle(self):
        if self.follower.active:
            self.unfollow()
        elif not self.closing and self.follower.start():
            self.source.begin()
            self.arm.message = "손 따라 하기 켜짐"
        self.show_follow()

    def unfollow(self, why="따라 하기 꺼짐"):
        self.follower.stop(why)
        self.show_follow()

    # 사람이 직접 조작하면 따라 하기는 끈다
    def key_nudge(self, direction):
        self.unfollow()
        self.arm.nudge(g.JOINTS[self.selected], direction)
        return "break"

    def on_slider(self, j, value):
        if abs(value - self.shown.get(j, value)) >= 0.26:
            self.unfollow()
        super().on_slider(j, value)

    def pose(self, pose):
        self.unfollow()
        super().pose(pose)

    def stop(self):
        self.follower.stop()
        result = super().stop()
        self.show_follow()
        return result

    def close(self):
        self.unfollow()
        super().close()

    def show_follow(self):
        on = self.follower.active
        self.follow_button.config(text="❚❚  따라 하기 멈추기 (F)" if on else "▶  따라 하기 시작 (F)",
                                  bg="#ef6c00" if on else "#2e7d32")
        self.follow_status.config(text=self.follower.status)

    def box(self, hand, preview):
        """영상이 놓이는 자리(x0, y0, 너비, 높이). 영상과 손 점이 같은 자리를 쓴다."""
        if preview is not None:
            w, h = preview.width, preview.height
        else:
            w, h = fit(hand.aspect if hand is not None else DemoHand.ASPECT, self.W, self.H)
        return (self.W - w) / 2, (self.H - h) / 2, w, h

    def draw(self, hand, preview=None):
        c = self.canvas
        c.delete("all")
        # 배경을 통째로 다시 칠한다(macOS Tk 는 지운 점의 잔상을 남긴다)
        c.create_rectangle(0, 0, self.W, self.H, fill="#111111", outline="")
        x0, y0, w, h = self.box(hand, preview)
        if preview is not None:
            self.photo.configure(data=preview.ppm, format="PPM")
            c.create_image(x0, y0, anchor="nw", image=self.photo)
        if hand is not None and not self.stale:
            # 영상은 이미 거울이므로 점도 같은 식으로 뒤집는다
            pts = [(x0 + (1 - x) * w, y0 + y * h) for x, y in hand.points]
            color = "#00e676" if self.follower.ref else "#ffd54f"
            for a, b in BONES:
                c.create_line(*pts[a], *pts[b], fill="black", width=4)
            for a, b in BONES:
                c.create_line(*pts[a], *pts[b], fill=color, width=2)
            for i, (x, y) in enumerate(pts):
                r = 6 if i in (4, 8) else 3
                c.create_oval(x - r, y - r, x + r, y + r, fill="#ff5252" if i in (4, 8) else "white", outline="black")
        state = "카메라 멈춤" if self.stale else "손 인식됨" if hand is not None else "손 없음"
        if preview is None:
            state += " · 영상 꺼짐"
        text = f"{self.source.label} · {state}"
        font = (runtime.FONT, 12, "bold")
        c.create_text(9, 9, anchor="nw", fill="black", font=font, text=text)
        c.create_text(8, 8, anchor="nw", fill="#e0e0e0" if hand is not None and not self.stale else "#ffcc80",
                      font=font, text=text)

    def paint(self):
        """제어 틱이 끝난 뒤(after_idle) 그린다. 15 fps 이하, 그리기가 느리면 더 드물게."""
        if self.pending is None:
            return
        wait = self.next_paint - self.clock()
        if wait > 0:
            self.root.after(max(1, int(wait * 1000)), self.paint)      # 한가한 틈을 계속 두드리지 않는다
            return
        hand, preview = self.pending
        self.pending = None
        began = time.perf_counter()
        self.draw(hand, preview)
        self.next_paint = self.clock() + max(1 / 15, 3 * (time.perf_counter() - began))

    def queue_paint(self, hand, preview):
        first = self.pending is None
        self.last, self.pending = (hand, preview), (hand, preview)
        if first:
            self.root.after_idle(self.paint)

    def follow_step(self):
        was = self.follower.active
        try:
            seq, t, hand, preview = self.source.latest()
        except Exception as e:
            self.unfollow(str(e))
            return
        if self.clock() - t > STALE:
            if self.follower.active:
                self.follower.lose("카메라 멈춤 → 멈춤")
            if not self.stale:
                self.stale = True
                self.queue_paint(*self.last)
        elif seq != self.seq:
            self.seq = seq
            self.stale = False
            self.follower.update(hand, t)         # 제어가 먼저, 그리기는 나중에
            self.queue_paint(hand, preview)
        elif self.follower.active and self.arm.state != "on":
            self.follower.stop("힘이 꺼짐 → 따라 하기 꺼짐")
        if was or self.follower.active:
            self.show_follow()

    def step(self):
        self.follow_step()
        return super().step()


def main(argv=None):
    ap = argparse.ArgumentParser(description="SO-101 손 따라 하기")
    ap.add_argument("--sim", action="store_true", help="팔 없이 가짜 버스로")
    ap.add_argument("--demo", action="store_true", help="카메라 대신 합성 손(실물은 --test-limit 5 이하만)")
    ap.add_argument("--test-limit", type=float, metavar="도", help="시작 자세 ±도 안에서만")
    ap.add_argument("--camera", type=int, metavar="번호", help="macOS 내장만, 기타 OS 단일 카메라 탐지")
    ap.add_argument("--no-preview", action="store_true", help="카메라 영상은 창에 보이지 않고 손 점만")
    ap.add_argument("--flip", default="", help="방향 뒤집기: pan,reach,height,roll 중 골라 쉼표로")
    runtime.options(ap)
    args = ap.parse_args(argv)
    runtime.validate(args, ap)
    flip = [f for f in args.flip.split(",") if f]
    if set(flip) - set(FLIPS):
        ap.error(f"--flip 은 {','.join(FLIPS)} 만")
    if args.demo and not args.sim and not (args.test_limit is not None and 0 < args.test_limit <= 5):
        ap.error("실물에서 --demo 는 --test-limit 5 이하와 함께")

    import tkinter as tk

    # 카메라를 먼저 연다. 권한이 없으면 팔의 힘은 켜지 않는다
    source = DemoHand(preview=not args.no_preview) if args.demo else Camera(args.camera, preview=not args.no_preview)
    arm = bus = None
    try:
        cal = runtime.calibration(args, g.JOINTS)
        bus = g.FakeBus() if args.sim else g.open_real_bus(cal, runtime.port(args.port))
        arm = g.Arm(bus, cal, test_limit_deg=args.test_limit)
        root = tk.Tk()
        if not arm.power_on():
            sys.exit(arm.message)
        app = HandApp(root, arm, source, sim=args.sim, flip=flip)
        for sig in runtime.SIGNALS:
            signal.signal(sig, app.on_signal)
        root.mainloop()
    finally:
        # 어떤 길로 끝나든 힘은 끈다
        if arm is not None and arm.anchor is not None:
            arm.power_off(arm.message)
        if bus is not None and not args.sim:
            bus.disconnect(disable_torque=False)
        source.close()


if __name__ == "__main__":
    runtime.launch(main)

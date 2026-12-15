"""손 따라 하기 시뮬레이션 시험(가짜 버스 + 합성 손). 실행: python -m unittest test_so101_hand -v

환경 변수 HAND_IMAGE=<손 사진 경로> 를 주면 실제 MediaPipe 인식까지 도는 시험도 한다(사진은 저장소에 없음).
"""

import os
import time
import tkinter as tk
import unittest
from unittest import mock

import so101_gui as g
import so101_hand as h
from test_so101_gui import DT, make, run

REF = dict(x=0.5, y=0.0, depth=0.0, roll=0, pinch=1.0)


def hand(**change):
    return h.DemoHand.make(**{**REF, **change})


def middle(**kw):
    """가운데 자세에서 따라 하기를 켠 팔."""
    arm, bus, clock = make(**kw)
    arm.move_pose(arm.middle_pose())
    arm.set_goal("gripper", arm.to_raw("gripper", 50))
    run(arm, clock, 6)
    follower = h.Follower(arm)
    assert follower.start()
    return arm, bus, clock, follower


def feed(arm, clock, follower, value, seconds):
    for i in range(int(seconds / DT)):
        clock.t += DT
        follower.update(value, clock.t)
        arm.tick()


def angles(arm, bus):
    return {j: arm.to_unit(j, bus.pos[j]) for j in g.JOINTS}


class Features(unittest.TestCase):
    def test_synthetic_hand_reads_back(self):
        f = hand(x=0.6, y=0.1, depth=0.2, roll=0, pinch=0.4).features()
        base = hand().features()
        self.assertAlmostEqual(f["x"], 0.6, delta=0.01)
        self.assertAlmostEqual(f["y"] - base["y"], 0.1, delta=0.01)
        self.assertAlmostEqual(f["depth"] - base["depth"], 0.2, delta=0.01)
        self.assertAlmostEqual(f["pinch"], 0.4, delta=0.01)
        turned = hand(roll=30).features()
        self.assertAlmostEqual((turned["roll"] - base["roll"] + 180) % 360 - 180, 30, delta=0.1)


class Following(unittest.TestCase):
    def test_start_does_not_jump_wherever_the_hand_is(self):
        arm, bus, clock, f = middle()
        before = dict(bus.pos)
        feed(arm, clock, f, hand(x=0.9, y=0.3, depth=0.4, roll=80, pinch=0.1), 2)
        for j in g.JOINTS:
            self.assertAlmostEqual(bus.pos[j], before[j], delta=1, msg=j)
        self.assertEqual(f.status, "따라 하는 중")

    def moved(self, **change):
        arm, bus, clock, f = middle()
        feed(arm, clock, f, hand(), 1)
        before = angles(arm, bus)
        feed(arm, clock, f, hand(**change), 3)
        after = angles(arm, bus)
        return {j: after[j] - before[j] for j in g.JOINTS if abs(after[j] - before[j]) > 0.5}

    def test_each_hand_axis_moves_its_joints(self):
        m = self.moved(x=0.6)
        self.assertEqual(list(m), ["shoulder_pan"])
        self.assertAlmostEqual(m["shoulder_pan"], 12, delta=0.5)
        m = self.moved(y=0.1)
        self.assertEqual(list(m), ["elbow_flex"])
        self.assertAlmostEqual(m["elbow_flex"], -10, delta=0.5)
        m = self.moved(depth=0.2)
        self.assertEqual(sorted(m), ["elbow_flex", "shoulder_lift"])
        self.assertAlmostEqual(m["shoulder_lift"], 14, delta=0.7)
        m = self.moved(roll=30)
        self.assertEqual(list(m), ["wrist_roll"])
        self.assertAlmostEqual(m["wrist_roll"], -30, delta=0.7)
        m = self.moved(pinch=0.7)
        self.assertEqual(list(m), ["gripper"])
        self.assertAlmostEqual(m["gripper"], -27, delta=0.7)

    def test_flip(self):
        arm, bus, clock, _ = middle()
        f = h.Follower(arm, flip=["pan"])
        f.start()
        feed(arm, clock, f, hand(), 1)
        feed(arm, clock, f, hand(x=0.6), 2)
        self.assertLess(angles(arm, bus)["shoulder_pan"], -11)

    def test_speed_limit_holds_for_a_fast_hand(self):
        arm, bus, clock, f = middle()
        feed(arm, clock, f, hand(), 1)
        n = len(bus.log)
        prev = dict(bus.pos)
        for x in (0.62, 0.74, 0.86, 0.98):                  # JUMP 보다 작은 걸음으로 빠르게
            feed(arm, clock, f, hand(x=x, y=0.0), DT)
        feed(arm, clock, f, hand(x=0.98), 2)
        for e in bus.log[n:]:
            for j in g.JOINTS:
                self.assertLessEqual(abs(e[1][j] - prev[j]) / DT, 30 * g.TPD, j)
            prev = e[1]
        self.assertGreater(bus.pos["shoulder_pan"], arm.mid("shoulder_pan") + 100)

    def test_lost_hand_stops_in_place_then_new_reference(self):
        arm, bus, clock, f = middle()
        feed(arm, clock, f, hand(), 1)
        feed(arm, clock, f, hand(x=0.64), 0.3)              # 아직 가는 중
        feed(arm, clock, f, None, DT)
        stopped = dict(bus.pos)
        feed(arm, clock, f, None, 2)
        self.assertEqual(bus.pos, stopped)
        feed(arm, clock, f, hand(x=0.2, y=-0.2, depth=-0.3), 2)   # 전혀 다른 곳에서 다시
        for j in g.JOINTS:
            self.assertAlmostEqual(bus.pos[j], stopped[j], delta=1, msg=j)
        feed(arm, clock, f, hand(x=0.25, y=-0.2, depth=-0.3), 2)
        self.assertAlmostEqual((bus.pos["shoulder_pan"] - stopped["shoulder_pan"]) / g.TPD, 6, delta=0.5)

    def test_teleporting_hand_is_a_new_reference(self):
        arm, bus, clock, f = middle()
        feed(arm, clock, f, hand(), 1)
        before = dict(bus.pos)
        feed(arm, clock, f, hand(x=0.9), 2)
        self.assertAlmostEqual(bus.pos["shoulder_pan"], before["shoulder_pan"], delta=1)

    def test_low_pass_smooths_jitter(self):
        arm, bus, clock, f = middle()
        feed(arm, clock, f, hand(), 1)
        goals = []
        for i in range(100):
            feed(arm, clock, f, hand(x=0.5 + (0.01 if i % 2 else -0.01)), DT)
            goals.append(arm.goal["shoulder_pan"] / g.TPD)
        self.assertLess(max(goals[20:]) - min(goals[20:]), 0.4)       # 입력은 2.4° 로 떨림

    def test_past_the_limit_then_back_to_reference_returns_to_start(self):
        arm, bus, clock, f = middle()
        mid = arm.mid("shoulder_pan")
        arm.limits["shoulder_pan"] = (mid - 100, mid + 100)
        feed(arm, clock, f, hand(), 1)
        for x in (0.6, 0.7, 0.8):
            feed(arm, clock, f, hand(x=x), 1)
        self.assertAlmostEqual(bus.pos["shoulder_pan"], mid + 100, delta=1)
        for x in (0.7, 0.6, 0.5):
            feed(arm, clock, f, hand(x=x), 1)
        self.assertAlmostEqual(bus.pos["shoulder_pan"], mid, delta=1)

    def test_pinch_then_open_covers_the_whole_gripper(self):
        arm, bus, clock, f = middle()
        arm.set_goal("gripper", arm.to_raw("gripper", 5))
        run(arm, clock, 6)
        feed(arm, clock, f, hand(pinch=1.0), 1)               # 닫힌 집게 + 벌린 손으로 시작
        feed(arm, clock, f, hand(pinch=0.2), 2)
        feed(arm, clock, f, hand(pinch=1.4), 6)
        self.assertGreater(angles(arm, bus)["gripper"], 90)

    def test_test_limit_5_degrees_over_whole_demo(self):
        arm, bus, clock = make(test_limit_deg=5)
        f = h.Follower(arm)
        f.start()
        moved = dict.fromkeys(g.JOINTS, 0.0)
        for _name, value in h.DemoHand.frames():
            clock.t += 1 / 30
            f.update(value, clock.t)
            arm.tick()
            for j in g.JOINTS:
                d = abs(bus.pos[j] - g.REST[j])
                self.assertLessEqual(d, 5 * g.TPD + 1, j)
                moved[j] = max(moved[j], d / g.TPD)
        for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_roll", "gripper"):
            self.assertGreater(moved[j], 1, j)
        self.assertEqual(moved["wrist_flex"], 0)

    def test_stop_button_and_stall_end_following(self):
        arm, bus, clock, f = middle()
        feed(arm, clock, f, hand(), 1)
        arm.power_off()
        feed(arm, clock, f, hand(x=0.6), 0.5)
        self.assertFalse(f.active)
        arm.power_on()
        feed(arm, clock, f, hand(x=0.6), 1)                  # 다시 켜도 저절로 따라 하지 않는다
        self.assertAlmostEqual(bus.pos["shoulder_pan"], arm.mid("shoulder_pan"), delta=1)

        arm, bus, clock, f = middle()
        feed(arm, clock, f, hand(), 1)
        bus.blocked.add("shoulder_pan")
        for x in (0.62, 0.72, 0.82):
            feed(arm, clock, f, hand(x=x), 1)
        self.assertFalse(f.active)
        self.assertEqual(bus.goal["shoulder_pan"], bus.pos["shoulder_pan"])

    def test_gripper_does_not_keep_squeezing(self):
        arm, bus, clock, f = middle()
        feed(arm, clock, f, hand(), 1)
        bus.blocked.add("gripper")
        feed(arm, clock, f, hand(pinch=0.2), 3)
        worst = 0
        for _ in range(200):
            feed(arm, clock, f, hand(pinch=0.2), DT)
            worst = max(worst, abs(bus.goal["gripper"] - bus.pos["gripper"]))
        self.assertTrue(f.active)
        self.assertLessEqual(worst, 2 * g.TPD + 1)
        bus.blocked.clear()
        before = bus.pos["gripper"]
        feed(arm, clock, f, hand(pinch=1.2), 2)              # 벌리면 바로 풀린다
        self.assertGreater(bus.pos["gripper"], before + 100)


class Window(unittest.TestCase):
    def setUp(self):
        self.root = tk.Tk()
        self.arm, self.bus, self.clock = make()
        self.arm.move_pose(self.arm.middle_pose())
        run(self.arm, self.clock, 6)
        self.source = h.DemoHand(clock=self.clock)
        self.app = h.HandApp(self.root, self.arm, self.source, sim=True, clock=self.clock)
        self.app.TICK_MS = 10**8
        for after_id in self.root.tk.splitlist(self.root.tk.call("after", "info")):
            self.root.after_cancel(after_id)
        self.root.update()
        self.root.focus_force()

    def tearDown(self):
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def spin(self, seconds):
        for _ in range(int(seconds / DT)):
            self.clock.t += DT
            if not self.app.step():
                return
            self.root.update()

    def key(self, name):
        self.root.focus_force()
        self.root.update()
        self.root.event_generate(f"<KeyPress-{name}>", when="now")
        self.root.update()

    def test_off_by_default_f_toggles_and_manual_input_takes_over(self):
        self.source.begin()
        start = dict(self.bus.pos)
        self.spin(4)
        self.assertEqual(self.bus.pos, start)
        self.key("f")
        self.assertTrue(self.app.follower.active)
        self.spin(3)                                          # 대본의 '오른쪽'
        self.assertGreater(self.arm.to_unit("shoulder_pan", self.bus.pos["shoulder_pan"]), 8)
        self.key("f")
        held = dict(self.bus.pos)
        self.spin(2)
        self.assertEqual(self.bus.pos, held)
        for takeover in (lambda: self.key("Right"), lambda: self.app.rows[0][1].set(-10.0),
                         lambda: self.app.pose(self.arm.middle_pose()), lambda: self.key("Escape"),
                         lambda: self.key("space")):
            self.key("f")
            self.assertTrue(self.app.follower.active)
            self.spin(0.2)
            takeover()
            self.spin(0.2)
            self.assertFalse(self.app.follower.active)
        self.assertFalse(self.bus.torque)
        self.key("f")                                         # 힘이 꺼져 있으면 안 켜진다
        self.assertFalse(self.app.follower.active)

    def test_frozen_camera_stops_arm(self):
        self.key("f")
        self.spin(2.0)
        frozen = self.source.latest()
        self.source.latest = lambda: frozen
        self.spin(h.STALE + 0.1)
        held = dict(self.bus.pos)
        self.spin(1)
        self.assertEqual(self.bus.pos, held)
        self.assertIn("카메라", self.app.follower.status)

    def test_close_returns_to_rest(self):
        self.key("f")
        self.spin(3)
        self.app.close()
        self.spin(10)
        self.assertFalse(self.bus.torque)
        self.assertEqual(self.bus.pos["elbow_flex"], g.REST["elbow_flex"])


def decode(preview):
    """Preview.ppm → (높이, 너비, 3) RGB 배열."""
    import numpy as np

    head, rest = preview.ppm.split(b"\n", 1)
    magic, w, h, top = head.split()
    assert (magic, int(w), int(h), top) == (b"P6", preview.width, preview.height, b"255")
    return np.frombuffer(rest, np.uint8).reshape(preview.height, preview.width, 3)


def blob_hits(app, hand, preview):
    """창이 점을 찍는 자리와 같은 식으로 영상 픽셀을 읽어, 합성 점 색(255,200,60)이 나온 개수."""
    img = decode(preview)
    x0, y0, w, h = app.box(hand, preview)
    hits = 0
    for x, y in hand.points:
        px, py = round((1 - x) * w), round(y * h)
        patch = img[max(py - 1, 0):py + 2, max(px - 1, 0):px + 2].reshape(-1, 3).astype(int)
        hits += bool((abs(patch - (255, 200, 60)).max(axis=1) <= 40).any() or
                     (abs(patch - (230, 160, 60)).max(axis=1) <= 40).any())
    return hits


class PreviewGeometry(unittest.TestCase):
    def test_aspect_is_kept_and_image_is_mirrored(self):
        import numpy as np

        for aspect, size in ((0.5625, (400, 225)), (0.75, (300, 225)), (1.5, (150, 225)), (0.4, (400, 160))):
            self.assertEqual(h.fit(aspect, 400, 225), size)
        raw = np.zeros((360, 640, 3), np.uint8)
        raw[:40, :80] = (0, 0, 255)                                  # BGR 빨강, 원본 왼쪽 위
        view = decode(h.make_preview(raw))
        self.assertEqual(view.shape, (225, 400, 3))
        self.assertTrue((view[5:20, -40:-5] == (255, 0, 0)).all())   # 거울이라 오른쪽 위
        self.assertTrue((view[5:20, 5:40] == 0).all())
        four_three = h.make_preview(np.zeros((480, 640, 3), np.uint8))
        self.assertEqual((four_three.width, four_three.height), (300, 225))

    def test_points_land_on_the_same_frame_for_whole_demo(self):
        root = tk.Tk()
        try:
            arm, _bus, clock = make()
            for aspect in (0.5625, 0.75):
                source = h.DemoHand(clock=clock, aspect=aspect)
                app = h.HandApp(root, arm, source, sim=True, clock=clock)
                total = hits = 0
                for _name, hand in source.all[::6]:
                    if hand is None:
                        continue
                    hand.aspect = aspect
                    preview = h.make_preview(source.frame(hand))
                    hits += blob_hits(app, hand, preview)
                    total += 21
                self.assertGreater(total, 300)
                self.assertGreaterEqual(hits / total, 0.97, aspect)
                app.root.update_idletasks()
        finally:
            root.destroy()


class LivePreview(unittest.TestCase):
    def setUp(self):
        self.root = tk.Tk()
        self.arm, self.bus, self.clock = make()
        self.arm.move_pose(self.arm.middle_pose())
        run(self.arm, self.clock, 6)
        self.source = h.DemoHand(clock=self.clock)
        self.app = h.HandApp(self.root, self.arm, self.source, sim=True, clock=self.clock)
        self.app.TICK_MS = 10**8
        for after_id in self.root.tk.splitlist(self.root.tk.call("after", "info")):
            self.root.after_cancel(after_id)
        self.root.update()

    def tearDown(self):
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def spin(self, seconds):
        for _ in range(int(seconds / DT)):
            self.clock.t += DT
            self.app.step()
            self.root.update()

    def items(self):
        c = self.app.canvas
        kinds = [c.type(i) for i in c.find_all()]
        return kinds.count("image"), kinds.count("line"), kinds.count("oval")

    def test_video_shows_with_and_without_a_hand(self):
        self.spin(0.5)
        self.assertEqual(self.items(), (1, 42, 21))              # 영상 + 선(검정 테두리·색) + 점
        self.assertEqual((self.app.photo.width(), self.app.photo.height()), (400, 225))
        self.source.t0 = self.clock.t - 12.0                    # 대본의 '손 치움' 구간(12~13초)
        self.spin(0.5)
        self.assertEqual(self.source.label, "손 치움")
        self.assertEqual(self.items(), (1, 0, 0))                # 손이 없어도 영상은 계속
        self.assertEqual((self.app.photo.width(), self.app.photo.height()), (400, 225))

    def test_stale_camera_hides_dots_and_says_so(self):
        self.spin(0.5)
        frozen = self.source.latest()
        self.source.latest = lambda: frozen
        self.spin(h.STALE + 1.5)                                 # 그리기가 느린 PC 에서도 간격(최대 수백 ms) 안에 표시
        self.assertEqual(self.items()[1:], (0, 0))
        texts = [self.app.canvas.itemcget(i, "text") for i in self.app.canvas.find_all()
                 if self.app.canvas.type(i) == "text"]
        self.assertTrue(any("카메라 멈춤" in t for t in texts))

    def test_no_preview_option_shows_dots_only(self):
        self.source.preview = False
        self.source._shown = (None, None)
        self.spin(0.5)
        image, lines, ovals = self.items()
        self.assertEqual((image, ovals), (0, 21))
        self.assertTrue(any("영상 꺼짐" in self.app.canvas.itemcget(i, "text") for i in self.app.canvas.find_all()
                            if self.app.canvas.type(i) == "text"))

    def run_follow(self, slow):
        """합성 손 대본 전체를 따라 하며 마지막 팔 자세. slow 면 그리기마다 0.12초씩 걸린다."""
        self.app.follower.start()
        self.source.begin()
        draws = []
        real_draw = self.app.draw

        def draw(hand, preview=None):
            draws.append(1)
            if slow:
                time.sleep(0.12)
            real_draw(hand, preview)

        self.app.draw = draw
        self.spin(8)
        return dict(self.bus.pos), len(draws)

    def test_slow_preview_does_not_hold_back_control(self):
        fast_pose, fast_draws = self.run_follow(False)
        self.tearDown()
        self.setUp()
        slow_pose, slow_draws = self.run_follow(True)
        self.assertEqual(slow_pose, fast_pose)                   # 제어 결과는 그리기 속도와 무관
        self.assertLessEqual(fast_draws, 8 * 15 + 3)             # 15 fps 이하
        self.assertLess(slow_draws, fast_draws / 2)              # 느리면 더 드물게 그린다


class NothingIsSaved(unittest.TestCase):
    def test_source_never_writes_frames(self):
        with open(h.__file__, encoding="utf-8") as f:
            src = f.read()
        for word in ("imwrite", "VideoWriter", "urlopen", "requests", "socket", ".save(", "open("):
            self.assertNotIn(word, src, word)


MAC = h.Device("fixture-b", "‘MacBook Air’ 카메라", "‘MacBook Air’ 카메라",
               "Apple Inc.", "bltn", "AVCaptureDeviceTypeBuiltInWideAngleCamera")
PHONE = h.Device("fixture-a", "‘Test iPhone’ 카메라", "iPhone18,3",
                 "Apple Inc.", "ipod", "AVCaptureDeviceTypeContinuityCamera", True)
WEBCAM = h.Device("0x1234", "USB Webcam", "UVC", "Acme", "usb ", "AVCaptureDeviceTypeExternal")


class Capture:
    """가짜 VideoCapture. 몇 번, 어떤 번호로 열렸는지 센다."""
    opened = []

    def __init__(self, index, *_a):
        Capture.opened.append(index)

    def isOpened(self):
        return self.works

    works = True

    def read(self):
        time.sleep(1 / 30)
        import numpy as np
        return True, np.full((360, 640, 3), 90, np.uint8)

    def release(self):
        pass


@mock.patch("runtime.MAC", True)
class CameraSelection(unittest.TestCase):
    """내장 카메라는 장치 속성으로만 고른다. 순서·개수가 바뀌어도 폰으로 가지 않는다."""

    def open_with(self, devices, status=3, index=None, works=True):
        import cv2

        Capture.opened, Capture.works = [], works
        with mock.patch.object(h, "camera_details", return_value=(status, devices)), \
                mock.patch.object(h, "Detector", return_value=mock.Mock(return_value=None)), \
                mock.patch.object(cv2, "VideoCapture", Capture):
            camera = h.Camera(index)
        camera.close()
        return camera

    def test_builtin_is_found_whatever_the_order(self):
        for devices, where in (([PHONE, MAC], 1), ([MAC, PHONE], 0), ([MAC], 0), ([WEBCAM, PHONE, MAC], 2),
                               ([MAC, WEBCAM], 0)):
            camera = self.open_with(devices)
            self.assertEqual(Capture.opened, [where], [d.name for d in devices])     # 정확히 한 번, 내장 번호로
            self.assertIs(camera.device, MAC)

    def test_name_alone_does_not_make_a_builtin(self):
        fake = h.Device("zz", "MacBook Air 카메라 (가짜)", "x", "Acme", "usb ", "AVCaptureDeviceTypeExternal")
        with self.assertRaises(SystemExit):
            self.open_with([fake])
        self.assertEqual(Capture.opened, [])
        self.assertFalse(PHONE.builtin or WEBCAM.builtin or fake.builtin)
        self.assertTrue(MAC.builtin)

    def test_no_builtin_stops_without_opening_anything(self):
        for devices in ([], [PHONE], [PHONE, WEBCAM]):
            with self.assertRaises(SystemExit) as stop:
                self.open_with(devices)
            self.assertIn("내장 카메라를 확인하지 못했습니다", str(stop.exception))
            self.assertIn("팔의 힘도 켜지 않음", str(stop.exception))
            self.assertEqual(Capture.opened, [], devices)

    def test_two_builtins_is_ambiguous(self):
        twin = h.Device("zzz", "내장 둘째", "m", "Apple Inc.", "bltn", "AVCaptureDeviceTypeBuiltInWideAngleCamera")
        with self.assertRaises(SystemExit):
            self.open_with([MAC, twin])
        self.assertEqual(Capture.opened, [])

    def test_explicit_number_must_still_be_the_builtin(self):
        self.open_with([PHONE, MAC], index=1)
        self.assertEqual(Capture.opened, [1])
        for devices, index in (([PHONE, MAC], 0), ([MAC], 5), ([MAC, PHONE], 1)):
            with self.assertRaises(SystemExit):
                self.open_with(devices, index=index)

    def test_failed_open_does_not_fall_back_to_another_camera(self):
        with self.assertRaises(SystemExit) as stop:
            self.open_with([PHONE, MAC], works=False)
        self.assertEqual(Capture.opened, [1])                      # 내장 한 번만 시도, 폰은 열지 않음
        self.assertIn("대신하지 않음", str(stop.exception))

    def test_denied_permission_opens_nothing(self):
        with self.assertRaises(SystemExit):
            self.open_with([MAC], status=2)
        self.assertEqual(Capture.opened, [])

    def test_device_list_is_sorted_like_opencv(self):
        with mock.patch.object(h, "read_devices", return_value=(3, [MAC, PHONE])):
            self.assertEqual([d.unique_id for d in h.camera_details()[1]], [PHONE.unique_id, MAC.unique_id])

    def test_main_aborts_before_touching_the_arm_when_no_builtin(self):
        with mock.patch.object(h, "camera_details", return_value=(3, [PHONE])), \
                mock.patch.dict(os.environ, {"SO101_NONET": "1"}), \
                mock.patch.object(h.g, "open_real_bus") as bus, mock.patch.object(h.g.Arm, "power_on") as power:
            with self.assertRaises(SystemExit):
                h.main(["--sim"])
        bus.assert_not_called()
        power.assert_not_called()

    def test_window_shows_real_camera_name_and_version(self):
        camera = self.open_with([PHONE, MAC])
        root = tk.Tk()
        try:
            arm, _bus, clock = make()
            h.HandApp(root, arm, camera, sim=True, clock=clock)
            root.update()
            labels = []
            stack = [root]
            while stack:
                w = stack.pop()
                stack.extend(w.winfo_children())
                if w.winfo_class() == "Label":
                    labels.append(w.cget("text"))
            self.assertTrue(any("MacBook Air" in t and "내장(bltn)" in t and "모델" in t for t in labels), labels)
            self.assertTrue(any(h.VERSION_TEXT in t for t in labels))
            self.assertIn(h.VERSION, root.title())
        finally:
            root.destroy()


@mock.patch("runtime.MAC", True)
class Permission(unittest.TestCase):
    def test_denied_camera_exits_without_opening(self):
        import cv2

        with mock.patch.object(h, "camera_details", return_value=(2, [MAC])), \
                mock.patch.object(cv2, "VideoCapture") as capture:
            with self.assertRaises(SystemExit) as stop:
                h.Camera()
        self.assertIn("거절", str(stop.exception))
        capture.assert_not_called()


@unittest.skipUnless(os.environ.get("HAND_IMAGE"), "HAND_IMAGE 없음")
@mock.patch("runtime.MAC", True)
class RealDetector(unittest.TestCase):
    """사진을 옮기고·키우고·돌려 만든 '녹화'를 실제 MediaPipe 에 넣는다."""

    def features(self, dx=0.0, scale=1.0, deg=0.0):
        import cv2

        img = cv2.imread(os.environ["HAND_IMAGE"])
        height, width = img.shape[:2]
        size = int(max(width, height) * 1.4)
        canvas = cv2.copyMakeBorder(img, (size - height) // 2, (size - height + 1) // 2,
                                    (size - width) // 2, (size - width + 1) // 2, cv2.BORDER_REPLICATE)
        m = cv2.getRotationMatrix2D((size / 2, size / 2), deg, scale)
        m[0, 2] += dx * size
        moved = cv2.cvtColor(cv2.warpAffine(canvas, m, (size, size), borderMode=cv2.BORDER_REPLICATE),
                             cv2.COLOR_BGR2RGB)
        det = h.Detector()
        try:
            for i in range(3):
                found = det(moved, i / 30)
        finally:
            det.close()
        self.assertIsNotNone(found)
        return found.features()

    def test_camera_thread_with_fake_capture(self):
        import cv2

        frame = cv2.imread(os.environ["HAND_IMAGE"])

        class Capture:
            def isOpened(self):
                return True

            def read(self):
                time.sleep(1 / 30)
                return True, frame.copy()

            def release(self):
                pass

        with mock.patch.object(h, "camera_details", return_value=(3, [PHONE, MAC])), \
                mock.patch.object(cv2, "VideoCapture", return_value=Capture()) as opened:
            camera = h.Camera()
        try:
            self.assertEqual(opened.call_args[0][0], 1)           # 아이폰이 아니라 맥 카메라
            time.sleep(1.0)
            seq, t, found, shown = camera.latest()
            self.assertGreater(seq, 10)
            self.assertLess(time.monotonic() - t, h.STALE)
            self.assertIsNotNone(found)
        finally:
            camera.close()

    def fake_camera(self, frames):
        import cv2

        class Capture:
            n = 0

            def isOpened(self):
                return True

            def read(self):
                time.sleep(1 / 30)
                Capture.n += 1
                return True, frames(Capture.n)

            def release(self):
                pass

        with mock.patch.object(h, "camera_details", return_value=(3, [MAC])), \
                mock.patch.object(cv2, "VideoCapture", return_value=Capture()):
            return h.Camera()

    def test_preview_runs_when_no_hand_is_found(self):
        import numpy as np

        def frames(n):
            img = np.full((360, 640, 3), 90, np.uint8)
            img[:40, :80] = (0, 0, 255)                                  # 원본 왼쪽 위 표식
            img[300:340, 40 + 5 * (n % 100):80 + 5 * (n % 100)] = (0, 255, 0)   # 움직이는 초록 막대
            return img

        camera = self.fake_camera(frames)
        try:
            time.sleep(0.8)
            first = camera.latest()
            time.sleep(0.4)
            second = camera.latest()
        finally:
            camera.close()
        self.assertIsNone(first[2])
        self.assertGreater(second[0], first[0])
        self.assertNotEqual(first[3].ppm, second[3].ppm)                 # 영상이 실시간으로 바뀜
        view = decode(second[3])
        self.assertTrue((view[5:20, -40:-5] == (255, 0, 0)).all())       # 거울

    def test_dots_land_on_the_hand_in_the_same_frame(self):
        import cv2

        frame = cv2.imread(os.environ["HAND_IMAGE"])
        camera = self.fake_camera(lambda _n: frame.copy())
        try:
            time.sleep(1.0)
            _seq, _t, found, preview = camera.latest()
        finally:
            camera.close()
        self.assertIsNotNone(found)
        view = decode(preview)
        self.assertAlmostEqual(preview.height / preview.width, frame.shape[0] / frame.shape[1], delta=0.01)
        root = tk.Tk()
        try:
            arm, _bus, clock = make()
            app = h.HandApp(root, arm, h.DemoHand(clock=clock), sim=True, clock=clock)
            _x0, _y0, w, hh = app.box(found, preview)
        finally:
            root.destroy()
        skin = 0
        for x, y in found.points:
            px, py = round((1 - x) * w), round(y * hh)
            r, g_, b = view[max(py - 3, 0):py + 4, max(px - 3, 0):px + 4].reshape(-1, 3).mean(axis=0)
            skin += bool(r > g_ > b and r > 90)                           # 살색 계열
        self.assertGreaterEqual(skin, 18)                                 # 21점 중

    def test_directions(self):
        base = self.features()
        # 영상에서 왼쪽으로 옮기면 거울 화면(사용자 기준)에서는 오른쪽
        self.assertAlmostEqual(self.features(dx=-0.1)["x"] - base["x"], 0.1, delta=0.03)
        self.assertAlmostEqual(self.features(scale=1.2)["depth"] - base["depth"], 0.18, delta=0.08)
        # 영상을 반시계로 20° 돌리면 거울 화면에서는 시계 방향
        turn = (self.features(deg=20)["roll"] - base["roll"] + 180) % 360 - 180
        self.assertAlmostEqual(turn, -20, delta=7)


if __name__ == "__main__":
    unittest.main()

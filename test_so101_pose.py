"""오프라인 포즈 추론 및 가짜 버스 제어 시험."""

import contextlib
import ctypes
import ctypes.util
import io
import os
import subprocess
import sys
import unittest
from unittest import mock

import so101_gui as g
import so101_pose as p
from test_so101_gui import make
from test_so101_hand import hand


def pose(dx=0, dy=0, visible=True):
    image = [(0, 0, 0, 0)] * 33
    world = [(0, 0, 0)] * 33
    for i, xy in {11: (.6, .4), 12: (.4, .4), 13: (.7, .4), 14: (.3, .4),
                  15: (.7, .2), 16: (.3 + dx, .2 + dy)}.items():
        image[i] = (*xy, float(visible or i != 14), 1)
        world[i] = (*xy, 0)
    return p.Pose(image, world, 1)


class Features(unittest.TestCase):
    def test_pan_elevations_elbow_and_wrist(self):
        f = pose().features("right")
        self.assertAlmostEqual(f["pan"], .5)
        self.assertAlmostEqual(f["lift"], 0)
        self.assertAlmostEqual(f["elbow"], 90)
        self.assertAlmostEqual(f["wrist"], 63)

        tilted = pose()
        tilted.world[14] = (.3, .3, 0)
        tilted.world[16] = (.2, .3, 0)
        f = tilted.features("right")
        self.assertAlmostEqual(f["lift"], 45)
        self.assertAlmostEqual(f["elbow"], 45)
        self.assertAlmostEqual(f["wrist"], 13.5)

    def test_side_and_cli(self):
        self.assertEqual(p.parse_args([]).arm, "right")
        args = p.parse_args(["--sim", "--demo", "--arm", "left", "--flip", ",".join(p.MAPPING),
                             "--camera", "2", "--test-limit", "3"])
        self.assertEqual((args.arm, args.camera, args.test_limit), ("left", 2, 3))
        self.assertEqual(args.flip, set(p.MAPPING))
        self.assertAlmostEqual(pose().features("left")["pan"], -.5)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            p.parse_args(["--demo"])

    def test_visibility_and_presence(self):
        self.assertIsNone(pose(visible=False).features("right"))
        self.assertIsNotNone(pose(visible=False).features("left"))
        sample = pose()
        sample.image[12] = (.4, .4, 1, .44)
        self.assertIsNone(sample.features("left"))

    def test_hand_nearest_selected_pose_wrist(self):
        sample = pose()
        left, right = hand(), hand()
        left.points[0] = sample.image[15][:2]
        right.points[0] = sample.image[16][:2]
        self.assertIs(sample.matching_hand("right", [left, right]), right)
        self.assertIsNone(sample.matching_hand("right", [left]))


class Following(unittest.TestCase):
    def setUp(self):
        self.arm, _, _ = make()
        self.follow = p.Follower(self.arm)

    def test_f_captures_current_goal_with_zero_jump(self):
        self.arm.set_goal("shoulder_pan", self.arm.goal["shoulder_pan"] + 10)
        before = self.arm.goal.copy()
        sample = pose(dx=.09)
        self.assertTrue(self.follow.start(sample, hand(roll=55), "right", 1))
        self.assertEqual(before, self.arm.goal)
        self.follow.update(sample, hand(roll=55), "right", 1.03)
        self.assertEqual(before, self.arm.goal)

    def test_wrist_and_pan_flip(self):
        original = self.arm.goal.copy()
        self.follow.start(pose(), None, "right", 1)
        self.follow.update(pose(dx=.06, dy=.07), None, "right", 2)
        normal = self.arm.goal.copy()
        self.arm.goal.update(original)
        self.follow = p.Follower(self.arm, flip=("pan", "wrist"))
        self.follow.start(pose(), None, "right", 1)
        self.follow.update(pose(dx=.06, dy=.07), None, "right", 2)
        for joint in ("shoulder_pan", "wrist_flex"):
            self.assertNotEqual(normal[joint], original[joint])
            self.assertAlmostEqual(self.arm.goal[joint] - original[joint], original[joint] - normal[joint])

    def test_hand_missing_keeps_hand_goals_and_arm_follows(self):
        self.follow.start(pose(), hand(), "right", 1)
        self.follow.update(pose(), hand(roll=18, pinch=.8), "right", 2)
        last = self.arm.goal.copy()
        self.follow.update(pose(dx=.05), None, "right", 2.1)
        self.assertTrue(self.follow.active)
        self.assertNotEqual(last["shoulder_pan"], self.arm.goal["shoulder_pan"])
        for key in ("wrist_roll", "gripper"):
            self.assertEqual(last[key], self.arm.goal[key])
        self.follow.update(pose(dx=.05), hand(roll=-90, pinch=1.2), "right", 2.2)
        for key in ("wrist_roll", "gripper"):
            self.assertEqual(last[key], self.arm.goal[key])

    def test_invisible_elbow_holds_and_reacquires_at_zero(self):
        self.follow.start(pose(), hand(), "right", 1)
        self.follow.update(pose(dx=.07), hand(), "right", 2)
        self.assertNotEqual(self.arm.goal["shoulder_pan"], self.arm.cmd["shoulder_pan"])
        self.follow.update(pose(visible=False), None, "right", 2.1)
        self.assertEqual(self.arm.goal, self.arm.cmd)
        self.assertFalse(self.follow.ref)
        held = self.arm.cmd.copy()
        for i in range(p.ACQUIRE):
            self.follow.update(pose(dx=-.10), hand(roll=50), "right", 3 + i * .03)
            self.assertEqual(self.arm.goal, held)
        self.assertTrue(self.follow.ref)
        self.follow.update(pose(dx=-.05), None, "right", 4)
        self.assertNotEqual(self.arm.goal["shoulder_pan"], held["shoulder_pan"])

    def test_jump_and_stall_hold(self):
        self.follow.start(pose(), None, "right", 1)
        self.follow.update(pose(dx=.2), None, "right", 1.03)
        self.assertFalse(self.follow.ref)
        self.assertEqual(self.arm.goal, self.arm.cmd)
        self.arm.stalls += 1
        self.follow.update(pose(), None, "right", 1.06)
        self.assertFalse(self.follow.active)

    def test_grip_stall_does_not_press_further(self):
        joint = "gripper"
        self.arm.set_goal(joint, self.arm.to_raw(joint, 65))
        self.follow.start(pose(), hand(), "right", 1)
        self.follow.update(pose(), hand(pinch=.6), "right", 2)
        bite = self.arm.to_raw(joint, 35)
        self.arm.cmd[joint] = self.arm.goal[joint] = bite
        self.arm.present[joint] = bite + 2 * g.TPD
        self.arm.grip_stalls += 1
        self.follow.update(pose(), hand(pinch=.3), "right", 3)
        self.assertEqual(self.arm.goal[joint], bite)

    def test_test_limit_clamps_all_six_goals(self):
        arm, _, _ = make(test_limit_deg=2)
        follow = p.Follower(arm)
        follow.start(pose(), hand(), "right", 1)
        follow.update(pose(dx=.12, dy=.07), hand(roll=80, pinch=.2), "right", 2)
        for joint in g.JOINTS:
            self.assertLessEqual(abs(arm.goal[joint] - arm.anchor[joint]), 2 * g.TPD + 1e-10)
        self.assertAlmostEqual(abs(arm.goal["shoulder_pan"] - arm.anchor["shoulder_pan"]), 2 * g.TPD)

    def test_camera_failure_precedes_bus_open(self):
        with mock.patch.dict(os.environ, {"SO101_NONET": "1"}), \
                mock.patch.object(p, "Camera", side_effect=SystemExit("권한 없음")), \
                mock.patch.object(g, "open_real_bus") as bus, self.assertRaises(SystemExit):
            p.main([])
        bus.assert_not_called()


@mock.patch("runtime.MAC", True)
class CameraStartup(unittest.TestCase):
    def test_avfoundation_device_indices_preserve_native_order(self):
        objc = mock.Mock()
        objc.objc_getClass.side_effect = lambda name: name
        objc.sel_registerName.side_effect = lambda name: name
        native_devices = [(b"6C70", b"MacBook Air"), (b"2852", b"iPhone")]

        def message(receiver, selector, *args):
            if selector == b"objectAtIndex:":
                return receiver[args[0]]
            if selector == b"uniqueID":
                return receiver[0]
            if selector == b"localizedName":
                return receiver[1]
            return {b"stringWithUTF8String:": b"vide", b"authorizationStatusForMediaType:": 3,
                    b"devicesWithMediaType:": native_devices, b"count": 2, b"UTF8String": receiver}[selector]

        with mock.patch.object(ctypes.util, "find_library", return_value="libobjc"), \
                mock.patch.object(ctypes, "CDLL", return_value=objc), \
                mock.patch.object(ctypes, "CFUNCTYPE", return_value=lambda _symbol: message):
            self.assertEqual(p.camera_devices(), (3, [("6C70", "MacBook Air"), ("2852", "iPhone")]))

    def test_pose_camera_retries_until_it_gets_a_real_frame(self):
        import cv2

        cap = mock.Mock()
        cap.isOpened.return_value = True
        cap.read.side_effect = [(False, None), (True, None), (True, object())]
        devices = [("6C70", "MacBook Air"), ("2852", "iPhone")]
        with mock.patch.object(p, "camera_devices", return_value=(3, devices)), \
                mock.patch.object(cv2, "VideoCapture", return_value=cap) as opened, \
                mock.patch.object(p, "Detector"), mock.patch.object(p.threading, "Thread"), \
                mock.patch.object(p.time, "sleep"):
            camera = p.Camera(None)
            camera.close()
        opened.assert_called_once_with(0, cv2.CAP_AVFOUNDATION)
        self.assertEqual(camera.label, "MacBook Air")
        self.assertEqual(cap.read.call_count, 3)

    def test_pose_camera_releases_capture_when_warmup_times_out(self):
        import cv2

        cap = mock.Mock()
        cap.isOpened.return_value = True
        cap.read.return_value = (True, None)
        clock = 0.0

        def sleep(seconds):
            nonlocal clock
            clock += seconds

        with mock.patch.object(p, "camera_devices", return_value=(3, [("6C70", "MacBook Air")])), \
                mock.patch.object(cv2, "VideoCapture", return_value=cap), \
                mock.patch.object(p.time, "monotonic", side_effect=lambda: clock), \
                mock.patch.object(p.time, "sleep", side_effect=sleep), \
                mock.patch.object(p, "Detector") as detector, mock.patch.object(p.threading, "Thread"), \
                self.assertRaises(SystemExit):
            p.Camera(0)
        self.assertGreater(cap.read.call_count, 1)
        self.assertAlmostEqual(clock, 3.0)
        detector.assert_not_called()
        cap.release.assert_called_once()


@unittest.skipUnless(sys.platform == "darwin", "macOS sandbox")
class OfflineInference(unittest.TestCase):
    def test_load_and_infer_under_network_sandbox(self):
        script = """
import numpy as np
from so101_pose import Detector
detector = Detector()
try:
    blank = np.zeros((180, 320, 3), dtype=np.uint8)
    for t, expected in ((10, 10000), (10, 10001), (9, 10002)):
        pose, hands = detector(blank, t)
        assert detector.last_ts_ms == expected
        assert pose is None and hands == []
finally:
    detector.close()
"""
        result = subprocess.run(
            ["/usr/bin/sandbox-exec", "-p", p.NO_NET, sys.executable, "-c", script],
            cwd=p.HERE, env={**os.environ, "SO101_NONET": "1"}, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class Window(unittest.TestCase):
    def test_rgb_is_mirrored_and_overlay_uses_same_coordinates(self):
        import tkinter as tk
        import numpy as np

        arm, _, _ = make()
        root = tk.Tk()
        root.withdraw()
        try:
            app = p.PoseApp(root, arm, p.Demo(), "right", sim=True)
            rgb = np.zeros((360, 640, 3), dtype=np.uint8)
            rgb[:, :320] = (255, 0, 0)
            rgb[:, 320:] = (0, 0, 255)
            app.draw(rgb, pose(), None)
            photo = str(app.photo)
            self.assertEqual(root.tk.call(photo, "get", 0, 100), (0, 0, 255))
            self.assertEqual(root.tk.call(photo, "get", 639, 100), (255, 0, 0))
            arm_line = next(i for i in app.canvas.find_all() if app.canvas.type(i) == "line"
                            and app.canvas.itemcget(i, "fill") == "#86CBEB")
            self.assertEqual(app.canvas.coords(arm_line), [384, 144, 448, 144, 448, 72])
        finally:
            root.destroy()

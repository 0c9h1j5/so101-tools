from argparse import Namespace
from pathlib import Path
import sys
import unittest
from unittest import mock

import cv2
import models
import runtime
import so101_gui as gui


class Configuration(unittest.TestCase):
    def test_example_rest_and_other_arm(self):
        args = Namespace(sim=False, calibration=Path(__file__).parent / "calibration/hyjun_follower.json")
        cal = runtime.calibration(args, gui.JOINTS)
        arm = gui.Arm(object(), cal)
        self.assertEqual(arm.rest_pose(), gui.REST)
        cal["gripper"]["homing_offset"] += 1
        other = gui.Arm(object(), cal)
        other.anchor = dict.fromkeys(gui.JOINTS, 2000)
        self.assertEqual(other.rest_pose(), other.anchor)

    def test_ambiguous_selection(self):
        for items in ([], ["COM1", "COM2"]):
            with self.assertRaises(SystemExit):
                runtime.single(items, "--port")

    def test_usb_selection(self):
        with mock.patch("serial.tools.list_ports.comports", return_value=[
            Namespace(vid=None, device="ignored"), Namespace(vid=1, device="COM4")
        ]):
            self.assertEqual(runtime.port(None), "COM4")
            self.assertEqual(runtime.port("COM8"), "COM8")

    def test_camera_selection_without_capture(self):
        module = mock.Mock()
        module.enumerate_cameras.return_value = [Namespace(index=2)]
        with mock.patch.dict(sys.modules, cv2_enumerate_cameras=module):
            for platform, backend in [("win32", cv2.CAP_DSHOW), ("linux", cv2.CAP_V4L2)]:
                with mock.patch.object(sys, "platform", platform):
                    self.assertEqual(runtime.local_camera(None, cv2), (2, backend))
                    self.assertEqual(runtime.local_camera(0, cv2), (0, backend))

    def test_corrupt_model(self):
        with self.assertRaises(SystemExit):
            models.verify("hand_landmarker", b"not the model")

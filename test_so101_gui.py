"""so101_gui 시뮬레이션 시험(가짜 버스). 실행: python -m unittest test_so101_gui -v"""

import os
import signal
import tkinter as tk
import unittest

import so101_gui as g

# 캘리브레이션 파일의 2026-12-11 값(시험이 파일에 기대지 않게 복사)
CAL = {
    j: {"range_min": lo, "range_max": hi, "homing_offset": 0}
    for j, lo, hi in [
        ("shoulder_pan", 674, 3269), ("shoulder_lift", 923, 3171), ("elbow_flex", 949, 3138),
        ("wrist_flex", 823, 3109), ("wrist_roll", 0, 4095), ("gripper", 2045, 3376),
    ]
}
DT = 0.02


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def make(**kw):
    clock, bus = Clock(), g.FakeBus()
    arm = g.Arm(bus, CAL, clock=clock, **kw)
    assert arm.power_on()
    return arm, bus, clock


def run(arm, clock, seconds, dt=DT):
    for _ in range(int(seconds / dt)):
        clock.t += dt
        arm.tick()


def goals_sent(bus):
    return [e[1] for e in bus.log if e[0] == "goals"]


class PowerOn(unittest.TestCase):
    def test_goal_is_present_pose_before_torque(self):
        arm, bus, _ = make()
        on = bus.log.index(("torque", True))
        self.assertEqual({e[1]: e[2] for e in bus.log[:on]}, g.REST)
        self.assertEqual(bus.pos, g.REST)

    def test_read_failure_keeps_torque_off(self):
        bus = g.FakeBus()
        bus.fail = True
        arm = g.Arm(bus, CAL)
        self.assertFalse(arm.power_on())
        self.assertNotIn(("torque", True), bus.log)


class Limits(unittest.TestCase):
    def test_goals_stay_inside_calibration_with_margin(self):
        arm, bus, clock = make()
        for sign in (1, -1):
            for j in g.JOINTS:
                arm.set_goal(j, sign * 1e6)
            run(arm, clock, 20)
            for j in g.JOINTS:
                lo, hi = CAL[j]["range_min"], CAL[j]["range_max"]
                self.assertGreaterEqual(bus.pos[j], lo, j)
                self.assertLessEqual(bus.pos[j], hi, j)
                if sign > 0 and j != "elbow_flex":      # 팔꿈치 위쪽 끝은 쉬는 자세까지 허용
                    self.assertAlmostEqual(bus.pos[j], hi - g.MARGIN, delta=1)
        self.assertAlmostEqual(bus.pos["elbow_flex"], CAL["elbow_flex"]["range_min"] + g.MARGIN, delta=1)

    def test_test_limit_is_5_degrees_from_start(self):
        arm, bus, clock = make(test_limit_deg=5)
        arm.move_pose(arm.middle_pose())
        run(arm, clock, 10)
        arm.set_goal("shoulder_pan", 1e6)
        run(arm, clock, 10)
        for j in g.JOINTS:
            self.assertLessEqual(abs(bus.pos[j] - g.REST[j]), 5 * g.TPD + 1, j)


class Speed(unittest.TestCase):
    def test_key_repeat_does_not_run_ahead(self):
        arm, _bus, _clock = make()
        for _ in range(100):
            arm.nudge("shoulder_pan", 1)
        self.assertAlmostEqual(arm.goal["shoulder_pan"] - g.REST["shoulder_pan"], g.KEY_LEAD, delta=1)

    def check_speed(self, bus, dt):
        prev = dict(g.REST)
        for goals in goals_sent(bus):
            for j in g.JOINTS:
                self.assertLessEqual(abs(goals[j] - prev[j]) / dt, 30 * g.TPD, j)
            prev = goals

    def test_slider_jump_is_rate_limited(self):
        arm, bus, clock = make()
        arm.set_goal("shoulder_pan", 1e6)
        run(arm, clock, 6)
        self.check_speed(bus, DT)

    def test_stalled_loop_does_not_jump(self):
        arm, bus, clock = make()
        arm.set_goal("shoulder_pan", 1e6)
        clock.t += 5.0
        arm.tick()
        self.assertLessEqual(goals_sent(bus)[-1]["shoulder_pan"] - g.REST["shoulder_pan"], 30 * g.TPD * g.MAX_DT)

    def test_pose_move_is_synchronized_and_limited(self):
        arm, bus, clock = make()
        arm.move_pose(arm.middle_pose())
        run(arm, clock, 2)
        frac = [(bus.pos[j] - g.REST[j]) / (arm.mid(j) - g.REST[j]) for j in ("shoulder_lift", "elbow_flex")]
        self.assertAlmostEqual(frac[0], frac[1], delta=0.01)
        run(arm, clock, 5)
        self.assertAlmostEqual(bus.pos["elbow_flex"], arm.mid("elbow_flex"), delta=1)
        self.check_speed(bus, DT)


class Safety(unittest.TestCase):
    def test_stop_then_resume_takes_dropped_pose_without_jump(self):
        arm, bus, clock = make()
        arm.set_goal("shoulder_pan", g.REST["shoulder_pan"] + 300)
        run(arm, clock, 3)
        arm.power_off()
        self.assertFalse(bus.torque)
        arm.set_goal("shoulder_pan", 3000)             # 꺼진 동안 명령은 무시
        bus.pos["shoulder_lift"] += 100                # 팔이 처짐
        n = len(bus.log)
        arm.power_on()
        self.assertEqual(bus.pos["shoulder_lift"], g.REST["shoulder_lift"] + 100)
        self.assertEqual(bus.log[-1], ("torque", True))
        self.assertTrue(all(e[0] == "goal" for e in bus.log[n:-1]))
        run(arm, clock, 1)
        self.assertEqual(bus.pos["shoulder_lift"], g.REST["shoulder_lift"] + 100)

    def test_overload_temperature_and_comm_error_cut_torque(self):
        for breaker in (lambda b: b.status.update(elbow_flex=0x20),
                        lambda b: b.temp.update(elbow_flex=70),
                        lambda b: setattr(b, "fail", True)):
            arm, bus, clock = make()
            breaker(bus)
            run(arm, clock, 1)
            self.assertEqual(arm.state, "off")
            if not bus.fail:
                self.assertFalse(bus.torque)
            else:
                self.assertIn("전원 어댑터", arm.message)

    def test_blocked_joint_holds_instead_of_pushing(self):
        arm, bus, clock = make()
        bus.blocked.add("shoulder_lift")
        arm.set_goal("shoulder_lift", 3000)
        run(arm, clock, 5)
        self.assertEqual(arm.state, "on")
        self.assertTrue(bus.torque)
        self.assertEqual(bus.goal["shoulder_lift"], bus.pos["shoulder_lift"])

    def test_gripper_squeeze_does_not_stop_arm(self):
        arm, bus, clock = make()
        arm.set_goal("gripper", 3000)
        run(arm, clock, 5)
        bus.blocked.add("gripper")
        arm.set_goal("gripper", 2100)
        run(arm, clock, 5)
        self.assertEqual(arm.state, "on")
        self.assertLessEqual(abs(bus.goal["gripper"] - bus.pos["gripper"]), 2 * g.TPD + 1)


class Shutdown(unittest.TestCase):
    def test_goes_to_rest_then_cuts_torque(self):
        arm, bus, clock = make()
        arm.move_pose(arm.middle_pose())
        run(arm, clock, 6)
        arm.begin_shutdown()
        run(arm, clock, 2)
        self.assertTrue(bus.torque)
        run(arm, clock, 6)
        self.assertEqual(arm.state, "off")
        self.assertEqual(bus.log[-1], ("torque", False))
        for j in g.JOINTS:
            self.assertAlmostEqual(bus.pos[j], g.REST[j], delta=1)

    def test_blocked_on_the_way_keeps_torque(self):
        arm, bus, clock = make()
        arm.move_pose(arm.middle_pose())
        run(arm, clock, 6)
        bus.blocked.add("elbow_flex")
        arm.begin_shutdown()
        run(arm, clock, 10)
        self.assertEqual(arm.state, "on")
        self.assertTrue(bus.torque)


class Window(unittest.TestCase):
    """실제 tk 창 + 가짜 버스: 키보드·슬라이더·버튼·닫기."""

    def setUp(self):
        self.root = tk.Tk()
        self.arm, self.bus, self.clock = make()
        self.app = g.App(self.root, self.arm, sim=True)
        self.app.TICK_MS = 10**8                      # 자동 루프는 멈추고 시험이 step() 을 부름
        for after_id in self.root.tk.splitlist(self.root.tk.call("after", "info")):
            self.root.after_cancel(after_id)
        self.root.update()
        self.root.focus_force()

    def tearDown(self):
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def key(self, name):
        self.root.event_generate(f"<KeyPress-{name}>", when="now")

    def spin(self, seconds):
        for _ in range(int(seconds / DT)):
            self.clock.t += DT
            if not self.app.step():
                return
            self.root.update()

    def alive(self):
        try:
            return bool(self.root.winfo_exists())
        except tk.TclError:
            return False

    def deg(self, j):
        return self.arm.to_unit(j, self.bus.pos[j])

    def test_keys_move_2_degrees_and_space_stops(self):
        before = self.deg("shoulder_lift")
        self.key("2")
        self.key("Right")
        self.spin(0.5)
        self.assertAlmostEqual(self.deg("shoulder_lift") - before, 2, delta=0.15)
        self.key("Down")
        self.spin(0.5)
        self.assertAlmostEqual(self.deg("shoulder_lift"), before, delta=0.15)
        self.key("space")
        self.assertFalse(self.bus.torque)
        self.app.resume_button.invoke()
        self.assertTrue(self.bus.torque)

    def test_refresh_does_not_command_but_slider_does(self):
        self.spin(0.5)
        self.assertEqual(self.bus.pos, g.REST)
        self.app.rows[0][1].set(20.0)
        self.spin(3)
        self.assertAlmostEqual(self.deg("shoulder_pan"), 20, delta=0.3)

    def test_close_returns_to_rest_then_off_then_window_gone(self):
        self.arm.move_pose(self.arm.middle_pose())
        self.spin(6)
        self.app.close()
        self.spin(8)
        self.assertFalse(self.alive())
        self.assertFalse(self.bus.torque)
        self.assertEqual(self.bus.pos["elbow_flex"], g.REST["elbow_flex"])

    def test_ctrl_c_twice_cuts_immediately(self):
        self.arm.move_pose(self.arm.middle_pose())
        self.spin(6)
        old = signal.signal(signal.SIGINT, self.app.on_signal)
        try:
            signal.raise_signal(signal.SIGINT)
            self.spin(0.2)
            self.assertEqual(self.arm.state, "returning")
            signal.raise_signal(signal.SIGINT)
            self.spin(0.1)
        finally:
            signal.signal(signal.SIGINT, old)
        self.assertFalse(self.alive())
        self.assertFalse(self.bus.torque)


if __name__ == "__main__":
    unittest.main()

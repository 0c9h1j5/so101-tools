import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths

paths.ensure_import_paths()

import argparse
import math
import os

import so101_gui as g
import hardware.win_bus as wb
from domain.config import default_robot_cal

DEFAULT_PORT = "COM3"
DEFAULT_CAL_PATH = default_robot_cal()
DEFAULT_V_MAX = 15.0
DEFAULT_A_MAX = 30.0
DEFAULT_TORQUE_LIMIT = 800

def add_arguments(ap):
    ap.add_argument("--sim", action="store_true", help="Run with FakeBus without serial import")
    ap.add_argument("--confirm-live", action="store_true", help="Confirm live hardware port open and torque")
    ap.add_argument("--port", default=DEFAULT_PORT, help="Serial port (default: COM3)")
    ap.add_argument("--cal", default=DEFAULT_CAL_PATH, help="Calibration JSON path")
    ap.add_argument("--test-limit", type=float, default=None, help="Limit motion to start pose +-deg")
    ap.add_argument("--v-max", type=float, default=DEFAULT_V_MAX, help="STS3215 RAM max velocity deg/s")
    ap.add_argument("--a-max", type=float, default=DEFAULT_A_MAX, help="STS3215 RAM max accel deg/s^2")
    ap.add_argument("--torque-limit", type=int, default=DEFAULT_TORQUE_LIMIT, help="RAM torque limit (1..1000)")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="SO-101 Windows manual controller launcher")
    add_arguments(ap)
    return ap.parse_args(argv)

def validate_args(args):
    if not math.isfinite(args.v_max) or args.v_max <= 0.0:
        raise ValueError(f"--v-max must be > 0, got {args.v_max}")
    if not math.isfinite(args.a_max) or args.a_max <= 0.0:
        raise ValueError(f"--a-max must be > 0, got {args.a_max}")
    if not 1 <= int(args.torque_limit) <= 1000:
        raise ValueError(f"--torque-limit must be in 1..1000, got {args.torque_limit}")
    if args.test_limit is not None and (not math.isfinite(args.test_limit) or args.test_limit <= 0.0):
        raise ValueError(f"--test-limit must be > 0, got {args.test_limit}")

def load_manual_calibration(cal_path, sim=False):
    if os.path.isfile(cal_path):
        from control.rig import load_robot_calibration

        return load_robot_calibration(cal_path)
    if sim:
        from control.rig import synthetic_calibration
        return synthetic_calibration()
    raise FileNotFoundError(f"calibration file not found: {cal_path}")

def _hold_arm_cls():
    from control.rig import FilteredArm
    return FilteredArm


def _hold_app_cls():
    import tkinter as tk

    class HoldApp(g.App):
        def __init__(self, root, arm, sim=False):
            self.stop_latched = False
            self.stop_failed = False
            super().__init__(root, arm, sim=sim)
            btn = getattr(self, "stop_button", None)
            if btn is not None and hasattr(btn, "config"):
                btn.config(text="■  정지 (현재 위치 유지)  —  스페이스")
            for child in (root.winfo_children() if hasattr(root, "winfo_children") else []):
                try:
                    if isinstance(child, tk.Label) and "힘을 끄면" in str(child.cget("text")):
                        child.config(text="정지해도 힘은 유지되어 팔이 떨어지지 않습니다. 쉬는 자세로 가려면 창을 닫으세요 (도착 후 힘 끔).")
                except Exception:
                    pass

        def stop(self):
            self.stop_latched = True
            self.arm.estop_active = True
            self._attempt_stop()
            self.refresh()
            return "break"

        def _attempt_stop(self):
            try:
                self.stop_failed = not self.arm.stop_hold("정지: 현재 위치 유지 (힘 유지)")
            except Exception as exc:
                self.stop_failed = True
                self.arm.message = str(exc)
            if self.stop_failed:
                self.arm.message = f"stop_failed: {self.arm.message}"

        def step(self):
            if self.stop_latched:
                if self.stop_failed and self.arm.state != "off":
                    self._attempt_stop()
                self.arm.tick()
                if self.arm.state == "held" and not self.arm.hold_confirmed:
                    self.stop_failed = True
                self.refresh()
                return True
            return super().step()

        def close(self):
            if self.stop_latched and self.arm.state != "off":
                self.arm.message = "정지 유지 중. 종료 전 다시 켜기로 조작을 승인하세요."
                self.refresh()
            else:
                super().close()

        def resume(self):
            if self.closing or self.stop_failed:
                return
            if self.arm.state == "held":
                if not self.arm.resume_hold():
                    return
                self.stop_latched = self.arm.estop_active = False
            elif self.arm.state == "off":
                self.arm.power_on()
            else:
                return
            self.set_ranges()
            self.refresh()

        def refresh(self):
            super().refresh()
            if self.stop_latched:
                for _, scale, _ in self.rows:
                    scale.config(state="disabled")
            btn = getattr(self, "resume_button", None)
            if btn is not None and hasattr(btn, "config"):
                btn.config(state="normal" if not self.stop_failed and self.arm.state in ("off", "held") else "disabled")

    return HoldApp


def create_bus_and_arm(args, bus_factory=None, find_port_fn=None):
    validate_args(args)
    if not args.sim and not getattr(args, "confirm_live", False):
        raise PermissionError("live hardware requires --confirm-live (or pass --sim)")
    cal = load_manual_calibration(args.cal, sim=args.sim)
    if args.sim:
        bus = g.FakeBus()
    else:
        bus = wb.open_windows_real_bus(
            cal,
            port=args.port,
            vel_deg_s=args.v_max,
            accel_deg_s2=args.a_max,
            torque_limit=int(args.torque_limit),
            enable_torque=False,
            bus_factory=bus_factory,
            find_port_fn=find_port_fn,
            joints=g.JOINTS,
        )
    arm = _hold_arm_cls()(bus, cal, test_limit_deg=args.test_limit)
    return bus, arm, cal

def run_gui(args, bus_factory=None, find_port_fn=None):
    import tkinter as tk

    bus, arm, _cal = create_bus_and_arm(args, bus_factory=bus_factory, find_port_fn=find_port_fn)
    app = None
    try:
        root = tk.Tk()
        if not arm.power_on():
            sys.exit(arm.message)
        app = _hold_app_cls()(root, arm, sim=args.sim)
        wb.install_windows_signal_handlers(app.on_signal, app.on_signal)
        root.mainloop()
    finally:
        if arm.anchor is not None:
            if app is None or not app.stop_latched:
                arm.power_off(arm.message)
        elif not args.sim:
            try:
                bus.disable_torque(num_retry=5)
            except Exception:
                pass
        if not args.sim:
            try:
                bus.disconnect(disable_torque=False)
            except Exception:
                pass

def main(argv=None):
    return run(parse_args(argv))


def run(args):
    run_gui(args)
    return 0

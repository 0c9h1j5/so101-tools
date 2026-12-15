#!/usr/bin/env python
"""SO-101 팔로워 조작 창 (리더 팔 없이).

실행:  python so101_gui.py          (실물)
       python so101_gui.py --sim    (가짜 버스, 팔 없이 연습)

서보에 쓰는 값은 Goal_Position 과 Torque_Enable 뿐이다(Torque_Enable 은 lerobot 이 Lock 도 함께 바꾼다).
캘리브레이션 파일은 읽기만 한다.
"""

import argparse
import runtime
import hashlib
import json
import shutil
import os
import signal
import subprocess
import sys
import time
import warnings

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
LABELS = ["밑동 회전", "어깨", "팔꿈치", "손목 굽힘", "손목 돌림", "집게"]

TPD = 4095 / 360          # 도 → 서보 눈금(lerobot DEGREES 환산과 같음)
VMAX = 25 * TPD           # 눈금/초. 요구 한도 30°/s 보다 낮게
MAX_DT = 0.05             # 화면이 멈췄다 돌아와도 한 번에 크게 뛰지 않게
MARGIN = 3 * TPD          # 캘리브레이션 끝에서 남기는 여유
TEMP_LIMIT = 60           # °C
STALL_ERR = 12 * TPD      # 명령과 실제가 이만큼 벌어진 채
STALL_TIME = 0.6          # 이 시간이 지나면 막힌 것으로 봄
SETTLE = 0.8              # 쉬는 자세 도착 뒤 힘 끄기 전 기다림
KEY_STEP_DEG = 2
KEY_LEAD = 10 * TPD       # 키를 누르고 있어도 목표가 이보다 앞서 쌓이지 않게

# 쉬는 자세(서보 눈금). 2026-12-11 에 힘이 꺼진 팔이 스스로 받쳐져 가만히 있던 자세를 읽은 값.
# 어깨는 뒤로, 팔꿈치는 끝까지 접힘. 캘리브레이션을 다시 하면 이 값도 다시 읽어야 한다.
REST = {
    "shoulder_pan": 2042, "shoulder_lift": 1061, "elbow_flex": 3134,
    "wrist_flex": 1828, "wrist_roll": 1898, "gripper": 2062,
}


# Only the original, unmodified calibration has a measured rest pose.
REST_CAL_SHA256 = "723e4c5db37fe3b3bc0ab0da8077949551d80fefb87aa850f5c31f0b16d347b3"


class Arm:
    """창과 상관없는 안전 로직. bus 는 lerobot SerialMotorsBus 또는 FakeBus."""

    def __init__(self, bus, cal, clock=time.monotonic, test_limit_deg=None):
        self.bus, self.cal, self.clock = bus, cal, clock
        self.test_limit = None if test_limit_deg is None else test_limit_deg * TPD
        self.state = "off"           # off | on | returning
        self.message = ""
        self.off_failed = False      # 힘 끄기 실패 경고는 덮어쓰지 않는다
        fingerprint = hashlib.sha256(json.dumps(cal, sort_keys=True).encode()).hexdigest()
        self.use_rest = test_limit_deg is None and (
            isinstance(bus, FakeBus) or fingerprint == REST_CAL_SHA256
        )
        self.anchor = None           # 처음 켰을 때 자세
        self.present = {}
        self.cmd = {}                # 지금 서보에 보내는 값(실수)
        self.goal = {}
        self.speed = {}
        self.limits = {}
        self.temps = {}
        self.stalls = 0              # 몸통 막힘·집게 걸림 횟수(손 따라 하기가 본다)
        self.grip_stalls = 0
        self._stall_since = {}
        self._arrived_at = None
        self._last = 0.0
        self._last_health = 0.0

    # ── 환산 ────────────────────────────────
    def mid(self, j):
        return (self.cal[j]["range_min"] + self.cal[j]["range_max"]) / 2

    def to_unit(self, j, raw):
        """몸통 관절은 도, 집게는 0(닫힘)~100(열림) %."""
        if j == "gripper":
            lo, hi = self.cal[j]["range_min"], self.cal[j]["range_max"]
            return (raw - lo) / (hi - lo) * 100
        return (raw - self.mid(j)) / TPD

    def to_raw(self, j, unit):
        if j == "gripper":
            lo, hi = self.cal[j]["range_min"], self.cal[j]["range_max"]
            return lo + unit / 100 * (hi - lo)
        return self.mid(j) + unit * TPD

    def _compute_limits(self):
        for j in JOINTS:
            rmin, rmax = self.cal[j]["range_min"], self.cal[j]["range_max"]
            lo, hi = rmin + MARGIN, rmax - MARGIN
            if self.test_limit is not None:
                lo = max(lo, self.anchor[j] - self.test_limit)
                hi = min(hi, self.anchor[j] + self.test_limit)
                keep = [self.present[j], self.anchor[j]]
            else:
                keep = [self.present[j], self.rest_pose()[j]]
            # 지금 자세·쉬는 자세가 여유 구간에 있으면 거기까지는 허용(캘리브레이션 범위 밖은 금지)
            lo = min([lo] + [max(k, rmin) for k in keep])
            hi = max([hi] + [min(k, rmax) for k in keep])
            self.limits[j] = (lo, hi)

    def clamp(self, j, raw):
        lo, hi = self.limits[j]
        return min(hi, max(lo, raw))

    # ── 버스 ────────────────────────────────
    def read_present(self):
        self.present = self.bus.sync_read("Present_Position", normalize=False, num_retry=2)

    def check_health(self):
        status = self.bus.sync_read("Status", normalize=False, num_retry=2)
        self.temps = self.bus.sync_read("Present_Temperature", normalize=False, num_retry=2)
        for j in JOINTS:
            if status[j]:
                raise RuntimeError(f"{j} 서보 경보(Status=0x{status[j]:02x}, 과부하·전압·온도)")
            if self.temps[j] >= TEMP_LIMIT:
                raise RuntimeError(f"{j} 온도 {self.temps[j]}°C")

    def power_on(self):
        """지금 자세를 목표로 먼저 쓴 다음 힘을 켠다."""
        try:
            self.read_present()
            self.check_health()
            if self.anchor is None:
                self.anchor = dict(self.present)
            self._compute_limits()
            for j in JOINTS:
                self.bus.write("Goal_Position", j, int(self.present[j]), normalize=False, num_retry=2)
            self.bus.enable_torque(num_retry=2)
        except Exception as e:
            self.fault(f"켜기 실패: {e}")
            return False
        self.cmd = {j: float(self.present[j]) for j in JOINTS}
        self.goal = dict(self.cmd)
        self.speed = {j: VMAX for j in JOINTS}
        self._stall_since = {}
        self._arrived_at = None
        self._last = self._last_health = self.clock()
        self.state = "on"
        self.message = "힘 켜짐"
        return True

    def power_off(self, message="힘 꺼짐"):
        self.state = "off"
        self.message = message
        try:
            self.bus.disable_torque(num_retry=5)
        except Exception as e:
            self.off_failed = True
            self.message = f"힘 끄기 실패! 전원 어댑터를 뽑으세요. ({e})"
            print(self.message, file=sys.stderr, flush=True)
            return False
        self.off_failed = False
        return True

    def fault(self, reason):
        print(f"이상 → 힘 끔: {reason}", file=sys.stderr, flush=True)
        if self.power_off(f"이상 → 힘 끔: {reason}"):
            self.message = f"이상 → 힘 끔: {reason}"

    # ── 명령 ────────────────────────────────
    def set_goal(self, j, raw):
        if self.state != "on":
            return
        self.goal[j] = self.clamp(j, raw)
        self.speed[j] = VMAX

    def nudge(self, j, direction):
        if self.state != "on":
            return
        step = self.to_raw(j, KEY_STEP_DEG) - self.to_raw(j, 0)   # 집게는 2 %
        target = self.goal[j] + direction * step
        self.set_goal(j, min(self.cmd[j] + KEY_LEAD, max(self.cmd[j] - KEY_LEAD, target)))

    def move_pose(self, pose):
        """모든 관절이 동시에 출발해 동시에 도착(가장 먼 관절이 VMAX)."""
        if self.state not in ("on", "returning"):
            return
        goal = {j: self.clamp(j, pose.get(j, self.cmd[j])) for j in JOINTS}
        duration = max(abs(goal[j] - self.cmd[j]) for j in JOINTS) / VMAX
        for j in JOINTS:
            self.goal[j] = goal[j]
            self.speed[j] = abs(goal[j] - self.cmd[j]) / duration if duration else VMAX

    def middle_pose(self):
        """캘리브레이션 범위의 가운데. 집게는 그대로."""
        return {j: self.mid(j) for j in JOINTS if j != "gripper"}

    def rest_pose(self):
        return dict(REST if self.use_rest else self.anchor)

    def begin_shutdown(self):
        """쉬는 자세(시험 모드는 시작 자세)로 천천히 간 뒤 힘을 끈다."""
        if self.state == "on":
            self.state = "returning"
            self._arrived_at = None
            self.message = "쉬는 자세로 가는 중… (정지: 스페이스)"
            self.move_pose(self.rest_pose())

    # ── 주기 처리 ───────────────────────────
    def tick(self):
        now = self.clock()
        dt = min(now - self._last, MAX_DT)
        self._last = now
        try:
            self.read_present()
            if self.state == "off":
                return
            if now - self._last_health >= 0.5:
                self._last_health = now
                self.check_health()
            for j in JOINTS:
                step = self.speed[j] * dt
                self.cmd[j] += max(-step, min(step, self.goal[j] - self.cmd[j]))
            self._check_stall(now)
            self.bus.sync_write(
                "Goal_Position", {j: int(round(self.cmd[j])) for j in JOINTS}, normalize=False
            )
            self._check_arrival(now)
        except Exception as e:
            if self.state != "off":
                self.fault(str(e))
            elif not self.off_failed:
                self.message = f"통신 오류: {e}"

    def _check_stall(self, now):
        for j in JOINTS:
            if abs(self.cmd[j] - self.present[j]) <= STALL_ERR:
                self._stall_since.pop(j, None)
                continue
            if now - self._stall_since.setdefault(j, now) < STALL_TIME:
                continue
            self._stall_since.pop(j)
            if j == "gripper":
                # 물건을 쥐면 정상. 더 조이지 않고 지금 위치 근처에서 유지
                bite = 2 * TPD if self.cmd[j] > self.present[j] else -2 * TPD
                self.cmd[j] = self.goal[j] = self.present[j] + bite
                self.grip_stalls += 1
                continue
            # 부딪힘 의심: 힘을 끄면 떨어지므로 그 자리에서 멈춘다
            for k in JOINTS:
                self.cmd[k] = self.goal[k] = float(self.present[k])
            self.state = "on"
            self.stalls += 1
            self.message = f"{LABELS[JOINTS.index(j)]} 막힘 → 그 자리에서 멈춤. 걸린 것을 확인하세요."
            return

    def _check_arrival(self, now):
        if self.state != "returning":
            return
        if any(abs(self.goal[j] - self.cmd[j]) >= 1 for j in JOINTS):
            self._arrived_at = None
        elif self._arrived_at is None:
            self._arrived_at = now
        elif now - self._arrived_at >= SETTLE:
            # 실제로 도착하지 않았으면 높은 곳에서 힘을 끄지 않는다
            far = [j for j in JOINTS if j != "gripper" and abs(self.goal[j] - self.present[j]) > STALL_ERR / 2]
            if far:
                self.state = "on"
                self.message = "쉬는 자세에 못 갔음 → 힘 유지. 팔을 받치고 정지를 누르세요."
            else:
                self.power_off("쉬는 자세에서 힘 끔")


class FakeBus:
    """시뮬레이션용 버스. 힘이 켜진 서보는 목표를 곧바로 따라간다."""

    def __init__(self, start=None):
        self.pos = dict(start or REST)
        self.goal = dict(self.pos)
        self.torque = False
        self.status = {j: 0 for j in JOINTS}
        self.temp = {j: 28 for j in JOINTS}
        self.blocked = set()
        self.fail = False
        self.log = []

    def _io(self):
        if self.fail:
            raise ConnectionError("가짜 통신 오류")

    def _follow(self):
        if self.torque:
            for j in JOINTS:
                if j not in self.blocked:
                    self.pos[j] = self.goal[j]

    def sync_read(self, name, **_):
        self._io()
        return dict({"Present_Position": self.pos, "Status": self.status,
                     "Present_Temperature": self.temp, "Goal_Position": self.goal}[name])

    def write(self, name, motor, value, **_):
        self._io()
        assert name == "Goal_Position", name
        self.log.append(("goal", motor, value))
        self.goal[motor] = value
        self._follow()

    def sync_write(self, name, values, **_):
        self._io()
        assert name == "Goal_Position", name
        self.log.append(("goals", dict(values)))
        self.goal.update(values)
        self._follow()

    def enable_torque(self, **_):
        self._io()
        self.log.append(("torque", True))
        self.torque = True
        self._follow()

    def disable_torque(self, **_):
        self._io()
        self.log.append(("torque", False))
        self.torque = False


class App:
    TICK_MS = 20

    def __init__(self, root, arm, sim=False):
        import tkinter as tk

        self.tk, self.root, self.arm = tk, root, arm
        self.selected = 0
        self.closing = False
        self.signals = 0
        self.shown = {}      # 슬라이더에 실제 놓인 값
        self.wanted = {}     # 프로그램이 놓으려던 값
        title = "SO-101 조작" + (" [시뮬레이션]" if sim else "")
        if arm.test_limit is not None:
            title += f" [시험: 시작 ±{arm.test_limit / TPD:.0f}°]"
        root.title(title)
        root.resizable(False, False)
        font = (runtime.FONT, 14)
        small = (runtime.FONT, 12)

        frame = tk.Frame(root, padx=16, pady=12)
        frame.pack()
        self.rows = []
        for i, j in enumerate(JOINTS):
            unit = "%" if j == "gripper" else "°"
            name = tk.Label(frame, text=f"{i + 1}  {LABELS[i]} ({unit})", font=font, anchor="w", width=16, padx=6)
            name.grid(row=i, column=0, sticky="w", pady=2)
            name.bind("<Button-1>", lambda _e, i=i: self.select(i))
            scale = tk.Scale(frame, orient="horizontal", length=380, resolution=0.5, font=small,
                             takefocus=0, command=lambda v, j=j: self.on_slider(j, float(v)))
            scale.grid(row=i, column=1)
            now = tk.Label(frame, text="", font=("Menlo", 13), width=14, anchor="e")
            now.grid(row=i, column=2)
            self.rows.append((name, scale, now))

        buttons = tk.Frame(root, padx=16)
        buttons.pack(fill="x")
        tk.Button(buttons, text="가운데 자세", font=font, takefocus=0,
                  command=lambda: self.pose(arm.middle_pose())).pack(side="left", expand=True, fill="x")
        tk.Button(buttons, text="쉬는 자세", font=font, takefocus=0,
                  command=lambda: self.pose(arm.rest_pose())).pack(side="left", expand=True, fill="x")
        self.resume_button = tk.Button(buttons, text="다시 켜기", font=font, takefocus=0, command=self.resume)
        self.resume_button.pack(side="left", expand=True, fill="x")

        # macOS 의 tk.Button 은 배경색을 무시해서 Label 로 만든 큰 버튼
        self.stop_button = tk.Label(root, text="■  정지 (힘 끄기)  —  스페이스", bg="#c62828", fg="white",
                                    font=(runtime.FONT, 24, "bold"), pady=16)
        self.stop_button.pack(fill="x", padx=16, pady=(10, 4))
        self.stop_button.bind("<Button-1>", lambda _e: self.stop())
        tk.Label(root, text="힘을 끄면 팔이 자기 무게로 떨어질 수 있습니다. 높이 있으면 먼저 손으로 받치세요.",
                 font=small, fg="#c62828").pack()
        tk.Label(root, text="1~6 관절 고르기 · ←→ (↑↓) 2° (집게 2 %) · 창 닫기 = 쉬는 자세 후 힘 끔",
                 font=small).pack()
        self.status = tk.Label(root, text="", font=font, wraplength=640, pady=8)
        self.status.pack()

        for n in range(1, 7):
            root.bind_all(str(n), lambda _e, i=n - 1: self.select(i))
        for key, d in (("<Left>", -1), ("<Down>", -1), ("<Right>", 1), ("<Up>", 1)):
            root.bind_all(key, lambda _e, d=d: self.arm.nudge(JOINTS[self.selected], d) or "break")
        root.bind_all("<space>", lambda _e: self.stop())
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.createcommand("::tk::mac::Quit", self.close)      # ⌘Q
        root.report_callback_exception = self.on_error

        self.select(0)
        self.set_ranges()
        self.refresh()
        root.after(self.TICK_MS, self.loop)

    def select(self, i):
        self.selected = i
        for k, (name, _s, _n) in enumerate(self.rows):
            name.config(bg="#ffd54f" if k == i else self.root.cget("bg"),
                        fg="black" if k == i else self.rows[k][2].cget("fg"))

    def set_ranges(self):
        for j, (_n, scale, _l) in zip(JOINTS, self.rows):
            if j not in self.arm.limits:
                continue
            lo, hi = (self.arm.to_unit(j, v) for v in self.arm.limits[j])
            # 눈금 반올림이 한도를 넘지 않게 안쪽으로
            scale.config(state="normal", from_=-(-lo * 2 // 1) / 2, to=(hi * 2 // 1) / 2)

    def on_slider(self, j, value):
        # 프로그램이 옮긴 슬라이더는 무시, 사람이 끈 것만 명령
        if abs(value - self.shown.get(j, value)) < 0.26:
            return
        self.shown[j] = self.wanted[j] = value
        self.arm.set_goal(j, self.arm.to_raw(j, value))

    def pose(self, pose):
        if self.arm.state == "on":
            self.arm.move_pose(pose)
            self.arm.message = "자세 이동 중…"

    def stop(self):
        self.arm.power_off("정지: 힘 꺼짐. '다시 켜기'로 이어서 조작")
        self.refresh()
        return "break"

    def resume(self):
        if self.arm.state == "off" and not self.closing:
            self.arm.power_on()
            self.set_ranges()
            self.refresh()

    def close(self):
        if self.arm.state == "off":
            self.quit()
            return
        self.closing = True
        self.arm.begin_shutdown()

    def quit(self):
        self.arm.power_off(self.arm.message)
        self.root.destroy()

    def on_signal(self, *_):
        self.signals += 1

    def on_error(self, _type, value, _tb):
        self.arm.fault(f"프로그램 오류: {value}")

    def refresh(self):
        on = self.arm.state == "on"
        for j, (_n, scale, label) in zip(JOINTS, self.rows):
            if j not in self.arm.present:
                continue
            target = self.arm.goal.get(j) if on else self.arm.present[j]
            if target is None:
                target = self.arm.present[j]
            value = round(self.arm.to_unit(j, target) * 2) / 2
            # 목표가 바뀔 때만 옮긴다(아직 전달 안 된 사용자의 끌기를 되돌리지 않게)
            if value != self.wanted.get(j):
                self.wanted[j] = value
                scale.config(state="normal")
                scale.set(value)
                self.shown[j] = float(scale.get())
            scale.config(state="normal" if on else "disabled")
            temp = self.arm.temps.get(j, "?")
            label.config(text=f"현재 {self.arm.to_unit(j, self.arm.present[j]):6.1f} {temp}°C")
        self.resume_button.config(state="normal" if self.arm.state == "off" else "disabled")
        self.status.config(text=self.arm.message)

    def loop(self):
        try:
            alive = self.step()
        except Exception:
            self.root.after(self.TICK_MS, self.loop)     # 루프는 끊지 않고 오류 처리로 넘김
            raise
        if alive:
            self.root.after(self.TICK_MS, self.loop)

    def step(self):
        """한 주기. 창이 닫혔으면 False."""
        if self.signals:                       # Ctrl-C: 한 번은 쉬는 자세로, 두 번은 즉시 끔
            if self.signals > 1 or self.arm.state == "off":
                self.quit()
                return False
            if not self.closing:
                self.close()
        was = self.arm.state
        self.arm.tick()
        if self.closing:
            if was == "returning" and self.arm.state == "on":
                self.closing = False           # 못 갔음: 창을 남겨 사람이 처리
                self.signals = 0
            elif self.arm.state == "off":
                print(self.arm.message, flush=True)
                self.quit()
                return False
        self.refresh()
        return True


def open_real_bus(cal, port):
    warnings.filterwarnings("ignore")
    from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

    if os.name != "nt" and not os.path.exists(port):
        sys.exit(f"포트가 없습니다: {port} (USB 연결 확인)")
    if os.name != "nt" and shutil.which("lsof"):
        aliases = {port, port.replace("/tty.", "/cu."), port.replace("/cu.", "/tty.")}
        others = subprocess.run(["lsof", "-nP", "-t", "--", *aliases],
                                capture_output=True, text=True).stdout.split()
        if others:
            sys.exit(f"다른 프로그램이 포트를 사용 중입니다 (PID {others}).")
    bus = SerialMotorsBus(port, {j: Motor(i + 1, "sts3215", MotorNormMode.RANGE_M100_100)
                                 for i, j in enumerate(JOINTS)})
    bus.connect(handshake=False)
    try:
        in_motor = bus.read_calibration()          # 읽기만
    except Exception as e:
        bus.disconnect(disable_torque=False)
        sys.exit(f"서보가 응답하지 않습니다(전원 어댑터 확인): {e}")
    for j in JOINTS:
        m = in_motor[j]
        if (m.range_min, m.range_max, m.homing_offset) != (
                cal[j]["range_min"], cal[j]["range_max"], cal[j]["homing_offset"]):
            bus.disconnect(disable_torque=False)
            sys.exit(f"{j}: 서보에 든 캘리브레이션이 파일과 다릅니다. 켜지 않았습니다.")
    return bus


def main(argv=None):
    ap = argparse.ArgumentParser(description="SO-101 팔로워 조작 창")
    ap.add_argument("--sim", action="store_true", help="팔 없이 가짜 버스로")
    ap.add_argument("--test-limit", type=float, metavar="도",
                    help="시작 자세 ±도 안에서만 움직이고, 닫을 때도 시작 자세로")
    runtime.options(ap)
    args = ap.parse_args(argv)
    runtime.validate(args, ap)

    import tkinter as tk

    cal = runtime.calibration(args, JOINTS)
    bus = FakeBus() if args.sim else open_real_bus(cal, runtime.port(args.port))
    arm = Arm(bus, cal, test_limit_deg=args.test_limit)
    try:
        root = tk.Tk()
        if not arm.power_on():
            sys.exit(arm.message)
        app = App(root, arm, sim=args.sim)
        for sig in runtime.SIGNALS:
            signal.signal(sig, app.on_signal)
        root.mainloop()
    finally:
        # 어떤 길로 끝나든 힘은 끈다
        if arm.anchor is not None:
            arm.power_off(arm.message)
        if not args.sim:
            bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    runtime.launch(main)

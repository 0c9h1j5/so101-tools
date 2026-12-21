
import math
import signal

import so101_gui as g
from safety.governor import HARD_MAX_ACCEL_DEG_S2, HARD_MAX_VEL_DEG_S
from vision.kinematics_math import require_finite as _finite

TPD = 4095 / 360
VID, PID, SERIAL_NUMBER = 0x1A86, 0x55D3, "5C93129676"
MAX_SPEED_STEPS = 3400
SAFE_SPEED_STEPS = math.floor(HARD_MAX_VEL_DEG_S * TPD)
MAX_ACCEL = 254
ACCEL_UNIT_STEPS_S2 = 100

RAM_WHITELIST = {
    "acceleration": ("Acceleration", 1, MAX_ACCEL),
    "goal_velocity": ("Goal_Velocity", 1, MAX_SPEED_STEPS),
    "goal_speed": ("Goal_Velocity", 1, MAX_SPEED_STEPS),
    "torque_limit": ("Torque_Limit", 1, 1000),
}

def deg_s_to_sts3215_speed_steps(deg_s):
    if isinstance(deg_s, bool):
        raise ValueError("deg_s must not be a boolean")
    deg_s = _finite(deg_s, "deg_s")
    return max(1, min(MAX_SPEED_STEPS, round(deg_s * TPD)))

def deg_s2_to_sts3215_accel(deg_s2):
    if isinstance(deg_s2, bool):
        raise ValueError("deg_s2 must not be a boolean")
    deg_s2 = _finite(deg_s2, "deg_s2")
    return max(1, min(MAX_ACCEL, math.floor(deg_s2 * TPD / ACCEL_UNIT_STEPS_S2)))

def write_ram_register(bus, register, motor, value):
    entry = RAM_WHITELIST.get(str(register).lower())
    if entry is None:
        raise ValueError(f"register {register!r} is not an allowed RAM safety register")
    name, lo, hi = entry
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if not lo <= value <= hi:
        raise ValueError(f"{name}={value} outside {lo}..{hi}")
    bus.write(name, motor, value, normalize=False, num_retry=2)

def _normalize_torque_limits(motor_names, torque_limit):
    if torque_limit is None:
        return None
    if isinstance(torque_limit, dict):
        out = {}
        for m in motor_names:
            val = int(torque_limit[m])
            if not 1 <= val <= 1000:
                raise ValueError("torque_limit must be 1..=1000")
            out[m] = val
        return out
    val = int(torque_limit)
    if not 1 <= val <= 1000:
        raise ValueError("torque_limit must be 1..=1000")
    return val

def _apply_gripper_torque_cap(joints, torque_limit):
    if torque_limit is None:
        return None
    if isinstance(torque_limit, dict):
        out = {}
        for j in joints:
            val = int(torque_limit[j])
            if not 1 <= val <= 1000:
                raise ValueError("torque_limit must be 1..=1000")
            out[j] = min(val, 500) if j == "gripper" else val
        return out
    val = int(torque_limit)
    if not 1 <= val <= 1000:
        raise ValueError("torque_limit must be 1..=1000")
    return {j: min(val, 500) if j == "gripper" else val for j in joints}

def apply_ram_safety_limits(bus, motor_names, vel_deg_s=5.0, accel_deg_s2=20.0, torque_limit=None):
    vel = max(min(_finite(vel_deg_s, "vel_deg_s"), HARD_MAX_VEL_DEG_S), 0.0)
    acc = max(min(_finite(accel_deg_s2, "accel_deg_s2"), HARD_MAX_ACCEL_DEG_S2), 0.0)
    names = list(motor_names)
    plan = {
        "Acceleration": deg_s2_to_sts3215_accel(acc),
        "Goal_Velocity": min(SAFE_SPEED_STEPS, deg_s_to_sts3215_speed_steps(vel)),
    }
    norm_torque = _normalize_torque_limits(names, torque_limit)
    if norm_torque is not None:
        plan["Torque_Limit"] = norm_torque
    for reg, value in plan.items():
        if isinstance(value, dict):
            for m in names:
                write_ram_register(bus, reg, m, value[m])
        else:
            for m in names:
                write_ram_register(bus, reg, m, value)
    for reg, value in plan.items():
        back = bus.sync_read(reg, names, normalize=False, num_retry=2)
        for m in names:
            expected = value[m] if isinstance(value, dict) else value
            if back[m] != expected or (reg == "Goal_Velocity" and back[m] < 1):
                raise RuntimeError(f"{m}: {reg} read back {back[m]}, expected {expected}")
    return plan


def sync_motion_speed(bus, motor_names, deg_s):
    if not hasattr(bus, "_side_arm_speed_steps"):
        return
    steps = min(SAFE_SPEED_STEPS, deg_s_to_sts3215_speed_steps(deg_s))
    if bus._side_arm_speed_steps == steps:
        return
    names = list(motor_names)
    bus._side_arm_speed_steps = None
    bus.sync_write("Goal_Velocity", dict.fromkeys(names, steps), normalize=False)
    measured = bus.sync_read("Goal_Velocity", names, normalize=False, num_retry=2)
    if any(measured[motor] != steps for motor in names):
        raise RuntimeError("Goal_Velocity could not be verified")
    bus._side_arm_speed_steps = steps

def find_so101_port(vid=VID, pid=PID, serial_number=SERIAL_NUMBER, list_ports_fn=None):
    if list_ports_fn is None:
        from serial.tools import list_ports
        list_ports_fn = list_ports.comports
    ports = list(list_ports_fn())
    hits = [p for p in ports if p.vid == vid and p.pid == pid
            and (serial_number is None or p.serial_number == serial_number)]
    if not hits:
        seen = ", ".join(f"{p.device}(VID={p.vid and hex(p.vid)}, PID={p.pid and hex(p.pid)}, SN={p.serial_number})"
                         for p in ports) or "none"
        raise FileNotFoundError(
            f"SO-101 not found: VID={vid:#06X} PID={pid:#06X} SN={serial_number}. Connected ports: {seen}")
    devices = sorted({p.device for p in hits})
    if len(devices) > 1:
        raise RuntimeError(f"ambiguous SO-101 match on {', '.join(devices)}; unplug the extra one")
    return devices[0]

def _lerobot_bus(port, joints):
    import warnings
    warnings.filterwarnings("ignore")
    from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus
    return SerialMotorsBus(port, {j: Motor(i + 1, "sts3215", MotorNormMode.RANGE_M100_100)
                                  for i, j in enumerate(joints)})

def open_windows_real_bus(cal, port=None, vel_deg_s=5.0, accel_deg_s2=20.0, torque_limit=None,
                          enable_torque=False, bus_factory=None, find_port_fn=None, joints=None):
    joints = list(joints or g.JOINTS)
    port = port or (find_port_fn or find_so101_port)()
    bus = (bus_factory or _lerobot_bus)(port, joints)
    bus.connect(handshake=False)
    try:
        torque_attempted = False
        in_motor = bus.read_calibration()
        for j in joints:
            m = in_motor[j]
            if (m.range_min, m.range_max, m.homing_offset) != (
                    cal[j]["range_min"], cal[j]["range_max"], cal[j]["homing_offset"]):
                raise RuntimeError(f"{j}: servo calibration differs from file; torque not enabled")
        present = None
        if enable_torque:
            present = bus.sync_read("Present_Position", normalize=False, num_retry=2)
        effective_torque = _apply_gripper_torque_cap(joints, torque_limit)
        limits = apply_ram_safety_limits(bus, joints, vel_deg_s, accel_deg_s2, effective_torque)
        bus._side_arm_speed_steps = limits["Goal_Velocity"]
        bus._side_arm_braking_deg_s2 = limits["Acceleration"] * ACCEL_UNIT_STEPS_S2 / TPD
        if enable_torque:
            for j in joints:
                bus.write("Goal_Position", j, int(present[j]), normalize=False, num_retry=2)
            torque_attempted = True
            bus.enable_torque(num_retry=2)
    except BaseException as exc:
        if torque_attempted:
            disable_and_verify_torque(bus, joints, exc)
        try:
            bus.disconnect(disable_torque=False)
        except Exception as disconnect_error:
            exc.add_note(f"servo disconnect failed: {disconnect_error}")
        raise
    return bus

def disable_and_verify_torque(bus, joints, failure):
    try:
        bus.disable_torque(num_retry=5)
    except Exception as exc:
        failure.add_note(f"servo torque disable failed: {exc}")
    try:
        registers = bus.sync_read("Torque_Enable", list(joints), normalize=False, num_retry=2)
        if any(registers[joint] != 0 for joint in joints):
            failure.add_note("servo torque remains enabled after cleanup")
    except Exception as exc:
        failure.add_note(f"servo torque disable could not be verified: {exc}")


def _cal_field(entry, *names, default=None):
    if isinstance(entry, dict):
        for n in names:
            if n in entry:
                return entry[n]
    else:
        for n in names:
            if hasattr(entry, n):
                return getattr(entry, n)
    if default is not None:
        return default
    raise KeyError(f"missing calibration field {names[0]}")

def build_calibration_dict_from_eeprom(raw_limits, joints=None):
    joints = list(joints or g.JOINTS)
    out = {}
    for idx, j in enumerate(joints, start=1):
        entry = raw_limits[j]
        out[j] = {
            "id": int(_cal_field(entry, "id", default=idx)),
            "drive_mode": int(_cal_field(entry, "drive_mode", default=0)),
            "homing_offset": int(_cal_field(entry, "Homing_Offset", "homing_offset")),
            "range_min": int(_cal_field(entry, "Min_Position_Limit", "range_min")),
            "range_max": int(_cal_field(entry, "Max_Position_Limit", "range_max")),
        }
    return out

def read_eeprom_calibration(port=None, bus=None, bus_factory=None, joints=None):
    joints = list(joints or g.JOINTS)
    own = bus is None
    if own:
        bus = (bus_factory or _lerobot_bus)(port or find_so101_port(), joints)
        bus.connect(handshake=False)
    try:
        mins = bus.sync_read("Min_Position_Limit", joints, normalize=False, num_retry=2)
        maxs = bus.sync_read("Max_Position_Limit", joints, normalize=False, num_retry=2)
        offs = bus.sync_read("Homing_Offset", joints, normalize=False, num_retry=2)
        raw = {
            j: {
                "Min_Position_Limit": mins[j],
                "Max_Position_Limit": maxs[j],
                "Homing_Offset": offs[j],
            }
            for j in joints
        }
        return build_calibration_dict_from_eeprom(raw, joints=joints)
    finally:
        if own:
            bus.disconnect(disable_torque=False)

def install_windows_signal_handlers(on_first_interrupt, on_second_interrupt, signal_module=signal):
    count = [0]

    def handler(_signum, _frame):
        count[0] += 1
        (on_first_interrupt if count[0] == 1 else on_second_interrupt)()

    installed = []
    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal_module, name, None)
        if sig is not None:
            signal_module.signal(sig, handler)
            installed.append(sig)
    return installed

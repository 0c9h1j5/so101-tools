# Windows environment and STS3215 register notes (Wave 1)

All facts below came from imports and code inspection only. No serial port, servo or camera was opened.

## 1. Environment

- Path: `C:\project\side_arm\.venv`, created with `python -m venv` (Python 3.12.3). `uv` was not usable (access denied).
- Exact pins: [requirements-win.txt](../requirements-win.txt) (`pip freeze`).
- Key packages: `opencv-python 5.1.0.95`, `numpy 2.5.4`, `pillow 13.0.0`, `pyserial 3.5`, `ultralytics 8.4.239`, `torch 2.11.0+cu128`, `torchvision 0.26.0+cu128`, `lerobot 0.7.1`, `feetech-servo-sdk 1.0.0`, `rustypot 1.16.0`, `pytest 9.2.0`.
- Install order matters. The RTX 5050 (Blackwell) needs the CUDA 12.8 wheel: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`. Install it first so `ultralytics` does not pull a CPU torch.
- `lerobot` pulls `opencv-python-headless`. It clashes with `opencv-python` (both provide `cv2`), so headless was removed and `opencv-python` reinstalled. `pip check` therefore reports `lerobot requires opencv-python-headless`. This is harmless: `import cv2` works.
- `lerobot 0.7.1` does not use `feetech-servo-sdk` / `scservo_sdk` for the bus. It uses `rustypot`, which `pip install lerobot` does not install by default, so `rustypot==1.16.0` is installed explicitly. This is the version of the macOS backup. `feetech-servo-sdk` is kept for completeness.
- `import lerobot.motors` and `from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus` work.

### PyTorch and YOLO

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU, driver 621.47 |
| Device used | `cuda` (`torch.cuda.is_available()` is True) |
| Synthetic 640x480 `numpy` frame, CUDA | median 11.7 ms (min 9.0, max 93.1, 20 runs after 3 warm-up runs) |
| Same frame, CPU | median 80.2 ms (first call 406 ms) |

`predict()` includes preprocessing and NMS. A real camera frame will be slower on the NMS step.

## 2. Bus API (`lerobot 0.7.1`)

- `lerobot.motors.SerialMotorsBus(port, motors, calibration=None)` is the real bus. It drives every model through `rustypot`, which holds each model's control table.
- `lerobot.motors.feetech.FeetechMotorsBus(port, motors, calibration=None, protocol_version=None)` is a deprecated subclass of `SerialMotorsBus`. It only emits a `DeprecationWarning`. The macOS scripts still use it.
- Motor definition: `Motor(id, "sts3215", MotorNormMode.RANGE_M100_100)`.
- Signatures (`normalize=False` gives raw register values):

```python
connect(handshake: bool = True)
read(data_name, motor, *, normalize=True, num_retry=0)
write(data_name, motor, value, *, normalize=True, num_retry=0)            # acknowledged
sync_read(data_name, motors=None, *, normalize=True, num_retry=0) -> dict
sync_write(data_name, values: dict | value, *, normalize=True, num_retry=0)  # no per-motor ack
enable_torque(motors=None, num_retry=0)    # also closes Lock
disable_torque(motors=None, num_retry=0)   # also opens Lock
disconnect(disable_torque=True)
configure_motors(return_delay_time=0, maximum_acceleration=254, acceleration=254)
```

- Register names are case-insensitive.
- `configure_motors()` writes `Maximum_Acceleration` (EEPROM region), `Acceleration` and `Phase`. Do not call it from the Wave 2 follower: it raises acceleration to 254 and touches EEPROM.
- Backup scripts call `connect(handshake=False)` and `sync_read(..., normalize=False)` / `write(..., normalize=False)`.

## 3. STS3215 registers (from `rustypot.find_model("sts3215")`)

Protocol v1, resolution 4096 steps/turn, little-endian words, `eeprom_lock = True`. Addresses are the ones `rustypot` uses. In the STS series, addresses 0-39 are EEPROM (saved across power cycles, flash wear on every write) and 40 and up are RAM.

| Register | Addr | Size | Type | RAM / EEPROM | Range / unit |
|---|---|---|---|---|---|
| `Torque_Enable` | 40 | 1 | R/W | RAM | 0 off, 1 on |
| `Acceleration` | 41 | 1 | R/W | **RAM** | 0-254, unit 100 steps/s^2. 0 means no ramp. |
| `Goal_Position` | 42 | 2 | R/W, sign-magnitude bit 15 | RAM | 0-4095 steps |
| `Goal_Time` | 44 | 2 | R/W | RAM | ms; not used |
| `Goal_Velocity` (alias `Goal_Speed`) | 46 | 2 | R/W, sign-magnitude bit 15 | **RAM** | steps/s; STS3215 max about 3400. In position mode it is the speed cap. **0 means no cap (full speed).** |
| `Torque_Limit` | 48 | 2 | R/W | **RAM** | 0-1000 (per mille of max torque) |
| `Lock` | 55 | 1 | R/W | RAM | 0 unlocks EEPROM writes, 1 locks |
| `Present_Position` | 56 | 2 | R, sign-magnitude bit 15 | RAM | 0-4095 steps |
| `Present_Velocity` (alias `Present_Speed`) | 58 | 2 | R | RAM | steps/s |
| `Present_Load` | 60 | 2 | R, sign bit 10 | RAM | per mille |
| `Present_Voltage` | 62 | 1 | R | RAM | 0.1 V |
| `Present_Temperature` | 63 | 1 | R | RAM | degrees C |
| `Status` | 65 | 1 | R | RAM | alarm bits (`status_alarms_only`) |
| `Moving` | 66 | 1 | R | RAM | 0/1 |
| `Present_Current` | 69 | 2 | R | RAM | about 6.5 mA per count |
| `Max_Torque_Limit` | 16 | 2 | R/W | **EEPROM** | 0-1000; avoid writing |
| `Min/Max_Position_Limit` (alias `Min/Max_Angle_Limit`) | 9 / 11 | 2 | R/W | **EEPROM** | calibration range |
| `Homing_Offset` (alias `Offset`) | 31 | 2 | R/W, sign bit 11 | **EEPROM** | calibration |
| `Operating_Mode` (alias `Mode`) | 33 | 1 | R/W | **EEPROM** | 0 position, 1 velocity, 2 pwm, 3 step |
| `P/I/D_Coefficient` | 21 / 23 / 22 | 1 | R/W | **EEPROM** | PID gains |
| `Protection_Current`, `Overload_Torque`, `Protective_Torque`, `Max_Temperature_Limit`, voltage limits | 28, 36, 34, 13, 14/15 | 1-2 | R/W | **EEPROM** | protections |
| `Maximum_Velocity_Limit` / `Maximum_Acceleration` | 84 / 85 | 1 | R/W | above the RAM boundary, but treat as non-volatile config | `Maximum_Acceleration` is written by `configure_motors()` (default 254); avoid |
| `ID`, `Baudrate` | 5 / 6 | 1 | R/W | **EEPROM** | never touch |

Source for the alias, type and address columns: the dump of `rustypot` registers. The units and ranges are the usual Feetech STS3215 figures and were not read from hardware.

## 4. Wave 2 guidance: dual-layer speed and acceleration safety

- Software layer: limit the per-step delta and the loop rate in Python.
- Servo layer, RAM only, no EEPROM wear: set **`Acceleration` (41)** and **`Goal_Velocity` (46)** with `bus.write(..., normalize=False)` after `enable_torque()`. Optionally lower `Torque_Limit` (48).
  - Suggested starting values, to tune on hardware: `Acceleration` 20-50, `Goal_Velocity` 300-600 steps/s, `Torque_Limit` about 500-700.
- RAM values reset to defaults on servo power loss. Re-apply them after every connect or power cycle.
- `Goal_Velocity = 0` removes the speed cap. Never write 0 as "stop"; use `disable_torque()` or hold the current `Goal_Position`.
- Write order on startup: read `Present_Position`, set `Goal_Position` to it, set `Acceleration` / `Goal_Velocity` / `Torque_Limit`, then `enable_torque()`.
- Do not write any EEPROM register (addresses 0-39) in the follower. Do not call `configure_motors()` and do not change `Lock`. `enable_torque()` / `disable_torque()` manage `Lock` themselves.
- Verify the values by reading them back (`bus.read("Acceleration", name, normalize=False)`) before the first move.

## 5. Baseline tests

`.venv\Scripts\python.exe -m pytest test_so101_gui.py -k "not test_ctrl_c_twice_cuts_immediately"` gives `17 passed, 1 deselected`. The deselected test sends `os.kill(pid, SIGINT)`, which terminates the process on Windows.

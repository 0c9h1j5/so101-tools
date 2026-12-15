"""Local configuration and CLI startup. No model downloads here."""
import json
import math
import os
from pathlib import Path
import signal
import sys

MAC = sys.platform == "darwin"
FONT = "Apple SD Gothic Neo" if MAC else "Malgun Gothic" if os.name == "nt" else "sans"
SIGNALS = [signal.SIGINT, signal.SIGTERM]
if hasattr(signal, "SIGHUP"):
    SIGNALS.append(signal.SIGHUP)
CAL_DIR = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower"
NO_NET = "(version 1)(allow default)(deny network-outbound (remote ip))(deny network-inbound (local ip))"


def launch(main):
    os.environ["HF_HUB_OFFLINE"] = "1"
    if MAC:
        # Run main directly inside the sandbox so an inherited flag cannot skip it.
        script = Path(sys.argv[0]).resolve()
        code = "import sys; sys.path.insert(0, sys.argv[1]); del sys.argv[:2]; "
        code += f"from {script.stem} import main; main()"
        os.execv("/usr/bin/sandbox-exec", ["sandbox-exec", "-p", NO_NET,
                 sys.executable, "-c", code, str(script.parent), *sys.argv])
    print("OS 네트워크 차단 없음. 오프라인 실행은 별도 설정이 필요합니다.", file=sys.stderr)
    main()


def options(parser):
    parser.add_argument("--port", help="USB 직렬 포트 (생략하면 단일 USB 포트 탐지)")
    parser.add_argument("--calibration", type=Path, help="개별 팔 보정 JSON 경로")


def single(items, option):
    if len(items) != 1:
        raise SystemExit(f"{option} 지정 필요. 후보 {items}")
    return items[0]


def port(value):
    if value:
        return value
    from serial.tools.list_ports import comports
    return single([p.device for p in comports() if p.vid is not None], "--port")


def calibration(args, joints):
    if args.sim and args.calibration is None:
        return {j: dict(range_min=0, range_max=4095, homing_offset=0) for j in joints}
    path = args.calibration or single(sorted(CAL_DIR.glob("*.json")), "--calibration")
    try:
        data = json.loads(path.expanduser().read_text(encoding="utf-8"))
        for i, joint in enumerate(joints, 1):
            entry = data[joint]
            lo, hi, offset = (entry[k] for k in ("range_min", "range_max", "homing_offset"))
            if (any(type(x) is not int for x in (lo, hi, offset))
                    or not 0 <= lo < hi <= 4095 or entry.get("id", i) != i):
                raise ValueError(joint)
        return data
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise SystemExit(f"보정 파일 오류 {path} ({exc})") from exc


def validate(args, parser):
    n = args.test_limit
    if n is not None and (not math.isfinite(n) or n <= 0):
        parser.error("--test-limit 은 유한한 양수입니다.")
    if getattr(args, "camera", None) is not None and args.camera < 0:
        parser.error("--camera 는 0 이상의 번호입니다.")


def local_camera(index, cv2):
    """Use one backend for both enumeration and capture. Never probe other feeds."""
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_V4L2
    if index is None:
        from cv2_enumerate_cameras import enumerate_cameras
        index = single([d.index for d in enumerate_cameras(backend)], "--camera")
    return index, backend

import inspect
import json
import subprocess
import time
from dataclasses import asdict, dataclass

import cv2
import numpy as np

_PS_PNP_CAMERAS = r"""
$ErrorActionPreference = 'Stop'
$out = @()
foreach ($d in (Get-PnpDevice -Class Camera,Image -ErrorAction SilentlyContinue)) {
  $out += [pscustomobject]@{
    FriendlyName = [string]$d.FriendlyName
    InstanceId = [string]$d.InstanceId
    Status = [string]$d.Status
    Present = [bool]$d.Present
  }
}
ConvertTo-Json -InputObject @($out) -Compress
"""


@dataclass
class CameraProbeResult:
    index: int
    backend: str
    friendly_name: str
    opened: bool
    width: int
    height: int
    dtype: str
    channels: int
    mean_luma: float
    std_luma: float
    mean_chroma_diff: float
    is_dark_or_uniform: bool
    stream_kind: str
    capture_ms: float
    error: str = ""

    def to_dict(self):
        return asdict(self)


def _backend_code(backend_name):
    key = str(backend_name or "DSHOW").strip().upper()
    if key == "DSHOW":
        return cv2.CAP_DSHOW
    if key == "MSMF":
        return cv2.CAP_MSMF
    if key == "ANY":
        return cv2.CAP_ANY
    raise ValueError(f"unsupported backend: {backend_name!r}")


def _run_powershell(script):
    return subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    ).stdout


def list_pnp_cameras(runner=None):
    out = ((runner or _run_powershell)(_PS_PNP_CAMERAS) or "").strip()
    if not out:
        return []
    data = json.loads(out)
    if isinstance(data, dict):
        data = [data]
    return [
        {
            "friendly_name": str(d.get("FriendlyName") or ""),
            "instance_id": str(d.get("InstanceId") or ""),
            "status": str(d.get("Status") or ""),
            "present": bool(d.get("Present")),
        }
        for d in data
    ]


def enumerate_backend_names(backend_name="DSHOW", runner=None):
    code = _backend_code(backend_name)
    if runner is None:
        try:
            from cv2_enumerate_cameras import enumerate_cameras as runner
        except ImportError:
            return {}
    try:
        return {int(c.index): str(c.name) for c in runner(code)}
    except Exception:
        return {}


def _is_ir_name(name):
    low = str(name or "").casefold()
    return " ir " in f" {low} " or low.endswith(" ir") or "infrared" in low


def classify_frame_metrics(frame, min_mean=5.0, min_std=2.0, mono_chroma_thresh=2.0, friendly_name=""):
    if frame is None:
        return {
            "width": 0,
            "height": 0,
            "dtype": "",
            "channels": 0,
            "mean_luma": 0.0,
            "std_luma": 0.0,
            "mean_chroma_diff": 0.0,
            "is_dark_or_uniform": True,
            "stream_kind": "unavailable",
        }
    arr = np.asarray(frame)
    if arr.size == 0 or arr.ndim < 2:
        return {
            "width": 0,
            "height": 0,
            "dtype": str(arr.dtype),
            "channels": 0,
            "mean_luma": 0.0,
            "std_luma": 0.0,
            "mean_chroma_diff": 0.0,
            "is_dark_or_uniform": True,
            "stream_kind": "unavailable",
        }
    h, w = int(arr.shape[0]), int(arr.shape[1])
    channels = 1 if arr.ndim == 2 else int(arr.shape[2])
    if channels == 1:
        plane = arr if arr.ndim == 2 else arr[:, :, 0]
        mean_luma = float(plane.mean())
        std_luma = float(plane.std())
        mean_chroma = 0.0
        is_dark = mean_luma < min_mean or std_luma < min_std
        kind = "ir_or_mono"
    else:
        b = arr[:, :, 0].astype(np.float32)
        g = arr[:, :, 1].astype(np.float32)
        r = arr[:, :, 2].astype(np.float32)
        mean_chroma = float((np.abs(r - g) + np.abs(g - b) + np.abs(r - b)).mean() / 3.0)
        gray = 0.114 * b + 0.587 * g + 0.299 * r
        mean_luma = float(gray.mean())
        std_luma = float(gray.std())
        is_dark = mean_luma < min_mean or std_luma < min_std
        if mean_chroma < mono_chroma_thresh or _is_ir_name(friendly_name):
            kind = "ir_or_mono"
        else:
            kind = "rgb"
    return {
        "width": w,
        "height": h,
        "dtype": str(arr.dtype),
        "channels": channels,
        "mean_luma": round(mean_luma, 2),
        "std_luma": round(std_luma, 2),
        "mean_chroma_diff": round(mean_chroma, 2),
        "is_dark_or_uniform": bool(is_dark),
        "stream_kind": kind,
    }


def _default_capture(index, backend_code):
    return cv2.VideoCapture(int(index), int(backend_code))


def probe_camera_index(
    index,
    backend_name="DSHOW",
    width=640,
    height=480,
    warmup_frames=5,
    friendly_name="",
    capture_factory=None,
):
    code = _backend_code(backend_name)
    factory = capture_factory or _default_capture
    cap = None
    try:
        cap = factory(int(index), code)
        if cap is None or not cap.isOpened():
            return (
                CameraProbeResult(
                    index=int(index),
                    backend=str(backend_name).upper(),
                    friendly_name=str(friendly_name),
                    opened=False,
                    width=0,
                    height=0,
                    dtype="",
                    channels=0,
                    mean_luma=0.0,
                    std_luma=0.0,
                    mean_chroma_diff=0.0,
                    is_dark_or_uniform=True,
                    stream_kind="unavailable",
                    capture_ms=0.0,
                    error="not_opened",
                ),
                None,
            )
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        except Exception:
            pass
        for _ in range(max(0, int(warmup_frames))):
            cap.read()
        t0 = time.perf_counter()
        ok, frame = cap.read()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if not ok or frame is None:
            return (
                CameraProbeResult(
                    index=int(index),
                    backend=str(backend_name).upper(),
                    friendly_name=str(friendly_name),
                    opened=True,
                    width=0,
                    height=0,
                    dtype="",
                    channels=0,
                    mean_luma=0.0,
                    std_luma=0.0,
                    mean_chroma_diff=0.0,
                    is_dark_or_uniform=True,
                    stream_kind="unavailable",
                    capture_ms=round(dt_ms, 2),
                    error="read_failed",
                ),
                None,
            )
        metrics = classify_frame_metrics(frame, friendly_name=friendly_name)
        return (
            CameraProbeResult(
                index=int(index),
                backend=str(backend_name).upper(),
                friendly_name=str(friendly_name),
                opened=True,
                width=metrics["width"],
                height=metrics["height"],
                dtype=metrics["dtype"],
                channels=metrics["channels"],
                mean_luma=metrics["mean_luma"],
                std_luma=metrics["std_luma"],
                mean_chroma_diff=metrics["mean_chroma_diff"],
                is_dark_or_uniform=metrics["is_dark_or_uniform"],
                stream_kind=metrics["stream_kind"],
                capture_ms=round(dt_ms, 2),
                error="",
            ),
            np.asarray(frame),
        )
    except Exception as exc:
        return (
            CameraProbeResult(
                index=int(index),
                backend=str(backend_name).upper(),
                friendly_name=str(friendly_name),
                opened=False,
                width=0,
                height=0,
                dtype="",
                channels=0,
                mean_luma=0.0,
                std_luma=0.0,
                mean_chroma_diff=0.0,
                is_dark_or_uniform=True,
                stream_kind="unavailable",
                capture_ms=0.0,
                error=str(exc),
            ),
            None,
        )
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


def probe_all_cameras(
    max_index=5,
    backends=("DSHOW", "MSMF"),
    width=640,
    height=480,
    warmup_frames=8,
    capture_factory=None,
    names_provider=None,
    pnp_runner=None,
):
    try:
        pnp_devices = list_pnp_cameras(runner=pnp_runner)
    except Exception:
        pnp_devices = []

    name_fn = names_provider or enumerate_backend_names
    backend_names = {str(b).upper(): name_fn(b) for b in backends}

    results = []
    frames = {}
    for idx in range(int(max_index) + 1):
        for b_name in backends:
            b_key = str(b_name).upper()
            fname = backend_names.get(b_key, {}).get(idx, "")
            res, frame = probe_camera_index(
                idx,
                backend_name=b_key,
                width=width,
                height=height,
                warmup_frames=warmup_frames,
                friendly_name=fname,
                capture_factory=capture_factory,
            )
            results.append(res)
            if frame is not None:
                frames[(idx, b_key)] = frame
    return {
        "pnp_devices": pnp_devices,
        "backend_names": backend_names,
        "probes": [r.to_dict() for r in results],
        "frames": frames,
    }


def select_rgb_camera_indices(probes, preferred_backend="DSHOW"):
    b_pref = str(preferred_backend).upper()
    by_idx = {}
    for p in probes:
        if p.get("stream_kind") != "rgb" or not p.get("opened") or p.get("is_dark_or_uniform"):
            continue
        if _is_ir_name(p.get("friendly_name", "")):
            continue
        idx = int(p["index"])
        cur = by_idx.get(idx)
        if cur is None or (cur.get("backend") != b_pref and p.get("backend") == b_pref):
            by_idx[idx] = p
    return sorted(by_idx.keys())


_PS_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
$out = @()
foreach ($d in (Get-PnpDevice -Class Camera,Image -ErrorAction SilentlyContinue)) {
  $loc = (Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName 'DEVPKEY_Device_InLocalMachineContainer' -ErrorAction SilentlyContinue).Data
  $cid = (Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName 'DEVPKEY_Device_ContainerId' -ErrorAction SilentlyContinue).Data
  $out += [pscustomobject]@{
    FriendlyName = $d.FriendlyName; InstanceId = $d.InstanceId; Status = [string]$d.Status
    Present = [bool]$d.Present; InLocalMachineContainer = [bool]$loc; ContainerId = [string]$cid }
}
ConvertTo-Json -InputObject @($out) -Compress
"""


@dataclass
class BuiltinCameraInfo:
    friendly_name: str
    instance_id: str
    status: str
    present: bool
    in_local_container: bool
    container_id: str


def find_builtin_camera_pnp(runner=None) -> BuiltinCameraInfo:
    out = (runner or _run_powershell)(_PS_SCRIPT)
    out = (out or "").strip()
    try:
        data = json.loads(out) if out else []
    except json.JSONDecodeError as e:
        raise RuntimeError(f"cannot parse PnP camera listing: {e}") from e
    if isinstance(data, dict):
        data = [data]
    for d in data:
        if (str(d.get("Status")) == "OK" and d.get("Present") is True
                and d.get("InLocalMachineContainer") is True):
            return BuiltinCameraInfo(str(d.get("FriendlyName") or ""), str(d.get("InstanceId") or ""),
                                     "OK", True, True, str(d.get("ContainerId") or ""))
    raise RuntimeError("no built-in camera (Status OK, Present, InLocalMachineContainer) found; "
                       "external/phone cameras are not used")


def enumerate_camera_names(backend=None, runner=None) -> dict:
    if backend is None:
        backend = cv2.CAP_MSMF
    if runner is None:
        try:
            from cv2_enumerate_cameras import enumerate_cameras as runner
        except ImportError as e:
            raise RuntimeError("cannot verify the camera: install cv2-enumerate-cameras "
                               "(pip install -r requirements-win.txt)") from e
    return {int(c.index): str(c.name) for c in runner(backend)}


def _backend_const(cap):
    name = getattr(cap, "getBackendName", lambda: "")()
    return {"MSMF": cv2.CAP_MSMF, "DSHOW": cv2.CAP_DSHOW}.get(str(name).upper())


def _same_camera(a: str, b: str) -> bool:
    return bool(a.strip()) and a.strip().casefold() == b.strip().casefold()


def _win_default_capture(device_index: int, backend=None):
    if backend is None:
        backend = cv2.CAP_MSMF
    return cv2.VideoCapture(device_index, backend)


def is_frame_dark_or_empty(frame, min_mean=5.0, min_std=2.0) -> bool:
    if frame is None:
        return True
    arr = np.asarray(frame)
    if arr.size == 0:
        return True
    return float(arr.mean()) < min_mean or float(arr.std()) < min_std


def diagnose_dark_frame(frame) -> str:
    if frame is None or np.asarray(frame).size == 0:
        detail = "frame is empty/None"
    else:
        arr = np.asarray(frame)
        detail = f"mean={float(arr.mean()):.2f}, std={float(arr.std()):.2f}"
    return (
        f"camera produced dark or uniform frame ({detail}); "
        "another app (e.g. WindowsCamera) may be holding the camera, "
        "or the hardware privacy shutter may be closed"
    )


def _accepts_backend_arg(factory) -> bool:
    try:
        sig = inspect.signature(factory)
    except (TypeError, ValueError):
        return False
    params = list(sig.parameters.values())
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
        return True
    positional = [
        p for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    return len(positional) >= 2


def _normalize_device_id(raw):
    if raw is None:
        return ""
    text = str(raw).strip().casefold()
    if not text:
        return ""
    if "#{" in text:
        text = text.split("#{", 1)[0]
    text = text.replace("\\", "#")
    while text.startswith("#") or text.startswith("?"):
        text = text[1:]
    return text


def _same_device_id(a, b):
    na = _normalize_device_id(a)
    nb = _normalize_device_id(b)
    return bool(na and nb and na == nb)


def _enumerate_backend_devices(backend):
    try:
        from cv2_enumerate_cameras import enumerate_cameras
        out = {}
        for c in enumerate_cameras(backend):
            path = str(getattr(c, "path", "") or "")
            stable = path.split("#{")[0].casefold() if path else ""
            sid = stable or f"{int(getattr(c, 'vid', 0))}:{int(getattr(c, 'pid', 0))}"
            out[int(c.index)] = {"name": str(c.name), "stable_id": sid, "norm_id": _normalize_device_id(sid)}
        return out
    except Exception:
        return {}


def _enumerate_backend_names(backend):
    return {i: d["name"] for i, d in _enumerate_backend_devices(backend).items()}


def resolve_camera_binding(
    index=None,
    name=None,
    exclude_stable_id=None,
    backend_name=None,
    stable_id=None,
    allow_multi_first=False,
    device_enumerator=None,
):
    if index is not None and (type(index) is not int or index < 0):
        return None
    backends = ((cv2.CAP_MSMF, "MSMF"), (cv2.CAP_DSHOW, "DSHOW"))
    if backend_name is not None:
        backends = tuple(pair for pair in backends if pair[1] == str(backend_name).upper())
        if not backends:
            raise ValueError(f"unsupported bound camera backend: {backend_name}")
    want_id = _normalize_device_id(stable_id)
    if stable_id and not want_id:
        return None
    excl_id = _normalize_device_id(exclude_stable_id)
    enum_fn = _enumerate_backend_devices if device_enumerator is None else device_enumerator
    for backend, bname in backends:
        devices = enum_fn(backend)
        hits = []
        if want_id:
            exact = [(i, d) for i, d in sorted(devices.items())
                     if _normalize_device_id(d.get("stable_id")) == want_id]
            hits = exact or [(i, d) for i, d in sorted(devices.items())
                             if want_id in _normalize_device_id(d.get("stable_id")).split("#")]
            if name and hits:
                want_name = str(name).strip().casefold()
                named = [(i, d) for i, d in hits if want_name in d["name"].strip().casefold()]
                if named:
                    hits = named
        elif name:
            want = str(name).strip().casefold()
            hits = [(i, d) for i, d in sorted(devices.items()) if d["name"].strip().casefold() == want]
            if not hits:
                hits = [(i, d) for i, d in sorted(devices.items()) if want in d["name"].strip().casefold()]
        elif index is not None and int(index) in devices:
            hits = [(int(index), devices[int(index)])]
        if not hits:
            continue
        if exclude_stable_id:
            hits = [(i, d) for i, d in hits
                    if d["stable_id"] != exclude_stable_id
                    and (not excl_id or _normalize_device_id(d.get("stable_id")) != excl_id)]
            if not hits:
                continue
        if len(hits) > 1 and index is not None:
            same_idx = [(i, d) for i, d in hits if i == int(index)]
            if same_idx:
                hits = same_idx
        if len(hits) > 1 and allow_multi_first and not want_id and index is None:
            hits.sort(key=lambda pair: (_normalize_device_id(pair[1].get("stable_id")), pair[0]))
            hits = [hits[0]]
        if len(hits) != 1:
            continue
        i, d = hits[0]
        return {"backend": backend, "backend_name": bname, "device_index": int(i),
                "device_name": d["name"], "stable_id": d["stable_id"], "names": {k: v["name"] for k, v in devices.items()}}
    return None


def verify_calibrated_camera_pair(resolved, size0, size1, stable_id0=None, stable_id1=None, *, backend=None):
    if _same_device_id(resolved.get("cam0", {}).get("stable_id"), resolved.get("cam1", {}).get("stable_id")):
        raise ValueError("duplicate stable IDs in site calibration camera pair")
    for slot, size, stable_id in (("cam0", size0, stable_id0), ("cam1", size1, stable_id1)):
        camera = resolved.get(slot, {})
        actual_size = camera.get("width"), camera.get("height")
        expected_size = tuple(size or ())
        if actual_size != expected_size:
            raise ValueError(f"{slot} opened at {actual_size}, but site calibration requires {expected_size}")
        actual_id = camera.get("stable_id")
        if stable_id and not _same_device_id(actual_id, stable_id):
            raise ValueError(f"{slot} stable ID {actual_id!r} does not match site calibration {stable_id!r}")
        if backend and str(camera.get("backend", "")).upper() != backend.upper():
            raise ValueError(f"{slot} backend does not match site calibration {backend!r}")


def verify_ordered_camera_ids(cal, explicit_ids):
    for slot, explicit in zip(("cam0", "cam1"), explicit_ids, strict=True):
        saved = getattr(cal, f"{slot}_stable_id", None)
        if explicit and saved and not _same_device_id(explicit, saved):
            raise ValueError(f"{slot} stable ID {explicit!r} does not match site calibration {saved!r}; recalibrate")

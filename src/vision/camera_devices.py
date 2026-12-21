import math
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from vision.camera_binding import (
    _accepts_backend_arg,
    _backend_const,
    _enumerate_backend_devices,
    _same_camera,
    _same_device_id,
    _win_default_capture,
    diagnose_dark_frame,
    enumerate_camera_names,
    find_builtin_camera_pnp,
    is_frame_dark_or_empty,
    resolve_camera_binding,
)

SIDE_CAMERA_SIZE = (1280, 720)
TOP_CAMERA_SIZE = (1920, 1080)


class WinCamera:

    def __init__(self, device_index=0, width=640, height=480, fps=30, builtin_only=True,
                 pnp_checker=find_builtin_camera_pnp, capture_factory=None, names_provider=enumerate_camera_names):
        self.device_index, self.width, self.height, self.fps = device_index, width, height, fps
        self.builtin_only = builtin_only
        self.pnp_checker = pnp_checker
        self.capture_factory = capture_factory
        self.names_provider = names_provider
        self.info = None
        self._cap = None
        self._thread = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest = None
        self._seq = 0
        self._backends = ()
        self._backend_idx = -1

    def _resolve_builtin_index(self):
        names = self.names_provider()
        hits = [i for i, n in sorted(names.items()) if _same_camera(n, self.info.friendly_name)]
        if len(hits) != 1:
            raise RuntimeError(f"cannot pick the built-in camera {self.info.friendly_name!r} automatically "
                               f"(matching indices: {hits}, all: {names}); pass --camera-index explicitly")
        return hits[0]

    def _verify_builtin(self, cap):
        try:
            names = self.names_provider(_backend_const(cap))
        except Exception as e:
            raise RuntimeError(f"cannot verify that camera index {self.device_index} is the built-in camera "
                               f"{self.info.friendly_name!r}: {e}") from e
        got = names.get(self.device_index)
        if got is None or not _same_camera(got, self.info.friendly_name):
            raise RuntimeError(
                f"camera index {self.device_index} is {got!r}, not the built-in camera "
                f"{self.info.friendly_name!r}; refusing to use it. Available: {names}. "
                f"Pass --camera-index <index of {self.info.friendly_name}>.")

    def _open_from_backend_index(self, start_idx):
        factory = self.capture_factory or _win_default_capture
        last_err = None
        for idx in range(start_idx, len(self._backends)):
            backend = self._backends[idx]
            cap = factory(self.device_index) if backend is None else factory(self.device_index, backend)
            if not cap.isOpened():
                cap.release()
                last_err = f"camera {self.device_index} could not be opened"
                continue
            if self.builtin_only:
                try:
                    self._verify_builtin(cap)
                except BaseException:
                    cap.release()
                    raise
            try:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.fps)
            except Exception:
                pass
            try:
                ok, frame = cap.read()
            except Exception:
                ok, frame = False, None
            if not ok or frame is None:
                cap.release()
                last_err = f"camera {self.device_index} opened but read() failed (backend={backend})"
                continue
            self._cap = cap
            self._backend_idx = idx
            return
        raise RuntimeError(last_err or f"camera {self.device_index} could not be opened")

    def open(self):
        if self.builtin_only:
            self.info = self.pnp_checker()
            if self.device_index is None:
                self.device_index = self._resolve_builtin_index()
        elif self.device_index is None:
            self.device_index = 0
        factory = self.capture_factory or _win_default_capture
        self._backends = (cv2.CAP_MSMF, cv2.CAP_DSHOW) if _accepts_backend_arg(factory) else (None,)
        self._open_from_backend_index(0)

    def _read_warmup_frame(self):
        try:
            ok, frame = self._cap.read()
        except Exception:
            return None
        if ok and frame is not None:
            return np.asarray(frame)
        return None

    def _release_cap(self):
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None

    def warmup_and_check(self, discard=10, min_mean=5.0, min_std=2.0):
        if self._cap is None:
            self.open()
        while True:
            last_frame = None
            for _ in range(max(0, int(discard)) + 1):
                last_frame = self._read_warmup_frame()
            if is_frame_dark_or_empty(last_frame, min_mean=min_mean, min_std=min_std) and self.capture_factory is None:
                for _ in range(25):
                    time.sleep(0.04)
                    last_frame = self._read_warmup_frame()
                    if not is_frame_dark_or_empty(last_frame, min_mean=min_mean, min_std=min_std):
                        break
            if not is_frame_dark_or_empty(last_frame, min_mean=min_mean, min_std=min_std):
                return last_frame
            next_idx = self._backend_idx + 1
            if next_idx < len(self._backends):
                self._release_cap()
                try:
                    self._open_from_backend_index(next_idx)
                    continue
                except RuntimeError:
                    pass
            self._release_cap()
            raise RuntimeError(diagnose_dark_frame(last_frame))

    def start(self):
        if self._thread is not None:
            return
        if self._cap is None:
            self.open()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="WinCamera", daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop.is_set():
            try:
                ok, frame = self._cap.read()
            except Exception:
                ok, frame = False, None
            if not ok or frame is None:
                time.sleep(0.01)
                continue
            ts = time.monotonic()
            with self._lock:
                self._seq += 1
                self._latest = (np.asarray(frame), ts, self._seq)

    def get_latest(self):
        with self._lock:
            return self._latest

    def is_healthy(self, max_age_s=0.3, now=None) -> bool:
        if self._thread is None or not self._thread.is_alive():
            return False
        latest = self.get_latest()
        if latest is None:
            return False
        now = time.monotonic() if now is None else now
        return (now - latest[1]) <= max_age_s

    def stop(self):
        self._stop.set()
        alive = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            alive = self._thread.is_alive()
            self._thread = None
        if self._cap is not None and not alive:
            try:
                self._cap.release()
            finally:
                self._cap = None
        with self._lock:
            self._latest = None


@dataclass(frozen=True)
class CapturedFrame:
    image: np.ndarray
    captured_monotonic: float
    sequence: int


class BoundCamera:
    def __init__(self, backend, device_index, device_name, stable_id=None, width=640, height=480, allow_backend_fallback=True):
        self.backend = backend
        self.backend_name = {cv2.CAP_MSMF: "MSMF", cv2.CAP_DSHOW: "DSHOW"}.get(backend, str(backend))
        self.device_index = int(device_index)
        self.device_name = str(device_name)
        self.stable_id = stable_id
        self.width = int(width)
        self.height = int(height)
        self._cap = None
        self._thread = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest = None
        self._seq = 0
        self._read_error = None
        self.allow_backend_fallback = allow_backend_fallback
        self.actual_fourcc = None
        self._peer_stable_id = None
        self._peer_index = None

    def _open_on(self, cv2_mod, backend, backend_name, index, device_name, stable_id, *, use_mjpg=None):
        if self._peer_index is not None and int(index) == int(self._peer_index):
            raise RuntimeError(f"refusing peer camera index {index}")
        devices = _enumerate_backend_devices(backend)
        got = devices.get(index)
        if got is None or got["name"].strip().casefold() != device_name.strip().casefold():
            raise RuntimeError(f"device binding mismatch at {backend_name} idx {index}: {got!r} != {device_name!r}")
        if stable_id and got.get("stable_id") and got["stable_id"] != stable_id and not _same_device_id(got["stable_id"], stable_id):
            raise RuntimeError(f"stable id mismatch at {backend_name} idx {index}: {got['stable_id']} != {stable_id}")
        if self._peer_stable_id and got.get("stable_id") and _same_device_id(got["stable_id"], self._peer_stable_id):
            raise RuntimeError(f"refusing peer camera stable_id {got['stable_id']}")
        want_mjpg = (backend == cv2_mod.CAP_DSHOW or self.width * self.height >= 1280 * 720) if use_mjpg is None else bool(use_mjpg)
        cap = cv2_mod.VideoCapture(index, backend)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"could not open {device_name!r} on {backend_name} idx {index}")
            if want_mjpg:
                cap.set(cv2_mod.CAP_PROP_FOURCC, cv2_mod.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2_mod.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2_mod.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2_mod.CAP_PROP_FPS, 30)
            sample = None
            for _ in range(5):
                ok, frame = cap.read()
                if ok and frame is not None:
                    sample = (np.asarray(frame).copy(), time.monotonic())
            if sample is None:
                if want_mjpg and use_mjpg is None:
                    cap.release()
                    return self._open_on(cv2_mod, backend, backend_name, index, device_name, stable_id, use_mjpg=False)
                raise RuntimeError(f"no frame from {device_name!r} on {backend_name} idx {index}")
            if hasattr(cap, "get"):
                reported = cap.get(cv2_mod.CAP_PROP_FOURCC)
                if reported is not None and math.isfinite(reported) and 0 < reported <= 0xFFFFFFFF:
                    self.actual_fourcc = int(reported).to_bytes(4, "little").decode("ascii", errors="replace")
            return cap, sample, index
        except BaseException:
            cap.release()
            raise

    def open(self):
        backends = [(self.backend, self.backend_name)]
        for b, bn in ((cv2.CAP_MSMF, "MSMF"), (cv2.CAP_DSHOW, "DSHOW")):
            if self.allow_backend_fallback and b != self.backend:
                backends.append((b, bn))
        errors = []
        for backend, bname in backends:
            index = self.device_index
            devices = _enumerate_backend_devices(backend)
            if backend != self.backend:
                matches = [i for i, d in sorted(devices.items())
                           if d["name"].strip().casefold() == self.device_name.strip().casefold()
                           and (not self.stable_id or d.get("stable_id") == self.stable_id
                                or _same_device_id(d.get("stable_id"), self.stable_id))]
                if len(matches) != 1:
                    errors.append(f"{bname}: same-identity device not found (matches={matches})")
                    continue
                index = matches[0]
            try:
                cap, (frame, timestamp), used_index = self._open_on(cv2, backend, bname, index, self.device_name, self.stable_id)
            except Exception as exc:
                errors.append(f"{bname}: {exc}")
                continue
            self.backend, self.backend_name, self.device_index = backend, bname, used_index
            self._cap = cap
            self._read_error = None
            self._latest = (frame, timestamp, self._seq)
            return frame
        raise RuntimeError("could not open " + self.device_name + ": " + " | ".join(errors))

    def start(self):
        if self._thread is not None:
            return
        if self._cap is None:
            self.open()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="BoundCamera", daemon=True)
        self._thread.start()

    def _reopen_same_device(self):
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        if self.stable_id:
            binding = resolve_camera_binding(
                index=self.device_index,
                name=self.device_name,
                exclude_stable_id=self._peer_stable_id,
                backend_name=self.backend_name,
                stable_id=self.stable_id,
            )
            if binding is None:
                raise RuntimeError(f"reopen could not resolve {self.device_name!r} ({self.stable_id})")
            if self._peer_index is not None and int(binding["device_index"]) == int(self._peer_index):
                raise RuntimeError(f"reopen resolved to peer index {binding['device_index']}")
            self.device_index = int(binding["device_index"])
        cap, (frame, timestamp), used_index = self._open_on(
            cv2, self.backend, self.backend_name, self.device_index, self.device_name, self.stable_id
        )
        self._cap = cap
        self.device_index = used_index
        with self._lock:
            self._seq += 1
            self._latest = (frame, timestamp, self._seq)
            self._read_error = None

    def _loop(self):
        buf = None
        use_buf = True
        stalls = 0
        last_good = time.monotonic()
        while not self._stop.is_set():
            try:
                if use_buf and buf is None:
                    with self._lock:
                        cur = self._latest[0] if self._latest is not None else None
                    if cur is not None and cur.dtype == np.uint8 and cur.ndim >= 2 and cur.shape[1] >= 16:
                        buf = np.empty(cur.shape, dtype=np.uint8)
                if use_buf and buf is not None:
                    buf[0, :16] = 0xA5
                    buf[-1, -16:] = 0x5A
                    try:
                        ok, frame = self._cap.read(buf)
                    except TypeError:
                        use_buf = False
                        buf = None
                        ok, frame = self._cap.read()
                    else:
                        if ok and frame is buf and np.all(buf[0, :16] == 0xA5) and np.all(buf[-1, -16:] == 0x5A):
                            if (time.monotonic() - last_good) < 1.2:
                                self._stop.wait(0.015)
                                continue
                            raise RuntimeError("stalled camera buffer unchanged")
                else:
                    ok, frame = self._cap.read()
                if not ok or frame is None:
                    raise RuntimeError("camera read failed")
                out = np.asarray(frame).copy()
            except Exception as exc:
                stalls += 1
                with self._lock:
                    self._read_error = str(exc)
                if (stalls >= 5 or "stalled camera buffer unchanged" in str(exc)) and (time.monotonic() - last_good) >= 1.2 and not self._stop.is_set():
                    try:
                        self._reopen_same_device()
                        buf = None
                        stalls = 0
                        last_good = time.monotonic()
                    except Exception as reopen_exc:
                        with self._lock:
                            self._read_error = f"{exc}; reopen failed: {reopen_exc}"
                        self._stop.wait(0.2)
                    continue
                self._stop.wait(0.01)
                continue
            stalls = 0
            now = time.monotonic()
            last_good = now
            with self._lock:
                self._seq += 1
                self._latest = (out, now, self._seq)
                self._read_error = None
            self._stop.wait(0.015)

    def get_latest(self, *, blocking=True):
        if not self._lock.acquire(blocking=blocking):
            return None
        try:
            if self._read_error is not None:
                raise RuntimeError(self._read_error)
            return self._latest
        finally:
            self._lock.release()

    def is_healthy(self, max_age_s=0.3):
        try:
            latest = self.get_latest()
        except RuntimeError:
            return False
        return latest is not None and (time.monotonic() - latest[1]) <= max_age_s

    def stop(self):
        self._stop.set()
        alive = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            alive = self._thread.is_alive()
            self._thread = None
        if self._cap is not None and not alive:
            try:
                self._cap.release()
            finally:
                self._cap = None


class CameraSlot:
    def __init__(self, cam_id, device_index, name=None):
        self.cam_id = cam_id
        self.requested_index = device_index
        self.requested_name = name
        self.device_index = device_index
        self.name = name
        self.backend_name = None
        self.stable_id = None
        self.binding = None
        self.cam = None
        self.status = "missing"
        self.error = "not started"
        self.last_frame = None
        self.last_ts = None
        self.last_wall = None
        self.last_seq = 0
        self.last_analysis = None

    def start(self, exclude_stable_id=None):
        self.status = "missing"
        self.binding = resolve_camera_binding(self.requested_index, self.requested_name, exclude_stable_id=exclude_stable_id)
        if self.binding is None:
            self.cam = None
            self.device_index = None if self.requested_name else self.requested_index
            self.name = self.requested_name
            probe = resolve_camera_binding(self.requested_index, self.requested_name) if (self.requested_name or self.requested_index is not None) else None
            if probe is not None and exclude_stable_id and probe.get("stable_id") == exclude_stable_id:
                self.error = f"duplicate device refused: same stable_id {exclude_stable_id}"
            else:
                self.error = f"device not found (name={self.requested_name!r}, index={self.requested_index!r})"
            return False
        self.device_index = self.binding["device_index"]
        self.name = self.binding["device_name"]
        self.backend_name = self.binding["backend_name"]
        self.stable_id = self.binding["stable_id"]
        try:
            cam = BoundCamera(self.binding["backend"], self.device_index, self.name, stable_id=self.stable_id)
            cam.open()
            self.cam = cam
            cam.start()
            self.device_index = cam.device_index
            self.backend_name = cam.backend_name
            return self.poll() == "ok"
        except Exception as exc:
            self.stop()
            self.status = "missing"
            self.error = f"{type(exc).__name__}: {exc}"[:240]
            return False

    def poll(self, max_age_s=0.3):
        if self.cam is None:
            return self.status
        try:
            latest = self.cam.get_latest()
        except Exception as exc:
            self.status = "error"
            self.error = f"{type(exc).__name__}: {exc}"[:240]
            return self.status
        if latest is None:
            self.status = "missing"
            self.error = "no frame produced"
            return self.status
        frame, ts, seq = latest
        self.last_frame = np.asarray(frame)
        self.last_ts = float(ts)
        self.last_seq = int(seq)
        age = time.monotonic() - self.last_ts
        self.last_wall = time.time() - age
        self.status = "ok" if 0.0 <= age <= max_age_s else "stale"
        self.error = "" if self.status == "ok" else f"stale frame age={age:.2f}s"
        return self.status

    def is_healthy(self):
        return self.poll() == "ok"

    def get_latest(self):
        if self.last_frame is None or self.last_ts is None:
            return None
        return self.last_frame, self.last_ts, self.last_seq

    def stop(self):
        if self.cam is not None:
            try:
                self.cam.stop()
            except Exception:
                pass
            self.cam = None

    def refresh(self, exclude_stable_id=None):
        self.stop()
        self.last_frame = None
        self.last_ts = None
        return self.start(exclude_stable_id=exclude_stable_id)


def bind_camera_slots(
    index0,
    name0,
    index1,
    name1,
    backend_name=None,
    stable_id0=None,
    stable_id1=None,
    device_enumerator=None,
):
    same_name_pair = bool(
        stable_id0 is None and index0 is None
        and name0 and name1
        and str(name0).strip().casefold() == str(name1).strip().casefold()
    )
    b0 = resolve_camera_binding(
        index0,
        name0,
        backend_name=backend_name,
        stable_id=stable_id0,
        allow_multi_first=same_name_pair,
        device_enumerator=device_enumerator,
    )
    slot0 = CameraSlot("cam0", index0, name0)
    slot1 = CameraSlot("cam1", index1, name1)
    if b0 is not None:
        slot0.binding = b0
        slot0.device_index = b0["device_index"]
        slot0.name = b0["device_name"]
        slot0.backend_name = b0["backend_name"]
        slot0.stable_id = b0["stable_id"]
    elif name0 or index0 is not None or stable_id0:
        slot0.status = "missing"
        slot0.error = f"device not found (name={name0!r}, index={index0!r}, id={stable_id0!r})"
    if type(index0) is int and type(index1) is int and index0 == index1:
        slot1.status = "missing"
        slot1.error = f"duplicate camera index refused: cam0 and cam1 both requested index {index0}"
        return slot0, slot1
    exclude = b0["stable_id"] if b0 is not None else None
    b1 = resolve_camera_binding(
        index1,
        name1,
        exclude_stable_id=exclude,
        backend_name=backend_name,
        stable_id=stable_id1,
        device_enumerator=device_enumerator,
    )
    if b1 is None:
        if name1 or index1 is not None or stable_id1:
            probe = resolve_camera_binding(
                index1,
                name1,
                backend_name=backend_name,
                stable_id=stable_id1,
                device_enumerator=device_enumerator,
            )
            if probe is not None and b0 is not None and (
                probe["stable_id"] == b0["stable_id"] or _same_device_id(probe["stable_id"], b0["stable_id"])
            ):
                slot1.status = "missing"
                slot1.error = f"duplicate device refused: cam0 and cam1 both resolve to {b0['device_name']!r} ({b0['stable_id']})"
            else:
                slot1.status = "missing"
                slot1.error = f"device not found (name={name1!r}, index={index1!r}, id={stable_id1!r})"
        return slot0, slot1
    slot1.binding = b1
    slot1.device_index = b1["device_index"]
    slot1.name = b1["device_name"]
    slot1.backend_name = b1["backend_name"]
    slot1.stable_id = b1["stable_id"]
    return slot0, slot1


class BoundDualCamera:

    def __init__(self, side_index=None, top_index=None, side_name=None, top_name=None,
                 backend="DSHOW", width=640, height=480,
                 side_width=None, side_height=None, top_width=None, top_height=None,
                 max_frame_age_s=0.3, max_pair_skew_s=0.075, side_id=None, top_id=None):
        self.side_index, self.top_index = side_index, top_index
        self.side_name, self.top_name = side_name, top_name
        self.side_id, self.top_id = side_id, top_id
        self.backend = backend
        self.width, self.height = int(width), int(height)
        self.side_width = int(side_width or width)
        self.side_height = int(side_height or height)
        self.top_width = int(top_width or width)
        self.top_height = int(top_height or height)
        self.slots = []
        self.resolved = {}
        self.max_frame_age_s = float(max_frame_age_s)
        self.max_pair_skew_s = float(max_pair_skew_s)
        self._pair_lock = threading.Lock()
        self._last_pair_sequence = None

    def open(self):
        self.close()
        slot0, slot1 = bind_camera_slots(
            self.side_index, self.side_name, self.top_index, self.top_name,
            backend_name=self.backend, stable_id0=self.side_id, stable_id1=self.top_id,
        )
        for slot in (slot0, slot1):
            if slot.binding is None:
                raise RuntimeError(f"{slot.cam_id} camera binding failed: {slot.error}")
        try:
            for slot in (slot0, slot1):
                if slot.cam_id == "cam0":
                    w, h = self.side_width, self.side_height
                else:
                    w, h = self.top_width, self.top_height
                cam = BoundCamera(slot.binding["backend"], slot.binding["device_index"],
                                  slot.binding["device_name"], stable_id=slot.binding["stable_id"],
                                  width=w, height=h, allow_backend_fallback=False)
                slot.cam = cam
                self.slots.append(slot)
                frame = cam.open()
                slot.device_index, slot.backend_name = cam.device_index, cam.backend_name
                slot.status, slot.error = "ok", ""
                self.resolved[slot.cam_id] = {
                    "device_index": slot.device_index, "device_name": slot.name,
                    "stable_id": slot.stable_id, "backend": slot.backend_name,
                    "width": int(frame.shape[1]), "height": int(frame.shape[0]),
                    "requested_width": w, "requested_height": h,
                    "fourcc": getattr(cam, "actual_fourcc", None),
                }
            if len(self.slots) == 2:
                self.slots[0].cam._peer_stable_id = self.slots[1].stable_id
                self.slots[0].cam._peer_index = self.slots[1].device_index
                self.slots[1].cam._peer_stable_id = self.slots[0].stable_id
                self.slots[1].cam._peer_index = self.slots[0].device_index
            for slot in self.slots:
                slot.cam.start()
        except BaseException:
            self.close()
            raise
        return self.resolved

    def _captured_pair(self):
        if len(self.slots) != 2:
            raise RuntimeError("BoundDualCamera is not open")
        samples = []
        for slot in self.slots:
            if slot.poll(self.max_frame_age_s) != "ok":
                raise RuntimeError(f"{slot.cam_id}: {slot.status}: {slot.error}")
            samples.append(CapturedFrame(*slot.get_latest()))
        if abs(samples[0].captured_monotonic - samples[1].captured_monotonic) > self.max_pair_skew_s:
            raise RuntimeError("stereo frame capture times are too far apart")
        a, b = samples[0].image, samples[1].image
        if a.shape == b.shape and float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16)))) < 3.0:
            raise RuntimeError("duplicate frames across stereo cameras")
        return tuple(samples)

    def is_healthy(self):
        slots = tuple(self.slots)
        if len(slots) != 2:
            return False
        try:
            latest = [slot.cam.get_latest() if slot.cam is not None else None for slot in slots]
        except RuntimeError:
            return False
        if any(frame is None for frame in latest):
            return False
        timestamps = [frame[1] for frame in latest]
        now = time.monotonic()
        return (all(0.0 <= now - t <= self.max_frame_age_s for t in timestamps)
                and abs(timestamps[0] - timestamps[1]) <= self.max_pair_skew_s)

    def read_captured_pair(self):
        deadline = time.monotonic() + self.max_frame_age_s
        with self._pair_lock:
            while True:
                try:
                    frames = self._captured_pair()
                    sequences = tuple(f.sequence for f in frames)
                    if self._last_pair_sequence is not None and any(
                        new <= old for new, old in zip(sequences, self._last_pair_sequence)
                    ):
                        raise RuntimeError("stereo pair has a repeated frame")
                    self._last_pair_sequence = sequences
                    return frames
                except RuntimeError:
                    if time.monotonic() >= deadline or len(self.slots) != 2:
                        raise
                    time.sleep(0.005)

    def read_pair(self):
        return tuple(sample.image for sample in self.read_captured_pair())

    def latest_frames(self):
        cameras = tuple(slot.cam for slot in self.slots)
        if len(cameras) != 2:
            return None, None
        latest = []
        for camera in cameras:
            try:
                latest.append(camera.get_latest(blocking=False) if camera is not None else None)
            except RuntimeError:
                latest.append(None)
        now = time.monotonic()
        preview_age = max(float(self.max_frame_age_s), 3.0)
        return tuple(sample[0] if sample is not None and 0 <= now - sample[1] <= preview_age else None
                     for sample in latest)

    def latest_pair(self):
        return tuple(sample.image for sample in self.latest_captured_pair())

    def latest_captured_pair(self):
        with self._pair_lock:
            return self._captured_pair()

    def close(self):
        for slot in self.slots:
            try:
                slot.stop()
            except Exception:
                pass
        self.slots = []
        self.resolved = {}
        self._last_pair_sequence = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def bound_dual_camera_from_args(args, cam0_name=None, cam1_name=None, cam0_id=None, cam1_id=None):
    side = (int(getattr(args, "cam_width", SIDE_CAMERA_SIZE[0])), int(getattr(args, "cam_height", SIDE_CAMERA_SIZE[1])))
    top = (int(getattr(args, "cam1_width", TOP_CAMERA_SIZE[0])), int(getattr(args, "cam1_height", TOP_CAMERA_SIZE[1])))
    return BoundDualCamera(
        side_index=getattr(args, "cam0_index", None), top_index=getattr(args, "cam1_index", None),
        side_name=cam0_name or getattr(args, "cam0_name", None), top_name=cam1_name or getattr(args, "cam1_name", None),
        side_id=cam0_id if cam0_id is not None else getattr(args, "cam0_id", None),
        top_id=cam1_id if cam1_id is not None else getattr(args, "cam1_id", None),
        backend=getattr(args, "backend", "DSHOW"),
        width=side[0], height=side[1],
        side_width=side[0], side_height=side[1], top_width=top[0], top_height=top[1],
        max_frame_age_s=1.0, max_pair_skew_s=0.25,
    )

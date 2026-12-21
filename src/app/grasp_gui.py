import json
import os
import queue
import threading
import time

from app.dual_preview import PREVIEW_INTERVAL_MS


class GraspGui:
    def __init__(self, root, session):
        import tkinter as tk

        self.tk = tk
        self.root = root
        self.session = session
        self.auto = False
        self._auto_thread = None
        self._auto_epoch = 0
        self._drag_epoch = 0
        self._drag_worker_active = False
        self._synced_drag_generation = int(getattr(session, "_drag_generation", 0))
        self._drag_lock = threading.Lock()
        self._drag_queue = queue.SimpleQueue()
        self._drag_events = queue.SimpleQueue()
        from app.dual_preview import DualPreview

        self.loop = session.make_step_loop(timeout=session._policy_max_wait_s())
        self._preview_stop = threading.Event()
        self._recovery_lock = threading.Lock()
        self._recovery_busy = False
        self._idle_observing = False
        self._feedback = queue.SimpleQueue()
        self._last_feedback = ""
        self._feedback_until = 0.0
        self._last_logged_feedback = ("", 0.0)
        self._last_logged_state = None
        self._last_logged_outcome_id = None
        self._preview_packet = None
        self._shown_preview = None
        self._drag_worker_thread = threading.Thread(target=self._drag_worker, daemon=True)
        self._drag_worker_thread.start()
        root.title(f"SO-101 grasp [{session.mode}]")
        self.status = tk.Label(root, text="", justify="left", font=("Malgun Gothic", 15, "bold"), anchor="w")
        self.status.pack(fill="x", padx=8, pady=6)
        self.preview = DualPreview(tk, root, on_boxes_changed=self._on_drag_boxes, on_drag_start=self._drag_start)
        self.detail = tk.Label(root, text="", justify="left", font=("Consolas", 11), anchor="w")
        self.detail.pack(fill="x", padx=8)
        bar = tk.Frame(root)
        bar.pack(fill="x", padx=8, pady=6)
        self._place_var = tk.BooleanVar(master=root, value=bool(getattr(session, "place_after_lift", False)))
        for text, cmd in (
            ("1 Step", self._step), ("Auto", self._toggle_auto), ("Hold", self._hold),
            ("수동 열기", self._manual_open), ("원자세 복귀", self._return_rest),
            ("Release", self._release), ("ESTOP", self._estop), ("Snapshot", self._snapshot),
            ("Clear Box", self._clear_drag_boxes),
        ):
            button = tk.Button(bar, text=text, command=cmd)
            button.bind("<space>", lambda _e: self._estop())
            button.pack(side="left", padx=2)
        place_chk = tk.Checkbutton(bar, text="Pick+Place", variable=self._place_var, command=self._toggle_place)
        place_chk.bind("<space>", lambda _e: self._estop())
        place_chk.pack(side="left", padx=6)
        root.bind_all("<space>", lambda _e: self._estop())
        root.protocol("WM_DELETE_WINDOW", self._close)
        self._run_bg(self._preview_loop)
        self._run_bg(self._idle_observe_loop)
        self._refresh()

    def _run_bg(self, fn):
        threading.Thread(target=fn, daemon=True).start()

    def _log_gui_event(self, kind, payload):
        out_dir = getattr(self.session, "out_dir", None)
        if not out_dir:
            return
        try:
            os.makedirs(out_dir, exist_ok=True)
            now_wall = time.strftime("%H:%M:%S")
            row = {"wall": now_wall, "t_mono": round(time.monotonic(), 3), "kind": str(kind), "payload": payload}
            with open(os.path.join(out_dir, "gui_events.jsonl"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                fh.flush()
            summary = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, default=str)
            with open(os.path.join(out_dir, "gui_live.log"), "a", encoding="utf-8") as lf:
                lf.write(f"[{now_wall}] {kind}: {summary[:400]}\n")
                lf.flush()
        except Exception:
            pass

    def _emit_feedback(self, msg):
        text = str(msg)
        self._feedback.put(text)
        now = time.monotonic()
        prev_text, prev_t = getattr(self, "_last_logged_feedback", ("", 0.0))
        if text != prev_text or (now - prev_t) >= 2.0:
            self._last_logged_feedback = (text, now)
            self._log_gui_event("feedback", text)

    def _step(self):
        if (self.auto or self.session.rig.motion_stop_pending or self.session._drag_pending is not None
                or bool(getattr(self, "_recovery_busy", False))):
            self._log_gui_event("button_ignored", {"button": "1 Step", "auto": self.auto, "drag_pending": self.session._drag_pending})
            return
        self._log_gui_event("button", {"button": "1 Step"})
        self.loop.resume()
        self.loop.request_step()

    def _toggle_auto(self):
        if self.auto:
            self._log_gui_event("button", {"button": "Auto OFF"})
            self._cancel_auto("auto_stopped")
            return
        if (self.loop._busy or self.session.rig.telemetry().state == "TRACKING"
                or not self._motion_idle_for_drag()):
            self._log_gui_event("button_ignored", {"button": "Auto ON", "busy": self.loop._busy, "state": self.session.rig.telemetry().state})
            return
        if not self.auto and (self.session._drag_pending is not None or bool(getattr(self, "_recovery_busy", False))):
            self._emit_feedback("양쪽 박스를 확정하거나 Clear Box를 누르세요")
            return
        self._log_gui_event("button", {"button": "Auto ON"})
        self.auto = True
        self._auto_epoch += 1
        self.loop.resume()
        epoch = self._auto_epoch
        self._auto_thread = threading.Thread(target=self._auto_loop, args=(epoch,), daemon=True)
        self._auto_thread.start()

    def _auto_loop(self, epoch=None):
        calls = 0
        holds = 0
        while (self.auto and (epoch is None or epoch == self._auto_epoch)
               and not self.session._closed and not self.session._done and calls < self.session.max_steps):
            if not self.loop.request_step():
                if self.loop._held:
                    break
                time.sleep(0.05)
                continue
            calls += 1
            while self.auto and self.loop._busy:
                time.sleep(0.02)
            outcome = self.loop.last_outcome
            if self.session._done or self.loop._held:
                break
            if isinstance(outcome, dict) and outcome.get("ok") and outcome.get("executed"):
                holds = 0
            else:
                holds += 1
                if holds >= 6:
                    break
            time.sleep(0.1)
        if epoch is None or epoch == self._auto_epoch:
            self.auto = False
            if (self.session.flags.closed or self.session._grasp_uncertain) and not self.session._done:
                last = getattr(self.loop, "last_outcome", None) or {}
                decision = getattr(self.loop, "last_decision", None)
                reason = last.get("outcome") if last.get("ok") is False else getattr(decision, "reason", None)
                self.session.hold("auto_recovery:" + (reason or "step_budget"))

    def _hold(self):
        self._log_gui_event("button", {"button": "Hold"})
        self.auto = False
        self._auto_epoch += 1
        self.session.request_hold("operator_hold", operator=True)
        self.loop.stop("operator_hold")
        self._run_bg(lambda: self.session.apply_hold("operator_hold", operator=True))

    def _recovery_input_locked(self):
        if bool(getattr(self, "auto", False)):
            return True
        if bool(getattr(getattr(self, "loop", None), "_busy", False)):
            return True
        if bool(getattr(self, "_recovery_busy", False)):
            return True
        if not getattr(self, "_idle_observing", False) and not self._motion_idle_for_drag():
            return True
        tel = self.session.rig.telemetry()
        return tel.state == "TRACKING"

    def _run_operator_recovery(self, action_fn, ok_msg, fail_prefix):
        lock = getattr(self, "_recovery_lock", None)
        if lock is not None:
            if not lock.acquire(blocking=False):
                self._emit_feedback("일시정지(Hold) 후 수동 복구하세요")
                return False
            try:
                if self._recovery_input_locked():
                    self._emit_feedback("일시정지(Hold) 후 수동 복구하세요")
                    return False
                with self.session.rig._cancel_lock:
                    expected_epoch = self.session._stop_epoch
                    expected_operator_hold = bool(self.session.rig.governor.operator_hold)
                self._recovery_busy = True
            finally:
                lock.release()
        else:
            if self._recovery_input_locked():
                self._emit_feedback("일시정지(Hold) 후 수동 복구하세요")
                return False
            with self.session.rig._cancel_lock:
                expected_epoch = self.session._stop_epoch
                expected_operator_hold = bool(self.session.rig.governor.operator_hold)
            self._recovery_busy = True

        def worker():
            try:
                res = action_fn(
                    expected_epoch=expected_epoch,
                    expected_operator_hold=expected_operator_hold,
                )
                self._log_gui_event("recovery", {"action": getattr(action_fn, "__name__", ""), "result": res})
                if res.get("ok"):
                    self._emit_feedback(ok_msg)
                else:
                    detail = res.get("error") or res.get("outcome") or "failed"
                    self._emit_feedback(f"{fail_prefix}: {detail}")
            except Exception as exc:
                self._log_gui_event("recovery_exc", {"action": getattr(action_fn, "__name__", ""), "error": f"{type(exc).__name__}: {exc}"})
                self._emit_feedback(f"{fail_prefix}: {type(exc).__name__}: {exc}")
            finally:
                self._recovery_busy = False

        self._run_bg(worker)
        return True

    def _manual_open(self):
        return self._run_operator_recovery(
            self.session.operator_manual_open,
            "수동 열기 완료 (파지·불확실성 해제)",
            "수동 열기 거부",
        )

    def _return_rest(self):
        return self._run_operator_recovery(
            self.session.operator_return_rest,
            "원자세(REST) 복귀 완료",
            "원자세 복귀 거부",
        )

    def _release(self):
        self._log_gui_event("button", {"button": "Release"})

        def release():
            result = self.session.release_hold()
            self._log_gui_event("release", result)
            if not result["ok"]:
                self._emit_feedback("Release refused · " + ", ".join(result.get("blocked", ())))

        self._run_bg(release)

    def _estop(self):
        self._log_gui_event("button", {"button": "ESTOP"})
        self.session.rig.request_estop()
        self.auto = False
        self._run_bg(self.session.estop)
        return "break"

    def _snapshot(self):
        self._run_bg(self.session.snapshot)

    def _cancel_auto(self, reason):
        self.auto = False
        self._auto_epoch += 1
        self.session.request_auto_stop()
        self.loop.stop(reason)

    def _toggle_place(self):
        want = bool(self._place_var.get())
        locked = self.session._motion_lock.acquire(blocking=False)
        try:
            rig = self.session.rig
            busy = self.loop._busy or rig.motion_stop_pending or rig.telemetry().state == "TRACKING"
            if not locked or busy:
                self._place_var.set(bool(self.session.place_after_lift))
                self._emit_feedback("동작·파지 중에는 모드를 변경할 수 없습니다")
                return
            grasp_locked = self.session._drag_locked()
            self._cancel_auto("mode_changed")
            if grasp_locked:
                self._place_var.set(bool(self.session.place_after_lift))
                self._emit_feedback("동작·파지 중에는 모드를 변경할 수 없습니다")
                return
            self.session.place_after_lift = want
            if want:
                self.session.max_steps = max(int(self.session.max_steps), 32)
            self._emit_feedback("Mode: Pick+Place" if want else "Mode: Pick+Lift")
        finally:
            if locked:
                self.session._motion_lock.release()

    def _motion_idle_for_drag(self):
        if self.session.rig.motion_stop_pending:
            return False
        lock = getattr(self.session, "_motion_lock", None)
        if lock is None:
            return True
        acquired = lock.acquire(blocking=False)
        if acquired:
            lock.release()
        return acquired

    def _drag_input_locked(self):
        if bool(getattr(self, "auto", False)):
            return True
        if bool(getattr(getattr(self, "loop", None), "_busy", False)):
            return True
        if bool(getattr(self, "_recovery_busy", False)):
            return True
        if self.session._drag_locked():
            return True
        if (not getattr(self, "_drag_worker_active", False)
                and not getattr(self, "_idle_observing", False)
                and not self._motion_idle_for_drag()):
            return True
        tel = self.session.rig.telemetry()
        return tel.state == "TRACKING"

    def _notify_drag_locked(self):
        if getattr(self, "_feedback", None) is not None:
            self._emit_feedback("일시정지(Hold) 후 목표 선택")

    def _drain_drag_events(self):
        events = getattr(self, "_drag_events", None)
        if events is None:
            return
        while True:
            try:
                item = events.get_nowait()
            except queue.Empty:
                break
            event, epoch, gen = item[0], item[1], item[2]
            payload = item[3] if len(item) > 3 else None
            if epoch != self._drag_epoch:
                continue
            self._synced_drag_generation = gen
            if event == "invalidate" and hasattr(self, "preview") and hasattr(self.preview, "invalidate_boxes"):
                self.preview.invalidate_boxes()
            elif event == "applied" and payload and hasattr(self, "preview") and hasattr(self.preview, "set_boxes"):
                self.preview.set_boxes(payload)

    def _sync_preview_drag_generation(self):
        self._drain_drag_events()
        gen = int(getattr(self.session, "_drag_generation", 0))
        synced = int(getattr(self, "_synced_drag_generation", gen))
        if gen != synced:
            self._synced_drag_generation = gen
            if hasattr(self, "preview") and hasattr(self.preview, "invalidate_boxes"):
                self.preview.invalidate_boxes()

    def _clear_drag_boxes(self):
        if self._drag_input_locked():
            self._notify_drag_locked()
            return False
        self.preview.clear_boxes()
        return True

    def _drag_start(self):
        if self._drag_input_locked():
            self._notify_drag_locked()
            return False
        self._sync_preview_drag_generation()
        self.session.pin_drag_preview(dict(getattr(self.preview, "_frame_stamps", {}) or {}))
        return self._queue_drag("partial", None)

    def _queue_drag(self, kind, payload):
        if self._drag_input_locked():
            self._notify_drag_locked()
            return False
        with self._drag_lock:
            self._drag_epoch += 1
            epoch = self._drag_epoch
            self.session.set_drag_pending(epoch, bump=True)
        self._drag_queue.put((kind, epoch, payload))
        return True

    def _drag_worker(self):
        while not self._preview_stop.is_set():
            try:
                kind, epoch, payload = self._drag_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                if epoch != self._drag_epoch or self._preview_stop.is_set():
                    continue
                self._drag_worker_active = True
                try:
                    with self.session._motion_lock:
                        if epoch != self._drag_epoch or self._preview_stop.is_set():
                            continue
                        if kind == "apply":
                            box0, box1, stamps = payload
                            res = self.session.set_drag_target(box0, box1, frame_stamps=stamps, ticket=epoch)
                        elif kind == "partial":
                            res = self.session.clear_drag_target(ticket=epoch, invalidate_preview=False)
                        else:
                            res = self.session.clear_drag_target(ticket=epoch, invalidate_preview=True)
                finally:
                    self._drag_worker_active = False
            except Exception as exc:
                res = {"ok": False, "error": str(exc)}
            if kind in ("apply", "clear"):
                self._log_gui_event("drag", {"kind": kind, "epoch": epoch, "ok": res.get("ok"),
                                             "error": res.get("error"), "target": res.get("target"),
                                             "drag_boxes": res.get("drag_boxes")})
            events = getattr(self, "_drag_events", None)
            with self._drag_lock:
                if epoch != self._drag_epoch:
                    continue
                if (res.get("ok") and kind != "partial") or kind == "apply" or res.get("error") == "grasp_active_drag_locked":
                    self.session.set_drag_pending(None, bump=False)
                gen = int(getattr(self.session, "_drag_generation", 0))
                if not res.get("ok"):
                    self._emit_feedback(f"드래그 거부: {res.get('error')}")
                    if events is not None:
                        events.put(("invalidate", epoch, gen))
                elif kind == "clear":
                    self._emit_feedback("Drag target cleared")
                    if events is not None:
                        events.put(("invalidate", epoch, gen))
                elif kind == "apply":
                    if events is not None:
                        events.put(("applied", epoch, gen, res.get("drag_boxes")))
                    tgt = res["target"]
                    mm = tgt["xyz_mm"]
                    width = round(float(tgt.get("radius_m") or 0.0) * 2000.0, 1)
                    self._emit_feedback(
                        f"드래그 타겟 확정 XYZ=({mm['x']},{mm['y']},{mm['z']})mm · 폭 {width}mm · yaw {tgt['yaw_deg']}° · reproj {tgt['reproj_err_px']}px"
                    )

    def _on_drag_boxes(self, boxes):
        if self._drag_input_locked():
            self._notify_drag_locked()
            return False
        if not boxes:
            return self._queue_drag("clear", None)
        if "cam0" not in boxes or "cam1" not in boxes:
            ok = self._queue_drag("partial", None)
            if ok:
                missing = "cam1" if "cam0" in boxes else "cam0"
                self._emit_feedback(f"{missing} 화면에서도 목표를 드래그하세요")
            return ok
        stamps = dict(getattr(self.preview, "box_stamps", {}) or {})
        if self.session.mode != "real":
            now_sel = float(self.session.clock())
            for cid in ("cam0", "cam1"):
                if stamps.get(cid) is None:
                    stamps[cid] = (0, now_sel)
        return self._queue_drag("apply", (boxes["cam0"], boxes["cam1"], stamps))

    def _close(self):
        self._cancel_auto("auto_stopped")
        self._preview_stop.set()
        self.root.destroy()

    def _idle_observe_loop(self):
        while not self._preview_stop.is_set():
            started = time.monotonic()
            try:
                if (not self.auto and not self.loop._busy and not self._recovery_busy
                        and not self.session.rig.estopped and self.session._drag_pending is None):
                    if self.session._motion_lock.acquire(blocking=False):
                        self._idle_observing = True
                        try:
                            if not self.auto and not self.loop._busy and not self._recovery_busy:
                                self.session.observe()
                        finally:
                            self._idle_observing = False
                            self.session._motion_lock.release()
            except Exception as exc:
                self._emit_feedback(f"Observe: {type(exc).__name__}: {exc}")
            self._preview_stop.wait(max(0.15, 0.8 - (time.monotonic() - started)))

    def _preview_loop(self):
        from app.dual_preview import encode_preview

        while not self._preview_stop.is_set():
            started = time.monotonic()
            try:
                images, status = self.session.preview_cameras()
                frame_sizes = {name: (frame.shape[1], frame.shape[0]) for name, frame in images.items()}
                encoded = {name: encode_preview(frame, self.preview.size) for name, frame in images.items()}
                self._preview_packet = encoded, frame_sizes, status
            except Exception as exc:
                self._emit_feedback(f"Camera preview: {exc}")
            self._preview_stop.wait(max(0.0, PREVIEW_INTERVAL_MS / 1000 - (time.monotonic() - started)))

    def _refresh(self):
        self._sync_preview_drag_generation()
        packet = self._preview_packet
        now = time.monotonic()
        while not self._feedback.empty():
            self._last_feedback = self._feedback.get()
            self._feedback_until = now + 15.0
        feedback = self._last_feedback if now <= self._feedback_until else ""
        if packet is not None:
            encoded, frame_sizes, status = packet
            selecting = self.preview._drag is not None or len(self.preview.box_stamps) == 1
            if packet is not self._shown_preview and not selecting:
                self.preview.show(encoded, frame_sizes=frame_sizes, frame_stamps=status.get("preview_stamps"))
                live_boxes = status.get("drag_boxes")
                if live_boxes and getattr(self.preview, "_drag", None) is None:
                    self.preview.set_boxes(live_boxes)
                self._shown_preview = packet
            state = "ESTOP" if self.session.rig.estopped else status["state"]
            cur_state_key = (state, status.get("hold_reason") or "", tuple(status.get("block_reasons") or ()))
            if cur_state_key != getattr(self, "_last_logged_state", None):
                self._last_logged_state = cur_state_key
                self._log_gui_event("state", {"state": state, "hold_reason": status.get("hold_reason"),
                                              "blocks": list(status.get("block_reasons") or ())})
            label = "MOVING" if state == "TRACKING" else state
            color = "#a11d21" if state == "ESTOP" else "#20663b" if state == "READY" else "#78450e"
            self.status.config(text=f"  {label}     {status['hold_reason']}", bg=color, fg="white")
            live_tgt = status.get("live_track_target")
            target = status.get("approved_drag_target") if status.get("drag_selection_active") else status.get("target")
            target = target or {}
            confirmed = status.get("approved_drag_at")
            shown_status = self._shown_preview[2] if self._shown_preview is not None else {}
            preview_times = [stamp[1] for stamp in (shown_status.get("preview_stamps") or {}).values()]
            stale = not preview_times or self.session.clock() - min(preview_times) > self.session._obs_max_age_s()
            lift_txt = f"   lift {float(status.get('live_track_lift_mm', 0.0)):+.1f} mm" if live_tgt else ""
            cam_status = (status.get("cameras") or {}).get("reference_reprojection") or {}
            drift = "   ".join(f"{k} ArUco/reference {v['status']}" for k, v in cam_status.items())
            detail_hint = feedback
            if not detail_hint and self._drag_input_locked():
                detail_hint = "일시정지(Hold) 후 목표 선택"
            step_summary = ""
            last_dec = getattr(self.loop, "last_decision", None)
            last_out = getattr(self.loop, "last_outcome", None)
            out_key = (id(last_dec), id(last_out))
            if (last_dec is not None or last_out is not None) and out_key != getattr(self, "_last_logged_outcome_id", None):
                self._last_logged_outcome_id = out_key
                self._log_gui_event("step", {
                    "decision": None if last_dec is None else {
                        "action": getattr(last_dec, "action", None),
                        "confidence": getattr(last_dec, "confidence", None),
                        "reason": getattr(last_dec, "reason", None),
                        "observation_id": getattr(last_dec, "observation_id", None),
                    },
                    "outcome": last_out,
                })
            if last_dec is not None or isinstance(last_out, dict):
                act = getattr(last_dec, "action", "") or (last_out.get("action", "") if isinstance(last_out, dict) else "")
                out_txt = last_out.get("outcome") or last_out.get("error") or "" if isinstance(last_out, dict) else ""
                rsn = getattr(last_dec, "reason", "") or ""
                step_summary = " ".join(p for p in (f"last={act}", f"({out_txt})" if out_txt else "", rsn[:40]) if p)
            blocks = " · ".join(status.get("block_reasons") or ())
            line3 = "   |   ".join(p for p in (detail_hint, blocks, step_summary) if p)
            detail = [
                f"승인 {target.get('source', 'MISSING')}   XYZ {target.get('xyz_mm', '—')} mm   "
                f"yaw {target.get('yaw_deg', '—')}°   radius {float(target.get('radius_m') or 0) * 1000:.1f} mm",
                f"실시간 XYZ {(live_tgt or {}).get('xyz_mm', '—')} mm{lift_txt}   "
                f"확인 {f'{confirmed:.2f} s' if confirmed is not None else '—'}"
                + ("   미리보기 지연" if stale else ""),
                f"{drift or 'Camera reference pending'}   floor clearance {(status.get('clearance') or {}).get('clearance_m', '—')} m",
                line3,
            ]
            self.detail.config(text="\n".join(detail))
        if self.session.rig.estopped:
            self.status.config(text="  ESTOP", bg="#a11d21", fg="white")
        if not self._preview_stop.is_set():
            self.root.after(PREVIEW_INTERVAL_MS, self._refresh)

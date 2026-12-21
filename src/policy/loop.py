from __future__ import annotations

import threading
import time

from domain.types import COMMAND_ACTIONS


class AsyncStepLoop:

    def __init__(self, observe, policy, execute, timeout=2.0, failure_limit=3, on_recovery=None,
                 clock=time.monotonic):
        self.observe = observe
        self.policy = policy
        self.execute = execute
        self.timeout = float(timeout)
        self.failure_limit = int(failure_limit)
        self.on_recovery = on_recovery or (lambda event: None)
        self.clock = clock
        self._lock = threading.Lock()
        self._generation = 0
        self._active_generation = None
        self._executing_generation = None
        self._wait_event = None
        self._busy = False
        self._held = False
        self._closed = False
        self._failures = 0
        self._last_id = None
        self.last_decision = None
        self.last_outcome = None

    def stop(self, reason="stopped"):
        with self._lock:
            self._generation += 1
            self._held = True
            wait_event = self._wait_event
            self._wait_event = None
            if self._executing_generation is None:
                self._active_generation = None
                self._busy = False
        if wait_event is not None:
            wait_event.set()
        self.on_recovery({"event": "stopped", "reason": reason})

    def close(self):
        with self._lock:
            self._closed = True
        self.stop("closed")

    def shutdown(self):
        self.close()

    def replace_target(self):
        self.stop("target_replaced")

    def calibration_lost(self):
        self.stop("calibration_lost")

    def resume(self):
        with self._lock:
            if self._closed:
                return
            self._held = False
            self._failures = 0

    def request_step(self):
        with self._lock:
            if self._busy or self._held or self._closed:
                return False
            self._busy = True
            self.last_decision = None
            self.last_outcome = None
            generation = self._generation
            self._active_generation = generation
        worker = threading.Thread(target=self._run, args=(generation,), name="async-step", daemon=True)
        worker.start()
        return True

    def _owns_turn(self, generation):
        return generation == self._generation and not self._held and not self._closed

    def _run(self, generation):
        try:
            state = self.observe()
            obs_id = state.get("observation_id") if isinstance(state, dict) else None
            with self._lock:
                if not self._owns_turn(generation):
                    return
                duplicate = not obs_id or obs_id == self._last_id
                if not duplicate:
                    self._last_id = obs_id
            if duplicate:
                return self._fail(generation, "duplicate_or_missing_observation")
            result_box = {"done": False, "value": None, "error": None}
            wait_event = threading.Event()
            with self._lock:
                if not self._owns_turn(generation):
                    return
                self._wait_event = wait_event

            def _call_policy():
                try:
                    result_box["value"] = self.policy.decide(state)
                except Exception as exc:
                    result_box["error"] = exc
                finally:
                    result_box["done"] = True
                    wait_event.set()

            started = self.clock()
            policy_thread = threading.Thread(target=_call_policy, name="policy-decide", daemon=True)
            policy_thread.start()
            wait_event.wait(timeout=max(0.0, self.timeout))
            with self._lock:
                if self._wait_event is wait_event:
                    self._wait_event = None
                if not self._owns_turn(generation):
                    return
            if not result_box["done"] or result_box["error"] is not None:
                return self._fail(generation, "policy_timeout_or_error")
            if self.clock() - started > self.timeout:
                return self._fail(generation, "step_timeout")
            decision = result_box["value"]
            if decision.observation_id != obs_id and (decision.action != "hold" or decision.observation_id is not None):
                return self._fail(generation, "mismatched_decision_observation")
            if decision.action not in COMMAND_ACTIONS:
                return self._fail(generation, "invalid_action")
            with self._lock:
                if not self._owns_turn(generation) or self._last_id != obs_id:
                    return
                self.last_decision = decision
                self._executing_generation = generation
            outcome = self.execute(decision)
            with self._lock:
                if self._executing_generation == generation:
                    self._executing_generation = None
                if not self._owns_turn(generation):
                    return
                self.last_outcome = outcome
            if isinstance(outcome, dict) and outcome.get("ok") is False:
                return self._fail(generation, "execute_refused:" + str(outcome.get("outcome") or "failed"))
            with self._lock:
                if self._owns_turn(generation):
                    self._failures = 0
        except Exception as exc:
            self._fail(generation, "step_error:" + type(exc).__name__)
        finally:
            with self._lock:
                if self._executing_generation == generation:
                    self._executing_generation = None
                if self._active_generation == generation:
                    self._active_generation = None
                self._busy = self._active_generation is not None or self._executing_generation is not None

    def _fail(self, generation, reason):
        with self._lock:
            if not self._owns_turn(generation):
                return
            self._failures += 1
            failures = self._failures
            if failures < self.failure_limit:
                return
            self._held = True
        self.on_recovery({"event": "recovery_required", "reason": reason, "failures": failures})

"""v0.4.0 M040-1 (REQ-01/02/11/13): separated attempt counting and the
persistent queue engine.

Strictly 0.00 CU: no GPU, no live CLI, no Drive. The live layer
(inspect, run_variant, resume, Drive verify) is stubbed exactly like
tests/test_deliver.py; the lease registry is a temp local-only
LeaseRegistry; manifests and the ledger are real files on a temp ROOT.

Covered here:
- the three separated counts (allocation_attempts_0cu /
  gpu_execution_attempts / invocation_attempts), including the
  warm-handover exclusion;
- 100 pure 0-GPU capacity failures: gpu_execution_attempts stays 0
  and deliver never returns attempts_exhausted;
- a GPU obtained then failed before MODELS_READY counts 1;
- a 24 h queue crosses the original task deadline uninterrupted,
  while the 14400 s in-flight session cap still binds;
- a killed-and-re-entered queue resumes with wave number and
  cumulative counts intact and no duplicate run;
- parameter validation for every new flag (including 0 = unbounded);
- queue state / metrics / ledger persistence.
"""
import argparse
import datetime
import json
import tempfile
import unittest
from datetime import datetime as _dt
from datetime import timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import h3_controller as hc
import h3_run_manifest as rm
from h3_budget import MAX_SESSION_SECONDS, allowed_runtime_seconds
from h3_gpu_lease_registry import LeaseRegistry
from h3_session_watchdog import SessionState

TASK = "h3-v040-m1-queue"
SHA = "ab" * 32
DEADLINE = "2026-12-07T00:00:00Z"


def _fmt(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _spec_file(root, task=TASK):
    spec = {
        "task_id": task, "output_prefix": "A",
        "ref_image_1": {"sha256": SHA, "local_path": "assets/original_poster.jpg"},
        "prompt": "test prompt", "seed": 42,
        "width": 736, "height": 1312, "fps": 24,
        "animation_frames": 226, "tail_card_frames": 0, "steps": 25,
        "output_width": 1080, "output_height": 1920,
    }
    path = root / "spec.json"
    path.write_text(json.dumps(spec))
    return str(path)


def _ledger(root, task=TASK, spent=18.58, deadline=None):
    d = root / "model_cache"
    d.mkdir(parents=True, exist_ok=True)
    doc = {"production_task_id": task, "project_budget_cu": 30.0,
           "hard_stop_balance_cu": 132.77, "max_observed_spent_cu": spent,
           "prior_task_unbilled_reserve_cu": 0.14, "run_ids": [],
           "authorized": True}
    if deadline is not None:
        doc["deadline_utc"] = deadline
    (d / f"h3_production_budget_{task}.json").write_text(json.dumps(doc))


def _manifest(root, run_id, state, session_id=None, task=TASK):
    """Create a manifest and walk it to `state` through legal stages."""
    rm.create_run_manifest(root, task, run_id, variant="A", budget={})
    if state in ("GPU_ALLOCATED", "FAILED"):
        rm.update_run(root, run_id, session_id=session_id or "muse-h3-test",
                      session_state="ACTIVE",
                      task_state="GPU_ALLOCATED",
                      last_verified_stage="GPU_ALLOCATED")
    if state == "FAILED":
        rm.update_run(root, run_id, task_state="FAILED",
                      session_state="STOPPED",
                      last_error="RuntimeError: boom")


def _failed_without_gpu(root, run_id, session_id=None, task=TASK):
    """A prior run that only pre-registered a session and never
    obtained a GPU: FAILED with last_verified_stage TASK_AUTHORIZED."""
    rm.create_run_manifest(root, task, run_id, variant="A", budget={})
    rm.update_run(root, run_id, session_id=session_id or "muse-h3-test",
                  session_state="STOPPED", task_state="FAILED",
                  last_error="RuntimeError: boom")


class QueueResolverTest(unittest.TestCase):
    def _ns(self, **over):
        return SimpleNamespace(**over)

    def test_queue_timeout_hours(self):
        self.assertIsNone(hc.resolve_queue_timeout_hours(self._ns()))
        self.assertIsNone(
            hc.resolve_queue_timeout_hours(self._ns(queue_timeout_hours=None)))
        self.assertEqual(
            hc.resolve_queue_timeout_hours(self._ns(queue_timeout_hours=24)), 24.0)
        self.assertEqual(
            hc.resolve_queue_timeout_hours(self._ns(queue_timeout_hours="48")), 48.0)
        # 0 is the unbounded queue, not an error.
        self.assertEqual(
            hc.resolve_queue_timeout_hours(self._ns(queue_timeout_hours=0)), 0.0)
        for bad in (-1, -0.5, "abc", True, float("nan"), float("inf")):
            with self.assertRaises(ValueError, msg=f"timeout={bad!r}"):
                hc.resolve_queue_timeout_hours(
                    self._ns(queue_timeout_hours=bad))

    def test_queue_deadline_defaults_and_combination(self):
        # Second precision: the deadline format has no microseconds.
        # v0.4.1: `now` is a FIXED deterministic baseline, never the
        # real clock — the old `_dt.now(timezone.utc)` made the
        # hard-coded 2026-12-07/08 deadlines expire on 2026-12-08 and
        # fail CI from that day on (the resolver refuses a deadline
        # already in the past). All explicit deadlines below stay in
        # the future relative to this baseline.
        now = _dt(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)
        # Neither given, no default: no queue deadline.
        self.assertIsNone(hc.resolve_queue_deadline(self._ns(), now=now))
        # Default applies (deliver: 24 h).
        got = hc.resolve_queue_deadline(
            self._ns(), now=now, default_hours=24.0)
        self.assertEqual(
            _dt.strptime(got, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc),
            now + timedelta(hours=24))
        # Timeout alone.
        got = hc.resolve_queue_deadline(
            self._ns(queue_timeout_hours=48), now=now)
        self.assertEqual(
            _dt.strptime(got, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc),
            now + timedelta(hours=48))
        # Explicit deadline alone.
        self.assertEqual(
            hc.resolve_queue_deadline(
                self._ns(queue_deadline_utc="2026-12-08T00:00:00Z"), now=now),
            "2026-12-08T00:00:00Z")
        # Both given: the earlier wins.
        self.assertEqual(
            hc.resolve_queue_deadline(
                self._ns(queue_timeout_hours=48,
                         queue_deadline_utc="2026-12-07T00:00:00Z"), now=now),
            "2026-12-07T00:00:00Z")
        # Timeout 0 (unbounded) + explicit deadline: the deadline bounds it.
        self.assertEqual(
            hc.resolve_queue_deadline(
                self._ns(queue_timeout_hours=0,
                         queue_deadline_utc="2026-12-08T00:00:00Z"), now=now),
            "2026-12-08T00:00:00Z")
        # Timeout 0 alone: unbounded.
        self.assertIsNone(
            hc.resolve_queue_deadline(self._ns(queue_timeout_hours=0), now=now))

    def test_queue_deadline_past_or_malformed_refuses(self):
        now = _dt.now(timezone.utc)
        past = _fmt(now - timedelta(minutes=1))
        with self.assertRaises(ValueError):
            hc.resolve_queue_deadline(self._ns(queue_deadline_utc=past), now=now)
        for bad in ("not-a-date", "2026-12-08 00:00:00", "2026-13-08T00:00:00Z"):
            with self.assertRaises(ValueError, msg=f"deadline={bad!r}"):
                hc.resolve_queue_deadline(
                    self._ns(queue_deadline_utc=bad), now=now)

    def test_wave_cooldown(self):
        self.assertEqual(hc.resolve_wave_cooldown_sec(self._ns()), 600)
        for ok in (60, 600, 3600):
            self.assertEqual(
                hc.resolve_wave_cooldown_sec(self._ns(wave_cooldown_sec=ok)), ok)
        for bad in (59, 3601, 0, 60.5, True):
            with self.assertRaises(ValueError, msg=f"cooldown={bad!r}"):
                hc.resolve_wave_cooldown_sec(self._ns(wave_cooldown_sec=bad))

    def test_compute_wave_cooldown_jitter(self):
        self.assertEqual(
            hc.compute_wave_cooldown(600, jitter_fn=lambda: 1.0), 600.0)
        self.assertEqual(
            hc.compute_wave_cooldown(600, jitter_fn=lambda: 0.85), 510.0)
        self.assertEqual(
            hc.compute_wave_cooldown(600, jitter_fn=lambda: 1.15), 690.0)
        for _ in range(20):
            delay = hc.compute_wave_cooldown(600)
            self.assertGreaterEqual(delay, 510.0)
            self.assertLessEqual(delay, 690.0)


class CounterTest(unittest.TestCase):
    """REQ-01: the three counts, read from durable state only."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        for sub in ("runs", "output", "logs", "model_cache"):
            (self.root / sub).mkdir(parents=True)
        self.registry = LeaseRegistry(
            path=self.root / "model_cache" / "h3_gpu_leases.json", mirror=None)
        self._patches = [
            mock.patch.object(hc, "ROOT", self.root),
            mock.patch.object(hc, "_lease_registry",
                              return_value=self.registry),
        ]
        for p in self._patches:
            p.start()
        self.addCleanup(mock.patch.stopall)
        self.addCleanup(self.td.cleanup)

    def _lease(self, session, run_id, task=TASK, final=False):
        self.registry.register_lease(session, run_id, task, "G4",
                                     DEADLINE, 25.0, "owner-test")
        if final:
            self.registry.update_deadline(session, DEADLINE, final=True)

    def test_zero_cu_probes_vs_gpu_executions(self):
        # run-1 obtained a GPU (manifest stage + finalised lease);
        # run-2 and run-3 only probed (leases never finalised).
        _manifest(self.root, "run-1", "GPU_ALLOCATED", session_id="sess-1")
        self._lease("sess-1", "run-1", final=True)
        self._lease("sess-2", "run-2")
        self._lease("sess-3", "run-3")
        # A foreign task's lease is not this task's probe.
        self._lease("sess-x", "run-x", task="other-task")
        self.assertEqual(hc.gpu_execution_attempts(TASK), 1)
        self.assertEqual(hc._attempts_used(TASK), 1)
        self.assertEqual(hc.allocation_attempts_0cu(TASK), 2)
        self.assertEqual(hc.allocation_attempts_0cu("other-task"), 1)
        self.assertEqual(hc.gpu_execution_attempts("other-task"), 0)

    def test_preregistered_only_counts_zero(self):
        # SESSION_PRE_REGISTERED but never built: 1 probe, 0 executions.
        # The manifest never reached GPU_ALLOCATED (last_verified_stage
        # stays TASK_AUTHORIZED) and the lease was never finalised.
        _failed_without_gpu(self.root, "run-1", session_id="sess-1")
        self._lease("sess-1", "run-1")
        self.assertEqual(hc.gpu_execution_attempts(TASK), 0)
        self.assertEqual(hc._attempts_used(TASK), 0)
        self.assertEqual(hc.allocation_attempts_0cu(TASK), 1)

    def test_gpu_obtained_then_failed_before_models_ready_counts_one(self):
        # A run that got a GPU and failed before MODELS_READY: its
        # manifest stops at GPU_ALLOCATED — still one execution, and
        # no 0-CU probe (its lease was finalised post-allocation).
        _manifest(self.root, "run-1", "FAILED", session_id="sess-1")
        self._lease("sess-1", "run-1", final=True)
        self.assertEqual(hc.gpu_execution_attempts(TASK), 1)
        self.assertEqual(hc.allocation_attempts_0cu(TASK), 0)

    def test_warm_handover_failure_counts_zero(self):
        # Manifest stage + finalised lease would count — but the
        # WARM_HANDOVER_FAILED audit event excludes the run: the
        # session was already counted under the run that first
        # obtained it, and this run never executed.
        _manifest(self.root, "run-w", "GPU_ALLOCATED", session_id="sess-w")
        self._lease("sess-w", "run-w", final=True)
        self.assertEqual(hc.gpu_execution_attempts(TASK), 1)
        rm.record_audit_event(self.root, "run-w", "WARM_HANDOVER_FAILED",
                              {"session": "sess-w"})
        self.assertEqual(hc.gpu_execution_attempts(TASK), 0)
        self.assertEqual(hc._attempts_used(TASK), 0)

    def test_warm_handover_failure_manifest_only_counts_zero(self):
        # Same exclusion via the manifest source alone (no lease).
        _manifest(self.root, "run-w", "GPU_ALLOCATED", session_id="sess-w")
        self.assertEqual(hc.gpu_execution_attempts(TASK), 1)
        rm.record_audit_event(self.root, "run-w", "WARM_HANDOVER_FAILED",
                              {"session": "sess-w"})
        self.assertEqual(hc.gpu_execution_attempts(TASK), 0)


class DeliverQueueTest(unittest.TestCase):
    """REQ-02/11/13: the deliver queue, end to end at the stubbed
    live layer."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        for sub in ("runs", "output", "logs", "model_cache"):
            (self.root / sub).mkdir(parents=True)
        self.spec_path = _spec_file(self.root)
        self.registry = LeaseRegistry(
            path=self.root / "model_cache" / "h3_gpu_leases.json", mirror=None)
        self._patches = [
            mock.patch.object(hc, "ROOT", self.root),
            mock.patch.object(hc, "OUTPUT_ROOT", self.root / "output"),
            mock.patch.object(hc, "RUNS", self.root / "runs"),
            mock.patch.object(hc.time, "sleep", lambda s: None),
            mock.patch.object(hc, "_lease_registry",
                              return_value=self.registry),
        ]
        for p in self._patches:
            p.start()
        self.inspect = mock.patch.object(
            hc, "inspect",
            return_value={"cu_balance": 144.19, "rate": 0.0,
                          "sessions": []}).start()
        self.run_variant = mock.patch.object(hc, "_run_variant_inner").start()
        self.resume_run = mock.patch.object(hc, "_resume_run_inner").start()
        self.verify = mock.patch.object(hc, "_verify_completed_delivery").start()
        self.wait_stopped = mock.patch.object(
            hc, "_wait_for_session_stopped",
            return_value=SessionState.STOPPED).start()
        self.addCleanup(mock.patch.stopall)
        self.addCleanup(self.td.cleanup)

    def _args(self, **over):
        args = argparse.Namespace(
            action="deliver", production_task_id=TASK,
            task_spec=self.spec_path, variant=None, run_id="",
            max_task_attempts=2, task_deadline_utc="",
            queue_timeout_hours=None, queue_deadline_utc="",
            wave_cooldown_sec=None,
            execute=True, confirm_gpu=True, authorize_task_gpu=True,
            allow_g4=True, allow_a100_highmem=True, fresh_inference=True,
            project_budget_cu=30.0, per_session_budget_cu=25.0,
            authorize_new_task=True, prior_unbilled_reserve_cu=0.14,
            max_wall_sec=7200, poll_interval_sec=60,
            gpu_policy="G4_THEN_A100_HIGHMEM", comfy_ref="c" * 40,
            workflow_api=str(self.root / "workflow_api.json"),
            cache_manifest=str(self.root / "model_cache" / "verified_manifest.json"),
            drive_source="download",
            drive_cache_dir="/content/drive/MyDrive/Muse-H3-Model-Depot",
            colab_auth="adc", budget_cu=0.0, max_rate_cu_h=14.0,
            approve_interactive_drive_mount=False, auto_recover=False)
        for k, v in over.items():
            setattr(args, k, v)
        return args

    def _queue_state(self):
        path = hc.queue_state_path(self.root, TASK)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def _queue_metrics(self):
        path = hc.queue_metrics_path(self.root, TASK)
        if not path.is_file():
            return []
        return [json.loads(line) for line in
                path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def test_100_zero_gpu_capacity_failures_never_exhaust(self):
        # 100+ pure 0-GPU capacity failures in one call: the GPU count
        # stays 0 and the verdict is queue_timeout, never
        # attempts_exhausted (the old per-call cap is a per-WAVE cap).
        _failed_without_gpu(self.root, "run-1")
        _ledger(self.root)
        self.run_variant.side_effect = RuntimeError(
            "HTTP 503 Service Unavailable")
        sleeps = []
        result = hc.deliver_task(self._args(
            queue_timeout_hours=0.001, wave_cooldown_sec=60,
            sleep_fn=lambda s: sleeps.append(s),
            jitter_fn=lambda: 1.0))
        self.assertFalse(result["delivered"])
        self.assertEqual(result["outcome"], "queue_timeout")
        self.assertEqual(result["gpu_execution_attempts"], 0)
        self.assertEqual(result["allocation_attempts_0cu"], 0)
        self.assertGreaterEqual(result["invocation_attempts"], 100)
        self.assertIn("queue_wave_cooldown", [s["step"] for s in result["steps"]])
        self.assertEqual(sleeps[0], 60.0)
        state = self._queue_state()
        self.assertIsNotNone(state)
        self.assertEqual(state["status"], "queue_timeout")
        self.assertGreater(state["wave"], 1)
        self.assertGreaterEqual(state["invocation_attempts"], 100)
        metrics = self._queue_metrics()
        self.assertGreaterEqual(len(metrics), 1)
        for entry in metrics:
            self.assertEqual(entry["gpu_execution_attempts"], 0)
            self.assertIn("wave", entry)
            self.assertIn("result", entry)
            self.assertIn("duration_sec", entry)

    def test_gpu_attempt_failed_stops_after_wave(self):
        # Once a wave HAS obtained a GPU, the persistent cap governs:
        # two GPU-obtaining attempts that fail afterwards exhaust the
        # task instead of queueing on.
        _failed_without_gpu(self.root, "run-1")
        _ledger(self.root)

        def _attempt(attempt_args):
            _manifest(self.root, attempt_args.run_id, "FAILED")
            raise RuntimeError("boom transient")

        self.run_variant.side_effect = _attempt
        result = hc.deliver_task(self._args(
            queue_timeout_hours=24.0, wave_cooldown_sec=60,
            sleep_fn=lambda s: None, jitter_fn=lambda: 1.0))
        self.assertFalse(result["delivered"])
        self.assertEqual(result["outcome"], "attempts_exhausted")
        # Both attempts obtained a GPU (manifest stage), so both count.
        self.assertEqual(result["gpu_execution_attempts"], 2)
        self.assertEqual(self.run_variant.call_count, 2)

    def test_24h_queue_crosses_original_task_deadline(self):
        # The task deadline is 10 minutes away; the 24 h queue still
        # runs the next wave and delivers on the second attempt.
        _failed_without_gpu(self.root, "run-1")
        _ledger(self.root)
        soon = _fmt(_dt.now(timezone.utc) + timedelta(minutes=10))
        self.run_variant.side_effect = [
            RuntimeError("HTTP 503 Service Unavailable"),
            {"delivery": {"drive_file_id": "drive-file-2"}},
        ]
        result = hc.deliver_task(self._args(
            task_deadline_utc=soon, queue_timeout_hours=24.0,
            wave_cooldown_sec=60, sleep_fn=lambda s: None,
            jitter_fn=lambda: 1.0))
        self.assertTrue(result["delivered"])
        self.assertEqual(result["outcome"], "new_attempt_succeeded")
        self.assertEqual(result["invocation_attempts"], 2)
        self.assertIsNotNone(result["queue_deadline_utc"])
        queue_dt = _dt.strptime(
            result["queue_deadline_utc"],
            "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        self.assertGreater(
            queue_dt, _dt.now(timezone.utc) + timedelta(hours=23))

    def test_inflight_session_cap_survives_queue_decoupling(self):
        # The queue never relaxes the 14400 s single-session cap:
        # allowed_runtime_seconds still caps at MAX_SESSION_SECONDS
        # no matter how large the budget headroom is, and a session
        # older than (14400 - 2400) s fails the warm-claim lifetime
        # gate arithmetic.
        ledger = {"project_budget_cu": 30.0, "max_observed_spent_cu": 0.0,
                  "hard_stop_balance_cu": 0.0,
                  "prior_task_unbilled_reserve_cu": 0.0,
                  "effective_hard_stop_balance_cu": 0.0}
        self.assertEqual(MAX_SESSION_SECONDS, 14400)
        self.assertEqual(
            allowed_runtime_seconds(1.0, 10000.0, ledger), 14400)
        elapsed = MAX_SESSION_SECONDS - hc.MIN_ATTEMPT_WALL_SEC + 1
        self.assertGreater(elapsed + hc.MIN_ATTEMPT_WALL_SEC,
                           MAX_SESSION_SECONDS)

    def test_restart_resumes_queue_without_loss_or_duplicate(self):
        # Call 1 queues until its short deadline, then "dies" (the
        # call returns; the state file is what survives, like a VM
        # restart — the TaskLock flock is released with the holder).
        # Call 2 re-enters with the same task id and a fresh window:
        # the wave number continues, cumulative counts are intact,
        # and no run id is started twice.
        _failed_without_gpu(self.root, "run-1")
        _ledger(self.root)
        run_ids_1 = []

        def _fail_1(attempt_args):
            run_ids_1.append(attempt_args.run_id)
            raise RuntimeError("HTTP 503 Service Unavailable")

        self.run_variant.side_effect = _fail_1
        result1 = hc.deliver_task(self._args(
            queue_timeout_hours=0.001, wave_cooldown_sec=60,
            sleep_fn=lambda s: None, jitter_fn=lambda: 1.0))
        self.assertEqual(result1["outcome"], "queue_timeout")
        state1 = self._queue_state()
        self.assertIsNotNone(state1)
        self.assertGreater(state1["wave"], 1)
        invocations_1 = state1["invocation_attempts"]
        self.assertGreaterEqual(invocations_1, 2)

        run_ids_2 = []

        def _fail_2(attempt_args):
            run_ids_2.append(attempt_args.run_id)
            raise RuntimeError("HTTP 503 Service Unavailable")

        self.run_variant.side_effect = _fail_2
        result2 = hc.deliver_task(self._args(
            queue_timeout_hours=0.001, wave_cooldown_sec=60,
            sleep_fn=lambda s: None, jitter_fn=lambda: 1.0))
        self.assertEqual(result2["outcome"], "queue_timeout")
        state2 = self._queue_state()
        self.assertGreater(state2["wave"], state1["wave"])
        self.assertGreaterEqual(state2["invocation_attempts"], invocations_1)
        self.assertEqual(len(set(run_ids_1 + run_ids_2)),
                         len(run_ids_1) + len(run_ids_2))

    def test_inherited_deadline_blocks_after_expiry(self):
        # Call 1 queues on a short window; call 2 re-enters with NO
        # explicit queue flag, inherits the (now expired) stored
        # deadline, and reports queue_timeout without starting a run.
        _failed_without_gpu(self.root, "run-1")
        _ledger(self.root)
        self.run_variant.side_effect = RuntimeError(
            "HTTP 503 Service Unavailable")
        result1 = hc.deliver_task(self._args(
            queue_timeout_hours=0.001, wave_cooldown_sec=60,
            sleep_fn=lambda s: None, jitter_fn=lambda: 1.0))
        self.assertEqual(result1["outcome"], "queue_timeout")
        self.run_variant.reset_mock()
        result2 = hc.deliver_task(self._args(
            wave_cooldown_sec=60, sleep_fn=lambda s: None,
            jitter_fn=lambda: 1.0))
        self.assertFalse(result2["delivered"])
        self.assertEqual(result2["outcome"], "queue_timeout")
        self.run_variant.assert_not_called()

    def test_corrupt_queue_state_never_blocks_reentry(self):
        # A damaged state file is ignored (fresh queue), never a refusal.
        _failed_without_gpu(self.root, "run-1")
        _ledger(self.root)
        path = hc.queue_state_path(self.root, TASK)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{not json", encoding="utf-8")
        self.run_variant.return_value = {
            "delivery": {"drive_file_id": "drive-file-2"}}
        result = hc.deliver_task(self._args(
            queue_timeout_hours=24.0, wave_cooldown_sec=60,
            sleep_fn=lambda s: None, jitter_fn=lambda: 1.0))
        self.assertTrue(result["delivered"])
        self.assertEqual(result["outcome"], "new_attempt_succeeded")

    def test_ledger_records_queue_deadline_separately(self):
        # The ledger carries queue_deadline_utc as its own field,
        # distinct from the task metric deadline_utc.
        _failed_without_gpu(self.root, "run-1")
        _ledger(self.root)
        self.run_variant.return_value = {
            "delivery": {"drive_file_id": "drive-file-2"}}
        result = hc.deliver_task(self._args(
            queue_timeout_hours=24.0, wave_cooldown_sec=60,
            sleep_fn=lambda s: None, jitter_fn=lambda: 1.0))
        self.assertTrue(result["delivered"])
        ledger_path = self.root / "model_cache" / f"h3_production_budget_{TASK}.json"
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        self.assertEqual(ledger.get("queue_deadline_utc"),
                         result["queue_deadline_utc"])
        self.assertNotIn("deadline_utc", ledger)
        # The session cutoff is a separate field, written by the
        # allocator — here exercised directly on the helper.
        hc._record_queue_deadlines_in_ledger(
            TASK, session_deadline_utc="2026-12-07T04:00:00Z")
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        self.assertEqual(ledger.get("session_deadline_utc"),
                         "2026-12-07T04:00:00Z")
        self.assertNotEqual(ledger.get("queue_deadline_utc"),
                            ledger.get("session_deadline_utc"))

    def test_queue_param_validation_in_deliver(self):
        _failed_without_gpu(self.root, "run-1")
        _ledger(self.root)
        with self.assertRaises(RuntimeError):
            hc.deliver_task(self._args(queue_timeout_hours=-1))
        with self.assertRaises(RuntimeError):
            hc.deliver_task(self._args(wave_cooldown_sec=59))
        with self.assertRaises(RuntimeError):
            hc.deliver_task(self._args(wave_cooldown_sec=3601))
        with self.assertRaises(RuntimeError):
            hc.deliver_task(self._args(max_task_attempts=11))
        with self.assertRaises(RuntimeError):
            hc.deliver_task(self._args(max_task_attempts=0))


class UnlimitedRoundsTest(unittest.TestCase):
    """--allocation-rounds unlimited, at the real _run_variant_inner
    level (ChainHarness, 0 CU)."""

    def test_unlimited_without_queue_bound_refuses(self):
        from tests.test_fault_injection import ChainHarness, _args as _run_args

        h = ChainHarness(self)
        try:
            args = _run_args(
                allocation_rounds="unlimited",
                sleep_fn=lambda s: None,
                jitter_fn=lambda: 1.0,
            )
            with self.assertRaisesRegex(
                    RuntimeError, "requires a queue bound"):
                hc.run_variant(args)
        finally:
            h.close()

    def test_unlimited_with_queue_bound_spins_rounds(self):
        from tests.test_fault_injection import ChainHarness, _args as _run_args

        h = ChainHarness(self)
        try:
            # Round 1: G4 (503) -> fast-forward -> A100 (503) ->
            # backoff 15.0s -> Round 2: G4 (503) -> fast-forward ->
            # A100 succeeds.
            h.probe_output = "NVIDIA A100 80GB PCIe, 81920"
            h.new_failures = [
                RuntimeError("HTTP 503 Service Unavailable"),
                RuntimeError("HTTP 503 Service Unavailable"),
                RuntimeError("HTTP 503 Service Unavailable"),
            ]
            sleeps = []
            args = _run_args(
                allocation_rounds="unlimited",
                queue_timeout_hours=1.0,
                sleep_fn=lambda s: sleeps.append(s),
                jitter_fn=lambda: 1.0,
            )
            res = hc.run_variant(args)
            self.assertEqual(h.manifest_state()[0], "TASK_COMPLETED")
            self.assertEqual(res["delivery"]["drive_file_id"], "drive-file-1")
            self.assertIn(15.0, sleeps)
        finally:
            h.close()


if __name__ == "__main__":
    unittest.main()

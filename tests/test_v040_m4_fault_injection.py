"""v0.4.0 M040-4 tests: fault-injection audit + cross-module integration.

Step 1 audit (this file does NOT rewrite what M040-1/2/3 already cover;
RequiredCoverageAuditTest pins those tests by name so deleting one fails
loudly here):

- 100x 0-GPU capacity failures count 0 attempts:
  tests/test_v040_m1_queue.py::QueueCountingTest
  .test_100_zero_gpu_capacity_failures_never_exhaust
- 24 h queue crosses the original task deadline:
  tests/test_v040_m1_queue.py::QueueCountingTest
  .test_24h_queue_crosses_original_task_deadline
- single-session 2-spec heterogeneous batch:
  tests/test_v040_m2_batch_warm.py::BatchSameSessionChainTest
  .test_two_specs_share_one_session (2 specs; the 3-spec case was the
  gap and is added here as ThreeSpecSameSessionChainTest)
- cross-task warm handover + A overspent past 15 CU, B still claims:
  tests/test_v040_m2_batch_warm.py::WarmClaimA100OverspendTest
  .test_a_spent_21_cu_on_a100_b_still_claims (21 CU on A100) plus
  RebindSessionTaskTest.test_rebind_moves_task_run_and_deadline
  (registry-level rebind). The gap was the CLAIM PATH with a lease
  bound to a DIFFERENT production_task_id than the claimant: added
  here as CrossTaskWarmClaimTest.
- whoami transient failure backs off and self-heals:
  tests/test_v040_m3_gates.py::WhoamiCacheTest
  .test_single_transient_failure_then_success and
  .test_multiple_transient_failures_then_success
- single 403 with valid credentials does not kill:
  tests/test_v040_m3_gates.py::AllocationFailureAuthTest
  .test_single_403_with_valid_credentials_continues
- build-time rate=0 does not kill the card:
  tests/test_v040_m3_gates.py::RateLaggingTest
  .test_rate_zero_uses_ceiling_and_completes
- no false ANOMALY:
  tests/test_v040_m3_gates.py::DeliveryStateAnomalyTest
  .test_dual_replay_no_false_anomaly and
  .test_stale_write_at_manifest_layer_is_warning_not_anomaly

New in this file (the gaps the audit found):

- ThreeSpecSameSessionChainTest: 3 heterogeneous specs, one session.
- CrossTaskWarmClaimTest: lease bound to task A, claimed by task B —
  rebind_session_task is called with B's ids BEFORE the new watchdog
  starts, and the warm_claim_decision audit names B.
- QueueWarmBudgetLinkageTest: one batch queue — wave 1 dies on a
  0-GPU 503 (counts 0 GPU attempts, cools down, retries), wave 2
  delivers spec A through the warm path, wave 3 is stopped by the
  per-spec budget gate before any allocation for spec B.
- BatchRestartResumeTest: a VM restart (process killed mid-attempt)
  leaves A completed / B pending on disk; re-entering the same
  command resumes B only and never re-runs A.
- TtlClampClaimAuditLinkageTest: a 7200 s TTL request clamps to the
  3600 s effective value, the lease stores the CLAMPED value, the
  claim succeeds with a warm_claim_decision audit event, and an
  expired lease is invisible to the claim path.

Offline only (0 CU): all Colab CLI, Drive, and sleep calls are
mocked/injected. No GPU session is ever created live.
"""

from __future__ import annotations

import datetime
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import h3_controller as hc  # noqa: E402
import h3_gpu_lease_registry as reg_mod  # noqa: E402
import h3_run_manifest as rm  # noqa: E402
import h3_session_watchdog as hwd  # noqa: E402
from h3_task_spec import TaskSpec  # noqa: E402
from tests.test_fault_injection import (  # noqa: E402
    ChainHarness,
    RUN_ID,
    TASK,
    _args as _run_args,
)
from tests.test_v040_m2_batch_warm import (  # noqa: E402
    COMFY_REF,
    FAKE_DRIVE_ID,
    FAKE_SHA256,
    FUTURE,
    OWNER,
    WARM_SID,
    _job_ready,
    _spec_dict,
    _write_spec,
)

FUTURE_DEADLINE = "2099-01-01T00:00:00Z"


# ---------------------------------------------------------------------------
# Step 1 audit: the eight required fault-injection tests exist
# ---------------------------------------------------------------------------

REQUIRED_COVERAGE = {
    "tests.test_v040_m1_queue": [
        "test_100_zero_gpu_capacity_failures_never_exhaust",
        "test_24h_queue_crosses_original_task_deadline",
    ],
    "tests.test_v040_m2_batch_warm": [
        "test_two_specs_share_one_session",
        "test_a_spent_21_cu_on_a100_b_still_claims",
        "test_rebind_moves_task_run_and_deadline",
    ],
    "tests.test_v040_m3_gates": [
        "test_single_transient_failure_then_success",
        "test_single_403_with_valid_credentials_continues",
        "test_rate_zero_uses_ceiling_and_completes",
        "test_dual_replay_no_false_anomaly",
    ],
}


class RequiredCoverageAuditTest(unittest.TestCase):
    """Pin the M040-1/2/3 fault-injection tests by name: if one is ever
    deleted or renamed, this audit fails instead of the coverage
    silently disappearing from the release notes."""

    def test_eight_required_fault_injection_tests_exist(self):
        loader = unittest.TestLoader()
        missing = []
        found = 0
        for module_name, test_names in REQUIRED_COVERAGE.items():
            suite = loader.loadTestsFromName(module_name)
            have = {t.id().rsplit(".", 1)[-1] for t in _iter_tests(suite)}
            for name in test_names:
                if name in have:
                    found += 1
                else:
                    missing.append(f"{module_name}.{name}")
        self.assertEqual(missing, [], f"required fault-injection tests missing: {missing}")
        self.assertEqual(found, 9)  # 8 required items; item 4 pins 2 tests


def _iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _iter_tests(item)
        else:
            yield item


# ---------------------------------------------------------------------------
# Gap 1: three heterogeneous specs, one GPU session (M040-2 covered two)
# ---------------------------------------------------------------------------

class ThreeSpecSameSessionChainTest(unittest.TestCase):
    """Spec A (seed 1) cold-starts the session; specs B (seed 2) and C
    (seed 3, different prompt) are injected through the warm stage-2
    dispatch on the SAME session — one allocation, one ComfyUI, three
    per-spec ledgers and manifests."""

    RUN_B = "h3-20261206T000000Z-batchb1"
    RUN_C = "h3-20261206T000000Z-batchc1"

    def setUp(self):
        self.h = ChainHarness(self)
        self.addCleanup(self.h.close)
        self.spec_a = _write_spec(self.h.root, "spec_a.json",
                                  task_id="batch-task-a", output_prefix="A",
                                  seed=1)
        self.spec_b = _write_spec(self.h.root, "spec_b.json",
                                  task_id="batch-task-b", output_prefix="B",
                                  seed=2)
        self.spec_c = _write_spec(
            self.h.root, "spec_c.json",
            task_id="batch-task-c", output_prefix="C", seed=3,
            prompt="A third fake prompt, different scene and wording.")
        for run_id, prefix in ((self.RUN_B, "B"), (self.RUN_C, "C")):
            mp4 = self.h.out_root / run_id / f"{prefix}.mp4"
            mp4.parent.mkdir(parents=True, exist_ok=True)
            mp4.write_bytes(b"fake-mp4")
        sha = self.h.sha
        self.h.job_probe_states = [
            _job_ready(RUN_ID, "A", sha=sha),
            _job_ready(self.RUN_B, "B", sha=sha),
            _job_ready(self.RUN_C, "C", sha=sha),
        ]
        self.ledger_paths_seen = []
        real_init = hc.initialize_project_budget

        def _spy_init(run_id, **kw):
            self.ledger_paths_seen.append((run_id, str(hc.LEDGER_PATH)))
            return real_init(run_id, **kw)

        self.h._po(hc, "initialize_project_budget", side_effect=_spy_init)

    def test_three_heterogeneous_specs_share_one_session(self):
        args = _run_args(
            task_spec=[str(self.spec_a), str(self.spec_b), str(self.spec_c)],
            variant=None,
            _batch_run_ids={"batch-task-a": RUN_ID,
                            "batch-task-b": self.RUN_B,
                            "batch-task-c": self.RUN_C},
            keep_warm_ttl=0)
        res = hc.run_variant(args)
        self.assertEqual(res["batch_id"], TASK)
        self.assertEqual([r["status"] for r in res["results"]],
                         ["completed", "completed", "completed"])
        self.assertEqual([r["task_id"] for r in res["results"]],
                         ["batch-task-a", "batch-task-b", "batch-task-c"])
        self.assertTrue(res["stop_ok"])
        self.assertFalse(res["warm_pooled"])
        # Exactly ONE GPU allocation for the whole batch.
        self.assertEqual(len(self.h.allocate_ids), 1)
        sid = self.h.allocate_ids[0]
        self.assertEqual(res["session"], sid)
        self.assertEqual([c[0] for c in self.h.download_calls],
                         [sid, sid, sid])
        self.assertEqual([c[0] for c in self.h.archive_calls],
                         ["A", "B", "C"])
        # The warm stage-2 bundle for C carries C's spec (seed 3).
        task_json = json.loads(
            (self.h.runs_root / f"task_{sid}.json").read_text(
                encoding="utf-8"))
        self.assertEqual(task_json["task_spec"]["task_id"], "batch-task-c")
        self.assertEqual(task_json["task_spec"]["seed"], 3)
        # Per-spec ledger binding: three distinct ledger paths.
        by_run = dict(self.ledger_paths_seen)
        for run_id, task_id in ((RUN_ID, "batch-task-a"),
                                (self.RUN_B, "batch-task-b"),
                                (self.RUN_C, "batch-task-c")):
            self.assertIn(run_id, by_run)
            self.assertIn(task_id, by_run[run_id])
        self.assertEqual(len({by_run[r] for r in
                              (RUN_ID, self.RUN_B, self.RUN_C)}), 3)
        # Per-spec manifests: all TASK_COMPLETED on the shared session.
        for run_id, task_id in ((RUN_ID, "batch-task-a"),
                                (self.RUN_B, "batch-task-b"),
                                (self.RUN_C, "batch-task-c")):
            manifest = rm.load_run_manifest(self.h.root, run_id)
            self.assertEqual(manifest["task_state"], "TASK_COMPLETED")
            self.assertEqual(manifest["session_state"], "STOPPED")
            self.assertEqual(manifest["session_id"], sid)
            self.assertEqual(manifest["production_task_id"], task_id)
        state = hc._load_batch_state(TASK)
        self.assertEqual(
            [s["status"] for s in state["specs"]],
            ["completed", "completed", "completed"])
        self.assertNotIn("refused backward move", self.h.audit_jsonl_text())


# ---------------------------------------------------------------------------
# Warm-claim harness shared by the cross-task and TTL-linkage tests
# (mirrors WarmClaimA100OverspendTest's setUp in test_v040_m2_batch_warm)
# ---------------------------------------------------------------------------

class _WarmClaimHarness(unittest.TestCase):
    CLAIM_TASK = TASK

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.manifest_file = self.root / "manifest.json"
        self.manifest_file.write_bytes(b"fake-manifest")
        self.manifest_sha = hc._file_sha256(self.manifest_file)
        self.registry = reg_mod.LeaseRegistry(
            path=self.root / "gpu_leases.json", mirror=None)
        self.args = SimpleNamespace(
            run_id=RUN_ID, production_task_id=self.CLAIM_TASK,
            comfy_ref=COMFY_REF, cache_manifest=str(self.manifest_file),
            max_rate_cu_h=14.0, max_wall_sec=3600, keep_warm_ttl=0)
        self.patches = [
            mock.patch.object(hc, "ROOT", self.root),
            mock.patch.object(hc, "_lease_registry",
                              return_value=self.registry),
            mock.patch.object(reg_mod, "current_owner_id",
                              return_value=OWNER),
            mock.patch.object(hwd, "query_session_state",
                              return_value=hwd.SessionState.ACTIVE),
            mock.patch.object(hc, "exec_script",
                              return_value={"returncode": 0,
                                            "stdout": "MUSE_WARM_HEALTH_OK {}",
                                            "stderr": ""}),
            mock.patch.object(hc, "allowed_runtime_seconds",
                              return_value=3600),
            mock.patch.object(hwd, "update_session_deadline"),
            mock.patch.object(hwd, "rebind_session_task",
                              return_value={"session_id": WARM_SID,
                                            "production_task_id": self.CLAIM_TASK,
                                            "run_id": RUN_ID}),
            mock.patch.object(hc, "record"),
        ]
        for p in self.patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(self.patches)])

    def _ledger(self, spent=0.0, task_id=None):
        return {"production_task_id": task_id or self.CLAIM_TASK,
                "project_budget_cu": 30.0,
                "hard_stop_balance_cu": 132.77,
                "max_observed_spent_cu": spent,
                "prior_task_unbilled_reserve_cu": 0.14}

    def _seed_warm(self, session_id, owner_task_id, spent, rate_cu_h=14.0,
                   warm_expires_at_utc=FUTURE):
        self.registry.register_lease(
            session_id, "h3-m4-prev-run", owner_task_id, "A100_HIGH_MEM",
            FUTURE, 25.0, OWNER, started_at_utc=None)
        return self.registry.mark_warm_idle(
            session_id, warm_ttl_sec=300,
            warm_expires_at_utc=warm_expires_at_utc,
            session_budget_spent_cu=spent, run_id="h3-m4-prev-run",
            comfy_ref=COMFY_REF,
            model_manifest_sha256=self.manifest_sha,
            rate_cu_h=rate_cu_h)

    def _claim(self, ledger):
        return hc._try_claim_warm_session(
            self.args, mock.Mock(), ledger, self.root,
            {"cu_balance": 150.0, "rate": 14.0, "sessions": []},
            time.monotonic())

    def _audit_decisions(self):
        return [e for e in rm.read_audit_log(self.root, RUN_ID)
                if e.get("event") == "warm_claim_decision"]

    def _lease(self, session_id):
        return next(l for l in self.registry.list_leases()
                    if l.get("session_id") == session_id)


# ---------------------------------------------------------------------------
# Gap 2: cross-production_task_id handover through the CLAIM path
# ---------------------------------------------------------------------------

class CrossTaskWarmClaimTest(_WarmClaimHarness):
    """The DUAL failure was a lease still bound to task A when task B
    tried to claim it. The M040-2 claim test seeded the lease under
    the CLAIMING task's own id, so the rebind was never exercised
    across tasks. Here the lease belongs to task A and B claims it:
    the claim must succeed, rebind_session_task must be called with
    B's ids before any watchdog starts, and both the lease record and
    the warm_claim_decision audit must name B."""

    CLAIM_TASK = "task-b-claim"
    PREV_TASK = "task-a-prev"

    def test_cross_task_claim_rebinds_before_watchdog(self):
        self._seed_warm(WARM_SID, self.PREV_TASK, spent=21.0)
        self.assertEqual(self._lease(WARM_SID)["production_task_id"],
                         self.PREV_TASK)
        claim = self._claim(self._ledger(spent=0.0))
        self.assertIsNotNone(claim)
        self.assertEqual(claim["session"], WARM_SID)
        # The managed-session record was rebound to B (the claimant),
        # not left on A: rebind was called exactly once, with B's ids.
        hwd.rebind_session_task.assert_called_once_with(
            WARM_SID, self.CLAIM_TASK, RUN_ID, claim["deadline_utc"])
        # The lease itself now belongs to B.
        self.assertEqual(self._lease(WARM_SID)["production_task_id"],
                         self.CLAIM_TASK)
        self.assertEqual(self._lease(WARM_SID)["run_id"], RUN_ID)
        # The audit decision names the claimant, the 21 CU prior spend,
        # and the attempt-anyway override (A's overspend never blocks B).
        decisions = self._audit_decisions()
        self.assertTrue(any(
            d["detail"].get("decision") == "allowed"
            and d["detail"].get("production_task_id") == self.CLAIM_TASK
            and d["detail"].get("session_spent_cu") == 21.0
            and d["detail"].get("decision_source") == "attempt-anyway_override"
            for d in decisions),
            f"no cross-task attempt-anyway audit event in {decisions}")


# ---------------------------------------------------------------------------
# Gap 3: TTL clamp + claim audit linkage
# ---------------------------------------------------------------------------

class TtlClampClaimAuditLinkageTest(_WarmClaimHarness):
    """REQ-07 clamps the TTL and REQ-08 audits the claim, but no test
    proved the two compose: the lease must store the CLAMPED effective
    value (never the 7200 s request), the claim on that lease must
    succeed with a warm_claim_decision audit event, and a lease whose
    (clamped) TTL has expired must be invisible to the claim path."""

    def test_clamped_ttl_lands_in_lease_and_claim_audit(self):
        decision = hc.clamp_keep_warm_ttl(7200)
        self.assertEqual(decision, {"requested": 7200, "cap": 3600,
                                    "effective": 3600, "clamped": True})
        before = datetime.datetime.now(datetime.timezone.utc)
        expires = (before + datetime.timedelta(
            seconds=decision["effective"])).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.registry.register_lease(
            WARM_SID, "h3-m4-prev-run", TASK, "A100_HIGH_MEM", FUTURE,
            25.0, OWNER, started_at_utc=None)
        marked = self.registry.mark_warm_idle(
            WARM_SID, warm_ttl_sec=decision["effective"],
            warm_expires_at_utc=expires,
            session_budget_spent_cu=0.0, run_id="h3-m4-prev-run",
            comfy_ref=COMFY_REF,
            model_manifest_sha256=self.manifest_sha, rate_cu_h=14.0)
        # The lease stores the clamped value, not the 7200 s request.
        self.assertEqual(marked["warm_ttl_sec"], 3600)
        self.assertEqual(marked["warm_expires_at_utc"], expires)
        after = datetime.datetime.now(datetime.timezone.utc)
        exp_dt = datetime.datetime.strptime(
            marked["warm_expires_at_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(
                tzinfo=datetime.timezone.utc)
        # Second-precision expiry string vs microsecond-precision
        # `before`: allow 1 s of truncation skew either way.
        delta = (exp_dt - before).total_seconds()
        self.assertGreaterEqual(delta, 3599.0)
        self.assertLessEqual(delta, 3601.0)
        self.assertLessEqual(
            exp_dt, after + datetime.timedelta(seconds=3600))
        # The claim on the clamped-TTL lease succeeds and is audited.
        claim = self._claim(self._ledger(spent=0.0))
        self.assertIsNotNone(claim)
        self.assertEqual(claim["session"], WARM_SID)
        decisions = self._audit_decisions()
        self.assertTrue(any(
            d["detail"].get("decision") == "allowed"
            for d in decisions),
            f"no allowed warm_claim_decision in {decisions}")

    def test_expired_lease_is_invisible_to_claim(self):
        past = (datetime.datetime.now(datetime.timezone.utc)
                - datetime.timedelta(seconds=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
        self._seed_warm(WARM_SID, TASK, spent=0.0,
                        warm_expires_at_utc=past)
        self.assertEqual(self.registry.find_warm_leases(owner_id=OWNER), [])
        self.assertIsNone(self._claim(self._ledger(spent=0.0)))


# ---------------------------------------------------------------------------
# Driver-level batch tests: queue + warm + budget, and VM-restart resume
# ---------------------------------------------------------------------------

class _BatchDriverHarness(unittest.TestCase):
    """_deliver_batch driver with mocked preflight / live usage /
    attempt execution (mirrors DeliverBatchDriverTest in
    test_v040_m2_batch_warm)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.specs = [TaskSpec.from_dict(_spec_dict("batch-a", "A", seed=1)),
                      TaskSpec.from_dict(_spec_dict("batch-b", "B", seed=2))]
        self.sleeps = []
        self.args = SimpleNamespace(
            production_task_id=TASK, workflow_api="workflow.json",
            restore_local=False,
            sleep_fn=lambda s: self.sleeps.append(s),
            jitter_fn=lambda: 1.0)
        self.patches = [
            mock.patch.object(hc, "ROOT", self.root),
            mock.patch.object(hc, "record"),
            mock.patch.object(hc, "validate_comfy_workflow",
                              return_value={}),
            mock.patch.object(hc, "_check_task_spec_refs",
                              return_value={}),
        ]
        for p in self.patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(self.patches)])

    def _run(self, max_attempts=2, queue_deadline=FUTURE_DEADLINE):
        return hc._deliver_batch(self.args, self.specs, max_attempts,
                                 queue_deadline, 24.0, 60)

    def _state_statuses(self):
        state = hc._load_batch_state(TASK)
        return {s["task_id"]: s for s in state["specs"]}

    def _queue_metrics(self):
        path = hc.queue_metrics_path(self.root, TASK)
        if not path.is_file():
            return []
        return [json.loads(line) for line in
                path.read_text(encoding="utf-8").splitlines() if line.strip()]


class QueueWarmBudgetLinkageTest(_BatchDriverHarness):
    """Queue + warm pool + budget, in one batch queue:

    wave 1 dies on a 0-GPU 503 (a capacity failure, never a GPU
    execution attempt): the driver cools down and retries instead of
    failing the batch. Wave 2 delivers spec A (the warm path — the
    attempt carries the batch's queue deadline into the run). Wave 3
    never starts: spec B's OWN ledger is nearly exhausted (29.5 of
    30.00 CU spent), so the per-spec budget gate fails it
    budget_insufficient without consuming a GPU. (A low live balance
    alone would NOT trip the gate: a task with no ledger yet gets a
    provisional ledger whose hard stop is baselined on the live
    balance, so the binding constraint is the spec's own ledger.)"""

    def test_queue_retry_warm_delivery_then_budget_gate(self):
        # Spec B's own ledger: 29.5 / 30.00 CU spent — a minimal
        # attempt cannot be funded, whatever the live balance says.
        ledger_path = hc.ledger_path_for_task(self.root, "batch-b")
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        ledger_path.write_text(json.dumps({
            "production_task_id": "batch-b",
            "project_budget_cu": 30.0,
            "per_session_budget_cu": 25.0,
            "max_observed_spent_cu": 29.5,
            "hard_stop_balance_cu": 120.5,
            "prior_task_unbilled_reserve_cu": 0.14,
        }), encoding="utf-8")
        attempts = []

        def _attempt(attempt_args):
            attempts.append(attempt_args)
            if len(attempts) == 1:
                raise RuntimeError("HTTP 503 Service Unavailable")
            # Wave 2: the warm attempt delivered spec A.
            state = hc._load_batch_state(TASK)
            by_id = hc._batch_state_statuses(state)
            by_id["batch-a"]["status"] = "completed"
            hc._save_batch_state(TASK, state)
            return {"results": [{"task_id": "batch-a",
                                 "status": "completed"}]}

        with mock.patch.object(hc, "inspect",
                               return_value={"cu_balance": 150.0,
                                             "rate": 14.0,
                                             "sessions": []}), \
                mock.patch.object(hc, "_run_variant_inner",
                                  side_effect=_attempt):
            verdict = self._run()
        self.assertFalse(verdict["delivered"])
        self.assertEqual(verdict["outcome"], "batch_partial")
        # Exactly two attempts ran: the 0-GPU wave and the warm wave.
        # The budget gate stopped wave 3 before any allocation.
        self.assertEqual(len(attempts), 2)
        self.assertEqual(verdict["gpu_execution_attempts"], 0)
        # Wave 1 was a 0-GPU capacity failure: one 60 s cooldown, one
        # queue metric, GPU attempts still zero.
        self.assertEqual(self.sleeps, [60.0])
        metrics = self._queue_metrics()
        self.assertEqual(len(metrics), 1)
        self.assertEqual(metrics[0]["wave"], 1)
        self.assertEqual(
            metrics[0]["result"],
            hc.classify_allocation_error("HTTP 503 Service Unavailable"))
        self.assertEqual(metrics[0]["gpu_execution_attempts"], 0)
        # The warm attempt carried the batch queue context into the run.
        wave2 = attempts[1]
        self.assertEqual([s.task_id for s in wave2._batch_specs],
                         ["batch-a", "batch-b"])
        self.assertEqual(wave2.queue_deadline_utc, FUTURE_DEADLINE)
        self.assertEqual(wave2.queue_timeout_hours, 24.0)
        # Spec A delivered, spec B failed on the budget gate alone.
        statuses = self._state_statuses()
        self.assertEqual(statuses["batch-a"]["status"], "completed")
        self.assertEqual(statuses["batch-b"]["status"], "failed")
        self.assertIn("budget_insufficient", statuses["batch-b"]["reason"])
        self.assertEqual(
            [r["status"] for r in verdict["batch_results"]],
            ["completed", "failed"])


class BatchRestartResumeTest(_BatchDriverHarness):
    """A VM restart kills the process mid-attempt: the durable batch
    state (A completed, B pending) is all that survives. Re-entering
    the same command resumes B only — A is never re-run, no new run
    id is minted for it, and the batch completes."""

    def test_vm_restart_mid_batch_resumes_only_pending_spec(self):
        phase1_attempts = []

        def _phase1(attempt_args):
            phase1_attempts.append(attempt_args)
            if len(phase1_attempts) == 1:
                state = hc._load_batch_state(TASK)
                by_id = hc._batch_state_statuses(state)
                by_id["batch-a"]["status"] = "completed"
                hc._save_batch_state(TASK, state)
                return {"results": [{"task_id": "batch-a",
                                     "status": "completed"}]}
            # The VM restart kills the process mid-attempt for B:
            # BaseException escapes the driver's transient handler,
            # exactly as a SIGKILL would (no verdict, state on disk
            # is what survives).
            raise KeyboardInterrupt("VM restart: process killed")

        with mock.patch.object(
                hc, "inspect",
                return_value={"cu_balance": 150.0, "rate": 14.0,
                              "sessions": []}), \
                mock.patch.object(hc, "_run_variant_inner",
                                  side_effect=_phase1):
            with self.assertRaises(KeyboardInterrupt):
                self._run()
        # The crash left A completed and B pending on disk.
        statuses = self._state_statuses()
        self.assertEqual(statuses["batch-a"]["status"], "completed")
        self.assertEqual(statuses["batch-b"]["status"], "pending")
        self.assertEqual(
            [s.task_id for s in phase1_attempts[0]._batch_specs],
            ["batch-a", "batch-b"])

        # Phase 2: a fresh process re-enters the same command.
        phase2_attempts = []

        def _phase2(attempt_args):
            phase2_attempts.append(attempt_args)
            state = hc._load_batch_state(TASK)
            by_id = hc._batch_state_statuses(state)
            by_id["batch-b"]["status"] = "completed"
            hc._save_batch_state(TASK, state)
            return {"results": [{"task_id": "batch-b",
                                 "status": "completed"}]}

        with mock.patch.object(
                hc, "inspect",
                return_value={"cu_balance": 150.0, "rate": 14.0,
                              "sessions": []}), \
                mock.patch.object(hc, "_run_variant_inner",
                                  side_effect=_phase2):
            verdict = self._run()
        self.assertTrue(verdict["delivered"])
        self.assertEqual(verdict["outcome"], "batch_completed")
        # Exactly one attempt in the resumed call, carrying B only:
        # A was never re-run.
        self.assertEqual(len(phase2_attempts), 1)
        self.assertEqual(
            [s.task_id for s in phase2_attempts[0]._batch_specs],
            ["batch-b"])
        statuses = self._state_statuses()
        self.assertEqual(statuses["batch-a"]["status"], "completed")
        self.assertEqual(statuses["batch-b"]["status"], "completed")
        self.assertEqual(
            [r["status"] for r in verdict["batch_results"]],
            ["completed", "completed"])


if __name__ == "__main__":
    unittest.main()

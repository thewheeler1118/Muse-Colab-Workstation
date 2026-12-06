"""v0.4.0 M040-2 tests: multi-spec batch execution + warm-pool fixes.

Task A — native same-session multi-spec batch: batch-spec loading and
resolution, 0-CU preflight, durable batch state, the deliver driver
(preflight refusal with zero allocations, completed-spec skip), and a
two-spec same-session run through the ChainHarness (one allocation,
one session, one ComfyUI, per-spec ledgers and manifests).

Task B — cross-command warm-pool claim fixes (REQ-06/07/08):
rebind_session_task atomic handover, _start_watchdog in-place retry,
the 14.9 CU cross-task fee gate removal (A overspent on A100, B still
claims on its own ledger), and the keep-warm TTL clamp to 3600 s.

Offline only (0 CU): all Colab CLI, Drive, and sleep calls are
mocked/injected. No GPU session is ever created live.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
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

OWNER = "owner-test-0001"
COMFY_REF = "61e524bdba7a4e193b45c2697f1af83c1beb86d6"
WARM_SID = "muse-h3-warm0001"
FUTURE = "2099-01-01T00:00:00Z"
FAKE_SHA256 = "a" * 64
FAKE_DRIVE_ID = "fake-drive-file-id-0000"


def _spec_dict(task_id, output_prefix, seed=42, frames=226, tail=48, **over):
    """A valid spec dict. animation_frames 226 + tail_card_frames 48
    gives total_frames 274 — the ChainHarness's canned VIDEO_READY
    output — so the batch chain test's worker states validate."""
    spec = {
        "task_id": task_id,
        "output_prefix": output_prefix,
        "ref_image_1": {"drive_file_id": FAKE_DRIVE_ID, "sha256": FAKE_SHA256},
        "prompt": "A short fake prompt for M040-2 testing only.",
        "seed": seed,
        "animation_frames": frames,
        "tail_card_frames": tail,
    }
    spec.update(over)
    return spec


def _write_spec(tmp: Path, name: str, **kwargs) -> Path:
    path = tmp / name
    path.write_text(json.dumps(_spec_dict(**kwargs)), encoding="utf-8")
    return path


def _job_ready(run_id, variant, frames=274, sha=None):
    """A canned VIDEO_READY worker state for one spec."""
    return {"run_id": run_id, "variant": variant, "stage": "VIDEO_READY",
            "output": {"file": f"/content/muse_h3/output/{variant}.mp4",
                       "frames": frames,
                       "sha256": sha or hashlib.sha256(b"fake-mp4").hexdigest(),
                       "seconds": frames / 24, "with_audio": True}}


# ---------------------------------------------------------------------------
# Task B-1: atomic watchdog handover (REQ-06)
# ---------------------------------------------------------------------------

class RebindSessionTaskTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.state_path = Path(self.tmp.name) / "managed_sessions.json"

    def _seed(self, session_id="sess-1", task_id="task-a",
              run_id="run-a", deadline="2099-01-01T00:00:00Z",
              status="active"):
        return hwd.record_session(
            session_id, "G4", run_id, deadline, path=self.state_path,
            production_task_id=task_id, status=status)

    def test_rebind_moves_task_run_and_deadline(self):
        self._seed()
        out = hwd.rebind_session_task(
            "sess-1", "task-b", "run-b", "2099-06-01T00:00:00Z",
            path=self.state_path)
        self.assertIsNotNone(out)
        self.assertEqual(out["production_task_id"], "task-b")
        self.assertEqual(out["run_id"], "run-b")
        self.assertEqual(out["deadline_utc"], "2099-06-01T00:00:00Z")
        self.assertEqual(out["version"], 2)
        self.assertIn("rebound_at_utc", out)
        # The record on disk moved too (a later reader sees B).
        again = hwd.rebind_session_task(
            "sess-1", "task-b", "run-b", "2099-06-01T00:00:00Z",
            path=self.state_path)
        self.assertEqual(again["production_task_id"], "task-b")

    def test_rebind_missing_record_returns_none(self):
        self.assertIsNone(hwd.rebind_session_task(
            "no-such-session", "task-b", "run-b", FUTURE,
            path=self.state_path))

    def test_rebind_stopped_record_returns_none(self):
        self._seed()
        hwd.mark_session_stopped("sess-1", hwd.SessionState.STOPPED,
                                 path=self.state_path)
        self.assertIsNone(hwd.rebind_session_task(
            "sess-1", "task-b", "run-b", FUTURE, path=self.state_path))

    def test_rebind_bad_deadline_raises(self):
        self._seed()
        with self.assertRaises(ValueError):
            hwd.rebind_session_task("sess-1", "task-b", "run-b",
                                    "not-a-date", path=self.state_path)
        with self.assertRaises(ValueError):
            hwd.rebind_session_task("sess-1", "", "run-b", FUTURE,
                                    path=self.state_path)


# ---------------------------------------------------------------------------
# Task B-3: TTL clamp logging (REQ-07)
# ---------------------------------------------------------------------------

class LogKeepWarmTtlDecisionTest(unittest.TestCase):
    def test_three_lines_name_requested_cap_effective(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with mock.patch.object(hc, "ROOT", root), \
                    mock.patch.object(hc, "record") as record:
                decision = hc.clamp_keep_warm_ttl(7200)
                buf = io.StringIO()
                with redirect_stdout(buf):
                    hc.log_keep_warm_ttl_decision(decision)
                out = buf.getvalue()
                self.assertIn("requested: 7200s", out)
                self.assertIn("cap: 3600s", out)
                self.assertIn("effective: 3600s", out)
                record.assert_called_once()
                event = record.call_args.args[0]
                self.assertEqual(event["event"], "keep_warm_ttl_clamped")
                self.assertEqual(event["requested_sec"], 7200)
                self.assertEqual(event["effective_sec"], 3600)

    def test_lifetime_clamp_reports_remaining_lifetime_cap(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with mock.patch.object(hc, "ROOT", root), \
                    mock.patch.object(hc, "record"):
                decision = hc.clamp_keep_warm_ttl(
                    1800, session_remaining_sec=900)
                buf = io.StringIO()
                with redirect_stdout(buf):
                    hc.log_keep_warm_ttl_decision(decision)
                out = buf.getvalue()
                self.assertIn("requested: 1800s", out)
                self.assertIn("cap: 900s", out)
                self.assertIn("effective: 900s", out)


class ResolveWarmClaimPolicyTest(unittest.TestCase):
    def test_default_is_attempt_anyway(self):
        self.assertEqual(hc.resolve_warm_claim_policy(None),
                         "attempt-anyway")
        self.assertEqual(
            hc.resolve_warm_claim_policy(SimpleNamespace()),
            "attempt-anyway")

    def test_explicit_policies_pass_through(self):
        for policy in ("strict", "attempt-anyway"):
            args = SimpleNamespace(warm_claim_policy=policy)
            self.assertEqual(hc.resolve_warm_claim_policy(args), policy)

    def test_unknown_policy_raises(self):
        with self.assertRaises(ValueError):
            hc.resolve_warm_claim_policy(
                SimpleNamespace(warm_claim_policy="dynamic"))


# ---------------------------------------------------------------------------
# Task B-1: watchdog readiness retry (REQ-06)
# ---------------------------------------------------------------------------

class StartWatchdogRetryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run_dir = Path(self.tmp.name) / "run"
        self.run_dir.mkdir()
        self.args = SimpleNamespace(production_task_id=TASK)
        self.recorded = []
        self.patches = [
            mock.patch.object(hc, "record",
                              side_effect=lambda e: self.recorded.append(e)),
        ]
        for p in self.patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(self.patches)])

    def _events(self, name):
        return [e for e in self.recorded if e.get("event") == name]

    def test_first_failure_retries_in_place_and_succeeds(self):
        proc1, proc2 = mock.Mock(), mock.Mock()
        proc1.poll.return_value = 1  # dead after the failed probe
        proc2.poll.return_value = None
        ready_path = self.run_dir / "watchdog_A_ready.json"
        ready_path.write_text("stale proof from the failed attempt",
                              encoding="utf-8")
        with mock.patch("subprocess.Popen",
                        side_effect=[proc1, proc2]) as popen, \
                mock.patch.object(
                    hc, "_wait_watchdog_ready",
                    side_effect=[RuntimeError("probe timed out"),
                                 {"session_id": "sess-1",
                                  "production_task_id": TASK}]):
            got = hc._start_watchdog(self.args, "sess-1", self.run_dir,
                                     "A")
        self.assertIs(got, proc2)
        self.assertEqual(popen.call_count, 2)
        # The stale readiness file was removed before the retry.
        self.assertFalse(ready_path.exists())
        self.assertEqual(len(self._events("watchdog_ready_retry")), 1)
        self.assertEqual(len(self._events("watchdog_ready")), 1)
        self.assertEqual(self._events("watchdog_ready")[0]["attempt"], 2)

    def test_two_failures_raise_and_record_both(self):
        proc = mock.Mock()
        proc.poll.return_value = 1
        with mock.patch("subprocess.Popen", return_value=proc), \
                mock.patch.object(
                    hc, "_wait_watchdog_ready",
                    side_effect=RuntimeError("probe timed out")):
            with self.assertRaises(RuntimeError):
                hc._start_watchdog(self.args, "sess-1", self.run_dir, "A")
        self.assertEqual(len(self._events("watchdog_ready_failed")), 2)
        self.assertEqual(len(self._events("watchdog_ready_retry")), 1)
        self.assertEqual(self._events("watchdog_ready"), [])


# ---------------------------------------------------------------------------
# Task B-2: the 14.9 CU cross-task fee gate is gone (REQ-08)
# ---------------------------------------------------------------------------

class WarmClaimA100OverspendTest(unittest.TestCase):
    """A spent past the old gate on A100; B still claims on its own ledger.

    The old gate (d) was session_spent_cu + estimated + 0.75 reserve
    <= 25.00 CU/session. At A100's 14 CU/h the warm-start estimate is
    1200 s * 14 / 3600 = 4.67 CU, so the old gate trips once A has
    spent ~19.6 CU — and with the old 2400 s cold-start estimate it
    tripped at ~14.9 CU (the task book's figure). A at 21.0 CU is past
    both trip points. Under the default attempt-anyway policy the
    claim is judged on B's own 30 CU ledger remainder + the live
    headroom + the session's remaining physical lifetime, and the
    override is audited.
    """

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
            run_id=RUN_ID, production_task_id=TASK, comfy_ref=COMFY_REF,
            cache_manifest=str(self.manifest_file), max_rate_cu_h=14.0,
            max_wall_sec=3600, keep_warm_ttl=0)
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
                                            "production_task_id": TASK,
                                            "run_id": RUN_ID}),
            mock.patch.object(hc, "record"),
        ]
        for p in self.patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(self.patches)])

    def _ledger(self, spent=0.0):
        return {"production_task_id": TASK, "project_budget_cu": 30.0,
                "hard_stop_balance_cu": 132.77,
                "max_observed_spent_cu": spent,
                "prior_task_unbilled_reserve_cu": 0.14}

    def _seed_warm(self, spent, rate_cu_h=14.0):
        self.registry.register_lease(
            WARM_SID, "h3-m4-prev-run", TASK, "A100_HIGH_MEM", FUTURE,
            25.0, OWNER, started_at_utc=None)
        return self.registry.mark_warm_idle(
            WARM_SID, warm_ttl_sec=300, warm_expires_at_utc=FUTURE,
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

    def test_a_spent_21_cu_on_a100_b_still_claims(self):
        self._seed_warm(spent=21.0, rate_cu_h=14.0)
        claim = self._claim(self._ledger(spent=0.0))
        self.assertIsNotNone(claim)
        self.assertEqual(claim["session"], WARM_SID)
        decisions = self._audit_decisions()
        self.assertTrue(any(
            d["detail"].get("decision") == "allowed"
            and d["detail"].get("decision_source") == "attempt-anyway_override"
            and d["detail"].get("session_spent_cu") == 21.0
            for d in decisions),
            f"no attempt-anyway override audit event in {decisions}")

    def test_strict_policy_still_refuses_the_same_session(self):
        self._seed_warm(spent=21.0, rate_cu_h=14.0)
        self.args.warm_claim_policy = "strict"
        claim = self._claim(self._ledger(spent=0.0))
        self.assertIsNone(claim)
        decisions = self._audit_decisions()
        self.assertTrue(any(
            d["detail"].get("decision") == "denied"
            and d["detail"].get("decision_source") == "strict_session_budget"
            for d in decisions),
            f"no strict refusal audit event in {decisions}")

    def test_b_own_ledger_exhausted_refuses_under_any_policy(self):
        self._seed_warm(spent=21.0, rate_cu_h=14.0)
        claim = self._claim(self._ledger(spent=29.5))
        self.assertIsNone(claim)


# ---------------------------------------------------------------------------
# Task A: batch loading, resolution, preflight, state
# ---------------------------------------------------------------------------

class LoadBatchSpecTest(unittest.TestCase):
    def test_path_items_resolve_relative_to_batch_file(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            spec_a = _write_spec(tmp, "a.json", task_id="batch-a",
                                 output_prefix="A", seed=1)
            spec_b = _write_spec(tmp, "b.json", task_id="batch-b",
                                 output_prefix="B", seed=2)
            batch = tmp / "batch.json"
            batch.write_text(json.dumps(["a.json", "b.json"]),
                             encoding="utf-8")
            specs = hc.load_batch_spec(batch)
            self.assertEqual([s.task_id for s in specs],
                             ["batch-a", "batch-b"])
            self.assertEqual([s.output_prefix for s in specs], ["A", "B"])

    def test_inline_spec_objects_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            batch = tmp / "batch.json"
            batch.write_text(json.dumps([
                _spec_dict("batch-a", "A", seed=1),
                _spec_dict("batch-b", "B", seed=2)]), encoding="utf-8")
            specs = hc.load_batch_spec(batch)
            self.assertEqual([s.task_id for s in specs],
                             ["batch-a", "batch-b"])

    def test_empty_list_missing_file_and_bad_item_raise(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            empty = tmp / "empty.json"
            empty.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                hc.load_batch_spec(empty)
            with self.assertRaises(ValueError):
                hc.load_batch_spec(tmp / "nope.json")
            bad = tmp / "bad.json"
            _write_spec(tmp, "a.json", task_id="batch-a",
                        output_prefix="A", seed=1)
            bad.write_text(json.dumps(["a.json", 42]), encoding="utf-8")
            with self.assertRaises(ValueError) as cm:
                hc.load_batch_spec(bad)
            self.assertIn("item 1", str(cm.exception))
            not_list = tmp / "not-list.json"
            not_list.write_text(json.dumps({"task_id": "x"}),
                                encoding="utf-8")
            with self.assertRaises(ValueError):
                hc.load_batch_spec(not_list)


class ResolveBatchSpecsTest(unittest.TestCase):
    def _args(self, **kw):
        base = {"task_spec": None, "batch_spec": None, "variant": None,
                "production_task_id": TASK}
        base.update(kw)
        return SimpleNamespace(**base)

    def test_repeated_task_spec_resolves_in_order(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            a = _write_spec(tmp, "a.json", task_id="batch-a",
                            output_prefix="A", seed=1)
            b = _write_spec(tmp, "b.json", task_id="batch-b",
                            output_prefix="B", seed=2)
            specs = hc.resolve_batch_specs(
                self._args(task_spec=[str(a), str(b)]))
            self.assertEqual([s.task_id for s in specs],
                             ["batch-a", "batch-b"])

    def test_duplicate_task_id_refused(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            a = _write_spec(tmp, "a.json", task_id="batch-a",
                            output_prefix="A", seed=1)
            b = _write_spec(tmp, "b.json", task_id="batch-a",
                            output_prefix="B", seed=2)
            with self.assertRaises(ValueError) as cm:
                hc.resolve_batch_specs(
                    self._args(task_spec=[str(a), str(b)]))
            self.assertIn("duplicate task_id", str(cm.exception))

    def test_two_sources_refused(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            a = _write_spec(tmp, "a.json", task_id="batch-a",
                            output_prefix="A", seed=1)
            batch = tmp / "batch.json"
            batch.write_text(json.dumps(["a.json"]), encoding="utf-8")
            with self.assertRaises(ValueError):
                hc.resolve_batch_specs(self._args(
                    task_spec=[str(a)], batch_spec=str(batch)))

    def test_batch_spec_wins_and_caches(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            a = _write_spec(tmp, "a.json", task_id="batch-a",
                            output_prefix="A", seed=1)
            batch = tmp / "batch.json"
            batch.write_text(json.dumps(["a.json"]), encoding="utf-8")
            args = self._args(batch_spec=str(batch))
            first = hc.resolve_batch_specs(args)
            second = hc.resolve_batch_specs(args)
            self.assertIs(first, second)
            self.assertEqual([s.task_id for s in first], ["batch-a"])


class PreflightBatchSpecsTest(unittest.TestCase):
    def _specs(self):
        return [TaskSpec.from_dict(_spec_dict("batch-a", "A", seed=1)),
                TaskSpec.from_dict(_spec_dict("batch-b", "B", seed=2))]

    def test_happy_path_returns_one_summary_per_spec(self):
        args = SimpleNamespace(workflow_api="workflow.json")
        with mock.patch.object(hc, "validate_comfy_workflow",
                              return_value={}), \
                mock.patch.object(hc, "_check_task_spec_refs",
                                  return_value={"ref_image_1": "ok"}):
            summaries = hc.preflight_batch_specs(args, self._specs())
        self.assertEqual([s["task_id"] for s in summaries],
                         ["batch-a", "batch-b"])
        self.assertEqual(summaries[0]["workflow"], "ok")

    def test_first_failing_spec_is_named(self):
        args = SimpleNamespace(workflow_api="workflow.json")
        specs = self._specs()

        def _refs(spec, drive=None):
            if spec.task_id == "batch-b":
                raise ValueError("ref_image_1 sha256 mismatch")
            return {}

        with mock.patch.object(hc, "validate_comfy_workflow",
                              return_value={}), \
                mock.patch.object(hc, "_check_task_spec_refs",
                                  side_effect=_refs):
            with self.assertRaises(ValueError) as cm:
                hc.preflight_batch_specs(args, specs)
        self.assertIn("batch-b", str(cm.exception))
        self.assertIn("sha256 mismatch", str(cm.exception))


class BatchStateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.specs = [TaskSpec.from_dict(_spec_dict("batch-a", "A", seed=1)),
                      TaskSpec.from_dict(_spec_dict("batch-b", "B", seed=2))]
        self.patch = mock.patch.object(hc, "ROOT", self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.record_patch = mock.patch.object(hc, "record")
        self.record_patch.start()
        self.addCleanup(self.record_patch.stop)

    def test_round_trip_and_status_update(self):
        state = hc._new_batch_state(TASK, self.specs)
        self.assertEqual(
            [s["status"] for s in state["specs"]], ["pending", "pending"])
        hc._save_batch_state(TASK, state)
        loaded = hc._load_batch_state(TASK)
        self.assertEqual(loaded["batch_id"], TASK)
        hc._update_batch_state(TASK, "batch-a", "completed", "run-a")
        loaded = hc._load_batch_state(TASK)
        by_id = hc._batch_state_statuses(loaded)
        self.assertEqual(by_id["batch-a"]["status"], "completed")
        self.assertEqual(by_id["batch-a"]["run_id"], "run-a")
        self.assertEqual(by_id["batch-b"]["status"], "pending")

    def test_missing_state_is_none_and_corrupt_state_is_none(self):
        self.assertIsNone(hc._load_batch_state(TASK))
        path = hc.batch_state_path(self.root, TASK)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{not json", encoding="utf-8")
        self.assertIsNone(hc._load_batch_state(TASK))
        # A corrupt state file never blocks re-entry.
        hc._update_batch_state(TASK, "batch-a", "completed", "run-a")

    def test_state_file_is_0600(self):
        import stat

        hc._save_batch_state(TASK, hc._new_batch_state(TASK, self.specs))
        mode = stat.S_IMODE(hc.batch_state_path(self.root, TASK).stat().st_mode)
        self.assertEqual(mode, 0o600)


# ---------------------------------------------------------------------------
# Task A: the deliver driver — preflight refusal, completed-spec skip
# ---------------------------------------------------------------------------

class DeliverBatchDriverTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.specs = [TaskSpec.from_dict(_spec_dict("batch-a", "A", seed=1)),
                      TaskSpec.from_dict(_spec_dict("batch-b", "B", seed=2))]
        self.args = SimpleNamespace(
            production_task_id=TASK, workflow_api="workflow.json",
            restore_local=False)
        self.patches = [
            mock.patch.object(hc, "ROOT", self.root),
            mock.patch.object(hc, "record"),
        ]
        for p in self.patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(self.patches)])

    def _run(self, max_attempts=2, queue_deadline=None):
        return hc._deliver_batch(self.args, self.specs, max_attempts,
                                 queue_deadline, 24.0, 600)

    def test_preflight_failure_is_deterministic_with_zero_allocations(self):
        # Any deterministic error in ANY spec refuses the whole batch
        # at 0 CU: allocate_managed_session must never be reached.
        with mock.patch.object(
                hc, "validate_comfy_workflow",
                side_effect=ValueError("workflow node missing")), \
                mock.patch.object(
                    hc, "allocate_managed_session",
                    side_effect=AssertionError("must not allocate")):
            verdict = self._run()
        self.assertFalse(verdict["delivered"])
        self.assertEqual(verdict["outcome"], "deterministic_error")
        self.assertIn("preflight failed", verdict["reason"])
        self.assertEqual(verdict["batch_task_ids"],
                         ["batch-a", "batch-b"])

    def test_completed_spec_is_skipped_and_batch_completes(self):
        # Both specs already TASK_COMPLETED with verified deliveries:
        # the driver skips both and completes without any GPU.
        completed = [{
            "production_task_id": "batch-a", "run_id": "run-a",
            "task_state": "TASK_COMPLETED",
            "created_at_utc": "2026-12-06T00:00:00Z",
        }, {
            "production_task_id": "batch-b", "run_id": "run-b",
            "task_state": "TASK_COMPLETED",
            "created_at_utc": "2026-12-06T00:00:00Z",
        }]

        def _task_runs(root, task_id):
            return [m for m in completed
                    if m["production_task_id"] == task_id]

        with mock.patch.object(hc, "validate_comfy_workflow",
                              return_value={}), \
                mock.patch.object(hc, "_check_task_spec_refs",
                                  return_value={}), \
                mock.patch.object(hc, "_task_runs",
                                  side_effect=_task_runs), \
                mock.patch.object(hc, "_verify_completed_delivery",
                                  return_value=("verified", {})), \
                mock.patch.object(
                    hc, "allocate_managed_session",
                    side_effect=AssertionError("must not allocate")):
            verdict = self._run()
        self.assertTrue(verdict["delivered"])
        self.assertEqual(verdict["outcome"], "batch_completed")
        self.assertEqual(
            [r["status"] for r in verdict["batch_results"]],
            ["skipped", "skipped"])
        state = hc._load_batch_state(TASK)
        self.assertEqual(
            [s["status"] for s in state["specs"]],
            ["skipped", "skipped"])

    def test_unverifiable_delivery_fails_only_that_spec(self):
        completed = [{
            "production_task_id": "batch-a", "run_id": "run-a",
            "task_state": "TASK_COMPLETED",
            "created_at_utc": "2026-12-06T00:00:00Z",
        }]

        def _task_runs(root, task_id):
            return [m for m in completed
                    if m["production_task_id"] == task_id]

        with mock.patch.object(hc, "validate_comfy_workflow",
                              return_value={}), \
                mock.patch.object(hc, "_check_task_spec_refs",
                                  return_value={}), \
                mock.patch.object(hc, "_task_runs",
                                  side_effect=_task_runs), \
                mock.patch.object(hc, "_verify_completed_delivery",
                                  return_value=("unverifiable",
                                                "Drive 500")):
            verdict = self._run(queue_deadline="2020-01-01T00:00:00Z")
        # batch-a failed on verification; batch-b is still pending but
        # the queue deadline is already past, so the batch times out
        # instead of allocating.
        self.assertFalse(verdict["delivered"])
        self.assertEqual(verdict["outcome"], "queue_timeout")
        state = hc._load_batch_state(TASK)
        by_id = hc._batch_state_statuses(state)
        self.assertEqual(by_id["batch-a"]["status"], "failed")
        self.assertEqual(by_id["batch-b"]["status"], "pending")


# ---------------------------------------------------------------------------
# Task A: two heterogeneous specs, one GPU session (ChainHarness)
# ---------------------------------------------------------------------------

class BatchSameSessionChainTest(unittest.TestCase):
    """Spec A (seed 1, 274 frames) cold-starts the session; spec B
    (seed 2, 274 frames, different refs) is injected through the warm
    stage-2 dispatch on the SAME session — same session id, same
    ComfyUI, no second allocation — and each spec archives inline
    with its own ledger binding and its own RunManifest."""

    RUN_B = "h3-20261206T000000Z-batchb1"

    def setUp(self):
        self.h = ChainHarness(self)
        self.addCleanup(self.h.close)
        self.spec_a = _write_spec(self.h.root, "spec_a.json",
                                  task_id="batch-task-a", output_prefix="A",
                                  seed=1)
        self.spec_b = _write_spec(self.h.root, "spec_b.json",
                                  task_id="batch-task-b", output_prefix="B",
                                  seed=2)
        # The harness seeds only the first run's local MP4 (RUN_ID /
        # A.mp4); the inline archive re-validates the local file, so
        # seed B's the same way or the second spec lands in
        # awaiting_archive for a missing file.
        b_mp4 = self.h.out_root / self.RUN_B / "B.mp4"
        b_mp4.parent.mkdir(parents=True, exist_ok=True)
        b_mp4.write_bytes(b"fake-mp4")
        # The job probes must answer with each spec's own run_id and
        # output prefix, or wait_for_worker refuses the state as
        # belonging to another run.
        sha = self.h.sha
        self.h.job_probe_states = [
            _job_ready(RUN_ID, "A", sha=sha),
            _job_ready(self.RUN_B, "B", sha=sha),
        ]
        # Record which ledger path initialize_project_budget sees per
        # call: _authorise_spec_run rebinds LEDGER_PATH to the spec's
        # own ledger before calling it.
        self.ledger_paths_seen = []
        real_init = hc.initialize_project_budget

        def _spy_init(run_id, **kw):
            self.ledger_paths_seen.append((run_id, str(hc.LEDGER_PATH)))
            return real_init(run_id, **kw)

        self.h._po(hc, "initialize_project_budget", side_effect=_spy_init)

    def test_two_specs_share_one_session(self):
        args = _run_args(
            task_spec=[str(self.spec_a), str(self.spec_b)],
            variant=None,
            _batch_run_ids={"batch-task-a": RUN_ID,
                            "batch-task-b": self.RUN_B},
            keep_warm_ttl=0)
        res = hc.run_variant(args)
        self.assertEqual(res["batch_id"], TASK)
        self.assertEqual([r["status"] for r in res["results"]],
                         ["completed", "completed"])
        self.assertEqual([r["task_id"] for r in res["results"]],
                         ["batch-task-a", "batch-task-b"])
        self.assertTrue(res["stop_ok"])
        self.assertFalse(res["warm_pooled"])
        # Exactly ONE GPU allocation for the whole batch.
        self.assertEqual(len(self.h.allocate_ids), 1)
        sid = self.h.allocate_ids[0]
        self.assertEqual(res["session"], sid)
        # Both specs downloaded on that same session.
        self.assertEqual([c[0] for c in self.h.download_calls],
                         [sid, sid])
        # Both specs archived inline (local -> Drive) before the
        # session stopped.
        self.assertEqual([c[0] for c in self.h.archive_calls],
                         ["A", "B"])
        # Each spec's task.json was injected on the session: the warm
        # stage-2 bundle for B carries B's spec.
        task_json = json.loads(
            (self.h.runs_root / f"task_{sid}.json").read_text(
                encoding="utf-8"))
        self.assertEqual(task_json["task_spec"]["task_id"],
                         "batch-task-b")
        self.assertEqual(task_json["task_spec"]["seed"], 2)
        # Per-spec ledger binding: the budget call for each run saw
        # that spec's own ledger path, never the batch id's.
        by_run = dict(self.ledger_paths_seen)
        self.assertIn(RUN_ID, by_run)
        self.assertIn(self.RUN_B, by_run)
        self.assertIn("batch-task-a", by_run[RUN_ID])
        self.assertIn("batch-task-b", by_run[self.RUN_B])
        self.assertNotEqual(by_run[RUN_ID], by_run[self.RUN_B])
        # Per-spec manifests: both TASK_COMPLETED, each naming its own
        # spec and the shared session.
        for run_id, task_id in ((RUN_ID, "batch-task-a"),
                                (self.RUN_B, "batch-task-b")):
            manifest = rm.load_run_manifest(self.h.root, run_id)
            self.assertEqual(manifest["task_state"], "TASK_COMPLETED")
            self.assertEqual(manifest["session_state"], "STOPPED")
            self.assertEqual(manifest["session_id"], sid)
            self.assertEqual(manifest["production_task_id"], task_id)
        # Durable batch state: both completed, so a VM restart
        # re-entering the same command skips both.
        state = hc._load_batch_state(TASK)
        self.assertEqual(
            [s["status"] for s in state["specs"]],
            ["completed", "completed"])
        # No backward-move ANOMALY: the inline DRIVE_VERIFIED archive
        # must not be followed by a refused GPU_STOP_CONFIRMED write
        # on the last spec's manifest.
        self.assertNotIn("refused backward move", self.h.audit_jsonl_text())


# ---------------------------------------------------------------------------
# Shared run-id generators: uniqueness at queue wave rates
# (follow-up fix for the ac0503e main-CI failure)
# ---------------------------------------------------------------------------

class FreshRunIdUniquenessTest(unittest.TestCase):
    """Both run-id generators must stay unique at the wave rates the
    queue test produces (~7000-8000 ids inside a few second-stamps:
    mocked sleep compresses thousands of waves into ~8 stamps).

    With the old 24-bit suffix the M040-1 restart test failed main CI
    twice in a row (6720 != 6721, then 7935 != 7936 — exactly one
    duplicate each; Monte Carlo gives a 15-36% collision chance per
    run at those rates). The batch path derives its per-spec run ids
    from _fresh_run_id too, so the same entropy is M040-2-relevant.
    20,000 ids per generator is ~3x the CI wave count; at 48 bits the
    collision expectation is ~1e-6, so a failure here means the
    entropy regressed, not bad luck.
    """

    def test_fresh_run_id_unique_at_queue_rates(self):
        import re

        ids = [hc._fresh_run_id() for _ in range(20000)]
        self.assertEqual(len(set(ids)), len(ids))
        for rid in ids[:100]:
            self.assertRegex(rid, r"^h3-\d{8}T\d{6}Z-[0-9a-f]{12}$")

    def test_create_run_id_unique_at_queue_rates(self):
        import re

        ids = [hc.create_run_id() for _ in range(20000)]
        self.assertEqual(len(set(ids)), len(ids))
        for rid in ids[:100]:
            self.assertRegex(rid, r"^h3-\d{8}T\d{6}Z-[0-9a-f]{12}$")


if __name__ == "__main__":
    unittest.main()

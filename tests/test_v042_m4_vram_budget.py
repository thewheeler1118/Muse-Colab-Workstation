"""v0.4.2 M042-4 tests: same-batch VRAM keep-alive TTLs, budget param
passthrough (wrapper + Muse adapter), batch ledger mis-write fix,
per-spec net-cost fields, and wrapped allocation-error classification.

Offline only (0 CU): all Colab CLI, Drive, and sleep calls are
mocked/injected. No GPU session is ever created live.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import h3_controller as hc  # noqa: E402
import h3_budget  # noqa: E402
from tests.test_fault_injection import (  # noqa: E402
    ChainHarness,
    RUN_ID,
    TASK,
    _args as _run_args,
)
from tests.test_v040_m2_batch_warm import _spec_dict, _write_spec  # noqa: E402

sys.path.insert(0, str(ROOT / "adapters"))
from muse.adapter import Authorization, to_wrapper_args  # noqa: E402

WRAPPER = ROOT / "scripts" / "run_h3_task.sh"


class KeepWarmTtlTest(unittest.TestCase):
    def test_intermediate_specs_get_300_floor(self):
        self.assertEqual(hc._batch_keep_warm_ttl_for_spec(
            SimpleNamespace(keep_warm_ttl=0), 0, 3), 300)
        self.assertEqual(hc._batch_keep_warm_ttl_for_spec(
            SimpleNamespace(keep_warm_ttl=0), 1, 3), 300)

    def test_last_spec_keeps_user_value(self):
        self.assertEqual(hc._batch_keep_warm_ttl_for_spec(
            SimpleNamespace(keep_warm_ttl=0), 2, 3), 0)
        self.assertEqual(hc._batch_keep_warm_ttl_for_spec(
            SimpleNamespace(keep_warm_ttl=600), 1, 2), 600)

    def test_user_value_above_floor_wins(self):
        self.assertEqual(hc._batch_keep_warm_ttl_for_spec(
            SimpleNamespace(keep_warm_ttl=600), 0, 2), 600)

    def test_single_spec_keeps_user_value(self):
        self.assertEqual(hc._batch_keep_warm_ttl_for_spec(
            SimpleNamespace(keep_warm_ttl=0), 0, 1), 0)
        self.assertEqual(hc._batch_keep_warm_ttl_for_spec(
            SimpleNamespace(keep_warm_ttl=120), 0, 2), 300)


class ChainVramAndPerSpecCostTest(unittest.TestCase):
    """3-spec chain with mocked _execute_spec_on_session: the injected
    task.json TTLs are [300, 300, 0] at user TTL 0, and each completed
    result carries its spec_observed_delta_cu."""

    def setUp(self):
        self.h = ChainHarness(self)
        self.addCleanup(self.h.close)
        self.spec_a = _write_spec(self.h.root, "spec_a.json",
                                  task_id="batch-task-a", output_prefix="A",
                                  seed=1)
        self.spec_b = _write_spec(self.h.root, "spec_b.json",
                                  task_id="batch-task-b", output_prefix="B",
                                  seed=2)
        self.spec_c = _write_spec(self.h.root, "spec_c.json",
                                  task_id="batch-task-c", output_prefix="C",
                                  seed=3)
        self.run_b = "h3-20261206T000000Z-batchb3"
        self.run_c = "h3-20261206T000000Z-batchc3"
        for run_id, prefix in ((self.run_b, "B"), (self.run_c, "C")):
            mp4 = self.h.out_root / run_id / f"{prefix}.mp4"
            mp4.parent.mkdir(parents=True, exist_ok=True)
            mp4.write_bytes(b"fake-mp4")
        self.task_jsons = {}

        def _spy_bootstrap(*a, **kw):
            out = self._real_bootstrap(*a, **kw)
            return out

    def test_ttls_and_per_spec_deltas(self):
        # Snapshot the task.json the controller injects per dispatch:
        # wrap the real dispatchers and read RUNS/task_<session>.json
        # after each call (the warm stage-2 bundle overwrites it).
        seen_ttls = []
        real_boot = hc._run_bootstrap
        real_boot_bundled = hc._run_bootstrap_bundled
        real_warm = hc._dispatch_warm_stage2

        def _wrap_boot(*a, **kw):
            out = real_boot(*a, **kw)
            p = self.h.runs_root / f"task_{a[1]}.json"
            if p.is_file():
                seen_ttls.append(json.loads(p.read_text(
                    encoding="utf-8")).get("keep_warm_ttl_sec"))
            return out

        def _wrap_bundled(*a, **kw):
            out = real_boot_bundled(*a, **kw)
            p = self.h.runs_root / f"task_{a[1]}.json"
            if p.is_file():
                seen_ttls.append(json.loads(p.read_text(
                    encoding="utf-8")).get("keep_warm_ttl_sec"))
            return out

        def _wrap_warm(*a, **kw):
            out = real_warm(*a, **kw)
            p = self.h.runs_root / f"task_{a[1]}.json"
            if p.is_file():
                seen_ttls.append(json.loads(p.read_text(
                    encoding="utf-8")).get("keep_warm_ttl_sec"))
            return out

        balances = {"batch-task-a": 148.0, "batch-task-b": 146.5,
                    "batch-task-c": 144.0}

        def _fake_execute(spec_args, spec, session, run_dir, boot,
                          budget_sec, start, ledger, ledger_path,
                          gpu_info, attempts):
            run_id = {"batch-task-a": RUN_ID, "batch-task-b": self.run_b,
                      "batch-task-c": self.run_c}[spec.task_id]
            return {"video": {"path": str(
                self.h.out_root / run_id / f"{spec.output_prefix}.mp4"),
                "sha256": self.h.sha, "frame_count": 274,
                "width": 1080, "height": 1920, "fps": 24.0},
                "live_balance_cu": balances[spec.task_id],
                "session": session}

        with mock.patch.object(hc, "_run_bootstrap",
                               side_effect=_wrap_boot), \
             mock.patch.object(hc, "_run_bootstrap_bundled",
                               side_effect=_wrap_bundled), \
             mock.patch.object(hc, "_dispatch_warm_stage2",
                               side_effect=_wrap_warm), \
             mock.patch.object(hc, "_execute_spec_on_session",
                               side_effect=_fake_execute):
            args = _run_args(
                task_spec=[str(self.spec_a), str(self.spec_b),
                           str(self.spec_c)],
                variant=None,
                _batch_run_ids={"batch-task-a": RUN_ID,
                                "batch-task-b": self.run_b,
                                "batch-task-c": self.run_c},
                keep_warm_ttl=0)
            res = hc.run_variant(args)
        self.assertEqual([r["status"] for r in res["results"]],
                         ["completed", "completed", "completed"])
        # First N-1 specs keep VRAM warm (300 s floor); the last spec
        # keeps the user value 0. The cold start writes task.json
        # twice (bundled bootstrap, then bootstrap), so spec A appears
        # twice — both 300.
        self.assertEqual(seen_ttls, [300, 300, 300, 0])
        # Per-spec observed deltas: A spent exactly 150.0 - 148.0.
        by_task = {r["task_id"]: r for r in res["results"]}
        self.assertEqual(by_task["batch-task-a"]["spec_observed_delta_cu"],
                         2.0)
        for task_id in ("batch-task-b", "batch-task-c"):
            delta = by_task[task_id].get("spec_observed_delta_cu")
            self.assertIsInstance(delta, float)
            self.assertGreaterEqual(delta, 0.0)


class ReconcileLedgerPathTest(unittest.TestCase):
    """M042-4.3: the cold-path reconcile in batch mode writes the
    spec-0 ledger, never a fake batch-id ledger."""

    def setUp(self):
        self.h = ChainHarness(self)
        self.addCleanup(self.h.close)
        self.spec_a = _write_spec(self.h.root, "spec_a.json",
                                  task_id="batch-task-a", output_prefix="A",
                                  seed=1)
        self.spec_b = _write_spec(self.h.root, "spec_b.json",
                                  task_id="batch-task-b", output_prefix="B",
                                  seed=2)
        self.run_b = "h3-20261206T000000Z-batchb4"
        b_mp4 = self.h.out_root / self.run_b / "B.mp4"
        b_mp4.parent.mkdir(parents=True, exist_ok=True)
        b_mp4.write_bytes(b"fake-mp4")
        self.reconcile_paths = []
        real_reconcile = hc.reconcile_budget

        def _recording(ledger, balance, path=None, **kw):
            self.reconcile_paths.append(str(path) if path else None)
            return real_reconcile(ledger, balance, path, **kw)

        self.h._po(hc, "reconcile_budget", side_effect=_recording)

    def test_cold_path_reconcile_uses_spec_ledger(self):
        with mock.patch.object(hc, "_execute_spec_on_session",
                               side_effect=lambda *a, **kw: {
                                   "video": {"path": str(
                                       self.h.out_root / RUN_ID / "A.mp4"),
                                       "sha256": self.h.sha,
                                       "frame_count": 274,
                                       "width": 1080, "height": 1920,
                                       "fps": 24.0},
                                   "live_balance_cu": 148.0,
                                   "session": a[2]}):
            args = _run_args(
                task_spec=[str(self.spec_a), str(self.spec_b)],
                variant=None,
                _batch_run_ids={"batch-task-a": RUN_ID,
                                "batch-task-b": self.run_b},
                keep_warm_ttl=0)
            res = hc.run_variant(args)
        self.assertEqual([r["status"] for r in res["results"]],
                         ["completed", "completed"])
        # Every reconcile call named a per-spec ledger path; none
        # named the batch id. The batch-id ledger is the harness's own
        # seeded fixture: the run may add queue-deadline bookkeeping
        # to it, but no spend is ever recorded against it (the cold
        # path no longer mis-writes the batch ledger as spec A).
        self.assertTrue(self.reconcile_paths)
        for path in self.reconcile_paths:
            self.assertIsNotNone(path)
            self.assertIn("batch-task-", path)
            self.assertNotIn(TASK, path)
        batch_ledger = json.loads((self.h.root / "model_cache"
                                   / f"h3_production_budget_{TASK}.json"
                                   ).read_text(encoding="utf-8"))
        self.assertEqual(batch_ledger["max_observed_spent_cu"], 0.0)
        self.assertEqual(batch_ledger["run_ids"], [RUN_ID])
        self.assertEqual(batch_ledger["hard_stop_balance_cu"], 132.77)


class WrappedAllocationErrorTest(unittest.TestCase):
    def test_paren_token_extraction(self):
        self.assertEqual(
            h3_budget.classify_wrapped_allocation_error(
                "GPU allocation failed (G4, CAPACITY_TRANSIENT): 503"),
            "CAPACITY_TRANSIENT")
        self.assertEqual(
            h3_budget.classify_wrapped_allocation_error(
                "GPU allocation failed (A100_HIGH_MEM, QUOTA_EXCEEDED): 403"),
            "QUOTA_EXCEEDED")

    def test_exhausted_rounds_tail_stripped(self):
        self.assertEqual(
            h3_budget.classify_wrapped_allocation_error(
                "GPU allocation failed (G4, CAPACITY_TRANSIENT): 503 Service "
                "Unavailable; exhausted 3 round(s)"),
            "CAPACITY_TRANSIENT")
        self.assertEqual(
            h3_budget.classify_wrapped_allocation_error(
                "GPU allocation failed: connection reset by peer; "
                "exhausted 2 round(s)"),
            "TRANSPORT_TRANSIENT")

    def test_plain_messages(self):
        self.assertEqual(
            h3_budget.classify_wrapped_allocation_error(
                "something completely unknown"),
            "UNKNOWN_FATAL")
        self.assertEqual(
            h3_budget.classify_wrapped_allocation_error(
                "quota exceeded for this project"),
            "QUOTA_EXCEEDED")


class WrapperBudgetFlagsTest(unittest.TestCase):
    """run_h3_task.sh budget flags, via the fake-venv-layout pattern
    from tests/test_run_h3_task_script.py: a temp repo root whose
    .venv/bin/python is a shell script recording the controller argv."""

    FAKE_PY = """#!/bin/sh
if [ "$1" = "-c" ]; then exit 0; fi
echo "$@" >> "{argv}"
"""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.fake_root = Path(self.td.name) / "repo"
        (self.fake_root / "scripts").mkdir(parents=True)
        import shutil  # noqa: PLC0415

        shutil.copy(WRAPPER, self.fake_root / "scripts" / "run_h3_task.sh")
        bin_dir = self.fake_root / ".venv" / "bin"
        bin_dir.mkdir(parents=True)
        fake_py = bin_dir / "python"
        fake_py.write_text(self.FAKE_PY.format(
            argv=self.fake_root / "argv.txt"), encoding="utf-8")
        fake_py.chmod(0o755)
        colab = bin_dir / "colab"
        colab.write_text("#!/bin/sh\necho Version: 0.7.5\n",
                         encoding="utf-8")
        colab.chmod(0o755)

    def _run(self, *extra):
        cmd = ["bash", str(self.fake_root / "scripts" / "run_h3_task.sh"),
               "--confirm-live", "--deliver",
               "--production-task-id", "wrap-task",
               "--task-spec", "/nonexistent/spec.json",
               "--run-id", "h3-20261209T000000Z-wrap01",
               "--authorize-new-task", *extra]
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=60, cwd=str(self.fake_root))
        argv_file = self.fake_root / "argv.txt"
        argv = argv_file.read_text(encoding="utf-8") if argv_file.is_file() \
            else ""
        return proc, argv

    def test_forwards_both_budgets(self):
        proc, argv = self._run("--project-budget-cu", "40",
                               "--per-session-budget-cu", "35")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--project-budget-cu 40", argv)
        self.assertIn("--per-session-budget-cu 35", argv)

    def test_single_flag_forwards_alone(self):
        proc, argv = self._run("--project-budget-cu", "40")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--project-budget-cu 40", argv)
        self.assertNotIn("--per-session-budget-cu", argv)

    def test_refuses_zero_negative_nonnumeric_and_inverted(self):
        for extra in (("--project-budget-cu", "0"),
                      ("--project-budget-cu", "-5"),
                      ("--project-budget-cu", "abc"),
                      ("--per-session-budget-cu", "0"),
                      ("--project-budget-cu", "30",
                       "--per-session-budget-cu", "35")):
            proc, _ = self._run(*extra)
            self.assertNotEqual(proc.returncode, 0, extra)
            self.assertIn("REFUSED", proc.stderr)


class AdapterBudgetFieldsTest(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.spec_path = Path(self.td.name) / "spec.json"
        self.spec_path.write_text(json.dumps({
            "task_id": "adapter-task", "output_prefix": "A",
            "ref_image_1": {"drive_file_id": "fake-drive-ref-1",
                            "sha256": "a" * 64},
            "prompt": "adapter test", "seed": 1}), encoding="utf-8")

    def _auth(self, **over):
        kw = {"confirm_live": True, "production_task_id": "adapter-task"}
        kw.update(over)
        return Authorization(**kw)

    def _args(self, auth):
        return to_wrapper_args(auth, str(self.spec_path))

    def test_maps_both_budgets(self):
        args = self._args(self._auth(project_budget_cu=40.0,
                                     per_session_budget_cu=35.0))
        self.assertIn("--project-budget-cu", args)
        self.assertIn("40.0", args)
        self.assertIn("--per-session-budget-cu", args)
        self.assertIn("35.0", args)

    def test_none_omits_both_flags(self):
        args = self._args(self._auth())
        self.assertNotIn("--project-budget-cu", args)
        self.assertNotIn("--per-session-budget-cu", args)

    def test_rejects_bad_values(self):
        for bad in (True, "40", float("nan"), float("inf"), 0, -1.0):
            with self.assertRaises(ValueError, msg=f"project={bad!r}"):
                self._auth(project_budget_cu=bad)
            with self.assertRaises(ValueError, msg=f"per-session={bad!r}"):
                self._auth(per_session_budget_cu=bad)

    def test_rejects_per_session_above_project(self):
        with self.assertRaises(ValueError):
            self._auth(project_budget_cu=30.0, per_session_budget_cu=35.0)


if __name__ == "__main__":
    unittest.main()

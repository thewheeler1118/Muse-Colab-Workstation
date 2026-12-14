"""v0.4.3 M043-3 tests: probe_actual_gpu transient retries and the
PRE_WORKER_INFRA_FAILED attempt exemption (max 2 per task).

Offline only (0 CU): exec/sleep mocked, manifests in a temp root.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import h3_controller as hc  # noqa: E402
import h3_run_manifest as rm  # noqa: E402
from h3_gpu_lease_registry import LeaseRegistry  # noqa: E402

A100_OK = {"stdout": "NVIDIA A100 80GB PCIe, 81920", "stderr": ""}


class ProbeRetryTest(unittest.TestCase):
    def setUp(self):
        self.records = []
        self.sleeps = []
        for p in (
            mock.patch.object(hc, "record",
                              side_effect=self.records.append),
            mock.patch.object(hc.time, "sleep",
                              side_effect=self.sleeps.append),
        ):
            p.start()
        self.addCleanup(mock.patch.stopall)

    def test_transient_channel_errors_retry_then_succeed(self):
        # Non-ReadTimeout channel error, then empty output
        # (incomplete evidence), then a healthy probe.
        with mock.patch.object(hc, "exec_script", side_effect=[
                RuntimeError("exec channel reset by peer"),
                {"stdout": "", "stderr": ""},
                A100_OK]) as exec_mock:
            info = hc.probe_actual_gpu("sess-1", "A100_HIGH_MEM")
        self.assertEqual(info["gpu"], "A100_HIGH_MEM")
        self.assertEqual(exec_mock.call_count, 3)
        self.assertEqual(self.sleeps, [10, 15])
        retries = [r for r in self.records
                   if r.get("event") == "gpu_probe_transient_retry"]
        self.assertEqual(len(retries), 2)

    def test_deterministic_hardware_mismatch_never_retried(self):
        with mock.patch.object(hc, "exec_script", return_value={
                "stdout": "Tesla T4, 15360", "stderr": ""}) as exec_mock:
            with self.assertRaises(RuntimeError) as ctx:
                hc.probe_actual_gpu("sess-1", "A100_HIGH_MEM")
        self.assertIn("hardware mismatch", str(ctx.exception))
        self.assertEqual(exec_mock.call_count, 1)
        self.assertEqual(self.sleeps, [])

    def test_deterministic_vram_insufficient_never_retried(self):
        with mock.patch.object(hc, "exec_script", return_value={
                "stdout": "NVIDIA A100 80GB PCIe, 40960",
                "stderr": ""}) as exec_mock:
            with self.assertRaises(RuntimeError) as ctx:
                hc.probe_actual_gpu("sess-1", "A100_HIGH_MEM")
        self.assertIn("VRAM insufficient", str(ctx.exception))
        self.assertEqual(exec_mock.call_count, 1)

    def test_four_attempts_then_raise(self):
        with mock.patch.object(
                hc, "exec_script",
                side_effect=RuntimeError("channel dead")) as exec_mock:
            with self.assertRaises(RuntimeError) as ctx:
                hc.probe_actual_gpu("sess-1", "G4")
        self.assertIn("after 4 attempts", str(ctx.exception))
        self.assertEqual(exec_mock.call_count, 4)
        self.assertEqual(self.sleeps, [10, 15, 25])


class PreWorkerExemptionTest(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.root = Path(self.td.name)
        (self.root / "model_cache").mkdir(parents=True)
        registry = LeaseRegistry(
            path=self.root / "model_cache" / "leases.json", mirror=None)
        for p in (
            mock.patch.object(hc, "ROOT", self.root),
            mock.patch.object(hc, "_lease_registry",
                              return_value=registry),
        ):
            p.start()
        self.addCleanup(mock.patch.stopall)

    def _run_at_gpu_allocated(self, task, run_id, exempt=False):
        rm.create_run_manifest(self.root, task, run_id, variant="A",
                               budget={})
        rm.update_run(self.root, run_id, session_id=f"sess-{run_id}",
                      session_state="STOPPED", task_state="FAILED",
                      last_verified_stage="GPU_ALLOCATED")
        if exempt:
            rm.record_audit_event(self.root, run_id,
                                  "PRE_WORKER_INFRA_FAILED",
                                  {"session": f"sess-{run_id}"})

    def test_one_exempt_run_counts_zero(self):
        self._run_at_gpu_allocated("task-a", "h3-run-1", exempt=True)
        self.assertEqual(hc._attempts_used("task-a"), 0)

    def test_exemption_capped_at_two(self):
        self.assertEqual(hc.MAX_PRE_WORKER_INFRA_EXEMPTIONS, 2)
        for i in (1, 2, 3):
            self._run_at_gpu_allocated("task-a", f"h3-run-{i}",
                                       exempt=True)
        # Third early death counts normally.
        self.assertEqual(hc._attempts_used("task-a"), 1)

    def test_unmarked_gpu_run_still_counts(self):
        self._run_at_gpu_allocated("task-a", "h3-run-1", exempt=True)
        self._run_at_gpu_allocated("task-a", "h3-run-2", exempt=False)
        self.assertEqual(hc._attempts_used("task-a"), 1)


if __name__ == "__main__":
    unittest.main()

"""v0.4.3 M043-2 tests: batch-aware resume warm handoff across a
host restart, fail-closed preservation, orphan-warm fallback, and
resume watchdog re-arm.

Offline only (0 CU): every Colab/Drive boundary mocked; lease and
manifest state in a temp root.
"""

from __future__ import annotations

import datetime
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import h3_controller as hc  # noqa: E402
import h3_run_manifest as rm  # noqa: E402
import h3_session_watchdog as hwd  # noqa: E402
import h3_video_qa as vqa  # noqa: E402
from h3_gpu_lease_registry import LeaseRegistry  # noqa: E402
from h3_session_watchdog import SessionState  # noqa: E402
from h3_task_spec import TaskSpec  # noqa: E402

FAKE_SHA = "a" * 64
FUTURE = "2099-01-01T00:00:00Z"
SID = "muse-h3-v043warm01"
OWNER = "owner-test-0001"


def _spec(task_id, prefix, frames=294, seed=1):
    return TaskSpec.from_dict({
        "task_id": task_id, "output_prefix": prefix,
        "ref_image_1": {"drive_file_id": "EXAMPLE_REF_1",
                        "sha256": FAKE_SHA},
        "prompt": "M043-2 test spec", "seed": seed,
        "animation_frames": frames, "tail_card_frames": 0,
    })


def _utc(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


class ResumeFinishPreserveTest(unittest.TestCase):
    """Spec A finished during the host restart; resume archives it
    online and parks the healthy session warm for B/Full."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.root = Path(self.td.name)
        for sub in ("runs", "output", "logs", "model_cache"):
            (self.root / sub).mkdir(parents=True)
        self.registry = LeaseRegistry(
            path=self.root / "model_cache" / "leases.json", mirror=None)
        self.started = _utc(datetime.datetime.now(
            datetime.timezone.utc) - datetime.timedelta(seconds=3600))
        self.registry.register_lease(
            SID, "h3-run-a", "task-a", "A100_HIGH_MEM", FUTURE, 25.0,
            OWNER, started_at_utc=self.started,
            comfy_ref="c" * 40, model_manifest_sha256="b" * 64,
            rate_cu_h=13.1)
        # Lease must read ACTIVE for mark_warm_idle.
        lease = self.registry.list_leases()[0]
        self.assertEqual(lease["session_id"], SID)
        self._force_lease_active()
        rm.create_run_manifest(self.root, "task-a", "h3-run-a",
                               variant="A", budget={})
        rm.update_run(self.root, "h3-run-a", session_id=SID,
                      session_state="ACTIVE", task_state="GPU_ALLOCATED",
                      last_verified_stage="GPU_ALLOCATED")
        rm.update_run(self.root, "h3-run-a", task_state="WORKER_STARTED",
                      last_verified_stage="WORKER_STARTED")
        rm.update_run(self.root, "h3-run-a",
                      task_state="INFERENCE_COMPLETED",
                      last_verified_stage="INFERENCE_COMPLETED")
        mp4 = self.root / "output" / "h3-run-a" / "A.mp4"
        mp4.parent.mkdir(parents=True, exist_ok=True)
        mp4.write_bytes(b"fake-mp4")
        self.records = []
        self.stop = mock.Mock(return_value={
            "session": SID, "stopped_confirmed": True,
            "state": "STOPPED", "record_marked": True})
        self.health_ok = True
        patches = [
            mock.patch.object(hc, "ROOT", self.root),
            mock.patch.object(hc, "OUTPUT_ROOT", self.root / "output"),
            mock.patch.object(hc, "RUNS", self.root / "runs"),
            mock.patch.object(hc, "_lease_registry",
                              return_value=self.registry),
            mock.patch.object(hc, "record",
                              side_effect=self.records.append),
            mock.patch.object(hc, "check_job_done_info",
                              return_value={"frames": 294}),
            mock.patch.object(hc, "check_remote_output",
                              return_value=None),
            mock.patch.object(hc, "exec_script",
                              side_effect=self._exec),
            mock.patch.object(hc, "_inspect_live", return_value={
                "cu_balance": 260.0, "rate": 13.1}),
            mock.patch.object(
                hc, "deliver_variant_to_drive_idempotent",
                return_value={"drive_file_id": "EXAMPLE_FILE",
                              "drive_output_folder_id": "EXAMPLE_FOLDER",
                              "state": "DELIVERED"}),
            mock.patch.object(hc, "stop_and_verify_session", self.stop),
            mock.patch.object(hc, "_managed_record", return_value={
                "session_id": SID, "status": "active",
                "started_at_utc": self.started}),
            mock.patch.object(vqa, "validate_final_video", return_value={
                "sha256": FAKE_SHA, "frame_count": 294}),
            mock.patch.object(hwd, "query_session_state",
                              return_value=SessionState.ACTIVE),
            mock.patch.object(hwd, "ensure_active_managed_record",
                              return_value={"session_id": SID,
                                            "status": "active"}),
            mock.patch.object(hwd, "update_session_deadline",
                              return_value={"session_id": SID}),
        ]
        for p in patches:
            p.start()
        self.addCleanup(mock.patch.stopall)
        self.manifest = rm.load_run_manifest(self.root, "h3-run-a")
        self.args = SimpleNamespace(
            run_id="h3-run-a", production_task_id="task-a",
            comfy_ref="c" * 40, cache_manifest="/nonexistent/m.json")

    def _force_lease_active(self):
        # register_lease records the session as allocated; flip the
        # confirmed state through the registry's own mutate path by
        # re-registering fields the warm gates read.
        import json as _json
        path = self.root / "model_cache" / "leases.json"
        doc = _json.loads(path.read_text(encoding="utf-8"))
        for lease in doc.get("leases", []):
            lease["last_confirmed_state"] = "ACTIVE"
        path.write_text(_json.dumps(doc), encoding="utf-8")

    def _exec(self, session, path, timeout=60, env=None):
        if "warm_health" in str(path):
            return {"stdout": "MUSE_WARM_HEALTH_OK\n"
                    if self.health_ok else "unhealthy",
                    "stderr": "", "returncode": 0}
        return {"stdout": "ok", "stderr": "", "returncode": 0}

    def test_preserve_warm_parks_session_without_stop(self):
        result = hc._resume_finish(
            self.args, self.manifest,
            {"stage": "VIDEO_READY", "output": {"frames": 294}},
            preserve_warm_for_batch=True)
        self.assertTrue(result["warm_pooled"])
        self.stop.assert_not_called()
        manifest = rm.load_run_manifest(self.root, "h3-run-a")
        self.assertEqual(manifest["task_state"], "TASK_COMPLETED")
        self.assertEqual(manifest["session_state"], "WARM_POOLED")
        self.assertTrue(
            manifest["artifacts"]["warm_lease_armed"])
        lease = self.registry.list_leases()[0]
        self.assertTrue(lease["warm_idle"])
        self.assertEqual(lease["warm_expires_at_utc"],
                         result["warm_expires_at_utc"])
        self.assertEqual(lease["comfy_ref"], "c" * 40)
        self.assertEqual(lease["rate_cu_h"], 13.1)
        events = [r for r in self.records
                  if r.get("event") == "batch_resume_warm_preserved"]
        self.assertEqual(len(events), 1)

    def test_health_probe_failure_fails_closed_to_stop(self):
        self.health_ok = False
        result = hc._resume_finish(
            self.args, self.manifest,
            {"stage": "VIDEO_READY", "output": {"frames": 294}},
            preserve_warm_for_batch=True)
        self.assertFalse(result["warm_pooled"])
        self.stop.assert_called_once_with(SID)
        manifest = rm.load_run_manifest(self.root, "h3-run-a")
        self.assertEqual(manifest["task_state"], "TASK_COMPLETED")
        self.assertEqual(manifest["session_state"], "STOPPED")
        lease = self.registry.list_leases()[0]
        self.assertFalse(lease.get("warm_idle"))

    def test_default_resume_still_stops_first(self):
        result = hc._resume_finish(
            self.args, self.manifest,
            {"stage": "VIDEO_READY", "output": {"frames": 294}})
        self.stop.assert_called_once_with(SID)
        self.assertNotIn("warm_pooled", result)
        manifest = rm.load_run_manifest(self.root, "h3-run-a")
        self.assertEqual(manifest["task_state"], "TASK_COMPLETED")

    def test_claim_same_session_for_next_spec(self):
        # Park warm via resume, then B claims the SAME session id.
        result = hc._resume_finish(
            self.args, self.manifest,
            {"stage": "VIDEO_READY", "output": {"frames": 294}},
            preserve_warm_for_batch=True)
        self.assertTrue(result["warm_pooled"])
        spec_b = _spec("task-b", "B", seed=2)
        claim_args = SimpleNamespace(
            run_id="h3-run-b", production_task_id="task-b",
            comfy_ref="c" * 40, cache_manifest="/nonexistent/m.json",
            max_rate_cu_h=14.0, warm_claim_policy="attempt-anyway")
        ledger = {"production_task_id": "task-b",
                  "project_budget_cu": 30.0, "per_session_budget_cu": 32.0,
                  "hard_stop_balance_cu": 230.0,
                  "max_observed_spent_cu": 0.0}
        with mock.patch("h3_gpu_lease_registry.current_owner_id",
                        return_value=OWNER), \
                mock.patch.object(hwd, "rebind_session_task",
                                  return_value={
                                      "session_id": SID,
                                      "prior_watchdog_pid": None,
                                      "prior_watchdog_converged": True}):
            claimed = hc._try_claim_warm_session(
                claim_args, spec_b, ledger, self.root / "runs",
                {"cu_balance": 260.0, "rate": 13.1}, 0.0)
        self.assertIsNotNone(claimed)
        self.assertEqual(claimed["session"], SID)
        lease = self.registry.list_leases()[0]
        self.assertFalse(lease["warm_idle"])
        self.assertEqual(lease["run_id"], "h3-run-b")


class OrphanWarmFallbackTest(unittest.TestCase):
    """Self-heal parks a warm session but the batch exits before any
    claim (remaining spec attempts-exhausted): the orphan is stopped
    and the queue persists failed."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.root = Path(self.td.name)
        for sub in ("runs", "output", "logs", "model_cache"):
            (self.root / sub).mkdir(parents=True)
        self.registry = LeaseRegistry(
            path=self.root / "model_cache" / "leases.json", mirror=None)
        self.expiry = _utc(datetime.datetime.now(
            datetime.timezone.utc) + datetime.timedelta(seconds=600))
        self.registry.register_lease(
            SID, "h3-run-a", "task-a", "A100_HIGH_MEM", self.expiry,
            25.0, OWNER, comfy_ref="c" * 40, rate_cu_h=13.1)
        import json as _json
        path = self.root / "model_cache" / "leases.json"
        doc = _json.loads(path.read_text(encoding="utf-8"))
        for lease in doc.get("leases", []):
            lease["last_confirmed_state"] = "ACTIVE"
            lease["warm_idle"] = True
            lease["warm_expires_at_utc"] = self.expiry
        path.write_text(_json.dumps(doc), encoding="utf-8")
        self.stop = mock.Mock(return_value={
            "session": SID, "stopped_confirmed": True,
            "state": "STOPPED", "record_marked": True})
        for p in (
            mock.patch.object(hc, "ROOT", self.root),
            mock.patch.object(hc, "OUTPUT_ROOT", self.root / "output"),
            mock.patch.object(hc, "RUNS", self.root / "runs"),
            mock.patch.object(hc, "_lease_registry",
                              return_value=self.registry),
            mock.patch.object(hc, "preflight_batch_specs",
                              return_value=None),
            mock.patch.object(hc, "_queue_sleep", lambda a, s: None),
            mock.patch.object(hc, "stop_and_verify_session", self.stop),
            mock.patch.object(hc, "inspect", return_value={
                "cu_balance": 260.0, "rate": 13.1, "sessions": []}),
            mock.patch.object(
                hc, "_run_variant_inner",
                side_effect=AssertionError("must not claim/start")),
        ):
            p.start()
        self.addCleanup(mock.patch.stopall)

    def test_unclaimed_preserved_warm_is_stopped_on_exit(self):
        specs = [_spec("task-a", "A"), _spec("task-b", "B", seed=2)]
        # A: non-terminal run with execution evidence (self-heal).
        rm.create_run_manifest(self.root, "task-a", "h3-run-a",
                               variant="A", budget={})
        rm.update_run(self.root, "h3-run-a", session_id=SID,
                      session_state="ACTIVE", task_state="GPU_ALLOCATED",
                      last_verified_stage="GPU_ALLOCATED")
        # B still has attempts left (preserve premise holds), but
        # its own ledger is nearly spent: the budget gate refuses
        # it before any claim of the parked session.
        import json as _json2
        (self.root / "model_cache"
         / "h3_production_budget_task-b.json").write_text(_json2.dumps({
             "production_task_id": "task-b", "project_budget_cu": 30.0,
             "per_session_budget_cu": 25.0,
             "hard_stop_balance_cu": 230.0,
             "max_observed_spent_cu": 29.9, "run_ids": []}),
             encoding="utf-8")

        def _fake_resume(task_id, run_id, preserve_warm_for_batch=False):
            self.assertTrue(preserve_warm_for_batch)
            for stage in ("WORKER_STARTED", "INFERENCE_COMPLETED",
                          "VIDEO_VALIDATED", "DRIVE_VERIFIED"):
                rm.update_run(self.root, run_id, task_state=stage,
                              session_state="WARM_POOLED",
                              last_verified_stage=stage)
            rm.update_run(self.root, run_id, task_state="TASK_COMPLETED",
                          session_state="WARM_POOLED",
                          last_verified_stage="TASK_COMPLETED",
                          artifacts={"warm_lease_armed": True,
                                     "warm_expires_at_utc": self.expiry})
            return ({"resumed": True, "warm_pooled": True,
                     "session": SID,
                     "warm_expires_at_utc": self.expiry}, None)

        args = SimpleNamespace(
            production_task_id="batch-orphan", run_id="",
            restore_local=True, no_restore_local=False,
            max_task_attempts=2, task_deadline_utc="",
            queue_timeout_hours=24, queue_deadline_utc=FUTURE,
            task_spec=["config/a.json", "config/b.json"],
            batch_spec=None)
        with mock.patch.object(hc, "_resume_one",
                               side_effect=_fake_resume), \
                mock.patch.object(hc, "inspect", return_value={
                    "cu_balance": 260.0, "rate": 13.1, "sessions": []}):
            verdict = hc._deliver_batch(args, specs, 2, FUTURE, 24.0, 600)
        self.assertEqual(verdict["outcome"], "batch_partial")
        self.stop.assert_called_once_with(SID)
        self.assertEqual(hc._load_queue_state("batch-orphan")["status"],
                         "failed")


class ResumeWatchdogRearmTest(unittest.TestCase):
    def test_dead_watchdog_is_rearmed(self):
        manifest = {"run_id": "h3-run-a", "variant": "A",
                    "production_task_id": "task-a"}
        args = SimpleNamespace(run_id="h3-run-a",
                              production_task_id="task-a")
        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(hc, "RUNS", Path(td)), \
                mock.patch.object(hc, "_managed_record", return_value={
                    "session_id": SID, "status": "active",
                    "watchdog_pid": 999999}), \
                mock.patch.object(hc, "_watchdog_pid_alive",
                                  return_value=False), \
                mock.patch.object(hwd, "ensure_active_managed_record",
                                  return_value={"session_id": SID}) as ensure, \
                mock.patch.object(hc, "_start_watchdog") as start_wd, \
                mock.patch.object(hc, "record"):
            hc._ensure_resume_watchdog(args, manifest, SID, 3600)
        ensure.assert_called_once()
        start_wd.assert_called_once()

    def test_live_watchdog_left_alone(self):
        manifest = {"run_id": "h3-run-a", "variant": "A",
                    "production_task_id": "task-a"}
        args = SimpleNamespace(run_id="h3-run-a",
                              production_task_id="task-a")
        with mock.patch.object(hc, "_managed_record", return_value={
                    "session_id": SID, "status": "active",
                    "watchdog_pid": 1234}), \
                mock.patch.object(hc, "_watchdog_pid_alive",
                                  return_value=True), \
                mock.patch.object(hc, "_start_watchdog") as start_wd:
            hc._ensure_resume_watchdog(args, manifest, SID, 3600)
        start_wd.assert_not_called()


if __name__ == "__main__":
    unittest.main()

"""v0.4.2 M042-1 tests: batch self-heal, 0-GPU orphan close, outer-finally
exception context, archive-recovery de-noise.

Offline only (0 CU): all Colab CLI, Drive, and sleep calls are
mocked/injected. No GPU session is ever created live.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import h3_controller as hc  # noqa: E402
import h3_run_manifest as rm  # noqa: E402
from h3_gpu_lease_registry import LeaseRegistry  # noqa: E402
from h3_task_spec import TaskSpec  # noqa: E402
from tests.test_fault_injection import (  # noqa: E402
    ChainHarness,
    RUN_ID,
    _args as _run_args,
)
from tests.test_v040_m2_batch_warm import _write_spec  # noqa: E402

FAKE_SHA = "a" * 64
FUTURE = "2099-01-01T00:00:00Z"


def _spec(task_id, prefix, seed=1, frames=226, tail=48):
    return TaskSpec.from_dict({
        "task_id": task_id, "output_prefix": prefix,
        "ref_image_1": {"drive_file_id": "fake-drive-ref-1",
                        "sha256": FAKE_SHA},
        "prompt": "M042-1 test spec", "seed": seed,
        "animation_frames": frames, "tail_card_frames": tail,
    })


def _manifest_at(root, task, run_id, stage, session_id=None):
    """Create a manifest and walk it forward to `stage`."""
    rm.create_run_manifest(root, task, run_id, variant="A", budget={})
    if stage == "TASK_AUTHORIZED":
        return
    rm.update_run(root, run_id, session_id=session_id or "sess-1",
                  session_state="ACTIVE", task_state="GPU_ALLOCATED",
                  last_verified_stage="GPU_ALLOCATED")
    if stage == "GPU_ALLOCATED":
        return
    rm.update_run(root, run_id, task_state=stage,
                  last_verified_stage=stage,
                  session_state="STOPPED" if stage == "GPU_STOP_CONFIRMED"
                  else "ACTIVE")


def _args(batch_id):
    return SimpleNamespace(
        production_task_id=batch_id, run_id="", restore_local=True,
        no_restore_local=False, max_task_attempts=2, task_deadline_utc="",
        queue_timeout_hours=None, queue_deadline_utc="",
        wave_cooldown_sec=None, execute=True, confirm_gpu=True,
        authorize_task_gpu=True, allow_g4=True, allow_a100_highmem=True,
        fresh_inference=True, project_budget_cu=30.0,
        per_session_budget_cu=25.0, authorize_new_task=True,
        prior_unbilled_reserve_cu=0.14, max_wall_sec=7200,
        poll_interval_sec=60, gpu_policy="G4_THEN_A100_HIGHMEM",
        comfy_ref="c" * 40,
        workflow_api="/nonexistent/workflow_api.json",
        cache_manifest="/nonexistent/verified_manifest.json",
        drive_source="download",
        drive_cache_dir="/content/drive/MyDrive/Muse-H3-Model-Depot",
        colab_auth="adc", budget_cu=0.0, max_rate_cu_h=14.0,
        approve_interactive_drive_mount=False, auto_recover=False)


class ExecutionEvidenceTest(unittest.TestCase):
    def test_session_id_is_evidence(self):
        self.assertTrue(hc._run_has_execution_evidence(
            {"session_id": "sess-1", "last_verified_stage": "TASK_AUTHORIZED"}))

    def test_gpu_allocated_stage_is_evidence(self):
        self.assertTrue(hc._run_has_execution_evidence(
            {"session_id": None, "last_verified_stage": "GPU_ALLOCATED"}))

    def test_later_stage_is_evidence(self):
        self.assertTrue(hc._run_has_execution_evidence(
            {"session_id": None, "last_verified_stage": "MODELS_READY"}))

    def test_bare_task_authorized_orphan_is_not_evidence(self):
        self.assertFalse(hc._run_has_execution_evidence(
            {"session_id": None, "last_verified_stage": "TASK_AUTHORIZED"}))
        self.assertFalse(hc._run_has_execution_evidence({}))


class OrphanCloseTest(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        for sub in ("runs", "output", "logs", "model_cache"):
            (self.root / sub).mkdir(parents=True)
        self._patches = [
            mock.patch.object(hc, "ROOT", self.root),
            mock.patch.object(hc, "OUTPUT_ROOT", self.root / "output"),
            mock.patch.object(hc, "RUNS", self.root / "runs"),
        ]
        for p in self._patches:
            p.start()
        self.addCleanup(mock.patch.stopall)
        self.addCleanup(self.td.cleanup)

    def test_closes_task_authorized_orphan_as_failed_with_0gpu_note(self):
        spec = _spec("orphan-task", "A")
        rm.create_run_manifest(self.root, "orphan-task", "h3-orphan-1",
                               variant="A", budget={})
        closed = hc._close_zero_gpu_authorized_orphans(
            [spec], detail="RuntimeError: GPU allocation failed")
        self.assertEqual(closed, ["h3-orphan-1"])
        manifest = rm.load_run_manifest(self.root, "h3-orphan-1")
        self.assertEqual(manifest["task_state"], "FAILED")
        self.assertIn("0-GPU allocation failed before session creation",
                      manifest.get("last_error") or "")
        # 0 GPU attempts consumed: the stage never reached GPU_ALLOCATED.
        self.assertEqual(hc._attempts_used("orphan-task"), 0)

    def test_leaves_gpu_allocated_and_session_runs_alone(self):
        spec = _spec("live-task", "A")
        _manifest_at(self.root, "live-task", "h3-live-1", "GPU_ALLOCATED",
                     session_id="sess-live")
        rm.create_run_manifest(self.root, "live-task", "h3-orphan-2",
                               variant="A", budget={})
        closed = hc._close_zero_gpu_authorized_orphans([spec], detail="boom")
        self.assertEqual(closed, ["h3-orphan-2"])
        live = rm.load_run_manifest(self.root, "h3-live-1")
        self.assertEqual(live["task_state"], "GPU_ALLOCATED")


class DeliverBatchSelfHealTest(unittest.TestCase):
    """M042-1: a non-terminal run with execution evidence is resumed
    0-CU instead of queueing a fresh GPU."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        for sub in ("runs", "output", "logs", "model_cache"):
            (self.root / sub).mkdir(parents=True)
        self.registry = LeaseRegistry(
            path=self.root / "model_cache" / "h3_gpu_leases.json", mirror=None)
        self._patches = [
            mock.patch.object(hc, "ROOT", self.root),
            mock.patch.object(hc, "OUTPUT_ROOT", self.root / "output"),
            mock.patch.object(hc, "RUNS", self.root / "runs"),
            mock.patch.object(hc.time, "sleep", lambda s: None),
            mock.patch.object(hc, "_lease_registry",
                              return_value=self.registry),
            mock.patch.object(hc, "_queue_sleep", lambda a, s: None),
            mock.patch.object(hc, "preflight_batch_specs", return_value=None),
            mock.patch.object(hc, "inspect", return_value={
                "cu_balance": 150.0, "rate": 5.0, "sessions": []}),
        ]
        for p in self._patches:
            p.start()
        self.run_variant = mock.patch.object(hc, "_run_variant_inner").start()
        self.addCleanup(mock.patch.stopall)
        self.addCleanup(self.td.cleanup)

    def _fake_resume_one(self, task_id, run_id, **_kw):  # v0.4.3 preserve flag
        # The real _resume_one would walk the manifest to
        # TASK_COMPLETED via DRIVE_VERIFIED; the fake mirrors the
        # legal forward walk only.
        rm.update_run(self.root, run_id, task_state="DRIVE_VERIFIED",
                      session_state="STOPPED",
                      last_verified_stage="DRIVE_VERIFIED")
        rm.update_run(self.root, run_id, task_state="TASK_COMPLETED",
                      session_state="STOPPED",
                      last_verified_stage="TASK_COMPLETED")
        return ({"resumed": True, "outcome": "recovered_from_drive_archive"},
                None)

    def test_self_heal_resumes_stopped_run_without_new_gpu(self):
        spec = _spec("heal-task-a", "A")
        _manifest_at(self.root, "heal-task-a", "h3-heal-run-1",
                     "GPU_STOP_CONFIRMED", session_id="sess-1")
        with mock.patch.object(hc, "_resume_one",
                               side_effect=self._fake_resume_one):
            verdict = hc._deliver_batch(
                _args("batch-heal-1"), [spec], 2, FUTURE, 24.0, 600)
        self.assertTrue(verdict["delivered"])
        self.assertEqual(verdict["outcome"], "batch_completed")
        # No new GPU was ever attempted for this batch.
        self.run_variant.assert_not_called()
        manifest = rm.load_run_manifest(self.root, "h3-heal-run-1")
        self.assertEqual(manifest["task_state"], "TASK_COMPLETED")

    def test_wave_failure_closes_orphan_and_classifies_capacity(self):
        spec_a = _spec("wave-task-a", "A")
        spec_b = _spec("wave-task-b", "B", seed=2)
        # Prologue orphan for spec A: created, never got a GPU.
        rm.create_run_manifest(self.root, "wave-task-a", "h3-wave-orphan-a",
                               variant="A", budget={})
        self.run_variant.side_effect = [
            RuntimeError("GPU allocation failed (G4, CAPACITY_TRANSIENT): "
                         "503 Service Unavailable; exhausted 3 round(s)"),
            ValueError("illegal spec: bad prompt"),
        ]
        verdict = hc._deliver_batch(
            _args("batch-wave-1"), [spec_a, spec_b], 2, FUTURE, 24.0, 600)
        self.assertEqual(verdict["outcome"], "deterministic_error")
        # The orphan is closed as FAILED with the 0-GPU note, and its
        # task still counts 0 GPU attempts.
        orphan = rm.load_run_manifest(self.root, "h3-wave-orphan-a")
        self.assertEqual(orphan["task_state"], "FAILED")
        self.assertIn("0-GPU allocation failed before session creation",
                      orphan.get("last_error") or "")
        self.assertEqual(hc._attempts_used("wave-task-a"), 0)
        # The wave metric names the real allocation class, not
        # UNKNOWN_FATAL.
        metrics_path = (self.root / "model_cache"
                        / "h3_queue_metrics_batch-wave-1.jsonl")
        results = [json.loads(line)["result"]
                   for line in metrics_path.read_text(
                       encoding="utf-8").splitlines() if line.strip()]
        self.assertIn("CAPACITY_TRANSIENT", results)
        self.assertNotIn("UNKNOWN_FATAL", results)


class ArchiveRecoveryDeNoiseTest(unittest.TestCase):
    """M042-1: recover_from_drive_archive from an already-stopped run
    must not request the backward VIDEO_VALIDATED / ARTIFACT_DURABLE
    moves — no 'refused backward move' ANOMALY on the benign path."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        for sub in ("runs", "output", "logs", "model_cache"):
            (self.root / sub).mkdir(parents=True)
        self._patches = [
            mock.patch.object(hc, "ROOT", self.root),
            mock.patch.object(hc, "OUTPUT_ROOT", self.root / "output"),
            mock.patch.object(hc, "RUNS", self.root / "runs"),
            mock.patch.object(hc.time, "sleep", lambda s: None),
        ]
        for p in self._patches:
            p.start()
        self.addCleanup(mock.patch.stopall)
        self.addCleanup(self.td.cleanup)

    def _drive(self, file_id="drive-file-9", folder_id="folder-9"):
        svc = mock.Mock()
        svc.files.return_value.get.return_value.execute.return_value = {
            "id": file_id, "name": "A.mp4", "trashed": False,
            "md5Checksum": hashlib.md5(b"fake-mp4").hexdigest(),
            "parents": [folder_id]}
        return svc

    def _download(self, file_id, dest, **kw):
        Path(dest).write_bytes(b"fake-mp4")
        return Path(dest)

    def test_stopped_run_recovers_without_backward_move_anomaly(self):
        run_id = "h3-recover-1"
        _manifest_at(self.root, "recover-task", run_id, "GPU_STOP_CONFIRMED",
                     session_id="sess-1")
        manifest = rm.load_run_manifest(self.root, run_id)
        manifest["artifacts"] = {"drive_file_id": "drive-file-9",
                                 "drive_output_folder_id": "folder-9"}
        video_info = {"frame_count": 274, "width": 1080, "height": 1920,
                      "fps": 24.0,
                      "sha256": hashlib.sha256(b"fake-mp4").hexdigest()}
        with mock.patch("h3_video_qa.validate_final_video",
                        return_value=video_info), \
             mock.patch.object(hc, "_download_drive_file",
                               side_effect=self._download):
            result = hc.recover_from_drive_archive(
                run_id, "A", manifest, drive=self._drive())
        self.assertIsNotNone(result)
        final = rm.load_run_manifest(self.root, run_id)
        self.assertEqual(final["task_state"], "TASK_COMPLETED")
        audit = (self.root / "runs" / "h3_audit.jsonl").read_text(
            encoding="utf-8") if (self.root / "runs"
                                  / "h3_audit.jsonl").is_file() else ""
        self.assertNotIn("refused backward move", audit)

    def test_inference_completed_control_still_advances(self):
        # Control: a run at INFERENCE_COMPLETED (before the stop) takes
        # the normal forward path and also lands TASK_COMPLETED.
        run_id = "h3-recover-2"
        rm.create_run_manifest(self.root, "recover-task-2", run_id,
                               variant="A", budget={})
        rm.update_run(self.root, run_id, session_id="sess-2",
                      session_state="ACTIVE", task_state="GPU_ALLOCATED",
                      last_verified_stage="GPU_ALLOCATED")
        rm.update_run(self.root, run_id, task_state="INFERENCE_COMPLETED",
                      last_verified_stage="INFERENCE_COMPLETED",
                      session_state="STOPPED")
        manifest = rm.load_run_manifest(self.root, run_id)
        manifest["artifacts"] = {"drive_file_id": "drive-file-9",
                                 "drive_output_folder_id": "folder-9"}
        video_info = {"frame_count": 274, "width": 1080, "height": 1920,
                      "fps": 24.0,
                      "sha256": hashlib.sha256(b"fake-mp4").hexdigest()}
        with mock.patch("h3_video_qa.validate_final_video",
                        return_value=video_info), \
             mock.patch.object(hc, "_download_drive_file",
                               side_effect=self._download):
            result = hc.recover_from_drive_archive(
                run_id, "A", manifest, drive=self._drive())
        self.assertIsNotNone(result)
        final = rm.load_run_manifest(self.root, run_id)
        self.assertEqual(final["task_state"], "TASK_COMPLETED")


class OuterFinallyExceptionContextTest(unittest.TestCase):
    """M042-1: a per-spec failure caught by the batch loop's inner
    except must still reach the outer finally — the run is not
    silently recorded as a normal stop."""

    def setUp(self):
        self.h = ChainHarness(self)
        self.addCleanup(self.h.close)
        self.spec_a = _write_spec(self.h.root, "spec_a.json",
                                  task_id="batch-task-a", output_prefix="A",
                                  seed=1)
        self.spec_b = _write_spec(self.h.root, "spec_b.json",
                                  task_id="batch-task-b", output_prefix="B",
                                  seed=2)
        self.run_b = "h3-20261206T000000Z-batchb5"
        b_mp4 = self.h.out_root / self.run_b / "B.mp4"
        b_mp4.parent.mkdir(parents=True, exist_ok=True)
        b_mp4.write_bytes(b"fake-mp4")

    def _run_with_b_failure(self, b_stage, b_error):
        def _fake_execute(spec_args, spec, session, run_dir, boot,
                          budget_sec, start, ledger, ledger_path,
                          gpu_info, attempts):
            if spec.task_id == "batch-task-a":
                return {"video": {"path": str(
                    self.h.out_root / RUN_ID / "A.mp4"),
                    "sha256": self.h.sha, "frame_count": 274,
                    "width": 1080, "height": 1920, "fps": 24.0},
                    "live_balance_cu": 148.0, "session": session}
            # Spec B: walk its manifest to the failure stage, then die.
            rm.update_run(self.h.root, self.run_b,
                          task_state=b_stage, last_verified_stage=b_stage,
                          session_state="ACTIVE")
            raise b_error

        with mock.patch.object(hc, "_execute_spec_on_session",
                               side_effect=_fake_execute):
            args = _run_args(
                task_spec=[str(self.spec_a), str(self.spec_b)],
                variant=None,
                _batch_run_ids={"batch-task-a": RUN_ID,
                                "batch-task-b": self.run_b},
                keep_warm_ttl=0)
            return hc.run_variant(args)

    def test_failure_after_inference_keeps_gpu_stop_confirmed(self):
        res = self._run_with_b_failure(
            "INFERENCE_COMPLETED", TimeoutError("poll lost"))
        self.assertEqual(
            [r["status"] for r in res["results"]],
            ["completed", "failed"])
        manifest = rm.load_run_manifest(self.h.root, self.run_b)
        # Inference finished but the poll/comm channel broke: the run
        # stays non-terminal GPU_STOP_CONFIRMED for the next Drive
        # self-heal — with the real error recorded, never blank.
        self.assertEqual(manifest["task_state"], "GPU_STOP_CONFIRMED")
        self.assertIn("TimeoutError: poll lost",
                      (manifest.get("last_transient_error") or {}).get("error") or "")
        events = [e.get("event")
                  for e in rm.read_audit_log(self.h.root, self.run_b)]
        self.assertIn("BATCH_SPEC_FAILED_AFTER_INFERENCE", events)

    def test_failure_before_inference_is_failed_with_real_error(self):
        res = self._run_with_b_failure(
            "MODELS_READY", RuntimeError("worker died"))
        self.assertEqual(
            [r["status"] for r in res["results"]],
            ["completed", "failed"])
        manifest = rm.load_run_manifest(self.h.root, self.run_b)
        self.assertEqual(manifest["task_state"], "FAILED")
        self.assertIn("RuntimeError: worker died",
                      manifest.get("last_error") or "")


if __name__ == "__main__":
    unittest.main()

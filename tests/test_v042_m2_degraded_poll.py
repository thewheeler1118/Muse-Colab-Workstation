"""v0.4.2 M042-2 tests: wait_for_worker degraded-poll fast escape, Drive
direct-upload bypass probe, _resume_run_inner degraded recovery, and the
Hua Di Wei Long Full end-to-end regression (worker already uploaded to
Drive + colab exec probe lost + session stopped -> 0-CU pull-back to
disk without reopening a card).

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
from h3_session_watchdog import SessionState  # noqa: E402
from tests.test_fault_injection import (  # noqa: E402
    ChainHarness,
    RUN_ID,
    TASK,
    _args as _run_args,
    _job_state,
)
from tests.test_v040_m2_batch_warm import (  # noqa: E402
    _job_ready,
    _spec_dict,
    _write_spec,
)

FAKE_SHA = hashlib.sha256(b"fake-mp4").hexdigest()
FULL_RUN_ID = "h3-20261208T215216Z-f43fa15bf24c"
FULL_TASK = "hua-di-wei-long-full-20261208"
FUTURE = "2099-01-01T00:00:00Z"


def _video_info(frames, sha=FAKE_SHA):
    return {"frame_count": frames, "width": 1080, "height": 1920,
            "fps": 24.0, "sha256": sha}


def _list_named_dispatch(run_id, variant, file_id="drive-file-9",
                         folder_id="folder-9"):
    """drive_depot.list_named side effect: root folder -> run folder ->
    the variant MP4 (each step needs the folder mimeType)."""
    def _dispatch(svc, parent, name):
        if parent == "root" and name == "Muse-H3-Video-Outputs":
            return [{"id": "root-folder",
                     "mimeType": "application/vnd.google-apps.folder",
                     "trashed": False}]
        if parent == "root-folder" and name == run_id:
            return [{"id": folder_id,
                     "mimeType": "application/vnd.google-apps.folder",
                     "trashed": False}]
        if parent == folder_id and name == f"{variant}.mp4":
            return [{"id": file_id, "name": f"{variant}.mp4",
                     "trashed": False, "parents": [folder_id]}]
        return []
    return _dispatch


def _fake_download(content=b"fake-mp4"):
    def _dl(file_id, dest, **kw):
        Path(dest).write_bytes(content)
        return Path(dest)
    return _dl


def _args_for_batch(batch_id):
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


class WaitForWorkerDegradedTest(unittest.TestCase):
    """wait_for_worker: 3 consecutive poll failures + a confirmed
    STOPPED session raises at once (no idle spin until the budget
    wall time); without a stop, the poll keeps timing out."""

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
        rm.create_run_manifest(self.root, TASK, RUN_ID, variant="A",
                               budget={})
        rm.update_run(self.root, RUN_ID, session_id="sess-1",
                      session_state="ACTIVE", task_state="GPU_ALLOCATED",
                      last_verified_stage="GPU_ALLOCATED")

    def _wait(self, session="sess-1", deadline_sec=3600, **over):
        import time  # noqa: PLC0415

        kw = {"session": session, "run_id": RUN_ID, "variant": "A",
              "deadline_monotonic": time.monotonic() + deadline_sec,
              "poll_interval_sec": 60, "degraded_after_failures": 3}
        kw.update(over)
        return hc.wait_for_worker(**kw)

    def test_stopped_session_raises_immediately_after_3_failures(self):
        poll = mock.Mock(side_effect=hc.WorkerPollError("exec channel lost"))
        with mock.patch.object(hc, "poll_worker", poll), \
             mock.patch.object(hc, "_poll_session_liveness",
                               return_value=SessionState.STOPPED):
            with self.assertRaises(RuntimeError) as ctx:
                self._wait()
        self.assertIn("STOPPED", str(ctx.exception))
        # Exactly 3 polls, then the escape — no 4th retry, no spin.
        self.assertEqual(poll.call_count, 3)

    def test_unknown_session_keeps_timing_out(self):
        poll = mock.Mock(side_effect=hc.WorkerPollError("exec channel lost"))
        with mock.patch.object(hc, "poll_worker", poll), \
             mock.patch.object(hc, "_poll_session_liveness",
                               return_value=SessionState.UNKNOWN), \
             mock.patch.object(hc, "_probe_drive_direct_upload",
                               return_value=None):
            with self.assertRaises(TimeoutError):
                self._wait(deadline_sec=0.5)
        # The degraded escape ran (liveness + probe) but nothing
        # confirmed a recovery, so the poll timed out as before.
        self.assertGreaterEqual(poll.call_count, 3)

    def test_models_ready_plus_drive_hit_recovers(self):
        poll = mock.Mock(side_effect=hc.WorkerPollError("exec channel lost"))
        recovered_video = {"path": str(self.root / "output" / RUN_ID / "A.mp4"),
                           "sha256": FAKE_SHA, "frame_count": 274}
        probe = mock.Mock(return_value={
            "video": recovered_video,
            "drive_file_id": "drive-file-9",
            "drive_output_folder_id": "folder-9"})
        # The run passed MODELS_READY before the poll broke.
        rm.update_run(self.root, RUN_ID, task_state="MODELS_READY",
                      last_verified_stage="MODELS_READY")
        with mock.patch.object(hc, "poll_worker", poll), \
             mock.patch.object(hc, "_poll_session_liveness",
                               return_value=SessionState.UNKNOWN), \
             mock.patch.object(hc, "_probe_drive_direct_upload", probe):
            with self.assertRaises(hc.DegradedPollRecovered) as ctx:
                self._wait()
        self.assertTrue(ctx.exception.recovered)
        self.assertEqual(ctx.exception.drive_file_id, "drive-file-9")
        self.assertEqual(ctx.exception.video, recovered_video)
        self.assertEqual(poll.call_count, 3)
        # The recovery is audited on the run.
        events = [e.get("event") for e in rm.read_audit_log(self.root, RUN_ID)]
        self.assertIn("RECOVERED_DURING_DEGRADED_POLL", events)

    def test_probe_not_attempted_before_models_ready(self):
        poll = mock.Mock(side_effect=hc.WorkerPollError("exec channel lost"))
        probe = mock.Mock(return_value=None)
        with mock.patch.object(hc, "poll_worker", poll), \
             mock.patch.object(hc, "_poll_session_liveness",
                               return_value=SessionState.UNKNOWN), \
             mock.patch.object(hc, "_probe_drive_direct_upload", probe):
            with self.assertRaises(TimeoutError):
                self._wait(deadline_sec=0.5)
        # Stage is still GPU_ALLOCATED: the Drive probe must not run.
        probe.assert_not_called()


class ProbeDriveDirectUploadTest(unittest.TestCase):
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
        rm.create_run_manifest(self.root, TASK, RUN_ID, variant="A",
                               budget={})

    def test_lands_validated_file(self):
        with mock.patch("drive_depot.drive_service",
                        return_value=mock.Mock()), \
             mock.patch("drive_depot.list_named",
                        side_effect=_list_named_dispatch(RUN_ID, "A")), \
             mock.patch.object(hc, "_download_drive_file",
                               side_effect=_fake_download()), \
             mock.patch("h3_video_qa.validate_final_video",
                        return_value=_video_info(274)):
            result = hc._probe_drive_direct_upload(RUN_ID, "A")
        self.assertIsNotNone(result)
        self.assertEqual(result["drive_file_id"], "drive-file-9")
        landed = self.root / "output" / RUN_ID / "A.mp4"
        self.assertTrue(landed.is_file())
        self.assertEqual(landed.read_bytes(), b"fake-mp4")

    def test_none_when_no_drive_file(self):
        with mock.patch("drive_depot.drive_service",
                        return_value=mock.Mock()), \
             mock.patch("drive_depot.list_named", return_value=[]):
            self.assertIsNone(
                hc._probe_drive_direct_upload(RUN_ID, "A"))

    def test_none_and_no_landing_on_validation_failure(self):
        with mock.patch("drive_depot.drive_service",
                        return_value=mock.Mock()), \
             mock.patch("drive_depot.list_named",
                        side_effect=_list_named_dispatch(RUN_ID, "A")), \
             mock.patch.object(hc, "_download_drive_file",
                               side_effect=_fake_download()), \
             mock.patch("h3_video_qa.validate_final_video",
                        side_effect=ValueError("bad video")):
            self.assertIsNone(
                hc._probe_drive_direct_upload(RUN_ID, "A"))
        self.assertFalse((self.root / "output" / RUN_ID / "A.mp4").exists())


class ResumeRunDegradedRecoveryTest(unittest.TestCase):
    """_resume_run_inner: a DegradedPollRecovered from wait_for_worker
    marks the run VIDEO_VALIDATED / ARTIFACT_DURABLE and resumes True."""

    def setUp(self):
        self.h = ChainHarness(self)
        self.addCleanup(self.h.close)

    def test_resume_recovers_from_degraded_poll(self):
        # The run exists with a live session; the first worker probe
        # says MODELS_READY (still running), so the resume re-enters
        # wait_for_worker — which is scripted to raise the degraded
        # recovery.
        rm.create_run_manifest(self.h.root, TASK, RUN_ID, variant="A",
                               budget={})
        rm.update_run(self.h.root, RUN_ID, session_id="muse-h3-test",
                      session_state="ACTIVE", task_state="GPU_ALLOCATED",
                      last_verified_stage="GPU_ALLOCATED")
        rm.update_run(self.h.root, RUN_ID, task_state="MODELS_READY",
                      last_verified_stage="MODELS_READY")
        self.h.job_probe_states = [_job_state("MODELS_READY")]
        self.h.query_plan = [SessionState.ACTIVE, SessionState.ACTIVE,
                             SessionState.ACTIVE]
        recovered = {"path": str(self.h.out_root / RUN_ID / "A.mp4"),
                     "sha256": self.h.sha, "frame_count": 274}
        exc = hc.DegradedPollRecovered(
            RUN_ID, "A", {"video": recovered,
                          "drive_file_id": "drive-file-9",
                          "drive_output_folder_id": "folder-9"})
        with mock.patch.object(hc, "wait_for_worker", side_effect=exc):
            result = hc._resume_run_inner(_run_args(action="resume"))
        self.assertTrue(result["resumed"])
        self.assertEqual(result["outcome"],
                         "recovered_from_drive_archive_during_degraded_poll")
        manifest = self.h.manifest()
        self.assertEqual(manifest["task_state"], "ARTIFACT_DURABLE")
        # _mark_local_video_validated advances task_state to
        # ARTIFACT_DURABLE; last_verified_stage stays VIDEO_VALIDATED
        # (the second update names only task_state).
        self.assertEqual(manifest["last_verified_stage"], "VIDEO_VALIDATED")


class ChainDegradedPollE2ETest(unittest.TestCase):
    """Single-spec chain: job probe answers MODELS_READY, then the
    exec channel dies (garbage output); the session is STOPPED, the
    Drive probe finds the direct upload, and the run recovers without
    ever calling h3_output_check.py or download_and_validate_variant."""

    def setUp(self):
        self.h = ChainHarness(self)
        self.addCleanup(self.h.close)
        self.h.job_probe_states = [
            _job_state("MODELS_READY"),
            "garbage-no-marker",
            "garbage-no-marker",
            "garbage-no-marker",
        ]
        # The degraded escape's liveness check (query 0) must see a
        # live session (so it proceeds to the Drive probe); every later
        # query — including the final stop check — must see STOPPED.
        self.h.query_plan = ([SessionState.ACTIVE]
                             + [SessionState.STOPPED] * 20)

    def test_degraded_poll_recovers_from_drive(self):
        import drive_depot  # noqa: PLC0415

        with mock.patch.object(drive_depot, "list_named",
                               side_effect=_list_named_dispatch(
                                   RUN_ID, "A")), \
             mock.patch.object(hc, "_download_drive_file",
                               side_effect=_fake_download()):
            res = self.h.run()
        self.assertTrue(res.get("recovered_during_degraded_poll"))
        landed = self.h.out_root / RUN_ID / "A.mp4"
        self.assertTrue(landed.is_file())
        self.assertEqual(landed.read_bytes(), b"fake-mp4")
        exec_names = [name for _, name in self.h.exec_calls]
        self.assertNotIn("h3_output_check.py", exec_names)
        # The exec-dependent download path was never used.
        self.assertEqual(self.h.download_calls, [])


class BatchDegradedPollExhaustedTest(unittest.TestCase):
    """3-spec batch: A completes, B recovers via degraded poll, C is
    never attempted — the remaining specs are session_exhausted."""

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
        self.run_b = "h3-20261206T000000Z-batchb2"
        self.run_c = "h3-20261206T000000Z-batchc2"
        b_mp4 = self.h.out_root / self.run_b / "B.mp4"
        b_mp4.parent.mkdir(parents=True, exist_ok=True)
        b_mp4.write_bytes(b"fake-mp4")
        c_mp4 = self.h.out_root / self.run_c / "C.mp4"
        c_mp4.parent.mkdir(parents=True, exist_ok=True)
        c_mp4.write_bytes(b"fake-mp4")

    def test_remaining_specs_exhausted_after_recovery(self):
        calls = []

        def _fake_execute(spec_args, spec, session, run_dir, boot,
                          budget_sec, start, ledger, ledger_path,
                          gpu_info, attempts):
            calls.append(spec.task_id)
            if spec.task_id == "batch-task-a":
                return {"video": {"path": str(self.h.out_root / RUN_ID / "A.mp4"),
                                  "sha256": self.h.sha, "frame_count": 274,
                                  "width": 1080, "height": 1920, "fps": 24.0},
                        "live_balance_cu": 148.0, "session": session}
            if spec.task_id == "batch-task-b":
                return {"video": {"path": str(self.h.out_root / self.run_b / "B.mp4"),
                                  "sha256": self.h.sha, "frame_count": 274,
                                  "width": 1080, "height": 1920, "fps": 24.0},
                        "live_balance_cu": 146.0, "session": session,
                        "recovered_during_degraded_poll": True}
            raise AssertionError("spec C must never be executed")

        with mock.patch.object(hc, "_execute_spec_on_session",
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
        self.assertEqual([r["task_id"] for r in res["results"]],
                         ["batch-task-a", "batch-task-b", "batch-task-c"])
        self.assertEqual([r["status"] for r in res["results"]],
                         ["completed", "completed", "session_exhausted"])
        self.assertEqual(calls, ["batch-task-a", "batch-task-b"])


class HuaDiWeiLongFullRegressionTest(unittest.TestCase):
    """M042-2 E2E regression for the Hua Di Wei Long Full case: the
    worker already direct-uploaded 345 frames to Drive, the colab exec
    probe is lost, the session is stopped — the batch self-heals 0-CU
    from the Drive archive without reopening a card."""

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
        # The Full run, exactly as Stage 1 left it: walked to
        # GPU_STOP_CONFIRMED, remote-upload evidence recorded, no
        # local MP4 on disk.
        rm.create_run_manifest(self.root, FULL_TASK, FULL_RUN_ID,
                               variant="full", budget={})
        rm.update_run(self.root, FULL_RUN_ID, session_id="muse-h3-full",
                      session_state="ACTIVE", task_state="GPU_ALLOCATED",
                      last_verified_stage="GPU_ALLOCATED")
        rm.update_run(self.root, FULL_RUN_ID,
                      task_state="GPU_STOP_CONFIRMED",
                      last_verified_stage="GPU_STOP_CONFIRMED",
                      session_state="STOPPED",
                      artifacts={"drive_file_id": "drive-file-full-9",
                                 "drive_output_folder_id": "folder-full-9"})
        # Resume never creates a ledger: seed the task's own ledger.
        (self.root / "model_cache"
         / f"h3_production_budget_{FULL_TASK}.json").write_text(json.dumps({
             "production_task_id": FULL_TASK, "project_budget_cu": 30.0,
             "hard_stop_balance_cu": 120.0, "max_observed_spent_cu": 0.0,
             "run_ids": [FULL_RUN_ID], "authorized": True}))

    def test_full_recovers_0cu_without_new_allocation(self):
        from h3_task_spec import TaskSpec  # noqa: PLC0415

        spec = TaskSpec.from_dict({
            "task_id": FULL_TASK, "output_prefix": "full",
            "ref_image_1": {"drive_file_id": "fake-drive-ref-1",
                            "sha256": "a" * 64},
            "prompt": "Hua Di Wei Long Full regression spec", "seed": 202612083,
            # 311 % 17 == 5 (the MiniMax frame rule); 311 + 34 tail = 345.
            "animation_frames": 311, "tail_card_frames": 34,
        })
        self.assertEqual(spec.total_frames, 345)
        import drive_depot  # noqa: PLC0415
        import h3_session_watchdog as hwd  # noqa: PLC0415

        svc = mock.Mock()
        svc.files.return_value.get.return_value.execute.return_value = {
            "id": "drive-file-full-9", "name": "full.mp4",
            "trashed": False,
            "md5Checksum": hashlib.md5(b"fake-mp4-full").hexdigest(),
            "parents": ["folder-full-9"]}

        with mock.patch.object(hc, "preflight_batch_specs",
                               return_value=None), \
             mock.patch.object(hc, "verify_environment",
                               return_value={"ok": True}), \
             mock.patch("drive_depot.drive_service",
                        return_value=svc), \
             mock.patch("drive_depot.list_named",
                        side_effect=_list_named_dispatch(
                            FULL_RUN_ID, "full",
                            file_id="drive-file-full-9",
                            folder_id="folder-full-9")), \
             mock.patch.object(hc, "_download_drive_file",
                               side_effect=_fake_download(b"fake-mp4-full")), \
             mock.patch("h3_video_qa.validate_final_video",
                        return_value=_video_info(345)), \
             mock.patch.object(hwd, "query_session_state",
                               return_value=SessionState.STOPPED), \
             mock.patch.object(hc, "allocate_managed_session",
                               side_effect=AssertionError(
                                   "must never allocate a new GPU")), \
             mock.patch.object(hc, "_queue_sleep", lambda a, s: None), \
             mock.patch.object(hc, "inspect", return_value={
                 "cu_balance": 150.0, "rate": 5.0, "sessions": []}):
            verdict = hc._deliver_batch(
                _args_for_batch("hua-di-wei-long-batch-v041-20261208-01"),
                [spec], 2, FUTURE, 24.0, 600)
        self.assertTrue(verdict["delivered"])
        self.assertEqual(verdict["outcome"], "batch_completed")
        manifest = rm.load_run_manifest(self.root, FULL_RUN_ID)
        self.assertEqual(manifest["task_state"], "TASK_COMPLETED")
        landed = self.root / "output" / FULL_RUN_ID / "full.mp4"
        self.assertTrue(landed.is_file())
        self.assertEqual(landed.read_bytes(), b"fake-mp4-full")


if __name__ == "__main__":
    unittest.main()

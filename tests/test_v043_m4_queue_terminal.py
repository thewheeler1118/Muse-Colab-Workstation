"""v0.4.3 M043-4 tests: queue terminal-state persistence, absolute
queue_deadline_utc locking, guardian expiry closure.

Offline only (0 CU): temp roots, stub guardian wrapper.
"""

from __future__ import annotations

import json
import os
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
from h3_gpu_lease_registry import LeaseRegistry  # noqa: E402
from h3_task_spec import TaskSpec  # noqa: E402

FUTURE = "2099-01-01T00:00:00Z"
PAST = "2000-01-01T00:00:00Z"
FAKE_SHA = "a" * 64
GUARDIAN = ROOT / "scripts" / "ensure_queue_alive.sh"


def _spec(task_id, prefix):
    return TaskSpec.from_dict({
        "task_id": task_id, "output_prefix": prefix,
        "ref_image_1": {"drive_file_id": "EXAMPLE_REF_1",
                        "sha256": FAKE_SHA},
        "prompt": "M043-4 test spec", "seed": 1,
        "animation_frames": 294, "tail_card_frames": 0,
    })


def _args(task_id, **over):
    args = SimpleNamespace(
        production_task_id=task_id, run_id="", restore_local=True,
        no_restore_local=False, max_task_attempts=2, task_deadline_utc="",
        queue_timeout_hours=24, queue_deadline_utc=FUTURE,
        wave_cooldown_sec=None, task_spec=["config/a.json"],
        batch_spec=None)
    for k, v in over.items():
        setattr(args, k, v)
    return args


class ReentryDeadlineLockTest(unittest.TestCase):
    def test_resolved_deadline_omits_relative_timeout(self):
        params = hc._queue_reentry_params(_args("t"), FUTURE)
        self.assertEqual(params["queue_deadline_utc"], FUTURE)
        self.assertNotIn("queue_timeout_hours", params)

    def test_unbounded_keeps_zero(self):
        params = hc._queue_reentry_params(
            _args("t", queue_timeout_hours=0, queue_deadline_utc=""),
            None)
        self.assertEqual(params["queue_timeout_hours"], 0)
        self.assertNotIn("queue_deadline_utc", params)

    def test_outcome_status_mapping(self):
        self.assertEqual(hc._queue_status_for_outcome("batch_partial"),
                         "failed")
        self.assertEqual(
            hc._queue_status_for_outcome("batch_archive_pending"),
            "awaiting_archive")
        self.assertEqual(hc._queue_status_for_outcome("blocked_live_session"),
                         "failed")
        self.assertEqual(hc._queue_status_for_outcome("attempts_exhausted"),
                         "failed")
        self.assertEqual(hc._queue_status_for_outcome("queue_timeout"),
                         "queue_timeout")
        self.assertEqual(hc._queue_status_for_outcome("batch_completed"),
                         "delivered")
        self.assertIsNone(hc._queue_status_for_outcome("live_unreadable"))


class BatchTerminalQueueStateTest(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.root = Path(self.td.name)
        for sub in ("runs", "output", "logs", "model_cache"):
            (self.root / sub).mkdir(parents=True)
        registry = LeaseRegistry(
            path=self.root / "model_cache" / "leases.json", mirror=None)
        for p in (
            mock.patch.object(hc, "ROOT", self.root),
            mock.patch.object(hc, "OUTPUT_ROOT", self.root / "output"),
            mock.patch.object(hc, "RUNS", self.root / "runs"),
            mock.patch.object(hc, "_lease_registry",
                              return_value=registry),
            mock.patch.object(hc, "preflight_batch_specs",
                              return_value=None),
            mock.patch.object(hc, "_queue_sleep", lambda a, s: None),
        ):
            p.start()
        self.addCleanup(mock.patch.stopall)

    def _seed_batch(self, batch_id, specs, statuses):
        state = hc._new_batch_state(batch_id, specs)
        for entry, status in zip(state["specs"], statuses):
            entry["status"] = status
        hc._save_batch_state(batch_id, state)

    def test_batch_partial_persists_failed_and_locked_deadline(self):
        specs = [_spec("task-a", "A"), _spec("task-b", "B")]
        self._seed_batch("batch-1", specs, ["completed", "failed"])
        verdict = hc._deliver_batch(
            _args("batch-1"), specs, 2, FUTURE, 24.0, 600)
        self.assertEqual(verdict["outcome"], "batch_partial")
        queue = hc._load_queue_state("batch-1")
        self.assertEqual(queue["status"], "failed")
        self.assertEqual(queue["queue_deadline_utc"], FUTURE)
        # Absolute deadline locked in reentry; no relative 24 h that
        # a guardian re-entry could restart.
        self.assertEqual(queue["reentry"]["queue_deadline_utc"], FUTURE)
        self.assertNotIn("queue_timeout_hours", queue["reentry"])

    def test_batch_archive_pending_persists_awaiting_archive(self):
        specs = [_spec("task-a", "A")]
        self._seed_batch("batch-2", specs, ["awaiting_archive"])
        verdict = hc._deliver_batch(
            _args("batch-2"), specs, 2, FUTURE, 24.0, 600)
        self.assertEqual(verdict["outcome"], "batch_archive_pending")
        self.assertEqual(hc._load_queue_state("batch-2")["status"],
                         "awaiting_archive")

    def test_reentry_past_deadline_closes_queue_timeout(self):
        # Existing queueing state whose absolute deadline has passed:
        # deliver_task closes it gracefully instead of raising.
        hc._save_queue_state("task-x", {
            "schema_version": hc.QUEUE_STATE_SCHEMA_VERSION,
            "production_task_id": "task-x",
            "queue_deadline_utc": PAST,
            "status": "queueing",
            "reentry": {"production_task_id": "task-x",
                        "queue_deadline_utc": PAST,
                        "queue_timeout_hours": 24},
        })
        result = hc.deliver_task(_args("task-x", queue_deadline_utc=PAST))
        self.assertEqual(result["outcome"], "queue_timeout")
        queue = hc._load_queue_state("task-x")
        self.assertEqual(queue["status"], "queue_timeout")
        self.assertEqual(queue["queue_deadline_utc"], PAST)
        self.assertNotIn("queue_timeout_hours", queue["reentry"])


class GuardianExpiryTest(unittest.TestCase):
    def test_expired_queueing_becomes_queue_timeout(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "model_cache").mkdir(parents=True)
            (root / "logs").mkdir(parents=True)
            state_path = (root / "model_cache"
                          / "h3_queue_state_guard-task.json")
            state_path.write_text(json.dumps({
                "production_task_id": "guard-task",
                "status": "queueing",
                "queue_deadline_utc": PAST,
                "reentry": {"production_task_id": "guard-task",
                            "task_spec": ["config/a.json"],
                            "queue_deadline_utc": PAST,
                            "queue_timeout_hours": 24},
            }), encoding="utf-8")
            wrapper = root / "wrapper.sh"
            wrapper.write_text("#!/usr/bin/env bash\nexit 0\n")
            wrapper.chmod(0o755)
            env = {**os.environ, "H3_GUARDIAN_ROOT": str(root),
                   "H3_GUARDIAN_WRAPPER": str(wrapper)}
            out = subprocess.run(
                ["bash", str(GUARDIAN), "--check",
                 "--production-task-id", "guard-task"],
                capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("queue_timeout", out.stdout)
            state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(state["status"], "queue_timeout")
            self.assertEqual(state["queue_deadline_utc"], PAST)
            self.assertNotIn("queue_timeout_hours", state["reentry"])
            log = (root / "logs" / "queue_guardian_guard-task.log")
            self.assertIn("queue_timeout", log.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

"""v0.4.2 M042-5 tests: queue reentry parameters + the
ensure_queue_alive.sh guardian (check / pause / unpause).

Offline only (0 CU): the guardian never creates a GPU session; the
relaunch target is a stub wrapper script in a temp fake repo root.
"""

from __future__ import annotations

import fcntl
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

GUARDIAN = ROOT / "scripts" / "ensure_queue_alive.sh"
FUTURE = "2099-01-01T00:00:00Z"
PAST = "2000-01-01T00:00:00Z"


def _reentry_args(**over):
    args = SimpleNamespace(
        production_task_id="guard-task", task_spec=["config/a.json"],
        batch_spec=None, max_task_attempts=2, queue_timeout_hours=24,
        queue_deadline_utc=FUTURE, wave_cooldown_sec=600,
        allocation_rounds=0, bootstrap_mode=None, keep_warm_ttl=0,
        warm_claim_policy=None, task_deadline_utc="",
        project_budget_cu=30.0, per_session_budget_cu=25.0,
        restore_local=False, no_restore_local=False,
        authorize_new_task=True, run_id="h3-20261209T000000Z-guard1")
    for k, v in over.items():
        setattr(args, k, v)
    return args


class QueueReentryParamsTest(unittest.TestCase):
    def test_omits_authorize_new_task_and_run_id(self):
        params = hc._queue_reentry_params(_reentry_args())
        self.assertNotIn("authorize_new_task", params)
        self.assertNotIn("run_id", params)
        # No credential-shaped key may ever be persisted.
        for key in params:
            self.assertNotIn("token", key.lower())
            self.assertNotIn("secret", key.lower())
            self.assertNotIn("password", key.lower())
            self.assertNotIn("credential", key.lower())

    def test_includes_specs_budgets_and_queue_params(self):
        params = hc._queue_reentry_params(_reentry_args())
        self.assertEqual(params["production_task_id"], "guard-task")
        self.assertEqual(params["task_spec"], ["config/a.json"])
        self.assertEqual(params["project_budget_cu"], 30.0)
        self.assertEqual(params["per_session_budget_cu"], 25.0)
        self.assertEqual(params["queue_timeout_hours"], 24)
        self.assertEqual(params["queue_deadline_utc"], FUTURE)
        self.assertEqual(params["max_task_attempts"], 2)

    def test_skips_none_and_batch_spec_variant(self):
        params = hc._queue_reentry_params(
            _reentry_args(task_spec=None, batch_spec="config/batch.json",
                          bootstrap_mode=None, warm_claim_policy=None))
        self.assertNotIn("task_spec", params)
        self.assertNotIn("bootstrap_mode", params)
        self.assertNotIn("warm_claim_policy", params)
        self.assertEqual(params["batch_spec"], "config/batch.json")

    def test_save_queue_state_round_trip_with_reentry(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        root = Path(td.name)
        (root / "model_cache").mkdir(parents=True)
        with mock.patch.object(hc, "ROOT", root):
            hc._save_queue_state("guard-task", {
                "schema_version": hc.QUEUE_STATE_SCHEMA_VERSION,
                "production_task_id": "guard-task",
                "status": "queueing",
                "reentry": hc._queue_reentry_params(_reentry_args()),
                "updated_at_utc": FUTURE,
            })
            state = hc._load_queue_state("guard-task")
        self.assertEqual(state["status"], "queueing")
        self.assertEqual(state["reentry"]["task_spec"], ["config/a.json"])
        self.assertNotIn("authorize_new_task", state["reentry"])
        mode = (root / "model_cache"
                / "h3_queue_state_guard-task.json").stat().st_mode & 0o777
        self.assertEqual(mode, 0o600)


class GuardianScriptTest(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.fake_root = Path(self.td.name) / "repo"
        (self.fake_root / "model_cache").mkdir(parents=True)
        (self.fake_root / "scripts").mkdir(parents=True)
        (self.fake_root / "logs").mkdir(parents=True)
        # Stub wrapper: records its argv, exits 0, never touches a GPU.
        self.stub = self.fake_root / "scripts" / "run_h3_task.sh"
        self.stub.write_text(
            "#!/bin/sh\n"
            f"echo \"$@\" >> \"{self.fake_root / 'stub_calls.log'}\"\n"
            "exit 0\n")
        self.stub.chmod(0o755)
        self.env = dict(os.environ)
        self.env["H3_GUARDIAN_ROOT"] = str(self.fake_root)
        self.env["H3_GUARDIAN_WRAPPER"] = str(self.stub)

    def _state(self, task_id, status="queueing", deadline=FUTURE,
               reentry=True):
        state = {"schema_version": 1, "production_task_id": task_id,
                 "status": status, "queue_deadline_utc": deadline,
                 "updated_at_utc": "2026-12-09T00:00:00Z"}
        if reentry:
            state["reentry"] = {
                "production_task_id": task_id,
                "task_spec": ["config/a.json"],
                "max_task_attempts": 2, "queue_timeout_hours": 24,
                "queue_deadline_utc": deadline,
                "project_budget_cu": 30.0, "per_session_budget_cu": 25.0}
        path = (self.fake_root / "model_cache"
                / f"h3_queue_state_{task_id}.json")
        path.write_text(json.dumps(state))
        return path

    def _run_guardian(self, *argv):
        return subprocess.run(
            ["bash", str(GUARDIAN), *argv], capture_output=True, text=True,
            env=self.env, timeout=60)

    def _stub_calls(self):
        log = self.fake_root / "stub_calls.log"
        return log.read_text(encoding="utf-8") if log.is_file() else ""

    def test_check_relaunches_queueing_free_lock(self):
        self._state("guard-task")
        proc = self._run_guardian("--check")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        # The stub runs in the background; give it a moment to record.
        import time  # noqa: PLC0415

        for _ in range(50):
            if "guard-task" in self._stub_calls():
                break
            time.sleep(0.1)
        calls = self._stub_calls()
        self.assertIn("--confirm-live", calls)
        self.assertIn("--deliver", calls)
        self.assertIn("--production-task-id guard-task", calls)
        self.assertIn("--task-spec config/a.json", calls)
        self.assertNotIn("--authorize-new-task", calls)
        self.assertNotIn("--run-id", calls)
        log = self.fake_root / "logs" / "queue_guardian_guard-task.log"
        self.assertTrue(log.is_file())

    def test_check_skips_delivered_paused_past_deadline_no_reentry(self):
        self._state("delivered-task", status="delivered")
        self._state("paused-task", status="paused")
        self._state("expired-task", deadline=PAST)
        self._state("no-reentry-task", reentry=False)
        proc = self._run_guardian("--check")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        import time  # noqa: PLC0415

        time.sleep(0.5)
        self.assertEqual(self._stub_calls(), "")

    def test_check_skips_when_lock_held(self):
        self._state("locked-task")
        lock_path = (self.fake_root / "model_cache"
                     / "h3_task_locked-task.lock")
        lock_path.write_bytes(b"")
        os.chmod(lock_path, 0o600)
        fd = os.open(lock_path, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            proc = self._run_guardian(
                "--check", "--production-task-id", "locked-task")
            self.assertEqual(proc.returncode, 0, proc.stderr)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
        import time  # noqa: PLC0415

        time.sleep(0.5)
        self.assertEqual(self._stub_calls(), "")

    def test_check_filters_by_production_task_id(self):
        self._state("guard-task")
        self._state("other-task")
        proc = self._run_guardian("--check", "--production-task-id",
                                  "other-task")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        import time  # noqa: PLC0415

        for _ in range(50):
            if "other-task" in self._stub_calls():
                break
            time.sleep(0.1)
        calls = self._stub_calls()
        self.assertIn("other-task", calls)
        self.assertNotIn("guard-task", calls)

    def test_pause_unpause_round_trip(self):
        self._state("guard-task")
        proc = self._run_guardian("--pause", "guard-task")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        state = json.loads((self.fake_root / "model_cache"
                            / "h3_queue_state_guard-task.json").read_text())
        self.assertEqual(state["status"], "paused")
        # A paused queue is never relaunched.
        self._run_guardian("--check")
        import time  # noqa: PLC0415

        time.sleep(0.5)
        self.assertEqual(self._stub_calls(), "")
        proc = self._run_guardian("--unpause", "guard-task")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        state = json.loads((self.fake_root / "model_cache"
                            / "h3_queue_state_guard-task.json").read_text())
        self.assertEqual(state["status"], "queueing")

    def test_unpause_refuses_non_paused_and_pause_unknown_fails(self):
        self._state("guard-task")
        proc = self._run_guardian("--unpause", "guard-task")
        self.assertNotEqual(proc.returncode, 0)
        proc = self._run_guardian("--pause", "no-such-task")
        self.assertNotEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()

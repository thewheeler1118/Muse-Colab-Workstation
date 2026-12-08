"""v0.4.1 (TASK-HOTFIX-V041): cross-task warm-pool watchdog abdication.

The v0.4.0 M040-2 handover left a hazard: after rebind_session_task
hands a warm session from task A to task B, A's old watch() loop kept
polling with A's ledger hard-stop and could stop B's GPU the moment
the cumulative spend crossed A's line. The fix has two layers:

1. watch()'s poll loop re-checks record ownership on every poll and
   abdicates (return 0, no stop) as soon as the record names another
   task or run.
2. watch() stamps its pid on the managed record and the ready file;
   rebind_session_task converges (SIGTERM) the prior watchdog before
   the record moves.

Strictly 0.00 CU: no GPU, no live CLI, no Drive. The live layer
(query_session_state, read_live_usage, stop) is mocked; the
convergence test spawns a local `sleep` process whose argv names
this module and the session, exactly like a real `watch` subprocess.

Task-book scenario: A started at 337.86 CU and spent 18 CU (hard
stop 307.86); B started later at 319.86 CU and spent 16 CU (hard
stop 289.86). Live balance 303.86 CU is below A's line but above
B's — A's watchdog would kill the session, B's must keep guarding.
"""
import datetime
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import h3_session_watchdog as wd
from h3_session_watchdog import (
    SessionState, _converge_prior_watchdog, _stamp_watchdog_pid,
    load_managed_sessions, rebind_session_task, record_session,
    should_stop, watch,
)

SID = "muse-h3-v041-test"
TASK_A = "h3-v041-task-a"
TASK_B = "h3-v041-task-b"
RUN_A = "h3-20261206T120000Z-aaaaaa"
RUN_B = "h3-20261206T130000Z-bbbbbb"

# Task-book numbers: A 337.86 - 18 = 319.86 when B starts;
# B 319.86 - 16 = 303.86 live now.
BALANCE_NOW = 303.86
INITIAL_A = 337.86
INITIAL_B = 319.86


def _future_deadline(hours=1):
    return (datetime.datetime.now(datetime.timezone.utc)
            + datetime.timedelta(hours=hours)).isoformat()


def _ledger_doc(task, initial, spent):
    return {
        "schema_version": 1,
        "production_task_id": task,
        "project_budget_cu": 30.0,
        "per_session_budget_cu": 25.0,
        "initial_balance_cu": initial,
        "hard_stop_balance_cu": initial - 30.0,
        "max_observed_spent_cu": spent,
        "prior_task_unbilled_reserve_cu": 0.0,
        "run_ids": [],
        "authorized": True,
    }


def _ledger_file(d, task, initial, spent):
    path = Path(d) / f"ledger-{task}.json"
    path.write_text(json.dumps(_ledger_doc(task, initial, spent)),
                    encoding="utf-8")
    return path


class AbdicationTest(unittest.TestCase):
    def _record(self, state, task=TASK_A, run=RUN_A):
        record_session(SID, "G4", run, _future_deadline(), path=state,
                       production_task_id=task)
        return load_managed_sessions(path=state)

    def _watch_mocks(self, stored_seq, ledger_path, ready_path=None):
        """Mocks for a watch() that must abdicate (or run) without
        ever touching the live layer after the handover."""
        patches = [
            mock.patch.object(wd, "load_managed_sessions",
                              side_effect=list(stored_seq)),
            mock.patch.object(wd, "_stamp_watchdog_pid",
                              return_value=True),
            mock.patch.object(wd, "LEDGER_PATH", ledger_path),
            mock.patch.object(wd, "query_session_state",
                              side_effect=AssertionError(
                                  "must not query the session after handover")),
            mock.patch.object(wd, "stop_managed_session",
                              side_effect=AssertionError(
                                  "must never stop the session after handover")),
            mock.patch("h3_budget.read_live_usage",
                       side_effect=AssertionError(
                           "must not read usage after handover")),
            mock.patch("auth_support.resolve_colab_executable",
                       return_value="/usr/bin/colab"),
        ]
        for p in patches:
            p.start()
        self.addCleanup(mock.patch.stopall)
        return ready_path

    def test_old_watchdog_abdicates_on_task_rebind(self):
        with tempfile.TemporaryDirectory() as d:
            state = Path(d) / "sessions.json"
            stored_a = self._record(state)
            stored_b = [dict(s, production_task_id=TASK_B, run_id=RUN_B)
                        for s in stored_a]
            ledger = Path(d) / "ledger.json"  # absent: ledger None
            ready = Path(d) / "ready.json"
            self._watch_mocks([stored_a, stored_b], ledger)
            with mock.patch.object(wd, "mark_session_stopped") as marked:
                rc = watch(SID, production_task_id=TASK_A, poll_sec=0.01,
                           ready_path=ready)
            self.assertEqual(rc, 0)
            marked.assert_not_called()
            # The ready file still proves the watch started bound to A.
            ready_doc = json.loads(ready.read_text(encoding="utf-8"))
            self.assertEqual(ready_doc["production_task_id"], TASK_A)
            self.assertEqual(ready_doc["watchdog_pid"], os.getpid())

    def test_old_watchdog_abdicates_on_run_rebind_only(self):
        # Same task, new run id (e.g. a same-task re-deliver): the old
        # watchdog still abdicates — its run is no longer the live one.
        with tempfile.TemporaryDirectory() as d:
            state = Path(d) / "sessions.json"
            stored_a = self._record(state)
            stored_b = [dict(s, run_id=RUN_B) for s in stored_a]
            ledger = Path(d) / "ledger.json"
            self._watch_mocks([stored_a, stored_b], ledger)
            with mock.patch.object(wd, "mark_session_stopped") as marked:
                rc = watch(SID, production_task_id=TASK_A, poll_sec=0.01)
            self.assertEqual(rc, 0)
            marked.assert_not_called()

    def test_task_book_scenario_a_line_would_kill_b_line_holds(self):
        # Direct should_stop proof for the task-book numbers: live
        # 303.86 CU is below A's hard stop (307.86) but above B's
        # (289.86), so A's watchdog would have stopped the session
        # while B's must keep guarding it.
        with tempfile.TemporaryDirectory() as d:
            state = Path(d) / "sessions.json"
            stored = self._record(state)
            rec = stored[0]
            ledger_a = _ledger_doc(TASK_A, INITIAL_A, 18.0)
            ledger_b = _ledger_doc(TASK_B, INITIAL_B, 16.0)
            stop_a, reason_a = should_stop(rec, BALANCE_NOW, ledger_a)
            self.assertTrue(stop_a)
            self.assertEqual(reason_a, "hard-stop balance reached")
            stop_b, _reason_b = should_stop(rec, BALANCE_NOW, ledger_b)
            self.assertFalse(stop_b)

    def test_new_watchdog_b_guards_b_ledger_boundary(self):
        # B's watchdog, bound to B's ledger at live 303.86 CU, polls
        # twice without stopping (B's line is 289.86) and only exits
        # when the session itself reports STOPPED.
        with tempfile.TemporaryDirectory() as d:
            state = Path(d) / "sessions.json"
            stored_b = self._record(state, task=TASK_B, run=RUN_B)
            ledger_b = _ledger_file(d, TASK_B, INITIAL_B, 16.0)
            states = [SessionState.ACTIVE, SessionState.ACTIVE,
                      SessionState.STOPPED]
            with mock.patch.object(wd, "load_managed_sessions",
                                  return_value=stored_b), \
                    mock.patch.object(wd, "_stamp_watchdog_pid",
                                      return_value=True), \
                    mock.patch.object(wd, "mark_session_stopped") as marked, \
                    mock.patch.object(wd, "LEDGER_PATH", ledger_b), \
                    mock.patch.object(wd, "query_session_state",
                                      side_effect=states), \
                    mock.patch.object(wd, "stop_managed_session",
                                      side_effect=AssertionError(
                                          "B must not stop a live session "
                                          "inside its own budget")), \
                    mock.patch("h3_budget.read_live_usage",
                               return_value={"balance": BALANCE_NOW,
                                             "rate": 0.0}), \
                    mock.patch("auth_support.resolve_colab_executable",
                               return_value="/usr/bin/colab"):
                rc = watch(SID, production_task_id=TASK_B, poll_sec=0.01)
            self.assertEqual(rc, 0)
            marked.assert_called_once_with(SID, SessionState.STOPPED)


class WatchdogPidTest(unittest.TestCase):
    def test_stamp_records_pid_only_while_bound(self):
        with tempfile.TemporaryDirectory() as d:
            state = Path(d) / "sessions.json"
            record_session(SID, "G4", RUN_A, _future_deadline(), path=state,
                           production_task_id=TASK_A)
            self.assertTrue(
                _stamp_watchdog_pid(SID, TASK_A, RUN_A, path=state))
            rec = load_managed_sessions(path=state)[0]
            self.assertEqual(rec["watchdog_pid"], os.getpid())
            # After a rebind to B, stamping with A's binding refuses
            # and the record no longer names any watchdog pid.
            rebind_session_task(SID, TASK_B, RUN_B, _future_deadline(),
                                path=state)
            self.assertFalse(
                _stamp_watchdog_pid(SID, TASK_A, RUN_A, path=state))
            rec = load_managed_sessions(path=state)[0]
            self.assertIsNone(rec.get("watchdog_pid"))
            # B's binding stamps fine.
            self.assertTrue(
                _stamp_watchdog_pid(SID, TASK_B, RUN_B, path=state))
            rec = load_managed_sessions(path=state)[0]
            self.assertEqual(rec["watchdog_pid"], os.getpid())

    def test_converge_rejects_bogus_pids(self):
        self.assertFalse(_converge_prior_watchdog(None, SID))
        self.assertFalse(_converge_prior_watchdog("", SID))
        self.assertFalse(_converge_prior_watchdog("not-a-pid", SID))
        self.assertFalse(_converge_prior_watchdog(-1, SID))
        self.assertFalse(_converge_prior_watchdog(os.getpid(), SID))
        # A live pid that is not a watchdog process is left alone.
        self.assertFalse(_converge_prior_watchdog(1, SID))

    def _set_pid(self, state, pid):
        def _set(s):
            s["watchdog_pid"] = pid
            return True
        wd._mutate_session(SID, state, _set)

    def test_rebind_converges_prior_watchdog_process(self):
        with tempfile.TemporaryDirectory() as d:
            state = Path(d) / "sessions.json"
            record_session(SID, "G4", RUN_A, _future_deadline(), path=state,
                           production_task_id=TASK_A)
            # A live process whose argv names this module and the
            # session, exactly like a real `watch` subprocess.
            proc = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)",
                 "h3_session_watchdog", SID])
            # Reap promptly once it dies, so the zombie does not mask
            # the exit check.
            threading.Thread(target=proc.wait, daemon=True).start()
            self.addCleanup(proc.kill)
            self._set_pid(state, proc.pid)
            rec = rebind_session_task(SID, TASK_B, RUN_B,
                                      _future_deadline(), path=state)
            self.assertEqual(rec["production_task_id"], TASK_B)
            self.assertEqual(rec["run_id"], RUN_B)
            self.assertEqual(rec["prior_watchdog_pid"], proc.pid)
            self.assertTrue(rec["prior_watchdog_converged"])
            self.assertIsNone(rec.get("watchdog_pid"))
            proc.wait(timeout=5)
            self.assertIsNotNone(proc.returncode)

    def test_rebind_leaves_non_watchdog_process_alone(self):
        with tempfile.TemporaryDirectory() as d:
            state = Path(d) / "sessions.json"
            record_session(SID, "G4", RUN_A, _future_deadline(), path=state,
                           production_task_id=TASK_A)
            proc = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)"])
            self.addCleanup(proc.kill)
            try:
                self._set_pid(state, proc.pid)
                rec = rebind_session_task(SID, TASK_B, RUN_B,
                                          _future_deadline(), path=state)
                alive_after_rebind = proc.poll() is None
            finally:
                proc.kill()
                proc.wait(timeout=5)
            # The rebind itself still succeeds; only the convergence
            # is skipped when the pid is not this session's watchdog.
            self.assertEqual(rec["production_task_id"], TASK_B)
            self.assertEqual(rec["prior_watchdog_pid"], proc.pid)
            self.assertFalse(rec["prior_watchdog_converged"])
            self.assertTrue(alive_after_rebind)


if __name__ == "__main__":
    unittest.main()

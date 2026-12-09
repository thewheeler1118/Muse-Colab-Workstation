"""v0.4.2 M042-3 tests: dynamic session-deadline refresh once a real
positive rate appears.

Offline only (0 CU): all Colab CLI, Drive, and sleep calls are
mocked/injected. No GPU session is ever created live.
"""

from __future__ import annotations

import datetime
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
import h3_session_watchdog as hwd  # noqa: E402
from tests.test_fault_injection import (  # noqa: E402
    ChainHarness,
    RUN_ID,
    TASK,
    _args as _run_args,
)

FUTURE = "2099-01-01T00:00:00Z"


def _utc(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _ctx(root, session="sess-1", started_ago_sec=600, rate_lagging=True,
         deadline_utc=None, max_rate=14.0):
    now = datetime.datetime.now(datetime.timezone.utc)
    started = now - datetime.timedelta(seconds=started_ago_sec)
    ledger_path = root / "model_cache" / f"h3_production_budget_{TASK}.json"
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps({
        "production_task_id": TASK, "project_budget_cu": 30.0,
        "hard_stop_balance_cu": 120.0, "max_observed_spent_cu": 0.0,
        "run_ids": [RUN_ID], "authorized": True}))
    return {
        "session": session,
        "args": SimpleNamespace(max_rate_cu_h=max_rate,
                                max_wall_sec=7200,
                                per_session_budget_cu=25.0,
                                project_budget_cu=30.0,
                                production_task_id=TASK),
        "ledger": json.loads(ledger_path.read_text(encoding="utf-8")),
        "ledger_path": ledger_path,
        "session_started_at_utc": _utc(started),
        "current_deadline_utc": deadline_utc or _utc(
            now + datetime.timedelta(seconds=3600)),
        "lagging": rate_lagging,
        "refreshed": False,
    }


class MaybeRefreshDeadlineTest(unittest.TestCase):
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

    def test_lagging_plus_real_rate_refreshes_deadline(self):
        ctx = _ctx(self.root)
        with mock.patch.object(hwd, "update_session_deadline",
                               return_value={"ok": True}) as upd, \
             mock.patch.object(hc, "_update_gpu_lease_deadline",
                               return_value=None) as lease:
            new_deadline = hc._maybe_refresh_session_deadline(
                ctx, live_rate=5.0, live_balance_cu=150.0,
                session_spent_cu=2.0)
        self.assertIsNotNone(new_deadline)
        self.assertTrue(ctx["refreshed"])
        upd.assert_called_once()
        lease.assert_called_once()
        # The ledger records the refreshed deadline.
        ledger = json.loads(ctx["ledger_path"].read_text(encoding="utf-8"))
        self.assertEqual(ledger.get("session_deadline_utc"), new_deadline)
        # A second call is a no-op (refresh happens once per session).
        with mock.patch.object(hwd, "update_session_deadline") as upd2:
            self.assertIsNone(hc._maybe_refresh_session_deadline(
                ctx, live_rate=5.0, live_balance_cu=150.0,
                session_spent_cu=2.0))
        upd2.assert_not_called()

    def test_not_lagging_is_noop(self):
        ctx = _ctx(self.root, rate_lagging=False)
        with mock.patch.object(hwd, "update_session_deadline") as upd:
            self.assertIsNone(hc._maybe_refresh_session_deadline(
                ctx, live_rate=5.0, live_balance_cu=150.0))
        upd.assert_not_called()

    def test_rate_zero_none_or_over_max_is_noop(self):
        for bad_rate in (0, 0.0, None, -1.0, 14.01, 100.0):
            ctx = _ctx(self.root)
            with mock.patch.object(hwd, "update_session_deadline") as upd:
                self.assertIsNone(
                    hc._maybe_refresh_session_deadline(
                        ctx, live_rate=bad_rate, live_balance_cu=150.0),
                    msg=f"rate={bad_rate!r}")
            upd.assert_not_called()

    def test_lifetime_cap_binds_near_4h(self):
        # Session started ~3h50m ago: only ~10m of lifetime remains,
        # so the refreshed deadline is capped by the 14400 s lifetime,
        # not by the budget math.
        ctx = _ctx(self.root, started_ago_sec=3 * 3600 + 50 * 60)
        with mock.patch.object(hwd, "update_session_deadline",
                               return_value={"ok": True}), \
             mock.patch.object(hc, "_update_gpu_lease_deadline",
                               return_value=None):
            new_deadline = hc._maybe_refresh_session_deadline(
                ctx, live_rate=5.0, live_balance_cu=150.0,
                session_spent_cu=2.0)
        self.assertIsNotNone(new_deadline)
        now = datetime.datetime.now(datetime.timezone.utc)
        parsed = datetime.datetime.fromisoformat(new_deadline)
        self.assertLessEqual((parsed - now).total_seconds(), 660)
        self.assertGreaterEqual((parsed - now).total_seconds(), 240)

    def test_budget_refusal_is_noop(self):
        # No budget headroom left (spent == per-session cap): the
        # refresh refuses instead of extending the deadline.
        ctx = _ctx(self.root)
        with mock.patch.object(hwd, "update_session_deadline") as upd:
            self.assertIsNone(hc._maybe_refresh_session_deadline(
                ctx, live_rate=5.0, live_balance_cu=150.0,
                session_spent_cu=25.0))
        upd.assert_not_called()

    def test_watchdog_failure_does_not_kill_run(self):
        ctx = _ctx(self.root)
        with mock.patch.object(hwd, "update_session_deadline",
                               side_effect=RuntimeError("watchdog down")), \
             mock.patch.object(hc, "_update_gpu_lease_deadline",
                               return_value=None):
            # A failed refresh returns None and never raises: the run
            # continues on its conservative deadline.
            self.assertIsNone(hc._maybe_refresh_session_deadline(
                ctx, live_rate=5.0, live_balance_cu=150.0,
                session_spent_cu=2.0))
        self.assertFalse(ctx["refreshed"])


class ChainDeadlineRefreshTest(unittest.TestCase):
    """ChainHarness: the cold path starts lagging (rate None on the
    probe), then a real positive rate appears at the tail — the
    refresh is called with that live rate."""

    def setUp(self):
        self.h = ChainHarness(self)
        self.addCleanup(self.h.close)
        # First inspect: no sessions, rate None (billing table has not
        # ticked yet); later inspects: rate 5.0.
        self.h.inspect_plan = [
            {"cu_balance": 150.0, "rate": None, "sessions": []},
            {"cu_balance": 150.0, "rate": 5.0, "sessions": []},
            {"cu_balance": 148.0, "rate": 5.0,
             "sessions": [{"id": "muse-h3-test"}]},
        ]
        self.refresh_calls = []
        real_refresh = hc._maybe_refresh_session_deadline

        def _recording(ctx, **kw):
            self.refresh_calls.append(kw.get("live_rate"))
            return real_refresh(ctx, **kw)

        self.h._po(hc, "_maybe_refresh_session_deadline",
                   side_effect=_recording)

    def test_refresh_called_with_real_rate(self):
        res = self.h.run()
        # The run delivered (video present) and the refresh was
        # invoked once a real positive rate was read.
        self.assertIn("video", res)
        self.assertIn(5.0, self.refresh_calls)


if __name__ == "__main__":
    unittest.main()

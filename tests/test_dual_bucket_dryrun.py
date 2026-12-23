"""v0.5.0-dev dual-bucket dry-run tests (Issue #34)."""
import json
import tempfile
import unittest
from pathlib import Path

import dual_bucket_runner
from dual_bucket_runner import check_wallclock_hours, run_dry_run

ROOT = Path(__file__).resolve().parents[1]


def sample_manifest():
    return json.loads(
        (ROOT / "schemas" / "sample_v05_dual_manifest.json").read_text())


class DualBucketDryRunTest(unittest.TestCase):
    def run_sample(self, tmp, **kwargs):
        logs = []
        defaults = {"batch_cu_cap": 60.0, "starting_balance_cu": 200.0,
                    "min_balance_floor_cu": 100.0}
        defaults.update(kwargs)
        result = run_dry_run(sample_manifest(), tmp, log=logs.append,
                             **defaults)
        return result, logs

    def test_bucket_order_boundary_fallback_and_bonus(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, logs = self.run_sample(tmp)
            self.assertEqual(
                result["simulated_done"],
                ["h3-dialogue-p0", "h3-dialogue-p1", "wan-action-p1",
                 "wan-interp-p2", "wan-bonus-p3"])
            self.assertTrue(result["clean_boundary"])
            self.assertEqual(result["fallbacks"], ["wan-interp-p2"])
            text = "\n".join(logs)
            self.assertLess(text.index("BUCKET1_H3"),
                            text.index("CLEAN_BOUNDARY"))
            self.assertLess(text.index("CLEAN_BOUNDARY"),
                            text.index("BUCKET2_WAN"))
            self.assertIn("FALLBACK wan-interp-p2", text)
            self.assertIn("BONUS_POOL open", text)
            # Simulated markers are JSON, never fake MP4s.
            markers = list(Path(tmp).rglob("*.dryrun.json"))
            self.assertEqual(len(markers), 5)
            self.assertEqual(list(Path(tmp).rglob("*.mp4")), [])

    def test_ledger_resume_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, _ = self.run_sample(tmp)
            self.assertEqual(len(first["simulated_done"]), 5)
            second, logs = self.run_sample(tmp)
            self.assertEqual(second["simulated_done"], [])
            self.assertEqual(len(second["skipped_done"]), 5)
            ledger = (Path(tmp) / "RUN_LEDGER.jsonl").read_text(
            ).splitlines()
            done = [json.loads(line) for line in ledger
                    if json.loads(line).get("status") == "DONE"]
            self.assertEqual(len(done), 5)

    def test_cu_cap_stops_before_unit(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, logs = self.run_sample(tmp, batch_cu_cap=8.0)
            self.assertEqual(result["simulated_done"],
                             ["h3-dialogue-p0"])
            self.assertIn("batch CU cap", result["stopped_reason"])

    def test_balance_floor_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, _ = self.run_sample(
                tmp, starting_balance_cu=108.0,
                min_balance_floor_cu=100.0, batch_cu_cap=None)
            self.assertEqual(result["simulated_done"],
                             ["h3-dialogue-p0"])
            self.assertIn("balance floor", result["stopped_reason"])

    def test_bonus_pool_closed_without_headroom(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, logs = self.run_sample(tmp, batch_cu_cap=20.0)
            self.assertNotIn("wan-bonus-p3", result["simulated_done"])
            self.assertEqual(result["bonus_skipped"], ["wan-bonus-p3"])
            self.assertIn("BONUS_POOL closed", "\n".join(logs))

    def test_hard_deadline_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, _ = self.run_sample(
                tmp, now="2026-12-23T00:00:00Z",
                hard_deadline_iso="2026-12-23T00:10:00Z")
            self.assertEqual(result["simulated_done"], [])
            self.assertIn("hard deadline", result["stopped_reason"])

    def test_wallclock_default_4h_no_warning(self):
        self.assertEqual(check_wallclock_hours(None), 4.0)
        self.assertEqual(check_wallclock_hours(4.0), 4.0)
        self.assertIsNone(dual_bucket_runner.wallclock_warning(4.0))
        with tempfile.TemporaryDirectory() as tmp:
            _, logs = self.run_sample(tmp)
            self.assertNotIn("WARNING", "\n".join(logs))

    def test_wallclock_10h_accepted_with_warning(self):
        self.assertEqual(check_wallclock_hours(10.0), 10.0)
        with tempfile.TemporaryDirectory() as tmp:
            result, logs = self.run_sample(
                tmp, session_wallclock_hours=10.0)
            self.assertEqual(len(result["simulated_done"]), 5)
            text = "\n".join(logs)
            self.assertIn("WARNING", text)
            self.assertIn("14400", text)
            self.assertIn("NOT_VERIFIED", text)
            for valve in ("--batch-cu-cap", "--min-balance-floor-cu",
                          "--hard-deadline-iso", "Drive checkpoint"):
                self.assertIn(valve, text)

    def test_wallclock_bounds(self):
        self.assertEqual(check_wallclock_hours(12.0), 12.0)
        for bad in (12.1, 0, 0.0, -1.0):
            with self.assertRaises(ValueError):
                check_wallclock_hours(bad)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                self.run_sample(tmp, session_wallclock_hours=12.1)

    def test_wallclock_gate_stops_long_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, _ = self.run_sample(
                tmp, session_wallclock_hours=0.4)
            self.assertEqual(result["simulated_done"], [])
            self.assertIn("wallclock", result["stopped_reason"])

    def test_interpolation_lora_disables_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, _ = self.run_sample(tmp, has_interpolation_lora=True)
            self.assertEqual(result["fallbacks"], [])

    def test_non_dry_run_cli_fails_closed(self):
        code = dual_bucket_runner.main(
            ["--manifest",
             str(ROOT / "schemas" / "sample_v05_dual_manifest.json")])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()

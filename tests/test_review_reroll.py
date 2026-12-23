"""v0.5.0-dev review / re-roll tests (Issue #34)."""
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from dual_engine_manifest import validate_manifest
from review_reroll import (
    contact_sheet_plan,
    export_reroll_manifest,
    extract_contact_sheet,
)

ROOT = Path(__file__).resolve().parents[1]


def sample_manifest():
    return json.loads(
        (ROOT / "schemas" / "sample_v05_dual_manifest.json").read_text())


class ReviewRerollTest(unittest.TestCase):
    def test_contact_sheet_plan(self):
        plan = contact_sheet_plan(294, 24)
        self.assertEqual([p["label"] for p in plan],
                         ["first", "p25", "p50", "p75", "last"])
        self.assertEqual(plan[0]["frame"], 0)
        self.assertEqual(plan[-1]["frame"], 293)
        self.assertAlmostEqual(plan[-1]["timestamp_s"], 293 / 24)
        self.assertAlmostEqual(plan[2]["fraction"], 0.5)
        with self.assertRaises(ValueError):
            contact_sheet_plan(0, 24)
        with self.assertRaises(ValueError):
            contact_sheet_plan(294, 0)

    def test_reroll_export_applies_overrides(self):
        queue = [
            {"unit_id": "h3-dialogue-p0", "action": "accept"},
            {"unit_id": "wan-action-p1", "action": "reroll",
             "seed": 1234, "prompt": "New action prompt."},
            {"unit_id": "wan-interp-p2", "action": "reject"},
        ]
        exported = export_reroll_manifest(sample_manifest(), queue)
        self.assertEqual([u["id"] for u in exported["units"]],
                         ["wan-action-p1"])
        self.assertEqual(exported["units"][0]["seed"], 1234)
        self.assertEqual(exported["units"][0]["prompt"],
                         "New action prompt.")
        self.assertEqual(validate_manifest(exported), [])

    def test_reroll_unknown_unit_and_bad_action(self):
        with self.assertRaises(ValueError):
            export_reroll_manifest(
                sample_manifest(),
                [{"unit_id": "nope", "action": "reroll"}])
        with self.assertRaises(ValueError):
            export_reroll_manifest(
                sample_manifest(),
                [{"unit_id": "wan-action-p1", "action": "maybe"}])
        with self.assertRaises(ValueError):
            export_reroll_manifest(
                sample_manifest(),
                [{"unit_id": "wan-action-p1", "action": "reroll"},
                 {"unit_id": "wan-action-p1", "action": "accept"}])

    def test_reroll_override_must_still_validate(self):
        with self.assertRaises(ValueError):
            export_reroll_manifest(
                sample_manifest(),
                [{"unit_id": "wan-action-p1", "action": "reroll",
                  "seed": -5}])

    @unittest.skipUnless(shutil.which("ffmpeg"),
                         "ffmpeg required for extraction test")
    def test_extract_contact_sheet_real_ffmpeg(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp4 = Path(tmp) / "clip.mp4"
            proc = subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                 "-i", "testsrc=duration=2:size=160x120:rate=24",
                 "-pix_fmt", "yuv420p", str(mp4)],
                capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out = extract_contact_sheet(mp4, Path(tmp) / "sheet.jpg",
                                        frames=48, fps=24)
            self.assertTrue(out.is_file())
            self.assertGreater(out.stat().st_size, 0)
            with self.assertRaises(FileNotFoundError):
                extract_contact_sheet(Path(tmp) / "missing.mp4",
                                      Path(tmp) / "x.jpg", 48, 24)


if __name__ == "__main__":
    unittest.main()

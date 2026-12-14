"""v0.4.3 M043-1 tests: inference-timeout double-deduction fix,
3600 s cap, per-GPU/frame admission, timeout-budget audit.

Offline only (0 CU): pure functions + mocked dispatch boundaries +
the ChainHarness batch chain. No GPU session is ever created live.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import h3_controller as hc  # noqa: E402
from h3_task_spec import TaskSpec  # noqa: E402
from tests.test_fault_injection import (  # noqa: E402
    ChainHarness,
    RUN_ID,
    TASK,
    _args as _run_args,
)
from tests.test_v040_m2_batch_warm import _job_ready, _write_spec  # noqa: E402

FAKE_SHA = "a" * 64


def _spec(task_id, prefix, frames, seed=1):
    return TaskSpec.from_dict({
        "task_id": task_id, "output_prefix": prefix,
        "ref_image_1": {"drive_file_id": "EXAMPLE_REF_1",
                        "sha256": FAKE_SHA},
        "prompt": "M043-1 test spec", "seed": seed,
        "animation_frames": frames, "tail_card_frames": 0,
    })


class RequiredWallTest(unittest.TestCase):
    def test_g4_examples(self):
        self.assertEqual(
            hc.required_spec_wall_seconds(_spec("t", "A", 294), "G4"), 1623)
        self.assertEqual(
            hc.required_spec_wall_seconds(_spec("t", "A", 345), "G4"), 1853)

    def test_a100_examples(self):
        for gpu in ("A100", "A100_HIGH_MEM", None, "UNKNOWN"):
            self.assertEqual(
                hc.required_spec_wall_seconds(_spec("t", "A", 294), gpu),
                2477, gpu)
            self.assertEqual(
                hc.required_spec_wall_seconds(_spec("t", "A", 345), gpu),
                2844, gpu)

    def test_timeout_formula_cap_and_floor(self):
        self.assertEqual(hc.INFERENCE_TIMEOUT_MAX_SEC, 3600)
        # Jin Fei Qu Full regression numbers: remaining 3778 s, ~2 s
        # elapsed since the budget was computed -> capped 3600, never
        # the double-deducted 140 s, never the old 1800 s cap.
        self.assertEqual(hc._inference_timeout_sec(3778, 2), 3600)
        self.assertEqual(hc._inference_timeout_sec(3778, 3518), 140)
        self.assertEqual(hc._inference_timeout_sec(2000, 0), 1880)
        self.assertEqual(hc._inference_timeout_sec(150, 100), 100)


class WarmDispatchTimeoutTest(unittest.TestCase):
    """_dispatch_warm_stage2 with a per-spec deadline base: the
    345-frame Full spec on A100 gets inference_timeout_sec 3600 and
    the decision lands in the audit log."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.root = Path(self.td.name)
        (self.root / "runs").mkdir(parents=True)
        self.records = []
        for p in (
            mock.patch.object(hc, "ROOT", self.root),
            mock.patch.object(hc, "RUNS", self.root / "runs"),
            mock.patch.object(hc, "validate_comfy_workflow",
                              return_value={}),
            mock.patch.object(hc, "_build_drive_upload_block",
                              side_effect=RuntimeError("no drive in test")),
            mock.patch.object(hc, "build_bootstrap_tar"),
            mock.patch.object(hc, "run_cli", return_value={}),
            mock.patch.object(hc, "_manifest_update"),
            mock.patch.object(hc, "record",
                              side_effect=self.records.append),
        ):
            p.start()
        self.addCleanup(mock.patch.stopall)

    def test_full_spec_timeout_3600_and_audit(self):
        spec = _spec("full-task", "Full", 345)
        ref = self.root / "ref.jpg"
        ref.write_bytes(b"fake")
        args = SimpleNamespace(
            run_id="h3-full-1", comfy_ref="c" * 40,
            production_task_id="full-task", workflow_api="wf.json",
            _ref_image_1_path=ref, _ref_image_2_path=ref,
            _gpu_model="A100", _session_spent_cu=16.43,
            keep_warm_ttl=0)
        # Budget computed 2 s ago (after 3518 s of wave history that
        # must NOT be deducted again).
        (self.root / "runs" / "h3-full-1").mkdir(parents=True)
        deadline_base = time.monotonic() - 2
        boot = hc._dispatch_warm_stage2(
            args, "sess-1", spec, self.root / "runs" / "h3-full-1",
            3778, 13.1, deadline_base)
        self.assertEqual(boot["task"]["inference_timeout_sec"], 3600)
        events = [r for r in self.records
                  if r.get("event") == "spec_timeout_budget_computed"]
        self.assertEqual(len(events), 1)
        ev = events[0]
        self.assertEqual(ev["run_id"], "h3-full-1")
        self.assertEqual(ev["variant"], "Full")
        self.assertEqual(ev["gpu_model"], "A100")
        self.assertEqual(ev["animation_frames"], 345)
        self.assertEqual(ev["budget_sec"], 3778)
        self.assertEqual(ev["inference_timeout_sec"], 3600)
        self.assertEqual(ev["required_wall_sec"], 2844)
        self.assertEqual(ev["rate_cu_h"], 13.1)
        self.assertEqual(ev["session_spent_cu"], 16.43)


class BatchAdmissionChainTest(unittest.TestCase):
    """_budget_i (2000 s) below required wall (2844 s for 345 frames
    on A100): the spec is session_exhausted, never dispatched, and
    consumes zero GPU attempts."""

    RUN_B = "h3-20261214T000000Z-v043b1"

    def setUp(self):
        self.h = ChainHarness(self)
        self.addCleanup(self.h.close)
        self.spec_a = _write_spec(
            self.h.root, "spec_a.json", task_id="batch-task-a",
            output_prefix="A", seed=1, frames=294, tail=0)
        self.spec_b = _write_spec(
            self.h.root, "spec_b.json", task_id="batch-task-b",
            output_prefix="Full", seed=2, frames=345, tail=0)
        b_mp4 = self.h.out_root / self.RUN_B / "Full.mp4"
        b_mp4.parent.mkdir(parents=True, exist_ok=True)
        b_mp4.write_bytes(b"fake-mp4")
        self.h.probe_output = "NVIDIA A100 80GB PCIe, 81920"
        # G4 capacity 503 -> fast-forward to A100 (the Jin Fei Qu card).
        self.h.new_failures = [RuntimeError("HTTP 503 Service Unavailable")]
        self.h.inspect_plan = [
            {"cu_balance": 276.04, "rate": 13.1, "sessions": []}]
        self.h.video_info = {**self.h.video_info, "frame_count": 294}
        self.h.job_probe_states = [
            _job_ready(RUN_ID, "A", frames=294, sha=self.h.sha)]
        real_allowed = hc.allowed_runtime_seconds

        def _allowed(rate, balance, ledger, **kw):
            # Spec B's remaining-budget computation (the only call
            # carrying session_spent_cu) grants exactly 2000 s.
            if "session_spent_cu" in kw:
                return 2000
            return real_allowed(rate, balance, ledger, **kw)

        self.h._po(hc, "allowed_runtime_seconds", side_effect=_allowed)

    def test_insufficient_remaining_rolls_session_exhausted(self):
        args = _run_args(
            task_spec=[str(self.spec_a), str(self.spec_b)],
            variant=None,
            _batch_run_ids={"batch-task-a": RUN_ID,
                            "batch-task-b": self.RUN_B},
            keep_warm_ttl=0)
        res = hc.run_variant(args)
        self.assertEqual([r["status"] for r in res["results"]],
                         ["completed", "session_exhausted"])
        self.assertIn("2000s", res["results"][1]["reason"])
        self.assertIn("2844s", res["results"][1]["reason"])
        # Zero failed-attempt consumption for the rolled spec, and it
        # was never dispatched (task.json still names spec A).
        self.assertEqual(hc._attempts_used("batch-task-b"), 0)
        sid = res["session"]
        task_json = json.loads(
            (self.h.runs_root / f"task_{sid}.json").read_text(
                encoding="utf-8"))
        self.assertEqual(task_json["task_spec"]["task_id"], "batch-task-a")
        state = hc._load_batch_state(TASK)
        self.assertEqual([s["status"] for s in state["specs"]],
                         ["completed", "session_exhausted"])


if __name__ == "__main__":
    unittest.main()

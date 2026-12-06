"""TASK-007.1, fix 1: scripts/run_h3_task.sh resolves its own
production interpreter and COLAB_CLI_PATH; run_h3_ab.sh forwards to it.

No GPU, no live CLI: the gates are exercised against the real repo
(no venv present there), and the happy path against a fake venv layout
in a temp dir whose python is a shell script that echoes its arguments.
"""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_h3_task.sh"
WRAPPER = ROOT / "scripts" / "run_h3_ab.sh"

FAKE_PY = """#!/bin/sh
if [ "$1" = "-c" ]; then exit 0; fi
echo "FAKE_PY ARGS: $@"
echo "COLAB_CLI_PATH=$COLAB_CLI_PATH"
echo "COLAB_CLI_ASSIGN_RETRIES=$COLAB_CLI_ASSIGN_RETRIES"
"""


class ScriptGateTest(unittest.TestCase):
    def _run(self, *args):
        return subprocess.run(["bash", str(SCRIPT), *args],
                              capture_output=True, text=True, timeout=30)

    def test_no_args_refuses_without_confirm_live(self):
        r = self._run()
        self.assertEqual(r.returncode, 2)
        self.assertIn("requires --confirm-live", r.stderr)

    def test_confirm_live_without_run_id_refuses(self):
        r = self._run("--confirm-live", "--production-task-id", "t-1",
                      "--task-spec", "config/task_spec.example.json")
        self.assertEqual(r.returncode, 2)
        self.assertIn("--run-id is required", r.stderr)

    def test_variant_and_task_spec_conflict_refuses(self):
        r = self._run("--confirm-live", "--production-task-id", "t-1",
                      "--variant", "A", "--task-spec", "x.json",
                      "--run-id", "h3-20261114T000000Z-abcdef")
        self.assertEqual(r.returncode, 2)
        self.assertIn("conflict", r.stderr)

    def test_max_attempts_without_deliver_or_auto_recover_refuses(self):
        r = self._run("--confirm-live", "--production-task-id", "t-1",
                      "--task-spec", "config/task_spec.example.json",
                      "--run-id", "h3-20261114T000000Z-abcdef",
                      "--max-task-attempts", "2")
        self.assertEqual(r.returncode, 2)
        self.assertIn("needs --deliver or --auto-recover", r.stderr)

    def test_max_attempts_out_of_range_refuses(self):
        r = self._run("--confirm-live", "--production-task-id", "t-1",
                      "--task-spec", "config/task_spec.example.json",
                      "--run-id", "h3-20261114T000000Z-abcdef",
                      "--deliver", "--max-task-attempts", "11")
        self.assertEqual(r.returncode, 2)
        self.assertIn("must be 1..10", r.stderr)

    def test_queue_flags_without_deliver_or_auto_recover_refuse(self):
        for flag, value in (("--queue-timeout-hours", "48"),
                            ("--queue-deadline-utc", "2026-12-07T00:00:00Z"),
                            ("--wave-cooldown-sec", "900")):
            r = self._run("--confirm-live", "--production-task-id", "t-1",
                          "--task-spec", "config/task_spec.example.json",
                          "--run-id", "h3-20261114T000000Z-abcdef",
                          flag, value)
            self.assertEqual(r.returncode, 2, flag)
            self.assertIn("needs --deliver or --auto-recover", r.stderr)

    def test_queue_timeout_hours_invalid_refuses(self):
        for bad in ("abc", "-1"):
            r = self._run("--confirm-live", "--production-task-id", "t-1",
                          "--task-spec", "config/task_spec.example.json",
                          "--run-id", "h3-20261114T000000Z-abcdef",
                          "--deliver", "--queue-timeout-hours", bad)
            self.assertEqual(r.returncode, 2, bad)
            self.assertIn("--queue-timeout-hours must be 0 or a positive number", r.stderr)

    def test_wave_cooldown_out_of_range_refuses(self):
        for bad in ("59", "3601", "abc"):
            r = self._run("--confirm-live", "--production-task-id", "t-1",
                          "--task-spec", "config/task_spec.example.json",
                          "--run-id", "h3-20261114T000000Z-abcdef",
                          "--deliver", "--wave-cooldown-sec", bad)
            self.assertEqual(r.returncode, 2, bad)
            self.assertIn("--wave-cooldown-sec must be 60..3600", r.stderr)

    def test_batch_spec_and_task_spec_conflict_refuses(self):
        # v0.4.0 M040-2: exactly one batch source.
        for args in (
            ["--confirm-live", "--production-task-id", "task-0071",
             "--task-spec", "x.json", "--batch-spec", "b.json",
             "--run-id", "r1"],
            ["--confirm-live", "--production-task-id", "task-0071",
             "--variant", "A", "--batch-spec", "b.json",
             "--run-id", "r1"],
        ):
            r = self._run(*args)
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn("conflict", r.stderr)

    def test_keep_warm_ttl_below_60_refuses(self):
        # v0.4.0 M040-2: 1..59 still refuse; > 3600 clamps (tested
        # in ScriptResolutionTest), it never refuses.
        r = self._run("--confirm-live", "--production-task-id", "task-0071",
                      "--task-spec", "x.json", "--run-id", "r1",
                      "--keep-warm-ttl", "59")
        self.assertEqual(r.returncode, 2)
        self.assertIn("REFUSED", r.stderr)

    def test_bad_warm_claim_policy_refuses(self):
        r = self._run("--confirm-live", "--production-task-id", "task-0071",
                      "--task-spec", "x.json", "--run-id", "r1",
                      "--warm-claim-policy", "dynamic")
        self.assertEqual(r.returncode, 2)
        self.assertIn("REFUSED", r.stderr)

    def test_deliver_and_auto_recover_conflict_refuses(self):
        r = self._run("--confirm-live", "--production-task-id", "t-1",
                      "--task-spec", "config/task_spec.example.json",
                      "--deliver", "--auto-recover")
        self.assertEqual(r.returncode, 2)
        self.assertIn("conflict", r.stderr)


class ScriptResolutionTest(unittest.TestCase):
    def _layout(self, venvs):
        td = tempfile.mkdtemp()
        self.addCleanup(lambda: shutil.rmtree(td, ignore_errors=True))
        root = Path(td)
        (root / "scripts").mkdir()
        shutil.copy(SCRIPT, root / "scripts" / "run_h3_task.sh")
        for venv in venvs:
            bin_dir = root / venv / "bin"
            bin_dir.mkdir(parents=True)
            py = bin_dir / "python"
            py.write_text(FAKE_PY, encoding="utf-8")
            py.chmod(0o755)
            colab = bin_dir / "colab"
            colab.write_text("#!/bin/sh\necho Version: 0.7.5\n",
                             encoding="utf-8")
            colab.chmod(0o755)
        return root

    def _run(self, root, *args, env=None):
        # Default env strips COLAB_CLI_ASSIGN_RETRIES so the "default
        # is 0" assertion is hermetic against the operator's shell.
        if env is None:
            import os
            env = {k: v for k, v in os.environ.items()
                   if k != "COLAB_CLI_ASSIGN_RETRIES"}
        return subprocess.run(
            ["bash", str(root / "scripts" / "run_h3_task.sh"), *args],
            capture_output=True, text=True, timeout=30, cwd=str(root),
            env=env)

    def _full_args(self):
        return ["--confirm-live", "--production-task-id", "task-0071",
                "--task-spec", "config/task_spec.example.json",
                "--run-id", "h3-20261114T000000Z-abcdef"]

    def test_no_venv_refuses_on_interpreter(self):
        # Full args in a layout with NO venv at all: the gates pass,
        # then the interpreter resolution refuses — before any live
        # call. Uses a temp layout (not the repo) because the production
        # dir legitimately HAS a venv, where the same command would
        # proceed to the controller instead.
        root = self._layout([])
        r = self._run(root, *self._full_args())
        self.assertEqual(r.returncode, 2)
        self.assertIn("no production venv python found", r.stderr)

    def test_prefers_venv_colab_cli(self):
        root = self._layout([".venv-colab-cli", ".venv"])
        r = self._run(root, *self._full_args())
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("COLAB_CLI_PATH="
                      + str(root / ".venv-colab-cli/bin/colab"), r.stdout)
        self.assertIn("h3_controller.py run --execute", r.stdout)
        self.assertIn("--task-spec config/task_spec.example.json", r.stdout)
        # v0.3.2 R6: the CLI's internal assign retries default to 0.
        self.assertIn("COLAB_CLI_ASSIGN_RETRIES=0", r.stdout)

    def test_assign_retries_operator_value_passes_through(self):
        import os
        root = self._layout([".venv-colab-cli"])
        env = {**os.environ, "COLAB_CLI_ASSIGN_RETRIES": "2"}
        r = subprocess.run(
            ["bash", str(root / "scripts" / "run_h3_task.sh"),
             *self._full_args()],
            capture_output=True, text=True, timeout=30, cwd=str(root),
            env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("COLAB_CLI_ASSIGN_RETRIES=2", r.stdout)

    def test_falls_back_to_venv(self):
        root = self._layout([".venv"])
        r = self._run(root, *self._full_args())
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("COLAB_CLI_PATH=" + str(root / ".venv/bin/colab"),
                      r.stdout)

    def test_deliver_forwards_without_run_id(self):
        # Deliver derives its run ids; --run-id must NOT be required
        # and --task-deadline-utc / --max-task-attempts pass through.
        root = self._layout([".venv-colab-cli"])
        r = self._run(root, "--confirm-live", "--production-task-id",
                      "task-0071", "--task-spec",
                      "config/task_spec.example.json", "--deliver",
                      "--task-deadline-utc", "2026-11-20T00:00:00Z",
                      "--max-task-attempts", "3")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("h3_controller.py deliver --execute", r.stdout)
        self.assertIn("--task-deadline-utc 2026-11-20T00:00:00Z", r.stdout)
        self.assertIn("--max-task-attempts 3", r.stdout)
        self.assertNotIn("--run-id", r.stdout)

    def test_auto_recover_run_forwards_flag(self):
        root = self._layout([".venv-colab-cli"])
        r = self._run(root, *self._full_args(), "--auto-recover")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("h3_controller.py run --execute", r.stdout)
        self.assertIn("--auto-recover", r.stdout)

    def test_deliver_forwards_max_attempts_10_and_queue_flags(self):
        # v0.4.0 M040-1: 10 is legal now, and the queue flags plus
        # unlimited allocation rounds forward to the controller.
        root = self._layout([".venv-colab-cli"])
        r = self._run(root, "--confirm-live", "--production-task-id",
                      "task-0071", "--task-spec",
                      "config/task_spec.example.json", "--deliver",
                      "--max-task-attempts", "10",
                      "--queue-timeout-hours", "48",
                      "--queue-deadline-utc", "2026-12-08T00:00:00Z",
                      "--wave-cooldown-sec", "900",
                      "--allocation-rounds", "unlimited")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("h3_controller.py deliver --execute", r.stdout)
        self.assertIn("--max-task-attempts 10", r.stdout)
        self.assertIn("--queue-timeout-hours 48", r.stdout)
        self.assertIn("--queue-deadline-utc 2026-12-08T00:00:00Z", r.stdout)
        self.assertIn("--wave-cooldown-sec 900", r.stdout)
        self.assertIn("--allocation-rounds unlimited", r.stdout)

    def test_allocation_rounds_zero_and_large_forward(self):
        root = self._layout([".venv-colab-cli"])
        for rounds in ("0", "100"):
            r = self._run(root, "--confirm-live", "--production-task-id",
                          "task-0071", "--task-spec",
                          "config/task_spec.example.json", "--deliver",
                          "--allocation-rounds", rounds)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn(f"--allocation-rounds {rounds}", r.stdout)

    def test_repeated_task_spec_forwards_all(self):
        # v0.4.0 M040-2: --task-spec is repeatable; every spec is
        # forwarded in order to the controller.
        root = self._layout([".venv-colab-cli"])
        r = self._run(root, "--confirm-live", "--production-task-id",
                      "task-0071", "--task-spec", "spec1.json",
                      "--task-spec", "spec2.json", "--deliver")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--task-spec spec1.json", r.stdout)
        self.assertIn("--task-spec spec2.json", r.stdout)

    def test_batch_spec_forwards(self):
        # v0.4.0 M040-2: a --batch-spec file forwards as-is.
        root = self._layout([".venv-colab-cli"])
        r = self._run(root, "--confirm-live", "--production-task-id",
                      "task-0071", "--batch-spec", "batch.json",
                      "--deliver")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--batch-spec batch.json", r.stdout)
        self.assertNotIn("--task-spec", r.stdout)

    def test_keep_warm_ttl_above_3600_clamps(self):
        # v0.4.0 M040-2 (REQ-07): > 3600 clamps to 3600 with the
        # requested / cap / effective lines, never a refusal.
        root = self._layout([".venv-colab-cli"])
        r = self._run(root, *self._full_args(), "--keep-warm-ttl", "7200")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("keep-warm-ttl requested: 7200s", r.stdout)
        self.assertIn("keep-warm-ttl cap: 3600s", r.stdout)
        self.assertIn("keep-warm-ttl effective: 3600s", r.stdout)
        self.assertIn("--keep-warm-ttl 3600", r.stdout)

    def test_warm_claim_policy_forwards(self):
        root = self._layout([".venv-colab-cli"])
        for policy in ("strict", "attempt-anyway"):
            r = self._run(root, *self._full_args(),
                          "--warm-claim-policy", policy)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn(f"--warm-claim-policy {policy}", r.stdout)


class WrapperTest(unittest.TestCase):
    def test_wrapper_forwards_arguments(self):
        r = subprocess.run(["bash", str(WRAPPER)],
                           capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 2)
        self.assertIn("requires --confirm-live", r.stderr)


if __name__ == "__main__":
    unittest.main()

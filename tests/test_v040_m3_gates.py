"""v0.4.0 M040-3 gates: the six cleanups (REQ-03/04/09/10 + rate lag,
custom budgets, deliver self-heal).

Strictly 0.00 CU: every Colab CLI, Drive and sleep call is mocked or
injected. No network, no GPU, no real Drive ids (every id below is a
synthetic fake).

Coverage, one class per task item:
  1. whoami process cache + exponential backoff (REQ-03)
  2. allocation-failure evidence + 401/403 true/false discrimination (REQ-04)
  3. new-machine colab usage rate lag (rate 0/None)
  4. explicitly authorised custom budgets
  5. --deliver default self-heal + no-progress loop guard
  6. non-interactive preflight pty downgrade, verify_drive.sh python
     resolution, DUAL delivery_state replay, reused_existing fields
     (REQ-09/10)
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import drive_depot  # noqa: E402
import h3_budget as hb  # noqa: E402
import h3_controller as hc  # noqa: E402
import h3_gpu_lease_registry as lr  # noqa: E402
import h3_run_manifest as rm  # noqa: E402
from tests.test_fault_injection import ChainHarness, RUN_ID, TASK, _args as _run_args  # noqa: E402

# Fake token material is always built from fragments, never written as
# one literal (scripts/secret_scan.py flags a bare ya29.<10+> token).
_FAKE_TOKEN = "ya29." + "CANARY_ACCESS_abcdefghij"


def _whoami_proc(email="Test@Example.COM", returncode=0, stderr=""):
    return SimpleNamespace(
        returncode=returncode,
        stdout=f"Email: {email}\n" if returncode == 0 else "",
        stderr=stderr)


class WhoamiCacheRetryTest(unittest.TestCase):
    """Item 1 (REQ-03): one successful whoami per process, bounded
    exponential-backoff retry on transient subprocess failure, and a
    failure message that tells jitter apart from an expired ADC."""

    def setUp(self):
        drive_depot.invalidate_cli_email_cache()
        lr.invalidate_owner_id_cache()

    def tearDown(self):
        drive_depot.invalidate_cli_email_cache()
        lr.invalidate_owner_id_cache()

    def _patch_run(self, side_effect):
        p1 = mock.patch.object(drive_depot, "resolve_colab_executable",
                               return_value="colab")
        p2 = mock.patch.object(subprocess, "run", side_effect=side_effect)
        p1.start()
        mock_run = p2.start()
        self.addCleanup(p1.stop)
        self.addCleanup(p2.stop)
        return mock_run

    def test_single_transient_failure_then_success(self):
        sleeps = []
        run = self._patch_run([
            SimpleNamespace(returncode=1, stdout="", stderr="boom"),
            _whoami_proc(),
        ])
        self.assertEqual(
            drive_depot.cached_cli_email(sleep_fn=sleeps.append),
            "test@example.com")
        self.assertEqual(run.call_count, 2)
        self.assertEqual(sleeps, [2.0])

    def test_multiple_transient_failures_then_success(self):
        sleeps = []
        run = self._patch_run([
            SimpleNamespace(returncode=1, stdout="", stderr="boom"),
            subprocess.TimeoutExpired(cmd=["colab"], timeout=65),
            SimpleNamespace(returncode=0, stdout="no email here\n",
                            stderr=""),
            _whoami_proc(),
        ])
        self.assertEqual(
            drive_depot.cached_cli_email(sleep_fn=sleeps.append),
            "test@example.com")
        self.assertEqual(run.call_count, 4)
        self.assertEqual(sleeps, [2.0, 5.0, 10.0])

    def test_second_call_in_same_process_spawns_no_subprocess(self):
        run = self._patch_run([_whoami_proc()])
        drive_depot.cached_cli_email()
        self.assertEqual(run.call_count, 1)
        run.reset_mock()
        self.assertEqual(drive_depot.cached_cli_email(), "test@example.com")
        self.assertEqual(run.call_count, 0)

    def test_exhausted_transient_failures_name_jitter_not_credentials(self):
        sleeps = []
        self._patch_run([
            SimpleNamespace(returncode=1, stdout="", stderr="boom"),
        ] * 5)
        with self.assertRaisesRegex(RuntimeError, "whoami_transient"):
            drive_depot.cached_cli_email(sleep_fn=sleeps.append)
        self.assertEqual(sleeps, [2.0, 5.0, 10.0, 20.0])

    def test_explicit_credential_evidence_fails_fast_without_retry(self):
        run = self._patch_run([
            SimpleNamespace(returncode=1, stdout="",
                            stderr="invalid_grant: Token has expired"),
        ])
        with self.assertRaisesRegex(RuntimeError, "whoami_credential"):
            drive_depot.cached_cli_email(sleep_fn=lambda s: None)
        self.assertEqual(run.call_count, 1)

    def test_registry_shares_the_same_cache(self):
        run = self._patch_run([_whoami_proc()])
        owner = lr.current_owner_id()
        self.assertEqual(owner, lr.owner_id_for("test@example.com"))
        self.assertEqual(run.call_count, 1)
        run.reset_mock()
        # The second call site (account_matches' helper) reuses the
        # cached email: no second subprocess.
        self.assertEqual(drive_depot.cached_cli_email(), "test@example.com")
        self.assertEqual(run.call_count, 0)

    def test_invalidation_after_refresh_respawns(self):
        run = self._patch_run([_whoami_proc(), _whoami_proc()])
        drive_depot.cached_cli_email()
        drive_depot.invalidate_cli_email_cache()
        self.assertEqual(drive_depot.cached_cli_email(), "test@example.com")
        self.assertEqual(run.call_count, 2)


class StructuredAllocationClassifyTest(unittest.TestCase):
    """Item 2 (REQ-04, classifier half): classification reads
    structured fields first — HTTP status, returncode, endpoint, GPU —
    and only falls back to truncated-text substrings."""

    def test_http_status_field_beats_misleading_text(self):
        # Text says "capacity" but the structured status is 403.
        failure = {"http_status": 403, "returncode": 1,
                   "endpoint": "/tun/m/assign", "gpu": "G4",
                   "error": "capacity exhausted", "stdout": "",
                   "stderr": ""}
        self.assertEqual(hb.classify_allocation_failure(failure),
                         "AUTH_FATAL")

    def test_structured_503_is_capacity(self):
        failure = {"http_status": 503, "returncode": 1,
                   "endpoint": "/tun/m/assign", "gpu": "G4",
                   "error": "", "stdout": "", "stderr": ""}
        self.assertEqual(hb.classify_allocation_failure(failure),
                         "CAPACITY_TRANSIENT")

    def test_text_only_fallback_still_works(self):
        self.assertEqual(hb.classify_allocation_failure(
            {"error": "HTTP 401 Unauthorized"}), "AUTH_FATAL")
        self.assertEqual(hb.classify_allocation_failure(
            {"error": "Quota exceeded for project"}), "QUOTA_EXCEEDED")
        self.assertEqual(hb.classify_allocation_failure(
            {"error": "connection reset by peer"}), "TRANSPORT_TRANSIENT")
        self.assertEqual(hb.classify_allocation_failure(
            {"error": "something entirely new"}), "UNKNOWN_FATAL")

    def test_extract_http_status(self):
        self.assertEqual(hb.extract_http_status("HTTP 403 Forbidden"), 403)
        self.assertEqual(hb.extract_http_status("status: 503"), 503)
        self.assertEqual(hb.extract_http_status("error 429"), 429)
        self.assertIsNone(hb.extract_http_status("no status here"))
        self.assertIsNone(hb.extract_http_status(""))


def _allocation_error_with_result(message, *, stdout="", stderr="",
                                  returncode=1):
    """A scripted run_cli failure carrying the full redacted result,
    the way the real run_cli attaches err._cli_result."""
    err = RuntimeError(message)
    err._cli_result = {
        "args": ["colab", "new", "--gpu-type", "G4"],
        "returncode": returncode,
        "stdout": hc.redact_sensitive_text(stdout),
        "stderr": hc.redact_sensitive_text(stderr),
    }
    return err


class AuthTransientTest(unittest.TestCase):
    """Item 2 (REQ-04, controller half): a single 403 with live-valid
    credentials must not kill the queue; only a refresh that still
    proves the credentials dead may fail fast."""

    def _probe(self, verdict, detail="test probe"):
        return mock.patch.object(
            hc, "_probe_credentials_after_auth_error",
            return_value={"verdict": verdict, "detail": detail,
                          "refreshed": verdict != "valid"})

    def test_single_403_with_valid_credentials_continues(self):
        h = ChainHarness(self)
        try:
            err = _allocation_error_with_result(
                "HTTP 403 Forbidden",
                stdout="POST /tun/m/assign -> HTTP 403 Forbidden\n"
                       "retry after backoff\n",
                stderr="Authorization: Bearer " + _FAKE_TOKEN + "\n"
                       "HTTP 403 Forbidden\n")
            # Like the 503 fast-forward: the successful allocation
            # lands on A100, so the fake probe reports A100.
            h.probe_output = "NVIDIA A100 80GB PCIe, 81920"
            h.new_failures = [err]
            with self._probe("valid", "read_live_usage returned a balance"):
                res = h.run(allocation_rounds=3)
            self.assertEqual(h.manifest_state()[0], "TASK_COMPLETED")
            # The 403 was a transient, not a kill: G4 failed once, the
            # run fast-forwarded to A100 and finished.
            self.assertEqual(len(h.allocate_ids), 2)
            audit = h.audit_jsonl_text()
            self.assertIn("allocation_failed", audit)
            self.assertIn("allocation_auth_probe", audit)
            # Full desensitised evidence on disk.
            evidence_path = (h.runs_root / RUN_ID
                             / "allocation_failures.jsonl")
            self.assertTrue(evidence_path.exists())
            entry = json.loads(evidence_path.read_text().splitlines()[0])
            self.assertEqual(entry["http_status"], 403)
            self.assertEqual(entry["returncode"], 1)
            self.assertEqual(entry["gpu"], "G4")
            self.assertEqual(entry["endpoint"], "/tun/m/assign")
            self.assertIn("HTTP 403 Forbidden", entry["stdout"])
            self.assertIn("elapsed_sec", entry)
            self.assertEqual(entry["error_class"], "AUTH_TRANSIENT")
            # Desensitisation: no token residue anywhere in the file.
            self.assertNotIn("CANARY_ACCESS", evidence_path.read_text())
            self.assertNotRegex(evidence_path.read_text(),
                                r"ya29\.[A-Za-z0-9_.\-]{10,}")
            # This run did a fresh upload: no reuse fields at all on
            # the fresh path (the reuse fields live on the
            # re-verification path, unit-tested in
            # ReusedExistingFieldsTest).
            self.assertNotIn("reused_existing", res["delivery"])
            self.assertNotIn("reused_prior_run", res["delivery"])
            self.assertEqual(res["delivery"]["drive_file_id"],
                             "drive-file-1")
        finally:
            h.close()

    def test_refresh_still_invalid_grant_fails_fast(self):
        h = ChainHarness(self)
        try:
            h.new_failures = [_allocation_error_with_result(
                "HTTP 401 Unauthorized",
                stderr="invalid_grant: Token has been expired or revoked\n")]
            with self._probe("invalid", "refresh failed: invalid_grant"):
                with self.assertRaisesRegex(RuntimeError,
                                           "credential invalid"):
                    h.run(allocation_rounds=3)
            self.assertEqual(len(h.allocate_ids), 1)
        finally:
            h.close()

    def test_persistent_401_after_refresh_fails_fast(self):
        h = ChainHarness(self)
        try:
            h.new_failures = [_allocation_error_with_result(
                "HTTP 401 Unauthorized",
                stderr="HTTP 401 Unauthorized on /tun/m/assign\n")]
            with self._probe("invalid",
                            "read_live_usage still returns 401"):
                with self.assertRaisesRegex(RuntimeError,
                                           "credential invalid"):
                    h.run(allocation_rounds=3)
            self.assertEqual(len(h.allocate_ids), 1)
        finally:
            h.close()


class RateLagZeroTest(unittest.TestCase):
    """Item 3: a just-allocated GPU whose billing table has not
    ticked yet (rate 0) is budgeted at the 14.0 CU/h ceiling, not
    killed. (rate None is covered in tests/test_fault_injection.py;
    the excessive-rate refusal is covered there too.)"""

    def test_rate_zero_uses_ceiling_and_completes(self):
        h = ChainHarness(self)
        try:
            h.inspect_plan = [
                {"cu_balance": 150.0, "rate": 5.0, "sessions": []},
                {"cu_balance": 150.0, "rate": 0.0, "sessions": []},
            ]
            res = h.run()
            self.assertEqual(h.manifest_state()[0], "TASK_COMPLETED")
            self.assertEqual(res["delivery"]["drive_file_id"],
                             "drive-file-1")
            events = [json.loads(line) for line in
                      h.audit_jsonl_text().splitlines() if line.strip()]
            lagging = [e for e in events
                       if e.get("event") == "live_rate_lagging"]
            self.assertEqual(len(lagging), 1)
            self.assertEqual(lagging[0]["live_rate"], 0.0)
            self.assertEqual(lagging[0]["fallback_rate_cu_h"], 14.0)
        finally:
            h.close()


class CustomBudgetTest(unittest.TestCase):
    """Item 4: the 30.00/25.00 CU defaults still apply, but an
    explicitly authorised non-default budget passes when it matches
    the task ledger's own authorised record — and only then."""

    def _ledger(self, tmp, project=40.0, per_session=20.0):
        path = Path(tmp) / "ledger.json"
        ledger = hb.load_or_create_budget_ledger(
            path, live_balance_cu=150.0, run_id=RUN_ID,
            authorize_new_task=True,
            project_budget_cu=project, per_session_budget_cu=per_session)
        return path, ledger

    def test_custom_budget_created_and_recorded(self):
        with tempfile.TemporaryDirectory() as d:
            path, ledger = self._ledger(d)
            self.assertEqual(ledger["project_budget_cu"], 40.0)
            self.assertEqual(ledger["per_session_budget_cu"], 20.0)
            self.assertEqual(ledger["hard_stop_balance_cu"], 110.0)

    def test_custom_budget_matching_ledger_passes_validation(self):
        with tempfile.TemporaryDirectory() as d:
            _, ledger = self._ledger(d)
            args = SimpleNamespace(project_budget_cu=40.0,
                                   per_session_budget_cu=20.0)
            self.assertEqual(hc._validate_task_budgets(args, ledger),
                             (40.0, 20.0))

    def test_custom_budget_mismatching_ledger_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            _, ledger = self._ledger(d)
            args = SimpleNamespace(project_budget_cu=30.0,
                                   per_session_budget_cu=25.0)
            with self.assertRaisesRegex(RuntimeError, "Budget mismatch"):
                hc._validate_task_budgets(args, ledger)

    def test_defaults_unchanged_when_no_custom_authorisation(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ledger.json"
            ledger = hb.load_or_create_budget_ledger(
                path, live_balance_cu=150.0, run_id=RUN_ID,
                authorize_new_task=True)
            self.assertEqual(ledger["project_budget_cu"], 30.0)
            self.assertEqual(ledger["per_session_budget_cu"], 25.0)
            args = SimpleNamespace(project_budget_cu=30.0,
                                   per_session_budget_cu=25.0)
            self.assertEqual(hc._validate_task_budgets(args, ledger),
                             (30.0, 25.0))

    def test_non_positive_or_inverted_budgets_refuse(self):
        with self.assertRaisesRegex(RuntimeError, "positive"):
            hb.load_or_create_budget_ledger(
                Path(tempfile.mkdtemp()) / "l.json", 150.0, RUN_ID,
                authorize_new_task=True, project_budget_cu=0.0,
                per_session_budget_cu=25.0)
        args = SimpleNamespace(project_budget_cu=20.0,
                               per_session_budget_cu=25.0)
        with self.assertRaisesRegex(RuntimeError, "per-session"):
            hc._validate_task_budgets(args, None)


class DeliverRestoreAndGuardTest(unittest.TestCase):
    """Item 5: --deliver self-heals by default in execute mode, and
    the loop guard trips on a frozen fingerprint, never on progress."""

    def test_resolve_restore_local_execute_default_on(self):
        self.assertTrue(hc.resolve_restore_local(
            SimpleNamespace(execute=True)))
        self.assertTrue(hc.resolve_restore_local(
            SimpleNamespace(execute=True, restore_local=False,
                            no_restore_local=False)))

    def test_no_restore_local_wins_over_everything(self):
        self.assertFalse(hc.resolve_restore_local(
            SimpleNamespace(execute=True, restore_local=True,
                            no_restore_local=True)))
        self.assertFalse(hc.resolve_restore_local(
            SimpleNamespace(execute=False, restore_local=True,
                            no_restore_local=True)))

    def test_probe_stays_readonly_unless_restore_forced(self):
        self.assertFalse(hc.resolve_restore_local(
            SimpleNamespace(execute=False)))
        self.assertTrue(hc.resolve_restore_local(
            SimpleNamespace(execute=False, restore_local=True,
                            no_restore_local=False)))

    def test_no_progress_guard_trips_on_frozen_fingerprint(self):
        guard = hc._NoProgressGuard(limit=3)
        fp = ("task-x", False, 1, 0, ())
        self.assertFalse(guard.observe(fp))
        self.assertFalse(guard.observe(fp))
        self.assertFalse(guard.observe(fp))
        self.assertTrue(guard.observe(fp))

    def test_no_progress_guard_resets_on_progress(self):
        guard = hc._NoProgressGuard(limit=3)
        base = ("task-x", False, 1, 0, ())
        self.assertFalse(guard.observe(base))
        self.assertFalse(guard.observe(base))
        # A wave advance / new attempt / manifest change resets it.
        self.assertFalse(guard.observe(("task-x", False, 2, 0, ())))
        self.assertFalse(guard.observe(("task-x", False, 2, 0, ())))
        self.assertFalse(guard.observe(("task-x", False, 2, 0, ())))
        self.assertTrue(guard.observe(("task-x", False, 2, 0, ())))

    def test_deliver_fingerprint_changes_with_attempts_and_manifests(self):
        a = hc._deliver_progress_fingerprint("t1", False, 1, 0)
        b = hc._deliver_progress_fingerprint("t1", False, 1, 1)
        c = hc._deliver_progress_fingerprint("t1", False, 2, 1)
        self.assertNotEqual(a, b)
        self.assertNotEqual(b, c)
        self.assertEqual(a, hc._deliver_progress_fingerprint("t1", False,
                                                             1, 0))

    def test_run_h3_task_script_passes_restore_flags(self):
        script = ROOT / "scripts" / "run_h3_task.sh"
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "scripts").mkdir()
            shutil.copy(script, root / "scripts" / "run_h3_task.sh")
            venv = root / ".venv-colab-cli" / "bin"
            venv.mkdir(parents=True)
            log = root / "argv.log"
            fake_py = venv / "python"
            fake_py.write_text(
                "#!/bin/sh\n"
                f"printf '%s\\n' \"$@\" >> {log}\n")
            fake_py.chmod(0o755)
            base = ["bash", str(root / "scripts" / "run_h3_task.sh"),
                    "--confirm-live", "--production-task-id", "test-task",
                    "--variant", "A", "--deliver"]
            out = subprocess.run(base + ["--no-restore-local"],
                                 capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            argv = log.read_text()
            self.assertIn("--no-restore-local", argv)
            self.assertNotIn("--restore-local", argv)
            log.unlink()
            out = subprocess.run(base + ["--restore-local"],
                                 capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("--restore-local", log.read_text())
            # Conflicts and missing --deliver are refused, not passed on.
            out = subprocess.run(
                base + ["--restore-local", "--no-restore-local"],
                capture_output=True, text=True)
            self.assertEqual(out.returncode, 2)
            out = subprocess.run(
                ["bash", str(root / "scripts" / "run_h3_task.sh"),
                 "--confirm-live", "--production-task-id", "test-task",
                 "--variant", "A", "--no-restore-local"],
                capture_output=True, text=True)
            self.assertEqual(out.returncode, 2)


def _preflight_args(drive_source, cache_manifest):
    return SimpleNamespace(
        run_id=RUN_ID, drive_source=drive_source,
        cache_manifest=str(cache_manifest),
        workflow_api=str(ROOT / "workflow_api.json"),
        comfy_ref="61e524bdba7a4e193b45c2697f1af83c1beb86d6",
        gpu_policy="G4_THEN_A100_HIGHMEM",
        project_budget_cu=30.0, per_session_budget_cu=25.0,
        production_task_id="test-preflight-task")


class PreflightDownloadPtyTest(unittest.TestCase):
    """Item 6 (REQ-09, preflight half): a missing PTY / drivemount
    patch is a non-blocking diagnostic in download mode and still a
    hard block in mount mode."""

    def _patched_preflight(self, args):
        """All live boundaries stubbed; only the pty/drivemount patch
        checks are left failing (patch absent, no PTY)."""
        patches = [
            mock.patch.object(hc, "resolve_optional_spec",
                              return_value=None),
            mock.patch.object(hc, "audit_user_adc_file",
                              return_value="adc ok"),
            mock.patch.object(hc, "_comfyui_cache_task",
                              return_value=None),
            mock.patch.object(hc, "verify_drive_download_preflight",
                              return_value={"token_id": "t",
                                            "probe_file_id": "f"}),
            mock.patch.object(hc, "verify_drive_file_token_archive",
                              return_value={}),
            mock.patch.object(hc, "validate_poster", return_value="ok"),
            mock.patch.object(hc, "validate_local", return_value=None),
            mock.patch.object(hc, "run_cli",
                              return_value={"returncode": 0,
                                            "stdout": "colab 0.7.5",
                                            "stderr": ""}),
            mock.patch.object(hc, "cli_post_body_patch_present",
                              return_value=True),
            mock.patch.object(hc, "cli_drivemount_timeout_patch_present",
                              return_value=False),
            mock.patch.object(hc, "read_live_usage",
                              return_value={"balance": 150.0, "rate": 5.0}),
            mock.patch.object(hc, "inspect",
                              return_value={"cu_balance": 150.0,
                                            "rate": 5.0, "sessions": []}),
            mock.patch.object(hc, "_read_task_ledger", return_value=None),
            mock.patch.object(hc, "STORY_DRIVE_ID", "EXAMPLE_STORY"),
            mock.patch("h3_environment.verify_environment",
                       return_value="env ok"),
            mock.patch("subprocess.run",
                       return_value=SimpleNamespace(stdout="",
                                                    stderr="",
                                                    returncode=1)),
        ]
        drive_patches = [
            mock.patch.object(drive_depot, "drive_service",
                              return_value=object()),
            mock.patch.object(drive_depot, "account_matches",
                              return_value=True),
            mock.patch.object(drive_depot, "verify_ready",
                              return_value="drive ready"),
            # No local depot config: the ACL check reports SKIPPED
            # instead of running a live audit.
            mock.patch.object(drive_depot, "CFG",
                              Path("/nonexistent/depot_config.json")),
        ]
        return patches + drive_patches

    def test_download_mode_pty_missing_is_diagnostic_only(self):
        with tempfile.TemporaryDirectory() as d:
            manifest = Path(d) / "verified_manifest.json"
            manifest.write_text(json.dumps(
                {"status": "ok", "files": [{"size": 10}]}))
            args = _preflight_args("download", manifest)
            with tempfile.TemporaryDirectory() as root_d:
                fake_root = Path(root_d)
                for name in ("h3_controller.py", "h3_contract.py",
                             "h3_remote_worker.py", "h3_gpu_probe.py",
                             "h3_drive_probe.py", "h3_init_remote.py",
                             "assemble.py", "build_api_candidate.py",
                             "drive_depot.py", "drive_api.py",
                             "drive_resumable.py", "auth_support.py",
                             "workflow_api.json",
                             "model_cache/verified_manifest.json",
                             "h3_budget.py", "h3_session_watchdog.py",
                             "h3_video_qa.py", "h3_mount_timeline.py",
                             "h3_mount_signature_probe.py",
                             "h3_comfyui_cache.py",
                             "V3_DRIVEMOUNT_TIMEOUT_PATCH.md"):
                    p = fake_root / name
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text("")
                patches = self._patched_preflight(args)
                with mock.patch.object(hc, "ROOT", fake_root), \
                        mock.patch.object(hc, "LEDGER_PATH",
                                          fake_root / "no-ledger.json"):
                    for p in patches:
                        p.start()
                    try:
                        result = hc.preflight(args)
                    finally:
                        for p in patches:
                            p.stop()
            self.assertTrue(result["passed"])
            self.assertFalse(result["checks"]["pty_capability"]["pass"])
            self.assertFalse(
                result["checks"]["pty_capability"]["blocking"])
            self.assertFalse(
                result["checks"]["cli_drivemount_timeout_patch"]["pass"])
            self.assertIn("pty_capability", result["non_blocking_failed"])
            self.assertIn("cli_drivemount_timeout_patch",
                          result["non_blocking_failed"])
            self.assertEqual(result["failed"], [])

    def test_mount_mode_pty_missing_still_blocks(self):
        with tempfile.TemporaryDirectory() as d:
            manifest = Path(d) / "verified_manifest.json"
            manifest.write_text(json.dumps(
                {"status": "ok", "files": [{"size": 10}]}))
            args = _preflight_args("mount", manifest)
            with tempfile.TemporaryDirectory() as root_d:
                fake_root = Path(root_d)
                for name in ("h3_controller.py", "h3_contract.py",
                             "h3_remote_worker.py", "h3_gpu_probe.py",
                             "h3_drive_probe.py", "h3_init_remote.py",
                             "assemble.py", "build_api_candidate.py",
                             "drive_depot.py", "drive_api.py",
                             "drive_resumable.py", "auth_support.py",
                             "workflow_api.json",
                             "model_cache/verified_manifest.json",
                             "h3_budget.py", "h3_session_watchdog.py",
                             "h3_video_qa.py", "h3_mount_timeline.py",
                             "h3_mount_signature_probe.py",
                             "h3_comfyui_cache.py",
                             "V3_DRIVEMOUNT_TIMEOUT_PATCH.md"):
                    p = fake_root / name
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text("")
                patches = self._patched_preflight(args)
                with mock.patch.object(hc, "ROOT", fake_root), \
                        mock.patch.object(hc, "LEDGER_PATH",
                                          fake_root / "no-ledger.json"):
                    for p in patches:
                        p.start()
                    try:
                        with self.assertRaisesRegex(
                                RuntimeError,
                                "pty_capability"):
                            hc.preflight(args)
                    finally:
                        for p in patches:
                            p.stop()


class VerifyDriveScriptTest(unittest.TestCase):
    """Item 6 (REQ-09, script half): verify_drive.sh resolves the
    production venv python automatically."""

    def test_repo_script_offline_step_passes(self):
        out = subprocess.run(["bash", str(ROOT / "scripts"
                                         / "verify_drive.sh")],
                             capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("OFFLINE manifest example OK", out.stdout)

    def test_script_prefers_venv_colab_cli_python(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "scripts").mkdir()
            shutil.copy(ROOT / "scripts" / "verify_drive.sh",
                        root / "scripts" / "verify_drive.sh")
            (root / "config").mkdir()
            shutil.copy(ROOT / "config" / "model_manifest.example.json",
                        root / "config" / "model_manifest.example.json")
            shutil.copy(ROOT / "h3_contract.py", root / "h3_contract.py")
            venv = root / ".venv-colab-cli" / "bin"
            venv.mkdir(parents=True)
            marker = root / "venv-used.txt"
            fake_py = venv / "python"
            fake_py.write_text(
                "#!/bin/sh\n"
                f"touch {marker}\n"
                "exec python3 \"$@\"\n")
            fake_py.chmod(0o755)
            out = subprocess.run(["bash", str(root / "scripts"
                                             / "verify_drive.sh")],
                                 capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("OFFLINE manifest example OK", out.stdout)
            self.assertTrue(marker.exists(),
                            "the .venv-colab-cli python was not used")


class DualReplayDeliveryStateTest(unittest.TestCase):
    """Item 6 (REQ-09, delivery-state half): replaying the DUAL run's
    worker-then-controller write order produces no false ANOMALY, and
    a genuinely illegal state move is still refused and alerted."""

    def _create(self, root):
        return rm.create_run_manifest(
            root, TASK, RUN_ID, variant="A", code_commit="abc1234",
            workflow_sha256="w" * 64, model_manifest_sha256="m" * 64,
            budget={"project_budget_cu": 30.0, "spent_cu": 0.0,
                    "hard_stop_balance_cu": 132.77})

    def test_dual_replay_no_false_anomaly(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self._create(root)
            # Worker uploads first: REMOTE_UPLOAD_VERIFIED on record.
            rm.update_run(root, RUN_ID, artifacts={
                "delivery_state": "REMOTE_UPLOAD_VERIFIED",
                "drive_file_id": "drive-file-7"})
            # Controller local tail (the DUAL double-writer) then tries
            # TEMPORARY and COMPLETE_LOCAL back-writes.
            events_seen = []
            with mock.patch.object(hc, "ROOT", root), \
                    mock.patch.object(hc, "record",
                                      side_effect=events_seen.append):
                self.assertFalse(hc._manifest_update_delivery_state(
                    RUN_ID, task_state="INFERENCE_COMPLETED",
                    artifacts={"delivery_state": "TEMPORARY"}))
                self.assertFalse(hc._manifest_update_delivery_state(
                    RUN_ID, task_state="VIDEO_VALIDATED",
                    artifacts={"local_sha256": "a" * 64,
                               "delivery_state": "COMPLETE_LOCAL"}))
            manifest = rm.load_run_manifest(root, RUN_ID)
            self.assertEqual(manifest["artifacts"]["delivery_state"],
                             "REMOTE_UPLOAD_VERIFIED")
            # Task state still advanced; local hash still landed.
            self.assertEqual(manifest["task_state"], "VIDEO_VALIDATED")
            self.assertEqual(manifest["artifacts"]["local_sha256"],
                             "a" * 64)
            self.assertTrue(any(
                e.get("event") == "delivery_state_stale_write_skipped"
                for e in events_seen))
            audit = rm.read_audit_log(root, RUN_ID)
            self.assertFalse(any(e["event"] == "ANOMALY" for e in audit))

    def test_stale_write_at_manifest_layer_is_warning_not_anomaly(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self._create(root)
            rm.update_run(root, RUN_ID, artifacts={
                "delivery_state": "REMOTE_UPLOAD_VERIFIED"})
            rm.update_run(root, RUN_ID, artifacts={
                "delivery_state": "TEMPORARY"})
            manifest = rm.load_run_manifest(root, RUN_ID)
            self.assertEqual(manifest["artifacts"]["delivery_state"],
                             "REMOTE_UPLOAD_VERIFIED")
            events = rm.read_audit_log(root, RUN_ID)
            stale = [e for e in events
                     if e["event"] == "DELIVERY_STATE_STALE_WRITE"]
            self.assertEqual(len(stale), 1)
            self.assertIn("REMOTE_UPLOAD_VERIFIED -> TEMPORARY",
                          stale[0]["detail"]["detail"])
            self.assertFalse(any(e["event"] == "ANOMALY" for e in events))

    def test_forward_write_still_applies(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self._create(root)
            with mock.patch.object(hc, "ROOT", root), \
                    mock.patch.object(hc, "record"):
                self.assertTrue(hc._manifest_update_delivery_state(
                    RUN_ID, task_state="INFERENCE_COMPLETED",
                    artifacts={"delivery_state": "TEMPORARY"}))
            self.assertEqual(
                rm.load_run_manifest(root, RUN_ID)["artifacts"]
                ["delivery_state"], "TEMPORARY")

    def test_true_illegal_task_state_move_still_anomaly(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self._create(root)
            rm.update_run(root, RUN_ID, task_state="GPU_ALLOCATED")
            m, applied, anomaly = rm.update_run(root, RUN_ID,
                                                task_state="PREFLIGHT")
            self.assertFalse(applied)
            self.assertIn("backward", anomaly)
            self.assertEqual(m["task_state"], "GPU_ALLOCATED")
            events = [e for e in rm.read_audit_log(root, RUN_ID)
                      if e["event"] == "ANOMALY"]
            self.assertEqual(len(events), 1)


class ReusedExistingFieldsTest(unittest.TestCase):
    """Item 6 (REQ-10): the delivery evidence now says in plain
    language that a same-run worker upload was re-verified — never a
    prior run's video — while keeping the compat field."""

    def test_same_run_reuse_fields(self):
        evidence = hc._existing_delivery_evidence(
            "A", RUN_ID,
            {"frame_count": 226, "width": 736, "height": 1312,
             "fps": 25, "sha256": "a" * 64},
            "drive-file-7", "folder-1", "upload succeeded but receipt lost")
        self.assertTrue(evidence["reused_existing"])  # compat field kept
        self.assertTrue(evidence["worker_upload_verified"])
        self.assertFalse(evidence["reused_prior_run"])
        self.assertIn("Same-run delivery", evidence["reuse_note"])
        self.assertIn("no earlier run's video was reused",
                      evidence["reuse_note"])
        self.assertTrue(evidence["drive_upload_verified"])


if __name__ == "__main__":
    unittest.main()

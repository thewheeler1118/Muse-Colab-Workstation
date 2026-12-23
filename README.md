# Muse-Colab-Workstation

Versioned Colab AI production workstation with audited workflows, code,
tests and runbooks. The production baseline is the Muse
Colab H3 controller/worker that renders MiniMax-H3 A/B video on Google
Colab GPUs from a Drive-hosted model depot.

> Visibility: this repo is **PUBLIC** — a deliberate, user-approved
> choice (approved 2026-11-16 for the migration, TASK-MIGRATION-010.1;
> re-confirmed 2026-11-20 for the v0.3.0 release). The earlier plan to
> make it private was dropped, not blocked: the token-scope note in
> `TASK-002_SECURITY_CI_PRODUCTION_REMEDIATION.md` no longer applies.
> Do not treat the repo as private.

## Status (2026-11-24, v0.3.2 — delivery correctness, de-identification & G4 fast fallback, Issue #21)

- **Variant A: SUCCEEDED** — run `h3-20261112T090027Z-8b07c6` (G4,
  274 frames, A.mp4 7,453,808 B, SHA-256
  `907a23dcf7fba719a3fd7d622c3477280698c2e1dd6a795c0f0ffd6593a63cbb`,
  poster-tail PSNR 31.38 dB). Archived to Drive
  `Muse-H3-Video-Outputs/h3-20261112T090027Z-8b07c6/` (folder
  `EXAMPLE_DRIVE_VIDEO_OUTPUTS_FOLDER_ID`, 6 files; A.mp4 Drive ID
  `EXAMPLE_DRIVE_VIDEO_A_MP4_ID`, local MD5 = server MD5
  `77f132fdf32c4a1a3ca1246b54371303`) — verified 2026-11-12 in the H3
  production session, not re-checked inside TASK-002.
- **Variant B: CANCELLED** — run `h3-20261112T093207Z-7ab515` was
  interrupted by a VM restart ~09:48 UTC; the orphan A100 session was
  stopped and no MP4 was produced. The B re-run was later cancelled
  (TASK-007): A/B was a probe, not the system goal, and the generic
  task engine is the production path.
- **Budget (task `h3-ab-20261111`)**: baseline 162.77 CU, max observed
  spent 18.58 CU (2026-11-12T09:49 UTC). Per-task independent 30 CU —
  never cumulative (see `docs/decisions/ADR-001.md`).
- **Tests in this repo**: 1456 total (1456 via the CI entry point).
  **1456 pass, 0 failures** (`python tests/run_ci_tests.py`); the
  plain discovery shows the same 2 asset-gated poster errors below —
  expected, not a regression.
- **v0.5.0-dev (2026-12-23, Issue #34, unreleased)**: dual-engine
  H3-Ref2VA + Wan2.2 offline contract and dry-run orchestrator
  (`dual_engine_manifest.py`, `wan22_adapter.py`,
  `h3_engine_adapter.py`, `dual_bucket_runner.py`,
  `review_reroll.py`; see `docs/ARCHITECTURE_V05_DUAL_ENGINE.md`
  and `BRAIN_HANDOFF.md`). The Wan2.2 Drive depot was probed
  zero-CU and holds only a `CACHE_INITIALIZED` manifest — zero
  weight files — so Wan load/generate fail closed and live
  dual-engine execution is `NOT_VERIFIED`. Session wall clock
  defaults to 4 h, per-task up to 12 h with a WARNING above 4 h
  (long live session NOT_VERIFIED). No tag, no Release,
  production untouched, 0 CU spent.
- **v0.4.3 (2026-12-14)**: multi-script cross-restart same-session
  continuation — inference-timeout double-deduction fix (per-spec
  deadline base, cap 1800 -> 3600 s, per-GPU/frame admission
  `required_spec_wall_seconds`, `spec_timeout_budget_computed`
  audit), batch-aware resume warm handoff (online archive, then a
  healthy ACTIVE session parks warm for the remaining specs instead
  of being stopped after a host restart; fail-closed health checks,
  orphan-warm stop fallback, resume watchdog re-arm),
  `probe_actual_gpu` transient retries (4 attempts; deterministic
  hardware rejection never retried) + `PRE_WORKER_INFRA_FAILED`
  attempt exemption (max 2 per task), and queue terminal-state
  closure with the absolute `queue_deadline_utc` locked into
  guardian re-entry (no more 24 h extension per re-entry). No Colab
  GPU was created and no CU was spent for this release; live E2E
  not yet run (see `CHANGELOG.md`).
- **v0.4.2 (2026-12-09)**: batch self-heal (non-terminal runs with
  execution evidence resume 0-CU from the Drive archive instead of
  queueing a fresh GPU; 0-GPU `TASK_AUTHORIZED` orphans closed as
  FAILED; the batch outer finally names the real per-spec error and
  keeps a post-inference poll timeout at non-terminal
  `GPU_STOP_CONFIRMED` for the next Drive self-heal), degraded-poll
  fast escape (confirmed-STOPPED session raises at once; a finished
  MP4 already on Drive is pulled back 0-CU and validated), dynamic
  session-deadline refresh once a real positive rate appears,
  same-batch VRAM keep-alive for the first N-1 specs (300 s floor),
  wrapper + Muse adapter budget passthrough
  (`--project-budget-cu` / `--per-session-budget-cu`), batch ledger
  mis-write fix + per-spec `spec_observed_delta_cu` + wrapped
  allocation-error classification, and the VM-restart-resilient queue
  guardian `scripts/ensure_queue_alive.sh`. No Colab GPU was created
  and no CU was spent for this release; live E2E not yet run;
  production upgrade follows as a separate step after release (see
  `CHANGELOG.md`). Batch budget semantics: per-spec independent
  ledger cap (`--project-budget-cu`, default 30 CU) + shared
  single-session cap (`--per-session-budget-cu`, default 25 CU).
- **v0.4.1 (2026-12-08)**: watchdog abdication after cross-task
  warm-pool rebind (old watchdog exits 0 on its next poll instead of
  stopping the new task's GPU; prior watchdog pid recorded and
  converged on rebind), hard-coded-date test bomb removed, batch
  launch template corrected (no `--keep-warm-ttl 3600` by default).
  No Colab GPU was created and no CU was spent for this release;
  live E2E not yet run; production upgrade follows as a separate step
  after release (see `CHANGELOG.md`).
- **v0.4.0 (2026-12-06)**: M040-1 persistent queueing (0-GPU capacity
  failures never consume a GPU attempt; queue bounded by queue
  deadline + 30 CU budget only), M040-2 native same-session
  multi-spec batch + warm-pool claim fixes (atomic cross-task rebind,
  14.9 CU fee gate removed under default `attempt-anyway`, keep-warm
  TTL clamped to 3600 s), M040-3 six false-kill / false-alarm
  cleanups (whoami backoff, 401/403 true/false discrimination,
  rate-0 ceiling, custom budgets, deliver self-heal, no false
  ANOMALY), M040-4 fault-injection completion + release. No Colab GPU
  was created and no CU was spent for this release; live E2E not yet
  run; production upgrade follows as a separate step after release
  (see `CHANGELOG.md`).
- **v0.3.2 (2026-11-24)**: R1 tri-state `/prompt` idempotency, R2
  tamper-evident delivery + 0-CU local restore, R3 metric F lease
  cross-check + Wilson 95% CI, R4 `EXAMPLE_*` de-identification +
  Drive ACL `audit-acl` + Apache-2.0 `LICENSE`, R5 worker stage AST
  gate + Muse adapter contract, R6 G4-first with
  `COLAB_CLI_ASSIGN_RETRIES=0` fast fallback. No Colab GPU was
  created and no CU was spent for this release; live E2E not yet run;
  production not upgraded (see `CHANGELOG.md`).
- **No Colab GPU was created, no CU was spent, and no Drive content was
  touched by this migration.**

## The two expected test failures (read this before running the suite)

`tests/test_contract.py::ContractTest.test_poster_hash` and
`tests/test_h3_production.py::ProductionTest.test_poster_sha256_required`
call `validate_poster` on `assets/original_poster.jpg`. The original
poster binary is intentionally **excluded** from this repo (no poster
binaries in git), so both fail in a clean checkout with:

```
ValueError: Original poster missing or SHA256 mismatch: <repo>/assets/original_poster.jpg
```

In the source project both pass because the poster file is present on
disk (source baseline: 173/173 OK, 2026-11-12). CI runs
`tests/run_ci_tests.py`, which runs the same discovery but skips exactly
those two tests with a printed reason. Run the plain discovery locally
only if the poster asset is present:

```bash
python -m unittest discover -s tests -q   # 1419 tests, 2 poster-gated errors in a clean checkout
python tests/run_ci_tests.py               # 1419 tests, 0 failures, 2 asset-gated skips
```

## Layout — flat repo root is deliberate (ADR-003)

Production modules import each other **top-level**
(`from h3_budget import ...`) and the tests do
`sys.path.insert(0, str(ROOT))`; `h3_controller.py` also inserts
`reference_v2/` into `sys.path` to import `colab_manager`. So v0.1.0
keeps **all verbatim production `.py` files flat at the repo root**.
Do not "tidy" them into packages in a drive-by commit — the package
refactor is a separate future PR, and `workstation/` currently holds
only a PLANNED layout document with no implementation.

```
Muse-Colab-Workstation/
├── h3_controller.py  h3_budget.py  h3_contract.py  h3_remote_worker.py ...
├── reference_v2/            # colab_manager.py + generate_video.py (vendored helpers)
├── model_cache/verified_manifest.example.json   # sanitized example only
├── config/                  # video_profiles.yaml, gpu_policy.yaml, budget_policy.yaml, *.example.json
├── jobs/minimax_h3_ab/      # job.yaml, video_contract.py (facade), README.md
├── workflows/               # source UI workflow, api copy, JSON schema
├── patches/google-colab-cli-0.7.5/   # real diffs vs pristine 0.7.5 wheel
├── scripts/                 # preflight / sessions / budget / drive / run / outputs / shutdown
├── adapters/muse/           # Muse adapter (TaskSpec mapping, explicit authorization, restart check, redaction)
├── adapters/antigravity/    # upstream compatibility notes (hooks.json is NOT a Muse hook)
├── docs/upstream/           # UPSTREAM_LOCK.json, PORTING_LEDGER.md, COMPATIBILITY_MATRIX.md
├── tests/                   # 8 migrated suites + test_savevideo_history.py + test_config_contract.py
├── docs/                    # architecture, execution_flow, module_inventory, code_provenance,
│                            # runbooks, incidents (24), audits, research, decisions (5), issues (9)
├── examples/  workstation/ (PLANNED)  .github/workflows/ci.yml
├── SOURCE_MANIFEST.json     # every file with size + SHA-256 (verify: scripts/verify_manifest.py)
└── README.md  AGENTS.md  CHANGELOG.md  pyproject.toml  requirements.lock
```

## Pinned values (single source of truth: the code)

| Item | Value |
|---|---|
| MiniMax-H3 HF revision | `54472221d27c695fca9621b0c3ed52f06c4af707` (4 files, 40,073,842,159 B) |
| ComfyUI commit | `61e524bdba7a4e193b45c2697f1af83c1beb86d6` |
| Video | 736×1312, 24 fps, 226 animation + 48 poster = 274 frames, 25 steps, beta, seeds 42/43, Turbo off |
| Final | 1080×1920, 274 frames, ~11.42 s |
| GPU plan | G4, G4 retry, then A100 High-Mem once (A100 40GB never allowed) |
| Budget | 30.00 CU per task, 25.00 CU per session, 0.75 CU cleanup reserve |
| READY manifest (Drive) | `EXAMPLE_DRIVE_READY_MANIFEST_ID`, depot root `EXAMPLE_DRIVE_DEPOT_ROOT_ID` |

Config YAMLs mirror these constants and are asserted by
`tests/test_config_contract.py`.

## How to use

```bash
# Offline checks (no GPU, no CU, no credentials)
python -m py_compile *.py
python tests/run_ci_tests.py
python scripts/check_workflow_schema.py
python scripts/verify_patch.py
python scripts/verify_manifest.py

# Read-only live checks (colab usage/sessions only, no GPU created)
./scripts/preflight.sh
./scripts/check_sessions.sh
./scripts/check_budget.sh
./scripts/verify_drive.sh
./scripts/verify_shutdown.sh

# LIVE GPU RUN — spends CU, needs explicit operator confirmation + TTY
./scripts/run_h3_task.sh --confirm-live --task-spec config/my-task.json --production-task-id <task_id> --run-id h3-<UTC>-<suffix>

# v0.4.0 standard templates (see docs/runbooks/production-run.md)
# 1. Single spec, persistent queue — waits for a GPU up to 24 h
#    (--authorize-new-task only for a NEW task id with no ledger yet;
#    omit it when resuming an existing task.)
./scripts/run_h3_task.sh --confirm-live --deliver --task-spec config/<task>.json --production-task-id <task_id> --authorize-new-task --queue-timeout-hours 24 --wave-cooldown-sec 600 --max-task-attempts 2
# 2. Multi-spec batch, one session — all specs on the GPU the first spec cold-starts;
#    the session stops cleanly 0 s after the last spec (default --keep-warm-ttl 0).
#    Do NOT add --keep-warm-ttl 3600 here: it would idle-burn up to an hour after
#    the last spec. --keep-warm-ttl is only for arming a warm pool for a LATER,
#    separate task to claim.
./scripts/run_h3_task.sh --confirm-live --deliver --task-spec config/<task-a>.json --task-spec config/<task-b>.json --production-task-id <batch_id> --authorize-new-task --queue-timeout-hours 24 --wave-cooldown-sec 600 --max-task-attempts 2
# 3. Three-spec collection (e.g. 294f + 294f + 345f), one session (v0.4.3):
#    --project-budget-cu 35 --per-session-budget-cu 32. On G4 the three specs
#    burn only ~11 CU, but on A100 (13.1 CU/h) they need ~22.3 CU + 0.75 CU
#    reserve ~= 23.1 CU; a 32 CU per-session cap leaves enough headroom to
#    finish all three on one A100 instead of rolling the last spec.
./scripts/run_h3_task.sh --confirm-live --deliver --task-spec config/<task-a>.json --task-spec config/<task-b>.json --task-spec config/<task-full>.json --production-task-id <batch_id> --authorize-new-task --queue-timeout-hours 24 --wave-cooldown-sec 600 --max-task-attempts 2 --project-budget-cu 35 --per-session-budget-cu 32
```

## CI is offline only

`.github/workflows/ci.yml` runs syntax checks, the test suite, the
workflow schema check, patch verification, a grep-based secret scan,
and the docs-index check. It never creates a GPU, never touches Drive,
and never uses a credential. Real GPU acceptance is a separate,
explicitly authorised manual task.

## Safety

- No credential, token, refresh token, cookie, password, or proxy auth
  material is in this repo. Secret scan result (2026-11-12): clean,
  except the redaction regexes in `reference_v2/colab_manager.py`
  (the scrubber itself, allow-listed) and two tuned-out false positives
  (the CI file's own search patterns; a dotted model filename). See
  `CHANGELOG.md` and `docs/code_provenance.md`.
- No model weights, poster binary, or MP4 in git (`.gitignore` + CI scan).
- No `colab-dfs-ext`, no Mac GPU relay, no third-party model substitution
  (ADRs 004–005).

## Known gaps (not hidden)

- `archive_variant_to_drive` exists but is **not called by `run_variant`**
  — Drive delivery is therefore UNVERIFIED in the live flow
  (`docs/execution_flow.md`, incident 24).
- `find_rendered_video` has no ffprobe decode gate and no RUN_ID-prefix
  fallback (P0 issue; regression tests added).
- VM restarts orphan GPU sessions; recovery is manual
  (`docs/runbooks/vm-restart-orphan-recovery.md`).
- The drivemount 600s fix is mock-verified; live mounts so far finished
  authorization inside the old 120s window (incident 07).
- Third-party `MiniMax_H3_Clean` files were never obtained; nothing from
  that audit is merged (P2 evaluation issue).

## Development flow

Issue → feature branch → tests → pull request → review → merge. Never
commit directly to `main`. See `AGENTS.md`.

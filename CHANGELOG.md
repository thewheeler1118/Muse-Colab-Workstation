# CHANGELOG

## Unreleased — v0.5.0-dev dual-engine offline contract (2026-12-23, Issue #34)

Release status: `V050_DEV_OFFLINE_ONLY` — NOT a release. No tag was
cut, production was not touched, no GPU session was created and
0.00 CU was spent. Live dual-engine execution is `NOT_VERIFIED`.

- `dual_engine_manifest.py`: `pipeline_manifest_v2` validator for
  mixed `h3_ref2va` / `wan22_i2v` / `wan22_f2v` units (H3
  `frames % 17 == 5`, 1-2 reference images, `<Picture N>`
  consistency; Wan `frames % 4 == 1`, I2V exactly one first-frame
  reference, F2V requires `end_image`), reusing `h3_task_spec`
  numeric bounds.
- `wan22_adapter.py`: Wan2.2 depot probe from filesystem evidence.
  The 2026-12-23 zero-CU probe found the Drive folder
  `Wan2.2-I2V-A14B-Diffusers` (`EXAMPLE_WAN22_FOLDER_ID`) contains
  only `model_cache_manifest.json` (`CACHE_INITIALIZED`,
  `Wan-AI/Wan2.2-I2V-A14B-Diffusers`, pinned revision
  `596658fd9ca6b7b71d5057529bbf319ecbc61d74`, 50 listed files) and
  zero weight files, no interpolation LoRA — depot not ready.
  `load_model`/`generate_unit` fail closed
  (`DepotNotReadyError` / `NotVerifiedError`); `vram_strategy`
  tiers and path-safe local stage/purge are offline-tested.
- `h3_engine_adapter.py`: H3 validation wrapper only; generation
  remains solely in the v0.4.3 controller.
- `dual_bucket_runner.py`: dry-run-only dual-bucket orchestrator
  (Bucket 1 H3 -> Clean Boundary -> Bucket 2 Wan with labelled
  `wan22_f2v` -> `wan22_i2v` fallback -> P3 Bonus Pool gated on
  remaining CU > 20 and remaining wall > 30 min), CU-cap /
  balance-floor / hard-deadline / wall-clock safety valves, and
  `RUN_LEDGER.jsonl` append+fsync idempotent resume. Session wall
  clock defaults to 4.0 h and may be specified per task up to
  12.0 h; above 4.0 h a WARNING is printed (original 14400 s
  ceiling, long live session NOT_VERIFIED, backstopped jointly by
  `--batch-cu-cap`, `--min-balance-floor-cu`, `--hard-deadline-iso`
  and per-unit Drive checkpoints); <= 0 or > 12.0 h is refused.
  The 14400 s ceiling (`h3_budget.MAX_SESSION_SECONDS` and its
  mirrors) is unchanged.
- `review_reroll.py`: contact-sheet frame plan (first/25/50/75/last),
  real ffmpeg extraction, `REVIEW_QUEUE.json` re-roll export with
  contract re-validation.
- `schemas/pipeline_manifest_v2.schema.json` +
  `schemas/sample_v05_dual_manifest.json`,
  `templates/BRAIN_HANDOFF.template.md`, `BRAIN_HANDOFF.md`,
  `docs/ARCHITECTURE_V05_DUAL_ENGINE.md` (including differences
  from the original v0.5.0 task specification and the live-run
  prerequisite checklist).
- Tests: 1419 -> 1456 (37 new), 0 failures
  (`python tests/run_ci_tests.py`).
- Update 2026-12-25: Drive-side weights sync completed --
  `Wan2.2-I2V-A14B-Diffusers@596658fd` + Morphic interpolation LoRA
  51/51 dual-verified, manifest `READY`, 126.62 GB, probe ready /
  dual_expert / LoRA DETECTED / mode `wan22_f2v`; live loading,
  generation and LoRA compatibility remain `NOT_VERIFIED`.
  `vram_strategy` corrected: <= 96 GB (A100 80 GB, G4 96 GB) now
  enables `model_cpu_offload` + `vae_tiling` (`full_speed=False`);
  only > 96 GB is full speed.
- No default budget / safety-constant changes: 30 CU/task,
  25 CU/session, 0.75 CU cleanup reserve, 14400 s cap unchanged.

## v0.4.3 — 2026-12-14 (TASK-RELEASE-V043, Issue #32)

Release status: `V043_OFFLINE_VERIFIED` (1419 offline tests, 0
failures, incl. 26 new v0.4.3 tests; GitHub Actions 6/6 checks on
the PR HEAD) — `V043_LIVE_E2E_NOT_YET_RUN` (no GPU session was
started, no CU spent for this release; the fixes target failure
classes proven live by the multi-script batch runs of 2026-12-10
and 2026-12-12, and must be proven live with a NEW task id and a
NEW budget ledger after release).

No default budget / safety-constant changes: 30 CU/task, 25
CU/session, 0.75 CU cleanup reserve, 14400 s cap, TaskLock,
tri-state shutdown, and the strict session pre-registration are
unchanged. `GPU_ATTEMPT_PLAN` stays `("G4", "G4", "A100_HIGH_MEM")`.
The only new caps are the inference-timeout ceiling (1800 ->
3600 s, still bounded by the outer budget/watchdog lines) and the
documented three-spec template parameters
(`--project-budget-cu 35 --per-session-budget-cu 32`, explicitly
authorised per task, re-checked against each ledger).

### M043-1 — inference-timeout double deduction + 3600 s cap + admission

- The batch `_idx >= 1` warm dispatch passed the wave `start` as
  the deadline base while `_budget_i` was already the remaining
  wall time, deducting queueing + prior-spec inference a second
  time (345-frame Full: 3778 s remaining computed as a 140 s
  inference timeout; the other batch: 4036 s -> 861 s). The base
  is now taken before dispatch (`_deadline_base`) and passed in;
  the warm-claim first-spec dispatch uses its claim-completion
  base the same way.
- `INFERENCE_TIMEOUT_MAX_SEC = 3600` replaces the 1800 s cap at
  all three task.json sites (legacy bootstrap, bundled Stage-2,
  warm dispatch) via `_inference_timeout_sec`: A100 294-frame
  inference measures 1766-1778 s and 345 frames ~2080 s, so 1800 s
  killed valid specs by construction.
- `required_spec_wall_seconds(spec, gpu_model)`: G4
  `max(1200, ceil(frames*4.5)+300)` (294f=1623 s, 345f=1853 s);
  A100/other/unknown `max(1800, ceil(frames*7.2)+360)`
  (294f=2477 s, 345f=2844 s). Batch admission for `_idx >= 1`
  checks remaining lifetime, per-session remainder, and the
  computed budget against it: a spec that cannot fit this session
  but affords a fresh one is `session_exhausted` (0 attempts
  consumed, rest rolls to a new card); only a spec whose own
  ledger/headroom cannot afford any session is
  `failed`/`budget_insufficient`. Doomed inference never starts.
- Every task.json generation records `spec_timeout_budget_computed`
  (run_id, variant, gpu_model, frames, budget_sec, elapsed_sec,
  inference_timeout_sec, required_wall_sec, rate_cu_h,
  session_spent_cu).

### M043-2 — batch-aware resume warm handoff

- `_deliver_batch` self-heal passes `preserve_warm_for_batch=True`
  to `_resume_one` -> `_resume_run_inner` -> `_resume_finish` when
  sibling specs are still pending with attempts left. Single-task
  deliver and manual resume keep the default False (zero change).
- Re-entering `wait_for_worker` on an ACTIVE session first re-arms
  the local watchdog when the recorded pid is not that session's
  live watchdog (host restart took the original): the managed
  record is atomically ensured active
  (`ensure_active_managed_record`, preserving `started_at_utc`)
  and a fresh readiness-gated watchdog starts — never naked
  polling.
- `_resume_finish` with preservation archives online while the
  session stays ACTIVE (video safe first), then checks, fail-
  closed: session still ACTIVE; remaining lifetime >= 1200 s;
  `h3_warm_health_probe.py` reports `MUSE_WARM_HEALTH_OK`; managed
  active record ensured and a lease exists. All pass: park warm
  600 s (clipped by lifetime/budget deadline) with the full
  claim fields, `TASK_COMPLETED`/`WARM_POOLED`, audit
  `batch_resume_warm_preserved`; the next spec claims the same
  session via `_try_claim_warm_session`. Any failure stops and
  verifies the session, `TASK_COMPLETED` (STOPPED).
- Orphan fallback: if the batch call exits with a self-heal-parked
  session still `warm_idle` under its resume expiry (never
  claimed), it is stopped before the verdict returns — no orphan
  warm card burning CU.

### M043-3 — probe hardening + pre-worker infra exemption

- `probe_actual_gpu`: deterministic hardware rejection (model
  mismatch / VRAM insufficient / unauthorised choice) raises
  immediately, never retried; every other cold-start exec failure
  (channel, timeout, non-zero exit, empty/incomplete output)
  retries up to 4 attempts, 10/15/25 s apart, recording
  `gpu_probe_transient_retry`.
- A cold run that obtained a GPU (`last_verified_stage` exactly
  `GPU_ALLOCATED`), died before the worker launched
  (`launch_worker` not done, non-deterministic error), and whose
  session is confirmed STOPPED records `PRE_WORKER_INFRA_FAILED`;
  `_attempts_used` exempts such runs, at most
  `MAX_PRE_WORKER_INFRA_EXEMPTIONS = 2` per task_id (the third
  counts normally).

### M043-4 — queue terminal closure + absolute deadline + templates

- Every terminal batch/single deliver verdict persists its queue
  status (`batch_partial`/`deterministic_error`/
  `attempts_exhausted`/`loop_guard`/`delivery_*`/`archive_failed`/
  `blocked_*`/`resume_refused`/`budget_insufficient` -> `failed`;
  `batch_archive_pending` -> `awaiting_archive`; delivered /
  queue_timeout as before). `live_unreadable` stays `queueing`
  (transient; the guardian retries). The guardian no longer
  relaunches a finished queue every 5 minutes.
- `_queue_reentry_params(args, queue_deadline)` locks the resolved
  absolute `queue_deadline_utc` into the reentry block and omits
  the relative `queue_timeout_hours` (kept only as 0 for an
  unbounded queue): guardian re-entry resumes the original window
  instead of restarting 24 h. `ensure_queue_alive.sh --check`
  closes an expired `queueing` queue atomically as
  `queue_timeout` with a closure log line; `deliver_task`
  re-entry past the deadline persists `queue_timeout` and returns
  gracefully.
- Docs: README, `adapters/muse/README.md`, and
  `docs/runbooks/production-run.md` keep the 1-2 spec templates
  and add the three-spec collection template (294f + 294f + 345f,
  `--project-budget-cu 35 --per-session-budget-cu 32`; G4 ~11 CU,
  A100 ~22.3 + 0.75 ~= 23.1 CU, 32 CU cap leaves one-card
  headroom).

## v0.4.2 — 2026-12-09 (TASK-RELEASE-V042)

Release status: `V042_RELEASE_PUBLISHED` / `OFFLINE_VERIFIED`
(1393 offline tests, 0 failures, incl. 56 new v0.4.2 tests; GitHub
Actions 6/6 checks on the PR HEAD) — `V042_LIVE_E2E_NOT_YET_RUN` (no
GPU session was started, no CU spent for this release; the release
must be proven live with a NEW task id and a NEW budget ledger after
release — v0.3.1/v0.3.2 history runs are never force-taken-over by
the v0.4.2 controller) — production upgrade follows as a separate
step after release (see `TASK-RELEASE-V042-PROGRESS.md`).

No budget / safety-constant changes: 30 CU/task, 25 CU/session,
0.75 CU cleanup reserve, 14400 s cap, TaskLock, tri-state shutdown,
and the v0.3.1 P0-B strict session pre-registration are unchanged.
`GPU_ATTEMPT_PLAN` stays `("G4", "G4", "A100_HIGH_MEM")`.

### M042-1 — batch self-heal + outer-finally exception context + archive-recovery de-noise

- `_deliver_batch` scans still-pending specs for non-terminal Runs
  with real execution evidence (a session id, or a stage at/after
  `GPU_ALLOCATED`) and resumes them before queueing a new GPU: a
  worker that already direct-uploaded to Drive with the session
  stopped recovers 0-CU from the Drive archive instead of re-queueing
  a fresh GPU (the Hua Di Wei Long Full case, covered by a dedicated
  end-to-end regression test).
- A wave that fails before any real GPU closes its pre-built
  `TASK_AUTHORIZED` manifests as FAILED with the note "0-GPU
  allocation failed before session creation"; `_attempts_used` stays
  0 and the orphans never block a later `_resume_one` or audit.
- The batch loop records per-run exceptions (`last_spec_exc`); the
  outer finally no longer relies only on `sys.exc_info()` (the inner
  `continue` cleared it). A run that failed before
  `INFERENCE_COMPLETED` is FAILED with the real `last_error`; a run
  that reached `INFERENCE_COMPLETED` and then exited on a poll
  timeout (`TimeoutError` only — a content failure such as an
  interrupted download or undecodable MP4 is FAILED at once) with the
  session stopped stays non-terminal `GPU_STOP_CONFIRMED` for the
  next Drive self-heal, with the caught exception in
  `transient_error` plus a `BATCH_SPEC_FAILED_AFTER_INFERENCE` audit
  event, never silently blank.
- `recover_from_drive_archive` from an already-stopped run
  (`GPU_STOP_CONFIRMED` or later) writes only artifacts and
  `session_state="STOPPED"` — it no longer requests the backward
  `VIDEO_VALIDATED` / `ARTIFACT_DURABLE` moves, so the benign
  recovery path logs no refused-backward-move ANOMALY.
- Fix found by the new tests: `_resume_run_inner` passed an
  undefined `spec` to `wait_for_worker` on the still-running path
  (`NameError`); it now rebuilds the spec from the manifest
  (`_spec_from_manifest`) before the poll loop.

### M042-2 — wait_for_worker dual fast-escape on probe loss

- Once the worker poll is degraded (3 consecutive failures), every
  retry first runs two control-plane checks that never depend on
  `colab exec`: session liveness (`query_session_state` — a confirmed
  STOPPED session raises at once instead of spinning until the
  budget wall time) and, when the run passed `MODELS_READY`, a Drive
  direct-upload probe (`Muse-H3-Video-Outputs/<run_id>/<variant>.mp4`
  downloaded to a temp file, fully validated, atomically landed —
  the run recovers as `recovered_during_degraded_poll`, skipping the
  exec-dependent output check / download). In batch mode the
  remaining specs are then marked `session_exhausted` for the next
  wave, since the exec channel is lost.
- Two existing fault-injection tests script their session-query plan
  explicitly now (`test_control_channel_disconnect`,
  `test_transient_poll_failures_recover`): the escape consumes liveness
  queries during polling, so the plan must read ACTIVE through the
  polling phase and STOPPED only at the stop verification.

### M042-3 — dynamic session-deadline refresh

- A session built while the billing table had not ticked yet starts
  with the conservative rate ceiling (14.0 CU/h) as its watchdog hard
  deadline (~2h05m). Once the first real positive rate
  (`0 < live_rate <= max_rate_cu_h`) is read — after the first
  subtask completes, or when the batch enters a later subtask's
  budget recalc — the deadline is recomputed from the measured rate,
  CU already spent, the per-session cap, the subtask ledger
  hard-stop, and the 14400 s lifetime cap, and the watchdog record +
  GPU lease + ledger are updated synchronously. A failed refresh
  never raises and never kills the run.

### M042-4 — same-batch VRAM keep-alive + budget passthrough + batch ledger/queue metrics fixes

- In a multi-spec batch the first N-1 specs' remote `task.json`
  carries `keep_warm_ttl_sec` of max(user TTL, 300), so the resident
  ComfyUI `:8188` + VRAM weights survive the spec switch (saves the
  ~80 s reload of the 40 GB models; ephemeral tokens are still wiped
  on worker exit). The last spec and the session-level warm-pool arm
  strictly keep the user-set value (default 0, immediate stop).
- `scripts/run_h3_task.sh` parses, validates (positive; per-session
  <= project) and forwards `--project-budget-cu` /
  `--per-session-budget-cu`; `adapters/muse/adapter.py`
  `Authorization` gains the optional `project_budget_cu` /
  `per_session_budget_cu` fields (`None` omits the flag; rejects
  bool, non-numeric, <= 0, NaN/Inf, and per-session > project).
  Batch semantics: per-spec independent ledger cap
  (`--project-budget-cu`, default 30 CU) + shared single-session cap
  (`--per-session-budget-cu`, default 25 CU); e.g. 4+ same-machine
  runs may explicitly pass `--project-budget-cu 40
  --per-session-budget-cu 35`. The controller re-checks both against
  the task ledger as the final review.
- The batch cold-path reconcile now passes the spec-0 ledger path,
  never the batch-id `LEDGER_PATH` (no more fake batch ledger file
  mis-writing `production_task_id` as spec A). Each completed spec's
  result and ledger record `spec_observed_delta_cu` (live-balance
  delta across that spec). The wave-failure metric unwraps the
  allocation-loop wrapper ("GPU allocation failed (...): ...;
  exhausted N round(s)") to the real class (e.g.
  `CAPACITY_TRANSIENT`) instead of uniform `UNKNOWN_FATAL`.

### M042-5 — VM-restart-resilient queue guardian

- `_save_queue_state` persists the task's idempotent `reentry`
  parameters (spec paths + public scheduling parameters only —
  never a token/secret, never `--authorize-new-task`, never
  `--run-id`; the ledger already exists on re-entry, so omitting
  `--authorize-new-task` is safe-idempotent).
- New executable `scripts/ensure_queue_alive.sh`: `--check`
  (relaunches a still-`queueing` task only when its deadline has not
  passed and its TaskLock is not held by an active controller;
  delivered / paused / `queue_timeout` / failed, a held lock, a past
  deadline, or a state without reentry parameters all return 0
  silently), `--pause <task>` (atomically sets the queue status to
  `paused`), `--unpause <task>` (restores `queueing` from `paused`
  only). Standard `*/5 * * * *` / `@reboot` hookup is documented in
  `docs/runbooks/production-run.md`; no live cron is mounted by this
  release.

## v0.4.1 — 2026-12-08 (TASK-HOTFIX-V041)

Release status: `V041_RELEASE_PUBLISHED` / `OFFLINE_VERIFIED`
(1337 offline tests, 0 failures, incl. 8 new v0.4.1 tests; GitHub
Actions 6/6 checks on the PR HEAD) — `V041_LIVE_E2E_NOT_YET_RUN` (no
GPU session was started, no CU spent for this release; the release
must be proven live with a NEW task id and a NEW budget ledger after
release — v0.3.1/v0.3.2 history runs are never force-taken-over by
the v0.4.1 controller) — production upgrade follows as a separate
step after release (see `TASK-HOTFIX-V041-PROGRESS.md`).

No budget / safety-constant changes: 30 CU/task, 25 CU/session,
0.75 CU cleanup reserve, 14400 s cap, TaskLock, tri-state shutdown,
and the v0.3.1 P0-B strict session pre-registration are unchanged.
`GPU_ATTEMPT_PLAN` stays `("G4", "G4", "A100_HIGH_MEM")`.

### Watchdog abdication after cross-task warm-pool rebind

- `h3_session_watchdog.py::watch()` re-checks record ownership on
  every poll, after re-reading the record and before any session
  query or `should_stop`: when the record names another task (or a
  new run id) the old watchdog prints a clear handover-abdication
  log and returns 0 — it can no longer keep polling with the old
  task's ledger hard-stop and stop a session that now belongs to the
  new task (the v0.4.0 M040-2 residual: no pid was recorded for the
  old watchdog, so nothing could retire it).
- Double insurance: `watch()` records its pid in the ready file and
  on the managed record (`watchdog_pid`, stamped only while the
  record still names its own task/run); `rebind_session_task`
  converges the prior watchdog (SIGTERM, only after /proc cmdline
  proves the pid really is this session's watchdog, ~2 s wait,
  zombie-aware) before the record moves, and records
  `prior_watchdog_pid` / `prior_watchdog_converged` on the rebound
  record. Convergence is best-effort and never blocks a rebind; the
  abdication check is the backstop. The controller's
  `warm_session_rebound` audit event now carries both fields. The
  stop path needs no change: a stopped record already makes any
  lingering watchdog exit 0 via the status check.
- New tests (`tests/test_v041_watchdog_abdication.py`, 8 items):
  abdication on task rebind and on run-only rebind (no query, no
  stop, no usage read after handover); the task-book scenario
  (A spent 18 CU, hard stop 307.86; B spent 16 CU, hard stop 289.86;
  live 303.86 CU — A's line would kill, B's holds); B's watchdog
  guarding B's ledger boundary; pid stamping/refusal after rebind;
  rebind converging a real prior watchdog process; rebind leaving a
  non-watchdog process alone.

### Hard-coded-date test bomb removed

- `tests/test_v040_m1_queue.py::test_queue_deadline_defaults_and_combination`
  used the real clock against hard-coded 2026-12-07/08 deadlines and
  failed CI from 2026-12-08 on (resolver refuses a past deadline).
  `now` is now a fixed deterministic baseline
  (2026-12-06 12:00 UTC). Full `tests/` sweep: no other
  calendar-sensitive hard-coded date — the other 2026-12-07/08
  literals are pure flag passthrough / record fields / malformed
  -format cases that never compare against the real clock.

### Batch launch template corrected

- `docs/runbooks/production-run.md`, `adapters/muse/README.md` and
  `README.md`: the multi-spec batch template no longer carries
  `--keep-warm-ttl 3600` — a same-command batch runs all specs in
  order in one session and must stop cleanly 0 s after the last spec
  (default `--keep-warm-ttl 0`); a 3600 s warm hold would idle-burn
  up to an hour of CU after the last spec. `--keep-warm-ttl` remains
  the explicit opt-in for arming a warm pool for a LATER, separate
  task to claim (unchanged section). Both one-click templates now
  include `--authorize-new-task` (new task ids only; omit when
  resuming an existing task).

## v0.4.0 — 2026-12-06 (TASK-RELEASE-V040)

Release status: `V040_RELEASE_PUBLISHED` / `OFFLINE_VERIFIED`
(1329 offline tests, 0 failures, incl. 129 new v0.4.0 tests; GitHub
Actions 6/6 checks on the PR HEAD) — `V040_LIVE_E2E_NOT_YET_RUN` (no
GPU session was started, no CU spent for this release; the release
must be proven live with a NEW task id and a NEW budget ledger after
release — v0.3.1/v0.3.2 history runs are never force-taken-over by
the v0.4.0 controller) — production upgrade follows as a separate
step after release (see `TASK-RELEASE-V040-PROGRESS.md`).

No budget / safety-constant changes: 30 CU/task, 25 CU/session,
0.75 CU cleanup reserve, 14400 s cap, TaskLock, tri-state shutdown,
and the v0.3.1 P0-B strict session pre-registration are unchanged.
`GPU_ATTEMPT_PLAN` stays `("G4", "G4", "A100_HIGH_MEM")`.

### M040-1 — Separated attempt counting + persistent queue engine (REQ-01/02/11/13)

- Absorbed the production 2026-12-05 counting hotfix verbatim
  (`_stage_reached_gpu`; `_attempts_used` counts only runs whose
  manifest stage reached `GPU_ALLOCATED` or whose lease was finalised
  post-allocation; per-call `started_this_call` second gate; warm +
  cold post-allocation `last_verified_stage="GPU_ALLOCATED"` writes
  and the matching test updates).
- Three counts, kept apart: `allocation_attempts_0cu` (lease probes
  that never got a billable machine), `gpu_execution_attempts`
  (runs that obtained a GPU — `_attempts_used`), and
  `invocation_attempts` (attempts started by one deliver call). Every
  deliver verdict reports all three plus `queue_deadline_utc`. A
  warm-pool claim whose handover failed before the local watchdog
  became ready (`WARM_HANDOVER_FAILED` audit event) counts zero as a
  GPU execution; a cold run failing at watchdog startup still counts
  one (its GPU was obtained and billed).
- `--max-task-attempts` legal range widened 1..3 → 1..10 (default 2)
  in the controller, `run_h3_task.sh`, and the Muse adapter.
- `--allocation-rounds` takes 1..N, 0, or `unlimited` (the old
  `MAX_ALLOCATION_ROUNDS = 5` hard cap is removed); unlimited rounds
  require a queue bound.
- New queue parameters on `deliver` / `--auto-recover` (controller,
  `run_h3_task.sh`, Muse adapter): `--queue-timeout-hours` (any
  positive number; 0 = unbounded, deliver default 24.0),
  `--queue-deadline-utc` (combines with the timeout — earlier wins;
  a past deadline is refused), `--wave-cooldown-sec` (60..3600,
  default 600, ±15% jitter).
- Queueing is bounded by the queue deadline and the 30 CU budget
  only: the task (metric) deadline and the 2700 s new-attempt margin
  no longer refuse a queued task, and the in-run allocation backoff
  aborts on the queue deadline instead. The single-session 14400 s
  lifetime cap still bounds a run once it holds a GPU.
- Queue state is durable: per-wave results append to
  `model_cache/h3_queue_metrics_<task>.jsonl`, current state lives in
  `model_cache/h3_queue_state_<task>.json` (atomic write), and the
  ledger records `queue_deadline_utc` and `session_deadline_utc` as
  separate fields. Re-entering the same command with the same
  production task id resumes the queue (stored deadline inherited
  when no explicit queue flag is given); the per-task `TaskLock`
  (flock, released on holder death) already handles restart residue,
  so no new lock mechanism was needed.
- No budget / safety-constant changes: 30 CU/task, 25 CU/session,
  0.75 CU cleanup reserve, 14400 s cap, TaskLock, tri-state shutdown,
  and the v0.3.1 P0-B strict session pre-registration are unchanged.

### M040-2 — Native same-session multi-spec batch + warm-pool claim fixes (REQ-06/07/08)

- Task A: `deliver`, `scripts/run_h3_task.sh`, and the Muse adapter
  accept one or more `--task-spec` (repeatable) or one `--batch-spec`
  (a JSON list of spec paths / inline specs). All specs are
  preflighted at 0 CU (schema, reference SHA-256, static workflow)
  before any GPU exists; a deterministic error in any spec refuses
  the whole batch. A TASK_COMPLETED sub-task whose delivery still
  verifies is skipped, never re-run. One GPU session runs the whole
  batch: the first unfinished spec cold-starts it, later specs are
  injected through the warm stage-2 dispatch on the same session,
  same ComfyUI, same watchdog, each archiving inline to Drive; when
  the 14400 s lifetime runs out the rest roll to a fresh GPU on the
  next attempt. Each spec keeps its own task_id ledger (30.00 CU),
  its own RunManifest (which now records the shared session id), and
  its own run id. The batch queues once (M040-1 parameters reused)
  and its per-spec state is durable
  (`model_cache/h3_batch_state_<batch>.json`, 0600), so a VM restart
  re-entering the same command resumes the unfinished specs.
- Task B-1 (REQ-06): `h3_session_watchdog.py` gains atomic
  `rebind_session_task(session_id, production_task_id, run_id,
  deadline_utc)` (one load-modify-save under the state lock, plus a
  `rebind` CLI subcommand). A claim now rebinds the managed record
  to B before B's watchdog starts — the DUAL handover death (record
  still named A, B's `watch()` exited 1) cannot recur. A first
  readiness failure retries the watchdog in place; a final handover
  failure releases to a cold allocation without counting against B's
  `gpu_execution_attempts`, and the claim is only counted once
  readiness passes.
- Task B-2 (REQ-08): the 14.9 CU cross-task fee gate is gone.
  `WARM_MIN_ATTEMPT_WALL_SEC = 1200` (20 min, the true warm-start
  wall time, not the 2400 s cold start). Under the default
  `attempt-anyway` policy (`--warm-claim-policy strict` keeps the old
  formula) the claim is judged on B's own ledger remainder + live
  headroom + the session's remaining physical lifetime — even when A
  spent > 14.9 CU on A100, B claims if its own budget and the session
  allow it. Every claim decision is audited (`warm_claim_decision`:
  spent / estimated / reserve / decision / source / policy).
- Task B-3 (REQ-07): `WARM_TTL_MAX_SEC` 900 → 3600 (60 min). An
  over-large `--keep-warm-ttl` is clamped to the compliant maximum
  (and to the session's remaining lifetime) with a requested / cap /
  effective three-line log, never a startup refusal; 1..59 s and
  non-integers still refuse.
- Two code defects found by the new tests and fixed in this module:
  the batch prologue never set `args._task_spec`, so the cold
  bootstrap's `resolve_optional_spec` refused a multi-spec run; and
  only the first spec's manifest recorded the session id (later
  specs' manifests had `session_id == ""`, invisible to resume /
  `_promote_batch_completed`). The outer-finally terminal manifest
  write no longer attempts a backward `DRIVE_VERIFIED` →
  `GPU_STOP_CONFIRMED` move for an inline-archived batch spec (it
  records only the confirmed stop, so no spurious ANOMALY).

## v0.3.2 — Delivery Correctness, De-identification & G4 Fast Fallback (TASK-RELEASE-V032, Issue #21)

Release status: `V032_RELEASE_PUBLISHED` / `OFFLINE_VERIFIED`
(1200 offline tests, 0 failures, incl. 107 new v0.3.2 tests; GitHub
Actions 6/6 on the PR HEAD) — `V032_LIVE_E2E_NOT_YET_RUN` (no GPU
session was started, no CU spent; the release must be proven live
with a NEW task id and a NEW budget ledger after release — v0.3.1
history runs are never force-taken-over by the v0.3.2 controller) —
`PRODUCTION_NOT_UPGRADED` (the production directory was never
touched; upgrading production needs separate approval) —
`F_95_NOT_VERIFIED` (metric F 95% reliability is not claimed; see R3).

No budget / safety-constant changes: 30 CU/task, 25 CU/session,
0.75 CU cleanup reserve, 14400 s cap, TaskLock, tri-state shutdown
(only `STOPPED` confirms), and the v0.3.1 P0-B strict session
pre-registration + `owner_id` recovery check are unchanged.
`GPU_ATTEMPT_PLAN` stays `("G4", "G4", "A100_HIGH_MEM")`.

Upstream: `SkyOneBranch/Antigravity-Colab-Workstation` v0.3.1
(`418797a4`, 2026-11-21) was verified read-only via the GitHub API.
Its root `LICENSE` is standard Apache-2.0 (blob SHA
`5ccb567fa1902a3cdd867288299aac2387bbac72`, 197 lines, 10,999 bytes,
`Copyright 2026 SkyOneBranch`). Muse adopts the canonical Apache-2.0
text (apache.org) at repo root `LICENSE` with an attribution header
citing that blob SHA; the upstream LICENSE wording differs from the
canonical text in places, so the canonical text was used, not a
verbatim copy. No upstream code was imported — no `.agents/` Hook,
no macOS script, no private path, no real TaskSpec, no Drive ID.
See `docs/upstream/UPSTREAM_LOCK.json`, `PORTING_LEDGER.md`,
`COMPATIBILITY_MATRIX.md`.

### M040-3 — Six false-kill / false-alarm cleanups (REQ-03/04/09/10)

- whoami process cache + exponential backoff (REQ-03): one
  successful `colab whoami` per process per auth, shared by
  `drive_depot.account_matches` and
  `h3_gpu_lease_registry.current_owner_id`; at most 5 attempts
  sleeping 2/5/10/20 s. Timeout / spawn failure / non-zero exit /
  email-less output with no explicit credential evidence is
  `whoami_transient` (retried); only `invalid_grant` / expired-token /
  re-auth evidence is `whoami_credential` (fails fast, no retry). The
  cache invalidates on credential refresh (preflight
  `_token_freshness`, `_probe_credentials_after_auth_error`); a new
  process starts empty. Confirmed credential failure still errors.
- Allocation-failure full desensitised evidence + 401/403 true/false
  discrimination (REQ-04): `run_cli` attaches the full redacted
  result as `err._cli_result`; `h3_budget.classify_allocation_failure`
  classifies on structured fields (HTTP status, returncode, endpoint,
  GPU) with text substrings only as fallback. Every allocation
  failure writes `runs/<run_id>/allocation_failures.jsonl` (full
  stdout/stderr, returncode, GPU, endpoint, status, elapsed) plus a
  structured `allocation_failed` audit event (stdout/stderr truncated
  to 4000 chars each, flagged). On AUTH_FATAL the controller calls
  `_probe_credentials_after_auth_error` (forced
  `ensure_token_freshness` + one live `read_live_usage`): a valid
  verdict reclassifies to AUTH_TRANSIENT and the queue keeps grabbing
  cards; only a confirmed-invalid verdict fails fast.
- New-machine `colab usage` rate lag: rate None/0 no longer raises.
  The run budgets at the GPU ceiling (`choice["max_rate_cu_h"]`,
  14.0 CU/h) and records `live_rate_lagging`; only
  `live["rate"] > args.max_rate_cu_h` refuses. Later polls read the
  real positive rate and the watchdog tightens from then on. The same
  fallback applies to both resume sites.
- Custom budgets by explicit authorisation: the 30.00/25.00 CU
  defaults are unchanged, but the `!= 30.0 / != 25.0` hard locks in
  `h3_budget._validate_ledger`, `h3_controller` and
  `h3_mount_acceptance` are replaced by "positive, per-session ≤
  project, matching the ledger's own authorised record".
  `config/budget_policy.yaml` still documents the defaults only; a
  custom authorisation lives on the ledger. ADR-001 carries a dated
  v0.4.0 amendment note; AGENTS.md, `docs/architecture.md`,
  `docs/execution_flow.md` and
  `docs/issues/p1-account-safe-30cu-ledger.md` are updated to the new
  rule.
- `--deliver` default self-heal + loop-guard unbinding: execute mode
  now restores a missing local MP4 by default
  (`resolve_restore_local`: `--no-restore-local` >
  `--restore-local` > execute-mode default; probe runs stay
  read-only unless `--restore-local` is passed), with both flags
  passed through by `scripts/run_h3_task.sh`. The named
  `guard > max_attempts + 10` threshold does not exist in the code
  (deviation, see below) — the actual guard was
  `QUEUE_GUARD_ITERATIONS = 100000`; it is kept as an absolute
  backstop behind the new `_NoProgressGuard`, which trips after
  `DELIVER_NO_PROGRESS_LIMIT = 3` consecutive iterations with an
  identical progress fingerprint (attempts, wave, invocations, run
  manifest states) and logs `loop_guard` with an explicit
  no-progress reason. It connects to M040-1's `started_this_call`
  per-call gate and the queue deadline, so a progressing loop never
  trips it.
- Non-interactive path (REQ-09/10): in preflight, `pty_capability`
  and `cli_drivemount_timeout_patch` are non-blocking diagnostics
  when `drive_source == "download"` (still hard blocks in mount
  mode); `scripts/verify_drive.sh` auto-resolves
  `.venv-colab-cli/bin/python` (then `.venv/bin/python`, then
  `python3`). Delivery-state double-writer: the controller's
  `_manifest_update_delivery_state` skips TEMPORARY / COMPLETE_LOCAL
  write-backs when the manifest is already at
  REMOTE_UPLOAD_VERIFIED or later (task state still advances), and
  the manifest's own backward-write refusal is now logged as the
  observable warning `DELIVERY_STATE_STALE_WRITE` instead of ANOMALY
  (true illegal task-state moves still log ANOMALY). Delivery
  evidence distinguishes a same-run re-verified worker upload
  (`worker_upload_verified: True, reused_prior_run: False`, plus a
  plain-language `reuse_note`) from a genuine prior-run reuse; the
  compat `reused_existing` field is kept.
- Tests: new `tests/test_v040_m3_gates.py` (36 tests) plus updated
  `test_fault_injection` rate tests, `test_v030_m1_backoff` (probe
  pinned invalid), `test_v032_r2_delivery_verify` (execute-mode
  restore default), `test_run_manifest` (stale-write warning) and
  `test_config_contract` (YAML documents defaults only). Full suite:
  1322 tests, 0 failures (baseline 1283; +39 = 36 new + 1 rate split
  + 1 config + 1 deliver-flag split), skipped=8.
- Deviation: the task brief named a `guard > max_attempts + 10`
  threshold to remove; no such guard exists in the code — the real
  guard is `QUEUE_GUARD_ITERATIONS = 100000` in both deliver loops.
  It was kept as the absolute backstop behind the no-progress guard
  rather than removed outright, so the loop can never be unbounded.

### M040-4 — Fault-injection test completion + release (REQ-01/02/03/04/06/07/08/09/10)

- Step 1 audit: the eight fault-injection behaviours the brief
  requires were already covered by M040-1/2/3 tests — no rewrites,
  pinned here by name in
  `tests/test_v040_m4_fault_injection.py::RequiredCoverageAuditTest`
  so deleting one fails loudly: 100× 0-GPU capacity failures count
  0 attempts (`test_v040_m1_queue`
  `.test_100_zero_gpu_capacity_failures_never_exhaust`); 24 h queue
  crosses the original task deadline (`test_v040_m1_queue`
  `.test_24h_queue_crosses_original_task_deadline`); two heterogeneous
  specs share one session (`test_v040_m2_batch_warm`
  `.test_two_specs_share_one_session`); A spent 21 CU on A100, B still
  claims (`test_v040_m2_batch_warm`
  `.test_a_spent_21_cu_on_a100_b_still_claims`) + atomic rebind
  (`test_rebind_moves_task_run_and_deadline`); whoami transient
  backoff self-heals (`test_v040_m3_gates`
  `.test_single_transient_failure_then_success`); single 403 with
  valid credentials continues (`test_v040_m3_gates`
  `.test_single_403_with_valid_credentials_continues`); build-time
  rate=0 uses the ceiling (`test_v040_m3_gates`
  `.test_rate_zero_uses_ceiling_and_completes`); no false ANOMALY on
  the DUAL replay (`test_v040_m3_gates`
  `.test_dual_replay_no_false_anomaly`).
- Gaps the audit found, closed with 7 new tests in
  `tests/test_v040_m4_fault_injection.py` (no production code
  changed in M040-4 — tests and docs only): three heterogeneous
  specs (seeds 1/2/3, different prompts) share one session, one
  allocation, three per-spec ledgers/manifests; a warm lease bound
  to task A claimed by task B — `rebind_session_task` is called with
  B's ids before the new watchdog starts, the lease record and the
  `warm_claim_decision` audit both name B (the M040-2 claim test had
  seeded the lease under the claiming task's own id); queue + warm
  pool + budget in one batch queue — wave 1 dies on a 0-GPU 503
  (0 GPU attempts, 60 s cooldown, retry), wave 2 delivers spec A
  carrying the batch queue deadline into the run, wave 3 never
  starts because spec B's own ledger is nearly exhausted; a VM
  restart killing the process mid-attempt leaves A completed / B
  pending on disk and re-entering the same command resumes B only;
  TTL clamp + claim audit compose — a 7200 s request clamps to the
  3600 s effective value, the lease stores the clamped value, the
  claim succeeds with a `warm_claim_decision` audit event, and an
  expired lease is invisible to the claim path.
- Test-design finding (not a code defect): a low live CU balance
  alone does NOT trip the per-spec budget gate — a task with no
  ledger yet gets a provisional ledger whose hard stop is baselined
  on the live balance, so the binding constraint is the spec's own
  ledger. The queue+warm+budget linkage test therefore seeds spec
  B's ledger at 29.5 / 30.00 CU spent instead of dropping the live
  balance.
- Docs: `README.md` (v0.4.0 status, 1329 tests), this file (v0.4.0
  release entry + M040-4), `docs/runbooks/production-run.md`
  (multi-spec batch, warm-pool claim policy + TTL clamp, deliver
  self-heal flags, the two standard one-click launch templates),
  `adapters/muse/README.md` (`--max-task-attempts` 1–10, the new
  queue/batch/warm/restore parameters, the two templates).
- Tests: full suite **1329 tests, 0 failures, skipped=8** (baseline
  1322; +7 = 1 coverage audit + 1 three-spec chain + 1 cross-task
  claim + 2 TTL-claim linkage + 1 queue/warm/budget linkage + 1
  VM-restart batch resume). Hotfix absorbed: the production
  2026-12-05 counting hotfix (M040-1) is in main; the production
  directory's 4-file drift against v0.3.2 is eliminated by the
  post-release production sync.
- Known deviations, release-wide (see also the per-module notes
  above): CI is 5 jobs / 6 checks (the brief says 6 jobs); `--queue-timeout-hours` and `--queue-deadline-utc` combine by
  earlier-wins (past deadline refused) rather than erroring on any
  combination; the run-id random suffix went 24-bit → 48-bit in a
  follow-up fix (PR #25) after the M040-1 queue test exposed a
  birthday collision in main CI; the old A watchdog process has no
  pid on disk, so B cannot terminate it — the handover relies on
  the old watchdog re-reading the rebound record each round; the
  `guard > max_attempts + 10` threshold named in the brief does not
  exist in the code (the real backstop is
  `QUEUE_GUARD_ITERATIONS = 100000` behind the no-progress guard);
  `docs/module_inventory.md` and `docs/upstream/PORTING_LEDGER.md`
  still say "60..900" for the warm TTL — both are frozen-hash
  migration snapshots / v0.3.0 history, left untouched; the live
  contract text (script header, adapter docstring, controller
  docstring, argparse help) says 3600.

### R1 (P0) — ComfyUI `/prompt` tri-state submit idempotency

- `h3_remote_worker.py`: `_find_prompt_by_client_id` now returns
  explicit `("found", pid)` / `("absent", None)` /
  `("unknown", detail)` tuples — `absent` only when `/queue` AND
  `/history` both succeed and both lack the `client_id`; any lookup
  failure is `unknown`, never mistaken for `absent`. `_submit_prompt`
  recovers directly on `found`, polls with bounded exponential
  backoff (max 5 probes, 1/2/4/8 s, 60 s window, ComfyUI liveness
  check) while `unknown` and **never re-POSTs while `unknown`**
  (still `unknown` after the window → fail-closed error carrying the
  `client_id`); at most 1 checked resubmit, only on explicit
  `absent`. Root cause fixed: the old code swallowed `/queue` /
  `/history` errors as `None` and treated them as "not queued",
  risking a duplicate inference submission while the 40 GB model
  load blocked the event loop.
- Tests: `tests/test_v032_r1_prompt_idempotency.py` (18 tests,
  written first — 4 failures + 14 errors pre-fix).

### R2 (P0) — Tamper-proof completed-delivery re-verification + 0-CU local self-heal

- `run_manifest.json["artifacts"]` now persists trusted
  `output_size` / `output_md5` (32-char lowercase hex) /
  `output_sha256` at first local acceptance + Drive archival
  (backward-compatible with `local_sha256` / `remote_upload`).
  `_verify_completed_delivery` always queries Drive and checks
  `trashed == False` / size / normalized `md5Checksum` (and
  `sha256Checksum` when a trusted SHA-256 exists): any mismatch or
  tampering → `"lost"`; transient query failure → `"unverifiable"`.
  When the local MP4 is missing, `restore_local=True` (`--deliver`
  / recovery path, `--restore-local` flag, default off) streams the
  Drive file back atomically at 0 CU, hash-checks it and runs
  `validate_final_video()` (frames/resolution/codec) before atomic
  placement — only then may `local_video_validated: True` be set.
  Read-only probe mode (`restore_local=False`, the default) never
  claims `local_video_validated: True` for a missing local file.
  Root cause fixed: the old code returned `("verified",
  {"local_video_validated": True, ...})` whenever the Drive file
  was not trashed, without comparing size/MD5 or restoring the
  local file.
- Tests: `tests/test_v032_r2_delivery_verify.py` (20 tests,
  written first — 3 failures + 6 errors pre-fix). Note:
  `_resume_stopped_session`'s metadata-only fallback was left
  untouched (pre-existing design, locked by M3 tests); `--deliver`
  on such runs reports `"unverifiable"` until `--restore-local`
  re-proves the file.

### R3 (P0) — Reliability metric F lease cross-check + Wilson 95% CI

- `h3_reliability.py`: `_evaluate_task_f` now cross-checks
  `model_cache/h3_gpu_leases.json` (lease entries are the
  pre-registration evidence — Muse has no literal
  `pending_session_id` field): any lease for the same
  `production_task_id` / `run_id` with real allocation evidence but
  no confirmed `STOPPED` (incl. `WARM_POOLED` / `warm_idle`) fails
  F with specific reasons; a pre-registered lease whose `colab new`
  failed and which is confirmed `STOPPED` is not a leak. A missing
  or corrupt lease file is fail-safe (recorded as
  `lease_evidence: "missing"/"corrupt"`, never silently treated as
  a pass or a failure). Every ratio metric gains `wilson_95_ci`
  (`{"lower", "upper"}`); `a_vs_f_comparison` (A vs F side by side,
  noting the denominators differ) and `startup_mode_breakdown`
  (cold start vs warm-pool reuse vs unknown) are added; top-level
  JSON fields stay backward-compatible. Zero failures need 73/73
  samples for a two-sided 95% lower bound of 0.95.
  `scripts/reliability_report.py` gains a `--summary` flag (human
  summary on stderr, stdout stays pure JSON).
- Tests: `tests/test_v032_r3_reliability.py` (15 tests, written
  first — 12 failures + 8 errors pre-fix).

### R4 (P0) — Public-repo minimum disclosure, 0-CU Drive ACL audit & license

- 20 distinct real Google Drive file/folder IDs (59 occurrences)
  in tracked source and public docs/examples were replaced with
  `EXAMPLE_*` placeholders. Runtime resolves real IDs from the
  gitignored `model_cache/local_drive_ids.json` (0600; refused with
  a warning if group/other-readable) or `H3_DRIVE_ID_*` env vars,
  falling back to `EXAMPLE_*` defaults for offline tests. A
  `model_cache/local_drive_ids.example.json` template is committed.
  `docs/deployment_status.json` is templated and records the
  history boundary: **Git history was not rewritten and still
  contains the real IDs** — treat pre-desensitization commits as
  sensitive. `scripts/secret_scan.py` gains a `drive-file-id` rule
  (HIGH) so real asset IDs cannot re-enter the tree.
- `drive_depot.py audit-acl` (read-only `files.get` / `files.list` /
  `permissions.list`): audits the model depot root + all weight
  files, the video-output archive directory, the ComfyUI source /
  Wheelhouse cache directory and the lease-registry mirror
  directory. Any `type == "anyone"` permission fail-closes with a
  non-zero exit and lists the exposed objects; no exposure prints
  `ACL_PRIVATE_VERIFIED`. Wired into `scripts/verify_drive.sh` and
  `h3_controller.py::preflight()` (skips explicitly when no local
  depot config exists, so offline/mock preflights do not fail for
  lack of credentials). A live read-only `audit-acl` run with
  credentials is recorded in the release report (0.00 CU).
- Root `LICENSE`: canonical Apache-2.0 (see upstream note above).
- Tests: `tests/test_v032_r4_desensitize_acl.py` (24 tests,
  written first — 5 failures + 18 errors pre-fix; real-form IDs in
  tests are built by concatenating short fragments, never written
  as literals).

### R5 (P1) — Worker full-stage static AST gate + Muse adapter contract + upstream ledger

- `h3_job_state.py`: `WORKER_PHASE_TO_JOB_STAGE` gains
  `"init": "JOB_STARTED"` (the only missing phase after auditing
  every phase the worker actually uses); `read_job_state()` now
  raises `ValueError` on any stage name outside `JOB_STAGES`.
  `h3_remote_worker.py` needed no code change: its `.get(name,
  name)` fallback is provably unreachable for audited phases.
- New static AST gate `tests/test_v032_r5_stage_ast_gate.py`
  (12 tests): scans `h3_remote_worker.py` for every `set_stage` /
  `write_job_state` / `_LAST_STAGE` assignment and upload/telemetry
  stage write, proving 100% land in the legal contract set
  (string-concatenated / f-string stage names are rejected).
- `adapters/muse/adapter.py`: `Authorization` and
  `to_wrapper_args()` now explicitly support and strictly validate
  `allocation_rounds` (`None` or 1..5), `bootstrap_mode` (`None` or
  `"bundled" | "legacy"`), `keep_warm_ttl` (0 or 60..900, **default
  0 — warm pooling stays OFF by default**, never silently paid
  warm-pooling). Invalid values (incl. bools and wrong-case modes) raise
  `ValueError`.
- `docs/upstream/*` refreshed: all `NOT STARTED` / `SPEC PENDING`
  staleness cleared; `CODE_INTEGRATED` / `OFFLINE_VERIFIED` /
  `LIVE_VERIFIED` / `NOT_OBSERVED` distinguished honestly (live is
  `NOT_OBSERVED` throughout — no successful live E2E run is
  recorded in-repo). Upstream v0.3.1 P0-1..P1-6 registered; P1-3 /
  P1-4 / P1-5 / P1-6 updated to ADAPTED by R1–R4 in the integration
  step (R5 had recorded them against the v0.3.1 baseline).
- Tests: `tests/test_muse_adapter.py` gains
  `AuthorizationExtendedParamsTest` (12 boundary tests).

### R6 (P0/P1) — Launch rules: G4 first + `COLAB_CLI_ASSIGN_RETRIES=0` fast fallback

- `GPU_ATTEMPT_PLAN` is **unchanged**:
  `("G4", "G4", "A100_HIGH_MEM")` in `h3_budget.py` and
  `config/gpu_policy.yaml` — attempt 0 `TRANSPORT_TRANSIENT`
  (proxy/TLS blip) still `continue`s into attempt 1, which must
  still be `"G4"` ("retry the same card once, never downgrade to
  A100 on a network blip").
- `h3_controller.py::run_cli()` and `scripts/run_h3_task.sh` now
  default `COLAB_CLI_ASSIGN_RETRIES` to `"0"` (env-overridable;
  `REQUEST_TIMEOUT` 120 and `COLAB_CLI_REQUEST_TIMEOUT` 180 kept,
  as is the 5 s delayed `inspect()` reconciliation after an
  allocation error). Root cause: `google-colab-cli 0.7.5`
  `client.py::assign()` defaults to `COLAB_CLI_ASSIGN_RETRIES="3"`
  (10 s / 20 s / 40 s backoff), burning ~212–214 s inside the CLI
  on every 503; with `0` a single 503 returns to the controller
  in seconds. G4 (RTX PRO 6000 Blackwell 96 GB, native hardware
  FP4, ~8.8 CU/h) stays first priority.
- In the inner allocation loop, attempt 0 G4 failing with
  `CAPACITY_TRANSIENT` (e.g. HTTP 503) now fast-forwards within the
  same round to `A100_HIGH_MEM` (attempt 2, skipping the doomed
  second G4 at attempt 1) with a `GPU_ALLOCATION_CAPACITY_FAST_FORWARD`
  audit event; attempt 0 `TRANSPORT_TRANSIENT` still retries G4 at
  attempt 1. Multi-round backoff (M1) is unchanged.
- Launch scheduling rules are now documented in
  `docs/runbooks/production-run.md` and `adapters/muse/README.md`:
  never run bare `colab new` outside the controller on a timer
  (prevents idle burn and `CRITICAL_ORPHAN_GPU_SESSION`); an
  urgent single task may start any time via `--deliver` (G4 in
  seconds, else A100 80 GB in seconds); non-urgent/batch tasks
  prefer Beijing 06:00–11:00 or 14:00–20:00 (North-America
  evening/late-night idle window, higher G4 hit rate); after a
  multi-round all-503 exit (0.00 CU), the outer reschedule cooldown
  is forced to **>= 15 minutes** (avoids `/tun/m/assign` 429 /
  412 `TooManyAssignmentsError`).
- Tests: `tests/test_v032_r6_g4_fallback.py` (6 new tests, written
  first — 3 failed pre-fix) + updated M1/fault-injection/script
  tests that had encoded the old retry-twice-on-503 behaviour.

## v0.3.1 — Live E2E Recovery Hotfix (TASK-HOTFIX-016, Issue #19)

Hotfix for the two defects `TASK-LIVE-E2E-015` exposed on real Colab
GPU (`V030_LIVE_E2E_FAILED`, task `shao-nian-v030-e2e-20261120-01`).
No feature work, no GPU-policy / backoff / timeout / budget changes,
no production-directory change. The 30 CU/task, 25 CU/session,
0.75 CU cleanup-reserve, 14400 s cap, TaskLock, ledger, version-gate
and shutdown-safety rules are unchanged.

Release status: `OFFLINE_VERIFIED` (1081 offline tests, 0 failures,
incl. 35 new hotfix tests and 18 deterministic fault-injection
scenarios T01–T18; GitHub Actions 6/6 on the PR HEAD) —
`LIVE_E2E_NOT_YET_RETESTED` (no paid GPU session was started, no CU
spent; the fix must be re-proven live with a NEW task id and a NEW
budget ledger after release — v0.3.0 history runs are never
force-taken-over by the v0.3.1 controller) —
`PRODUCTION_NOT_UPGRADED` (the production directory was never touched;
upgrading production needs separate approval).

### P0-A — F3 worker/controller stage contract

- `h3_job_state.py`: `WORKER_PHASE_TO_JOB_STAGE` gains
  `"setup_parallel": "RESTORING_MODELS"` — the F3 parallel-setup
  phase is worker-internal work, never `MODELS_READY`. This mirrors
  upstream's `dual_track_setup` → `RESTORING_MODELS` (upstream
  `h3_remote_worker.py:1237`, `_job_stage_for()`); Muse's F3 port had
  renamed the phase and dropped the normalizer, so the controller
  raised `RuntimeError: Unknown worker job stage: 'setup_parallel'`
  and failed run `h3-20261120T071209Z-4ea108`.
- `h3_remote_worker.py`: `emit_coldstart_metrics` no longer writes
  the raw worker phase into the job state — it maps through
  `WORKER_PHASE_TO_JOB_STAGE` (fallback `RESTORING_MODELS`). The
  upload block no longer writes the non-canonical stages
  `REMOTE_UPLOAD_FAILED` / `REMOTE_UPLOAD_VERIFIED` directly; both
  map to `INFERENCE_COMPLETED` (the outcome still travels in `extra`
  and the `REMOTE_UPLOAD_*_JSON` stdout lines). All twelve
  `set_stage(...)` call sites now map to a canonical job stage, and
  truly unknown stages still raise fail-closed at the controller.
- Tests: `tests/test_v031_hotfix_stage_contract.py` (15 tests,
  written first — 5 failed + 2 errored pre-fix, reproducing the
  defect exactly).

### P0-B — GPU session identity persistence and restart recovery

- `h3_controller.py`: the allocation loop now persists the session
  identity BEFORE `colab new` runs, via the new strict helper
  `_manifest_update_strict` (raises on failure; re-reads the manifest
  and verifies the session id landed). A failed pre-allocation write
  refuses the GPU — no session may exist without a recorded identity.
  The write is a pre-registration only: task_state stays
  `TASK_AUTHORIZED`, session_state stays `UNKNOWN` until the server
  confirms the session. The post-allocation `GPU_ALLOCATED` move
  (cold path and warm-claim path) is strict as well. Defect B is a
  gap upstream shares (upstream allocates before its manifest write
  too) — the fix is Muse-original, not a port.
- `_resume_sessionless_run` + `_find_interrupted_session_candidates`:
  a manifest with no session id is recovered from registry evidence
  (lease registry, managed-session file, Drive mirror only when local
  sources yield nothing), never by guessing: exact run_id +
  production_task_id match; foreign-owner records are never claimed
  (an explicit foreign owner poisons the session in every source);
  any UNKNOWN candidate refuses; two or more ACTIVE candidates refuse
  as conflicting; exactly one ACTIVE candidate is adopted (strict
  write + `SESSION_RECOVERED_FROM_REGISTRY` audit event) and flows
  into the existing session-state handling; all STOPPED candidates are
  confirmed in the registries and the existing stopped-session path
  decides (0-GPU Drive recovery or an audited FAILED close); zero
  candidates closes FAILED only after the live server confirms no
  session exists at all. The version and ledger gates still run first
  (B6: v0.3.0 runs are never force-taken-over).
- `_attempts_used` now counts distinct run ids with verified
  allocation evidence from the manifest OR the lease registry — one
  run counts once across its G4 → G4 → A100 rounds, and an unreadable
  registry raises instead of silently undercounting.
- Allocation-failure handler: `mark_session_stopped(session)` now
  passes the confirmed `"STOPPED"` verdict (the live-list check just
  above is the verdict) — the old call raised `ValueError` inside the
  helper and was swallowed, so the allocating record was never marked
  stopped.
- `_reconcile_task` reports sessionless manifests with their registry
  candidates (read-only: no live queries, no stops, no allocations).
- `deliver_task` gains two new refusal classes in
  `_RESUME_LIVE_SESSION_MARKERS` (`"conflicting"`,
  `"different account"`): both block a second GPU.
- Tests: `tests/test_v031_hotfix_session_recovery.py` (20 tests).

### §5.1 — G4 allocation-failure observability

- The allocation-failure handler now records a durable
  `allocation_failed` audit event (session, GPU, run, round, error
  class, error text). Previously only the in-memory `attempts` list
  carried the error — the E2E G4 failures (~212–214 s each) left no
  error text anywhere. No GPU policy, backoff, timeout or budget
  change; the class is only the recorded classification, never proof
  of a cause (G4 failure is NOT asserted to be capacity).

### §5.2 — fast-path contract review

- Re-audited the whole allocate → bootstrap → launch_worker → poll →
  models_ready → inference → validate → Drive → stop → completed
  chain: every `set_stage(...)` call site maps, every direct
  `write_job_state` uses a canonical stage, and every job stage the
  mapping can emit is in `JOB_STAGE_TO_MANIFEST_STAGE`. No further
  stage gap was found; no other code changed. Residual note: the
  worker's `_LAST_STAGE` starts as `"init"` (unmapped) — a token
  refresh before the first `set_stage` would still write the raw
  phase and fail closed at the controller, which is the safe
  direction; no silent wrong state is possible.

### TASK-HOTFIX-016B — ownership verification (PR #20 review patch)

- `_find_interrupted_session_candidates` no longer degrades a failed
  `current_owner_id()` lookup to "owner unknown, treat all as ours":
  a failed lookup, or a `None`/empty identity, refuses the whole
  recovery with `OWNER_ID_UNVERIFIABLE`. A candidate now needs a
  trusted lease/mirror record whose `owner_id` matches the current
  account; a managed record never carries `owner_id` and can only
  corroborate a session a trusted source already proves. Sessions
  with no ownership proof are reported as `unattributable` and block
  the recovery; sessions whose trusted sources disagree about the
  owner are reported as `conflicting` and block it too; a proven
  foreign session is never claimed (a valid candidate next to foreign
  evidence is still adopted, the foreign session untouched). Both new
  refusal classes are in `_RESUME_LIVE_SESSION_MARKERS`, so `deliver`
  blocks a second GPU on them as well.
- Tests: `OwnerVerificationTest` O01–O12 in
  `tests/test_v031_hotfix_session_recovery.py` (12 tests; 7 of them
  failed or errored against the pre-patch code, proving the hole).
  Full suite: 1093 tests, 0 failures.

### Tests

- New: `tests/test_v031_hotfix_stage_contract.py` (15),
  `tests/test_v031_hotfix_session_recovery.py` (20).
- Updated: `tests/test_recoverable_controller.py`
  (`test_no_session_id_refuses` now pins the new evidence-based
  refusal: no registry evidence + unreadable live list → refuse on
  UNKNOWN without closing the run).
- Fault-injection scenarios T01–T18 all covered (T01/T02 in the
  stage-contract file, T03–T18 in the session-recovery file);
  T03b (orphan allocating record resolves cleanly) is extra.
- Full suite: 1081 tests, 0 failures (Python 3.12 locally; 3.11 via
  CI), secret scan + gitleaks clean, Source Manifest verified.

## v0.3.0 — 2026-11-20 (TASK-VERSION-ROADMAP-011 / TASK-VERSION-INTEGRATION-012)

Integrated release (PR #18, single Merge Commit into `main`): the v0.2.0
fast cold start (F1–F5), v0.2.1 zero-compute optimisations (P1–P3) and
v0.3.0 self-healing + warm pool (M1–M4) stages, on top of the v0.1.0
Muse Adapter. **v0.2.0 and v0.2.1 were development stages only and were
never released separately** — their work is folded into this release
and no retroactive v0.2.0 / v0.2.1 Release will be created.

Release status: `OFFLINE_VERIFIED` (1046 offline tests, 0 failures;
GitHub Actions 6/6 on the release HEAD) — `LIVE_E2E_NOT_VERIFIED`
(no paid GPU session was started, no CU spent; Remote Seed, the
Python 3.13 wheelhouse and warm-pool reuse were never run live) —
`PRODUCTION_NOT_UPGRADED` (the production directory was never touched;
upgrading production needs separate approval).

### M4 — controlled warm session pool, default OFF (2026-11-20)

Muse-original reimplementation of the upstream v0.3.0 M4 behaviour
spec (no upstream code copied — upstream has no license; see
`docs/upstream/PORTING_LEDGER.md`). The pool is OFF by default:
`--keep-warm-ttl` accepts 0 (disabled) or 60–900 s, validated in the
controller, the wrapper, and the task dict. A healthy run may arm a
warm lease instead of stopping: the arm expiry is the minimum of
now + TTL, session start + 14400 s, and the session budget deadline;
the lease records `comfy_ref`, the model-manifest SHA-256, the spent
CU, and the rate, and the run manifest moves to session
`WARM_POOLED` with `warm_lease_armed: true`. Any arm failure falls
back to the normal stop — never a live session left unaccounted for.
A later run reuses a pooled session only after all five gates pass:
matching `comfy_ref` and manifest SHA-256, lifetime headroom
(elapsed + 2400 s ≤ 14400 s), session budget
(spent + new-task estimate + 0.75 CU reserve ≤ 25.0 CU), a live
`query_session_state` == ACTIVE, and a fresh `MUSE_WARM_HEALTH_OK`
from `h3_warm_health_probe.py` (`/object_info` must expose the four
MiniMax-H3 node types). Reuse dispatches a lightweight Stage-2
bundle (`_dispatch_warm_stage2`: worker, launcher, task, refs,
workflow, fail-soft upload block — no Stage-1 probe, the models are
already in the NVMe store); the worker skips setup when the resident
ComfyUI is alive with the pinned commit and all models present, and
scrubs ephemeral token files when a warm run ends. The manifest
`TASK_COMPLETED` gate accepts `WARM_POOLED` + armed (never an
unarmed pooled session); `record_warm_session_stopped` moves a
pooled run to STOPPED idempotently. Cross-task reclamation lives in
Muse's own `h3_shutdown_executor.py --stop-warm` (+
`verify_shutdown.sh --stop-warm`): expired warm leases are overdue
as `warm_ttl_expired`, `--stop-warm` stops them as `manual_stop_warm`
regardless of task scope, and confirmed stops update the pooled
manifests. The upstream macOS guardian scripts were NOT copied (no
Mac runtime dependency under the North Star) and no guardian was
installed. Reliability metric D now requires session STOPPED +
`GPU_STOP_CONFIRMED`, and `compute_reliability` reports
`warm_session_hits` + `warm_pooled_active_runs`.

Tests: `tests/test_v030_m4_warm_infra.py` (21: registry normalize /
mark / claim / find / confirm-clears-warm, manifest gate + idempotent
stop recording, reliability warm counts + metric-D exclusion,
executor warm audit + stop-warm-only, probe success / missing node /
non-dict) and `tests/test_v030_m4_controller_worker.py` (22: TTL
boundaries, all five claim gates, worker warm helpers, ChainHarness
arm-pools / arm-failure-falls-back-to-stop / TTL-0-cold-stop /
reuse-without-allocating / unhealthy-probe-refuses-reuse). Full
offline suite: 1046 tests, 0 failures. Live GPU verification:
NOT_VERIFIED — no warm session was ever created.

### M3 — host disconnect self-healing & Drive 0-GPU recovery (2026-11-20)

Muse-original reimplementation of the upstream v0.3.0 M3 behaviour
spec (no upstream code copied — upstream has no license; see
`docs/upstream/PORTING_LEDGER.md`). `_call_with_transient_retry`
(5 attempts, 5/10/20/30 s backoff, injectable sleep/on_retry) retries
transient network/TLS failures only — type-based
(ConnectionError/TimeoutError/ssl.SSLError) plus the h3_budget
transport classifier and the TLS/timeout phrases; auth, quota,
permission and input errors raise on the first attempt. Wired into
host polling (`poll_worker`), inspection (`_inspect_live`, keeping
the legacy bounded loop for non-network CLI errors), the resume
session-state query, and the deliver gates (`_verify_completed_delivery`,
`inspect()`). `h3_drive_token.ensure_token_freshness(min_remaining_sec=900)`
refreshes the user ADC silently when expired/invalid/near expiry
(service accounts refused, same as `_mint_token`; never logs token
material) and is wired into the 0-CU preflight as `token_freshness`.
`recover_from_drive_archive` recovers a finished video at 0 CU when
the host disconnects after the GPU stopped: it resolves the Drive
file from the manifest `drive_file_id` (size/MD5 checked against the
remote-upload evidence) or from `Muse-H3-Video-Outputs/<run_id>/<variant>.mp4`
via `list_named`, downloads to a temp file, validates with
`validate_final_video`, atomically moves it into place, and advances
the manifest VIDEO_VALIDATED → ARTIFACT_DURABLE → DRIVE_VERIFIED →
TASK_COMPLETED; a failed validation never leaves a partial file.
`_resume_stopped_session` tries it before the metadata-only server
verify, and after a failed local-MP4 archive. Never re-infers, never
allocates a GPU.

Tests: `tests/test_v030_m3_self_healing.py` (17: retry semantics,
archive recovery via file id / folder lookup / corrupt / Drive down,
resume wiring incl. download-failure fallback to server verify,
token freshness incl. service-account refusal, poll-worker retry).
Full offline suite: 1003 tests, 0 failures. Live GPU verification:
NOT_VERIFIED.

### M2 — two-stage bundled bootstrap (2026-11-20)

Muse-original reimplementation of the upstream v0.3.0 M2 behaviour
spec (no upstream code copied — upstream has no license; see
`docs/upstream/PORTING_LEDGER.md`). `--bootstrap-mode bundled|legacy`
(default `bundled`; the wrapper validates it). Stage 1 uploads ONE
deterministic tar (contract files, refs, manifest, workflow, probe
spec + scripts, and 0600 downscoped tokens — never
`h3_remote_worker.py`, refused at build time) plus the Stage-1
extractor, then runs the Drive download probe, which must print
`MUSE_DRIVE_DOWNLOAD_PROBE_OK` before Stage 2 is built or uploaded.
Stage 2 uploads ONE tar (`h3_job_state.py`, `h3_remote_worker.py`,
`h3_worker_launcher.py`, `task.json`); the launch execs the Stage-2
extractor, which invokes the same worker launcher. Both extractors
validate every tar member before extracting anything (absolute paths,
`..`, symlinks/hardlinks, device nodes, escapes, oversize bundles
rejected), enforce 0600 on `*token*.json`, and unlink the tar in
`finally`. Local token files and tars are unlinked after use. Run
manifests persist `bootstrap` telemetry (`mode`,
`bootstrap_wall_sec`, `cli_round_trips` — 4 bundled calls; legacy
records mode + wall time only). The mount source always uses legacy.
The bundled path cut the bootstrap from ~23 CLI round trips to 4.

Tests: `tests/test_v030_m2_bundled_bootstrap.py` (18: deterministic
tar + modes + forbidden/traversal rejection, mode resolution, both
extractors incl. validate-before-extract and tar unlinking, and
fault-injection execution — bundled success with telemetry, probe
failure never builds Stage 2, legacy mode keeps the old uploads,
mount falls back to legacy). The three chain harnesses now read real
fixture files (the bundled path reads them to build its tar) and stub
the new `_mint_drive_token_doc` seam. Full offline suite: 986 tests,
0 failures. Live GPU verification: NOT_VERIFIED.

### M1 — GPU 503 elastic backoff & error classification (2026-11-20)

Muse-original reimplementation of the upstream v0.3.0 M1 behaviour
spec (no upstream code copied — upstream has no license; see
`docs/upstream/PORTING_LEDGER.md`). `h3_budget.py` gains
`classify_allocation_error()` (`AUTH_FATAL`, `QUOTA_EXCEEDED`,
`CAPACITY_TRANSIENT`, `TRANSPORT_TRANSIENT`, `UNKNOWN_FATAL`) and
`compute_backoff_delay()` (`15s / 45s / 90s ±20%` jitter, later rounds
reuse 90s). `h3_controller.py` wraps the existing inner attempt plan
(`G4`, `G4`, `A100_HIGH_MEM`) in outer `--allocation-rounds` rounds
(1..5; default `3` for `deliver` / `--auto-recover`, `1` for a raw
run): capacity failures exhaust the inner plan, then back off before
the next round unless the task deadline leaves less than
`MIN_ATTEMPT_WALL_SEC + DEADLINE_MARGIN_SEC` after the delay; fatal,
quota and unknown errors fail fast with no retry; transport errors
retry the same G4 once and never fall back to A100. Each backoff
records `GPU_ALLOCATION_BACKOFF` in the controller audit log and the
run-manifest audit log. A failed attempt's lease and allocating
watchdog record are marked stopped immediately (no phantom
`not_yet_due` leases). `scripts/run_h3_task.sh` passes
`--allocation-rounds` through.

Tests: `tests/test_v030_m1_backoff.py` (21: classification matrix,
backoff schedule/jitter/clamps, rounds resolution/defaults, and
fault-injection execution — round-1 503 exhaustion → 15.0s sleep →
round-2 success, auth/quota fail-fast, deadline abort, stale ledger
deadline ignored, failed leases stopped immediately). Full offline
suite: 968 tests, 0 failures. Live GPU verification: NOT_VERIFIED.

## v0.2.1 development stage — folded into v0.3.0, never released separately (TASK-VERSION-ROADMAP-011)

### P1 — Drive upload MD5 hex alignment (2026-11-20)

Muse-original reimplementation of the upstream v0.2.1 P1 behaviour
spec (no upstream code copied — upstream has no license; see
`docs/upstream/PORTING_LEDGER.md`). `h3_remote_worker.py`:
`_md5_b64` is replaced by `_md5_hex` — `validate_assembled_mp4`
now returns the 32-char lowercase hex MD5 that matches Google Drive
API v3 `md5Checksum` directly, and the worker evidence
(`upload_remote_archive`) carries hex instead of base64. The
defensive `_normalize_md5` in `h3_drive_upload.py` already accepted
both forms (PR #62 lineage); it was verified, not re-implemented:
hex case-insensitively, 24-char base64 16-byte digests decoded to
hex, anything else lower-cased — and `verify_uploaded` fails closed
when an expected MD5 has no server `md5Checksum`.

Tests: `NormalizeMd5Tests` (4), `VerifyTests` gains the missing-
server-MD5 fail-closed case plus the no-MD5-requested pass case
(`tests/test_drive_upload.py`); `Md5HexTest` (2) in
`tests/test_remote_worker_v020.py`. Full offline suite: 925 tests,
0 failures. Live GPU verification: NOT_VERIFIED.

### P2 — Headless wheelhouse exclusions + py313 (2026-11-20)

Muse-original reimplementation of the upstream v0.2.1 P2 behaviour
spec (no upstream code copied — upstream has no license; see
`docs/upstream/PORTING_LEDGER.md`). `h3_comfyui_cache.py`:

- `SUPPORTED_PYTHON_TAGS` gains `py313` (the tag normalizer was
  already generic — "3.13"/"cp313"/"py313" all normalize without a
  code change).
- Headless-optional ComfyUI UI asset packages
  (`comfyui-workflow-templates`, `comfyui-workflow-templates-*`,
  `comfyui-embedded-docs`) are excluded from the wheelhouse by
  `filter_requirements_lines`, per the upstream audit of the pinned
  ComfyUI commit `61e524bdba7a4e193b45c2697f1af83c1beb86d6`
  (`server.py` + `app/frontend_management.py`);
  `comfyui-frontend-package` is intentionally kept (it calls
  `sys.exit(-1)` on `ImportError`).
- `manylinux_2_28_x86_64` (required by `av>=17.0.0`) needs no code
  change: `_wheel_matches_pytag` already accepts any
  `manylinux.*_x86_64` tag generically; a regression test proves a
  `manylinux_2_28_x86_64` wheel validates for `py313`.
- `verify()` gains the remote-only branch: an entry whose local copy
  is gone (staging cleaned after publish) is verified from server
  metadata alone — size + MD5 + SHA-256 against the manifest —
  instead of failing on the missing local file.

`h3_remote_worker.py`: the same headless set lives worker-side
(`HEADLESS_EXCLUDED_PACKAGES`/`HEADLESS_EXCLUDED_PREFIXES`);
`log_requirements_status` records headless-optional packages under
`excluded` instead of `missing`, and `pip_install_needed` no longer
counts them; `_install_requirements` installs a filtered
`wheelhouse_requirements.txt` on the offline path (otherwise
`--no-index` fails on packages neither installed nor in the bundle
and silently falls back to PyPI), while the PyPI fallback uses the
original file.

Tests: filter exclusions incl. prefix variants + frontend-package
kept, `py313` archive name + entry selection, `verify()` remote-only
(happy path, bad server MD5, local-file path) in
`tests/test_comfyui_wheelhouse.py`; excluded bucket + no-pip-needed
in `tests/test_h3_comfyui_cache.py`; filtered offline install +
fallback-to-original in `tests/test_remote_worker_v020.py`. Full
offline suite: 934 tests, 0 failures. The actual `py313` wheelhouse
bundle was NOT built or published (live network + Drive write, needs
separate authorization). Live GPU verification: NOT_VERIFIED.

### P3 — Monotonic MODELS_READY backfill + reliability calibration (2026-11-20)

Muse-original reimplementation of the upstream v0.2.1 P3 behaviour
spec (no upstream code copied — upstream has no license; see
`docs/upstream/PORTING_LEDGER.md`). `h3_controller.py`:

- `_backfill_models_ready_if_needed` backfills `MODELS_READY`
  monotonically (Muse's own `TASK_STAGES` order from
  `h3_run_manifest.py`; never a backward move, never raises) when a
  poll observes `INFERENCE_RUNNING` / `INFERENCE_COMPLETED` /
  `VIDEO_READY` or `coldstart_metrics` before a separate
  `MODELS_READY` poll arrived — the worker crosses
  MODELS_READY → INFERENCE_RUNNING in milliseconds while the
  controller polls every 60s.
- `_record_coldstart_metrics` backfills before persisting and records
  a `COLDSTART_METRICS` audit event in the run's audit log (via
  `record_audit_event` — the controller's `record()` writes a
  different log and does not count).

`h3_reliability.py`: `_evaluate_run_f` condition (2) now uses
`_has_models_ready_evidence` — an explicit `MODELS_READY` stage, a
`COLDSTART_METRICS` audit event, or the monotonic
`WORKER_STARTED -> INFERENCE_COMPLETED -> VIDEO_VALIDATED` chain
(first timestamps in order); incomplete or out-of-order chains still
fail closed.

Tests: `ModelsReadyBackfillTest` (6) in
`tests/test_controller_wheelhouse_telemetry.py`;
`tests/test_reliability_p3.py` (7: evidence legs, incomplete and
out-of-order chains, metric-F integration for a backfilled run);
`tests/test_fault_injection.py` baseline updated — the full chain
now records the backfilled `MODELS_READY` (intended behaviour
change, documented in Issue #13). Full offline suite: 947 tests,
0 failures. Live GPU verification: NOT_VERIFIED.

## v0.2.0 development stage — folded into v0.3.0, never released separately (TASK-VERSION-ROADMAP-011)

### F1 — Zero-copy high-concurrency Drive download (2026-11-20)

Muse-original reimplementation of the upstream v0.2.0 F1 behaviour
spec (no upstream code copied — upstream has no license; see
`docs/upstream/PORTING_LEDGER.md` in the adapter PR). `h3_drive_download.py`:

- Large fresh downloads no longer shard into `.part.shardN` temp
  files plus a merge. One `.part` file is preallocated with
  `os.truncate` and filled by lock-free multi-threaded `os.pwrite`
  (peak disk `<= 1.0x` the file size).
- `DEFAULT_CONCURRENT_WORKERS` 4 → 12, configurable via
  `H3_DRIVE_CONCURRENT_WORKERS` (1..16); process-wide Drive
  connection semaphore `DEFAULT_MAX_GLOBAL_CONNECTIONS = 16` via
  `H3_DRIVE_MAX_GLOBAL_CONNECTIONS`.
- Ordered in-flight streaming SHA-256: blocks hash in index order;
  a block that finishes out of order is read back with `os.pread`
  when its turn comes instead of being buffered whole. A successful
  concurrent download no longer re-reads the whole file for a second
  full hash — the streaming digest is the proof (post-metadata check
  and atomic replace unchanged).
- Atomic `.part.bitmap.json` block-level resume: an interrupted
  download refetches only its missing blocks.
- `abort_event` / `DriveDownloadAbortedError`: cancellation leaves
  `.part` + bitmap for resume.
- Single-flight `FileTokenProvider.refresh(failed_token_id=None)`:
  concurrent 401s trigger one token-file re-read, not one per thread.

Tests: new `tests/test_drive_download_v2.py` (17 tests, offline fake
transport). Updated `tests/test_drive_download.py`: default-workers
constant 12; the TASK-007.1 shard-merge test was retired because its
implementation no longer exists (replaced by the pwrite tests — an
intended behaviour change, recorded in the test file, not a silent
deletion). Full offline suite: 760 tests, 0 failures. Live GPU
verification: NOT_VERIFIED (no GPU run under this change).


TASK-012 §2 fix (2026-11-20, integration stage): the global
connection cap is now defined as simultaneously ACTIVE HTTP download
streams, not connections merely established. `_urlopen` returns a
`_PermitResponse` that holds one permit from connection
establishment until the Response is fully read and closed; the
previous helper released the permit as soon as `urlopen()` returned,
so a slow stream stopped counting against the cap while still
reading. The fix covers Range downloads, the single-stream path,
metadata requests and the probe. Release is idempotent (bounded
semaphore, lock-guarded), a failed `urlopen()` releases immediately,
and no code path acquires a second permit while holding one, so no
deadlock. 429/5xx backoff, token refresh and SHA-256 verification
are untouched. Tests: new `ConnectionPermitLifetimeTest` (6 tests in
`tests/test_drive_download_v2.py`): permit held during a slow read,
released on exception exit, released when `urlopen()` raises,
double close releases once, metadata request holds its permit, and
the cap bounds concurrent streams across three Downloaders.

### F2 — Offline ComfyUI wheelhouse cache (2026-11-20)

Muse-original reimplementation of the upstream v0.2.0 F2 behaviour
spec (no upstream code copied — upstream has no license; see
`docs/upstream/PORTING_LEDGER.md` in the adapter PR). `h3_comfyui_cache.py`:

- Drive SDK imports are lazy: the pure-stdlib wheelhouse helpers
  (`normalize_pkg_name`, `normalize_python_tag`,
  `filter_requirements_lines`, `filter_requirements_file`,
  `validate_wheelhouse_entry`, `select_wheelhouse_entry`,
  `build_wheelhouse_task_descriptor`, `verify_local_wheelhouse`)
  work with no Drive dependency (proven by a test that blocks all
  `google*` imports).
- `build-wheelhouse` / `publish-wheelhouse` (publish gated by
  `--allow-drive-write`) package deterministic
  `comfyui-wheelhouse-<commit>-<pytag>.tar.gz`
  (`wheelhouse/*.whl` + `wheelhouse/WHEELHOUSE_META.json`, mtime 0,
  rebuilds byte-identical) for Colab Linux x86_64 (`py311`/`py312`),
  excluding preinstalled `torch`, `torchvision`, `torchaudio`,
  `triton`, `nvidia-*`. A required package with no matching local
  wheel fails closed with its name listed.
- `verify_wheelhouse_on_drive` discovers commit-matching bundles in
  `Muse-H3-ComfyUI-Source` alongside the source tarball (the Muse
  equivalent of the upstream `--sync-shared-caches` discovery; Muse
  has no `setup_isolated_account.py` script, so there was nothing to
  update there — recorded NOT-APPLICABLE in the ledger).
- `h3_controller.py` wires optional `drive_download["wheelhouses"]`
  (one-entry list when a wheelhouse manifest exists, key absent
  otherwise). Worker-side install from the wheelhouse is F3, not F2.

Tests: new `tests/test_comfyui_wheelhouse.py` (19 tests, offline).
Full offline suite: 763 tests, 0 failures. Live GPU verification:
NOT_VERIFIED (no GPU run under this change).

### F3 — Dual-track parallel setup + wheelhouse-first install (2026-11-20)

Muse-original reimplementation of the upstream v0.2.0 F3 behaviour
spec (no upstream code copied — upstream has no license; see
`docs/upstream/PORTING_LEDGER.md`). `h3_remote_worker.py`:

- `ensure_comfy()` and `restore_weights()` now run concurrently via
  `ThreadPoolExecutor(max_workers=2)` with a shared `abort_event`
  (`run_setup_parallel`). The first failure sets the event; the
  surviving track's in-flight Drive download aborts through its
  progress callback (`_abort_progress` raises `_SetupAborted`) and
  the failure is reported with the stage that actually failed
  (`SetupTrackFailed`, carried into `WORKER_FAILED_JSON`).
- Thread-safe token refresh: `_request_token_refresh` serializes its
  once-per-token-id throttle with a lock, so two tracks expiring at
  once ask the controller once.
- Thread-local command failure tracking: the `run_cmd` failure record
  is per-thread now (`_cmd_failure_get`); the failing track's record
  travels with the failure to the main thread. Existing tests updated
  to the new accessor (same behaviour: set on failure, cleared on
  success).
- Wheelhouse-first install: when `drive_download["wheelhouses"]`
  carries an entry for this interpreter, the worker downloads the
  bundle with the standard Drive transport, extracts it with
  tar-member validation (absolute paths, `..`, symlinks/hardlinks,
  device nodes, escape rejected), verifies `WHEELHOUSE_META.json`
  against the entry (`commit` + `python_tag`), and installs with
  `pip install --no-index --find-links`. Any offline-path failure
  falls back to plain PyPI and emits structured
  `WHEELHOUSE_FALLBACK_PYPI`; a failed plain install still raises.

Tests: new `tests/test_remote_worker_v020.py` (25 tests, offline fake
transport). Full offline suite: 818 tests, 0 failures. Live GPU
verification: NOT_VERIFIED (no GPU run under this change).


### F4 — Independent NVMe model store + high-VRAM flags (2026-11-20)

Muse-original reimplementation of the upstream v0.2.0 F4 behaviour
spec (no upstream code copied — upstream has no license; see
`docs/upstream/PORTING_LEDGER.md`). `h3_remote_worker.py`:

- Weights now live in one NVMe store, `/content/nvme_models/h3`
  (overridable via `H3_NVME_MODELS_DIR`), and are atomically
  symlinked into `comfy/models` by `link_models_into_comfy()` (temp
  symlink + `os.replace`). A re-run reuses the store instead of
  re-downloading; a ComfyUI reinstall never touches the weights.
- The link step only links verified weights: store file must resolve
  inside the store (`require_inside`), exist, be readable, and match
  the pinned size and SHA-256 (`verify=True` by default). An existing
  correct link or correct real file is left alone; a stale link is
  atomically replaced; a real file with wrong content fails closed.
  `restore_weights` verifies each store file in-run (reuse-check hash
  or the downloader's streaming SHA-256), so it links with
  `verify=False` under a documented contract. The destination
  containment check is lexical (`_lexical_inside`): `require_inside`
  would follow an existing link into the store and fail every
  re-link.
- `restore_weights` gains an explicit `nvme_dir` parameter (tests
  isolate the store; production uses the env/default store).
- GPU VRAM auto-detection (`detect_gpu_vram_mib`, silent `nvidia-smi`
  probe, None on any failure) appends `--highvram --disable-mmap`
  for VRAM >= 76800 MiB, overridable via `H3_COMFY_VRAM_FLAGS`
  (split on whitespace; empty means no flags). The launch prints
  `COMFY_VRAM_FLAGS`.

Tests: `NvmeStoreTest` (11), `VramFlagsTest` (5) and
`RestoreWeightsNvmeTest` (3) in `tests/test_remote_worker_v020.py`
(19 new tests, offline fake filesystem/GPU probe); pre-existing
`WorkerDownloadTests` in `tests/test_drive_download.py` now pass an
explicit tmp store so they cannot leak fixtures into the global
default store. Full offline suite: 878 tests, 0 failures. Live GPU
verification: NOT_VERIFIED (no GPU run under this change).

### F5 — In-cloud remote seeding + cold-start telemetry (2026-11-20)

Muse-original reimplementation of the upstream v0.2.0 F5 behaviour
spec (no upstream code copied — upstream has no license; see
`docs/upstream/PORTING_LEDGER.md`). `drive_depot.py`:

- New `remote-seed` action, triple-gated: `--allow-drive-write`,
  `--allow-large-transfer`, and `--confirm-remote-seed`. It launches
  ONE temporary Colab session (G4, cheapest, via `allocation_command`
  + the watchdog's `record_session` / `confirm_session_active`) with a
  short-lived `drive.file` token (`mint_file_token`, delivered as a
  0600 file, never in the script, CLI args, or logs). The session
  downloads the locked `config/pinned_hf_files.json` weights in-cloud
  (8-way Range, SHA-256 verified), uploads them to the Drive Depot
  (reusing an identical file, never overwriting a differing one), and
  the local side verifies every entry server-side (`verify_drive_entry`)
  before the shared `_commit_ready_manifest` publishes the READY
  document (extracted from `seed()`'s tail, behaviour unchanged).
- The session stop runs in `finally` on every path and is tristate
  verified (`stop_and_verify` mirrors
  `h3_controller.stop_and_verify_session`); an unconfirmed stop raises
  `REMOTE_SEED_ORPHAN_RISK` and the seed never reports success. A
  failed `new` that still produced a session stops it before raising.
  The runner is injectable, so the whole flow is testable offline.

Cold-start telemetry:

- `h3_remote_worker.py`: the setup tracks record per-track wall time
  (`_SETUP_TRACK_TIMINGS`), the wheelhouse outcome (`_WHEELHOUSE_HIT`)
  and per-file reuse/download counts (`_RESTORE_COUNTS`). After setup
  succeeds, `main()` emits `COLDSTART_METRICS_JSON` (setup_seconds,
  comfy_install_seconds, restore_seconds, wheelhouse_hit,
  models_reused, models_downloaded, vram_mib) and persists the same
  report in `MUSE_H3_JOB_STATE.json`. VRAM is now detected once and
  shared by the flags and the report.
- `h3_run_manifest.py`: `validate_coldstart_metrics` (fail-closed
  shape check) + `update_run(..., coldstart_metrics=...)` stores the
  validated report; a later report replaces an earlier one.
- `h3_controller.py`: `parse_coldstart_metrics` extracts the report
  from exec/log text (last line wins, corrupt lines skipped);
  `_record_coldstart_metrics` persists the polled job state's report
  from `_manifest_worker_state` (same path as the remote-upload
  evidence), best-effort, never breaking a run.
- `h3_reliability.py`: the report gains a `coldstart` section —
  setup_seconds P50/P90 (`_percentile`, linear interpolation) and
  `wheelhouse_hit_rate` (Wilson rate over runs reporting a boolean
  hit; `None` means pip was skipped, not a miss). UNKNOWN when no run
  reports metrics.

Tests: `tests/test_drive_depot_remote_seed.py` (12: triple-flag CLI
gate, fake runner happy path, exec failure still stops, unconfirmed
stop is an orphan risk, report mismatch rejected before commit,
token never in the script), worker `ColdstartMetricsTest` (5) +
`RestoreCountsTest` (1) in `tests/test_remote_worker_v020.py`,
`tests/test_controller_wheelhouse_telemetry.py` (15: parse, validate,
manifest persistence, poll wiring),
`tests/test_reliability_coldstart.py` (6: P50/P90 + hit rate + helper).
Full offline suite: 917 tests, 0 failures. Live GPU verification:
NOT_VERIFIED. No live remote seed was started.

### Muse Adapter (Stage 1)


Muse-original adapter layer over the unchanged v0.1.0 production
core (`adapters/muse/`): TaskSpec mapping, explicit-authorization →
wrapper args, read-only restart check, redacted status reports, and
explicit production-dir / task-file location. No production module
was changed; budget constants (30 / 25 / 0.75 CU, 14400 s) are
asserted, not redefined. Antigravity compatibility, upstream lock,
porting ledger and version matrix: `adapters/antigravity/
COMPATIBILITY.md`, `docs/upstream/UPSTREAM_LOCK.json`,
`docs/upstream/PORTING_LEDGER.md`,
`docs/upstream/COMPATIBILITY_MATRIX.md`. License verdict: no license
was found upstream, so no Antigravity source is copied verbatim;
porting proceeds as specification + Muse-original reimplementation.

## v0.1.0 — 2026-11-12 — initial migration (TASK-001, local repo)

Initial private migration of the verified Muse Colab H3 production
baseline from `~/workspace/Muse_Colab_H3_Drive_v3/`. No production logic
was rewritten; all production files are verbatim copies (SHA-256
recorded in `SOURCE_MANIFEST.json`).

### Migrated

- 21 flat-root production modules + `workflow_api.json` +
  `requirements-local.txt` (verbatim).
- `reference_v2/colab_manager.py` **and** `reference_v2/generate_video.py`
  (verbatim). Correction found by the test run: an early grep that
  excluded `reference_v2/` lines wrongly concluded `generate_video.py`
  was unimported; full discovery failed with
  `ModuleNotFoundError: No module named 'generate_video'`, proving the
  transitive import (`colab_manager.py:39` imports 10 names from it).
  The file was then migrated verbatim and the suite re-run.
  `reference_v2/config.yaml` stays excluded: no production code path
  loads it (the loader takes an explicit path and is never called by the
  H3 controller or tests), and it holds a hardcoded Mac user path plus
  SVD settings unrelated to this job.
- 8 migrated test suites (173 tests) + live-only
  `tests/live_drive_resume_check.py` (naturally excluded from discovery).
- Project docs verbatim: v3 README/progress, deployment status, both
  MUSE prompt docs, storyboard references, Drive remote-download design
  doc, P0 archive prompt docs, pinned HF files, ComfyUI source manifest,
  depot config example, UI-format source workflow.
- Real CLI patch diffs (`patches/google-colab-cli-0.7.5/`), generated
  against the pristine 0.7.5 wheel and verified with `git apply --check`
  plus a byte-identical round-trip.

### Added in this migration

- Configs mirroring code constants (`config/*.yaml`, `*.example.json`),
  asserted by new `tests/test_config_contract.py` (4 tests).
- New regression tests `tests/test_savevideo_history.py` (8 tests) for
  `find_rendered_video` (PreviewVideo `{images, animated}` list/bool,
  legacy `{videos}`, bare `{animated}`, images-without-animated,
  suffix/size gates, missing file, documented no-ffprobe gap).
- `jobs/minimax_h3_ab/` (job.yaml, `video_contract.py` facade — imports
  verified — README with the MiniMax_H3_Clean non-presence note).
- `scripts/` wrappers (all verified against real controller/CLI
  behaviour; `run_h3_ab.sh` refuses without `--confirm-live`) plus
  `verify_manifest.py`, `verify_patch.py`, `check_workflow_schema.py`,
  `check_docs_index.py`.
- `docs/`: architecture, 19-stage execution flow (with one UNVERIFIED
  stage — see below), module inventory, code provenance, 4 runbooks,
  24 incident records, 5 ADRs, 9 issue drafts, audits/research notes.
- Offline-only CI (`.github/workflows/ci.yml`): py_compile, test suite,
  workflow schema check, patch verification, secret scan, docs-index
  check. No GPU, no Drive, no credentials.
- `requirements.lock` (72 pins from the verified source venv,
  Python 3.12.3) and `pyproject.toml`.

### Test results (2026-11-12, source venv python, new repo root)

- Source baseline: `python -m unittest discover -s tests -q` in the
  source project → **173 tests, OK**.
- New repo full discovery: **185 tests ran, 183 passed, 2 errors**.
  The 2 errors are the asset-gated poster tests, failing verbatim with
  `ValueError: Original poster missing or SHA256 mismatch:
  <repo>/assets/original_poster.jpg`:
  - `test_contract.ContractTest.test_poster_hash`
  - `test_h3_production.ProductionTest.test_poster_sha256_required`
  Both pass in the source project only because the poster binary is
  present there; the binary is intentionally excluded from this repo.
  This is recorded, not hidden.
- CI entry point `python tests/run_ci_tests.py`: **183 ran, 0 failures,
  0 errors, 2 asset-gated skips** (printed).
- `python h3_controller.py plan` verified (prints `no_gpu_created: true`,
  project budget 30.0, per-session 25.0). `--help` verified.
- `scripts/verify_patch.py`: OK. `scripts/check_workflow_schema.py`: OK.
  `python -m py_compile` over all repo Python files: OK.
  `jobs/minimax_h3_ab/video_contract.py` import smoke test: OK
  (736/1312/24, 226/274 frames, seeds 42/43, Turbo off).

### Secret scan (2026-11-12, new repo)

- Pattern scan (Google/GitHub token shapes, private keys,
  refresh_token/client_secret with values): **clean** after tuning —
  the only hits were (a) the redaction regexes in
  `reference_v2/colab_manager.py` (the scrubber itself, allow-listed in
  CI), (b) the CI workflow's own search-pattern literals (excluded by
  filename, documented in the workflow), and (c) a loose JWT-shape
  pattern false-positiving on a dotted model filename in
  `config/pinned_hf_files.json` (pattern removed from CI, documented).
- Broad word scan (`token|secret|password|api_key`, file:line only):
  all hits inspected — code words only (`name_tokens`, `token_hex`
  run-id suffix, `psnr_avg` token parsing, `atomic_secret_json`,
  comments stating tokens are never logged). No credential values found.
- No model weights, poster binary, or MP4 in the repo.

### Unverified / PLANNED (not claimed as done)

- **DRIVE_OUTPUT_VERIFIED stage is UNVERIFIED**: `archive_variant_to_drive`
  is defined but has no call site in `run_variant` (verified by grep).
  Drive delivery is not verified by the current live flow.
- **Variant B pending re-run** (run `h3-20261112T093207Z-7ab515`
  interrupted by VM restart; orphan A100 stopped; no MP4).
- `workstation/` package layout is PLANNED only (no implementation).
- `prompts_ab.py` / `workflow_builder.py` (MiniMax_H3_Clean) are NOT in
  this repo — the files were never obtained (P2 evaluation issue).
- Drivemount 600s fix: mock-verified; live mounts so far stayed inside
  the old 120s authorization window (incident 07).
- `find_rendered_video` has no ffprobe gate and no RUN_ID-prefix
  fallback (P0 issue; gap documented by a passing test).
- VM-restart orphan recovery is manual (incident 12).

### Safety

- No Colab GPU created, no CU spent, no Drive reads/writes, no `colab`
  commands run by this migration. No remote set, nothing pushed.
- GitHub repo creation is NOT part of this local build (parent agent
  verifies identity/permissions and creates the private repo).

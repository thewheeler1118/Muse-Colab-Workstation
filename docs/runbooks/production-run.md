# Production run runbook (live GPU, spends CU)

## Authorisation required

A production run needs the user's explicit go-ahead for THAT task (new
task = new 30 CU envelope, task_id + ledger). Never re-run on the basis of
an old authorisation.

## Steps

1. `./scripts/check_sessions.sh` — expect no active sessions and a known balance.
2. `./scripts/preflight.sh` — all checks green.
3. `./scripts/run_h3_task.sh --confirm-live --task-spec config/<task>.json --production-task-id <task_id> --run-id h3-<UTC>-<suffix>`
   (run-id format: h3-YYYYMMDDTHHMMSSZ-xxxxxx, see h3_controller.create_run_id).
   The task is declared in the spec file — see
   `docs/runbooks/generic-task-spec.md` and `config/task_spec.example.json`.
   The old `--variant A|B` form still works as a built-in test-fixture
   adapter only; new tasks always use `--task-spec`.
   The script resolves the production venv python and exports the
   matching `COLAB_CLI_PATH` itself (TASK-007.1); the legacy
   `run_h3_ab.sh` name is a thin wrapper that forwards to it.
   The script forwards --execute --confirm-gpu --authorize-task-gpu --allow-g4
   --allow-a100-highmem --fresh-inference. The run uses the noninteractive
   Drive download path by default (TASK-006 P0-B): the controller mints a
   short-lived read-only Drive token, proves the remote transport with a
   1 MiB Range probe, and the worker downloads the models — no TTY and no
   browser authorization step. The legacy interactive mount path needs
   --drive-source mount plus --approve-interactive-drive-mount and a TTY;
   this script does not pass them.
4. Watch the run dir logs/<run_id>/ (exec results are persisted per exec).
   Stage markers: WORKER_STAGE lines; completion requires MUSE_H3_DONE_JSON.
   A bare exec returncode 0 is NOT success (see incidents/17).
5. After one task's video succeeds, a new task is a new spec file (same
   procedure, new task_id, new 30 CU envelope). Do not start a second
   task while the first task's session is still active.
6. `./scripts/check_outputs.sh <local mp4>` — ffprobe must read exactly
   the spec's `total_frames` frames at the spec's `fps`, at the spec's
   `output_width`x`output_height` (A fixture: 274 frames at 24 fps,
   1080x1920).
7. `./scripts/verify_shutdown.sh` — no active sessions; verify the CU
   balance moved only by the expected amount.

## Supervised delivery (TASK-008, recommended entry point)

For a task that must finish unattended, run the task-level loop
instead of a single `run`:

`./scripts/run_h3_task.sh --confirm-live --deliver --task-spec config/<task>.json --production-task-id <task_id> [--task-deadline-utc <UTC>] [--max-task-attempts 2]`

or equivalently `run --auto-recover` with a `--run-id` for attempt 1
(default `--max-task-attempts 2`, hard cap 10). The loop, inside the
same TaskLock and 30 CU envelope, in order:

1. Reuses a `TASK_COMPLETED` run (0 CU) after re-verifying its Drive
   delivery evidence; if the evidence is gone it fails closed rather
   than re-inferring or blindly re-uploading.
2. Recovers a `COMPLETED_AWAITING_ARCHIVE` run by archiving only
   (0 GPU / 0 CU).
3. Resumes a non-terminal in-flight run (`_resume_run` takeover).
4. Only then, and only if the previous run is `FAILED` with its GPU
   session confirmed `STOPPED` by the three-state query, the remaining
   budget covers a full minimal run + cleanup reserve, and the queue
   deadline has not passed, starts a controlled new attempt with a
   derived run_id. An `ACTIVE` or `UNKNOWN` old session strictly blocks a
   second GPU. Deterministic errors (illegal spec, SHA-256 mismatch,
   403, ACCOUNT_MISMATCH, budget exhausted) fail closed immediately —
   never retried.

## Persistent queueing (v0.4.0 M040-1)

When no GPU is available, `deliver` waits instead of giving up after
one wave: `--queue-timeout-hours` (default 24, 0 = unbounded, bounded
only by the 30 CU budget and an explicit cancellation) or
`--queue-deadline-utc` bounds the wait — the earlier wins when both
are given. Waves are separated by `--wave-cooldown-sec` (default 600 s
±15% jitter). `--allocation-rounds` takes 1..N, 0 or `unlimited`
(unlimited needs a queue bound). The task `--task-deadline-utc`
(metric deadline) no longer refuses a queued task, and the 2700 s
new-attempt margin no longer applies before a GPU is held; the
single-session 14400 s lifetime cap still bounds a run once it holds
a GPU. Queue state survives a VM restart: re-entering the same
command with the same `--production-task-id` resumes the queue
(wave number and cumulative counts intact, no duplicate run) — the
stored queue deadline is inherited when no explicit queue flag is
given. Per-wave results land in
`model_cache/h3_queue_metrics_<task>.jsonl` and the current state in
`model_cache/h3_queue_state_<task>.json`; the ledger records
`queue_deadline_utc` (waiting) and `session_deadline_utc` (in-flight)
as separate fields. Three counts are kept apart in every verdict:
`allocation_attempts_0cu` (probes that never got a billable machine),
`gpu_execution_attempts` (runs that obtained a GPU), and
`invocation_attempts` (attempts started by this call).

An idle machine (no active sessions, live rate 0) is normal: the new
attempt's wall time is estimated at the conservative `--max-rate-cu-h`
ceiling (default 14.0 CU/h), never refused as unreadable. The
caller's `--run-id` is attempt 1 only — a second attempt always
derives a fresh run_id. A failed delivery exits non-zero (the
`deliver` / `run --auto-recover` command prints the JSON verdict
first, then exits 1), so a script must not treat exit 0 as success.

## Multi-spec batch, one session (v0.4.0 M040-2)

Repeat `--task-spec` (one file per spec) or pass one `--batch-spec`
(a JSON list of spec paths / inline specs). All specs are preflighted
at 0 CU (schema, reference SHA-256, static workflow) before any GPU
exists — a deterministic error in any spec refuses the whole batch.
The first unfinished spec cold-starts the session; later specs are
injected through the warm stage-2 dispatch on the SAME session, same
ComfyUI, same watchdog, each archiving inline to Drive. A
`TASK_COMPLETED` sub-task whose delivery still verifies is skipped,
never re-run. Each spec keeps its own `--production-task-id` ledger
(30.00 CU), its own RunManifest (recording the shared session id),
and its own run id, so no spec can spend another's budget or
attempts. When the 14400 s session lifetime runs out, the rest roll
to a fresh GPU on the next attempt. The batch queues once (the
M040-1 queue parameters are the batch's, not per spec's) and its
per-spec state is durable (`model_cache/h3_batch_state_<batch>.json`,
0600): a VM restart re-entering the same command resumes only the
unfinished specs.

Batch budget semantics (v0.4.2 M042-4.2): per-spec independent ledger
cap (`--project-budget-cu`, default 30 CU) + shared single-session
cap (`--per-session-budget-cu`, default 25 CU). Both are explicitly
authorised caps — pass them on the wrapper
(`--project-budget-cu 40 --per-session-budget-cu 35` for 4+ same-machine
runs) or through the Muse adapter (`project_budget_cu` /
`per_session_budget_cu`); the controller re-checks them against the
task ledger as the final review. Each completed spec's result and
ledger also record `spec_observed_delta_cu` — the CU that spec
observed being spent on the shared session (live-balance delta across
it) — so the per-spec cost is readable without manually summing
cumulative-vs-initial balances.

VRAM keep-alive (v0.4.2 M042-4.1): in a multi-spec batch the first
N-1 specs' remote `task.json` carries `keep_warm_ttl_sec` of
max(user TTL, 300), so the resident ComfyUI `:8188` + VRAM weights
survive the spec switch (saves the ~80 s reload of the 40 GB models;
ephemeral tokens are still wiped on worker exit). The last spec
strictly keeps the user-set value (default 0, immediate stop), and
the session-level warm-pool arm in the outer finally also keeps the
user-set value.

## Warm-pool claim (v0.4.0 M040-2)

After a run, `--keep-warm-ttl SEC` (0 = pool disabled, otherwise
60..3600) arms a bounded warm lease instead of stopping the session.
An over-large request is clamped to 3600 s (and to the session's
remaining lifetime) with a requested / cap / effective three-line
log, never a startup refusal. A later task claims the idle session
with `--warm-claim-policy`: `attempt-anyway` (default) judges the
claim on the CLAIMING task's own ledger remainder + live headroom +
the session's remaining physical lifetime, so a prior task that spent
past ~14.9 CU on A100 never blocks the claim; `strict` keeps the old
formula (prior spend + estimate + 0.75 CU reserve ≤ 25 CU/session).
Every claim decision is audited (`warm_claim_decision`: spent /
estimated / reserve / decision / source / policy). On a successful
claim the managed-session record is atomically rebound to the new
task/run/deadline before the new watchdog starts — the DUAL
handover death (record still named the old task, the new watchdog
refused to start) cannot recur. A warm session needs at least 1200 s
of remaining lifetime to be claimable (`WARM_MIN_ATTEMPT_WALL_SEC`).

## Deliver self-heal (v0.4.0 M040-3)

In execute mode `--deliver` restores a missing local MP4 from its
Drive archive by default (0 CU, hash-checked, fully validated before
it lands); `--no-restore-local` keeps the read-only probe behaviour
and `--restore-local` forces the restore on for a probe run. A
stale delivery-state write-back is logged as the warning
`DELIVERY_STATE_STALE_WRITE`, never as ANOMALY — a true illegal
task-state move still logs ANOMALY.

Batch self-heal (v0.4.2 M042-1): before queueing a new GPU, the batch
driver scans every still-pending spec for non-terminal Runs with real
execution evidence (a session id, or a stage at/after GPU_ALLOCATED)
and resumes them — a worker that already direct-uploaded to Drive
with the session stopped recovers 0-CU from the Drive archive instead
of re-queueing a fresh GPU. A wave that fails before any real GPU
closes its pre-built `TASK_AUTHORIZED` manifests as FAILED with the
note "0-GPU allocation failed before session creation" (0 GPU attempts
consumed); they never linger as non-terminal orphans. A per-spec
failure caught inside the batch loop is recorded per run and the
outer finally names the real error: a run that failed before
`INFERENCE_COMPLETED` is FAILED with that error, while a run that
reached `INFERENCE_COMPLETED` and then lost its poll/comm channel
stays at non-terminal `GPU_STOP_CONFIRMED` for the next Drive
self-heal, with the caught exception in `transient_error` — never
silently blank. Archive recovery from an already-stopped run
(`GPU_STOP_CONFIRMED`) no longer requests the backward
`VIDEO_VALIDATED` / `ARTIFACT_DURABLE` moves, so the benign recovery
path logs no refused-backward-move ANOMALY.

Degraded-poll fast escape (v0.4.2 M042-2): once the worker poll is
degraded (3 consecutive failures), every retry first runs two
control-plane checks that never depend on `colab exec` — session
liveness (a confirmed STOPPED session raises at once instead of
spinning until the budget wall time) and, when the run passed
`MODELS_READY`, a Drive direct-upload probe (a finished MP4 already
on Drive is downloaded to a temp file, fully validated, and the run
recovers from the lost poll as `recovered_during_degraded_poll`,
skipping the exec-dependent output check / download). In batch mode
the remaining specs are then marked `session_exhausted` for the next
wave, since the exec channel is lost.

Session deadline refresh (v0.4.2 M042-3): a session built while the
billing table had not ticked yet starts with the conservative rate
ceiling (14.0 CU/h) as its watchdog hard deadline (~2h05m). Once the
first real positive rate is read — after the first subtask completes,
or when the batch enters a later subtask's budget recalc — the
deadline is recomputed from the measured rate, CU already spent, the
per-session cap, the subtask ledger hard-stop, and the 14400 s
lifetime cap, and the watchdog record + GPU lease + ledger are
updated synchronously, so the controller poll window and the watchdog
hard deadline stay in sync without ever crossing a budget or lifetime
red line.

## Queue guardian (v0.4.2 M042-5)

`scripts/ensure_queue_alive.sh` is the VM-restart-resilient re-entry
for a queueing deliver: the queue state
(`model_cache/h3_queue_state_<task>.json`) now also persists the
task's idempotent `reentry` parameters (spec paths + public
scheduling parameters only — never a token/secret, never
`--authorize-new-task`, never `--run-id`). `--check` relaunches a
still-`queueing` task only when its deadline has not passed and its
TaskLock is not held by an active controller; delivered / paused /
`queue_timeout` / failed tasks, a held lock, a past deadline, or a
state without reentry parameters all return 0 silently (0 CU).
`--pause <task>` atomically sets the queue status to `paused` so the
guardian never relaunches after a manual SIGTERM pause;
`--unpause <task>` restores it to `queueing`. Standard hookup
(example only — mount it explicitly on the production host; this
release mounts no live cron anywhere):

```
*/5 * * * * /path/to/repo/scripts/ensure_queue_alive.sh --check >> /path/to/repo/logs/queue_guardian_cron.log 2>&1
@reboot sleep 60 && /path/to/repo/scripts/ensure_queue_alive.sh --check >> /path/to/repo/logs/queue_guardian_cron.log 2>&1
```

## Standard launch templates (v0.4.0)

1. **Single spec, persistent queue** — one script, one GPU, waits up
   to 24 h for capacity:

   `./scripts/run_h3_task.sh --confirm-live --deliver --task-spec config/<task>.json --production-task-id <task_id> --authorize-new-task --queue-timeout-hours 24 --wave-cooldown-sec 600 --max-task-attempts 2`

   (`--authorize-new-task` only for a NEW task id with no ledger yet;
   omit it when resuming an existing task.)

2. **Multi-spec batch, one session** — every spec runs in order on
   the GPU the first spec cold-starts; the session stops cleanly 0 s
   after the last spec finishes (default `--keep-warm-ttl 0`). Do NOT
   add `--keep-warm-ttl 3600` here: it would leave the session idling
   warm for up to an hour after the last spec, burning CU for nothing.
   `--keep-warm-ttl` is only for arming a warm pool for a LATER,
   separate task to claim (see "Warm-pool claim" above).

   `./scripts/run_h3_task.sh --confirm-live --deliver --task-spec config/<task-a>.json --task-spec config/<task-b>.json --production-task-id <batch_id> --authorize-new-task --queue-timeout-hours 24 --wave-cooldown-sec 600 --max-task-attempts 2`

   Replace the second `--task-spec` with `--batch-spec
   config/<batch>.json` for a batch file. Optional tuning:
   `--queue-deadline-utc <UTC>` (earlier than the timeout wins),
   `--allocation-rounds 1..N|0|unlimited` (unlimited needs a queue
   bound), `--warm-claim-policy strict|attempt-anyway` (default
   `attempt-anyway`), `--no-restore-local`, and explicitly authorised
   budget caps `--project-budget-cu 40 --per-session-budget-cu 35`
   for 4+ same-machine runs (defaults 30 / 25 CU; per-session must be
   <= project, and the controller re-checks both against the ledger).

3. **Three-spec collection, one session (v0.4.3)** — e.g. 294f +
   294f + 345f same-machine, recommended parameters
   `--project-budget-cu 35 --per-session-budget-cu 32`:

   `./scripts/run_h3_task.sh --confirm-live --deliver --task-spec config/<task-a>.json --task-spec config/<task-b>.json --task-spec config/<task-full>.json --production-task-id <batch_id> --authorize-new-task --queue-timeout-hours 24 --wave-cooldown-sec 600 --max-task-attempts 2 --project-budget-cu 35 --per-session-budget-cu 32`

   Rationale: on G4 the three specs burn only ~11 CU, but on A100
   (13.1 CU/h) they need ~22.3 CU + 0.75 CU cleanup reserve
   ~= 23.1 CU. Setting the per-session cap to 32 CU ensures that
   even when allocation lands on A100, one card holds enough
   headroom to run all three specs back to back. The caps are
   explicitly authorised per task and re-checked against each
   spec's ledger; defaults (30 / 25 CU) stay unchanged for 1-2
   spec runs.

## Launch scheduling rules (v0.3.2 R6)

Allocation order is G4 first, always (`GPU_ATTEMPT_PLAN = (G4, G4,
A100_HIGH_MEM)` in `h3_budget.py` / `config/gpu_policy.yaml`):

- A 503 (capacity) on the first G4 attempt fast-forwards within the
  same round straight to A100 80GB High-Mem — the second G4 attempt
  is never spent on the same empty pool. A transport blip
  (proxy/TLS, `TRANSPORT_TRANSIENT`) on the first G4 attempt still
  retries the same G4 once and never cuts to A100. Multi-round
  elastic backoff (15s / 45s / 90s ±20%) is unchanged.
- `COLAB_CLI_ASSIGN_RETRIES` defaults to `0` in
  `h3_controller.run_cli` and `scripts/run_h3_task.sh` (an
  operator-set value passes through): the vendored CLI's internal
  assign retries are off, so a 503 returns to the controller at once
  instead of hiding inside the CLI for minutes.

When to launch:

1. **Never run bare `colab new` outside the controller on a timer
   to "grab" a card.** An untracked live GPU burns CU with no
   watchdog, no lease and no shutdown, and trips
   `CRITICAL_ORPHAN_GPU_SESSION`. All allocation goes through
   `scripts/run_h3_task.sh` (controller-owned, pre-registered,
   lease-tracked).
2. **Urgent single task: launch any time via `--deliver`.** G4
   available means seconds to allocation; G4 empty means a
   seconds-scale cut to A100 80GB in the same round — no waiting for
   a "good hour".
3. **Non-urgent or batched tasks: prefer Beijing 06:00–11:00 or
   14:00–20:00.** Those windows are North-America evening / late
   night, when the shared pool is quieter and G4 hit rate is higher.
4. **After an extreme-peak exit (all rounds 503, 0.00 CU spent):
   the outer reschedule must cool down >= 15 minutes before the
   next launch.** Hammering `/tun/m/assign` back-to-back risks
   429 / 412 `TooManyAssignmentsError`; the controller's own
   backoff does not cover a fresh outer launch.

## If the VM restarts mid-run

See vm-restart-orphan-recovery.md FIRST: check/download the orphan session
BEFORE stopping it — a completed render can otherwise be destroyed.

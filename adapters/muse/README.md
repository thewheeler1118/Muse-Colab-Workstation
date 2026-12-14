# Muse Adapter

Thin, Muse-original adaptation layer over the shared H3 production
core. It exists so that platform differences live in exactly one
place; the production modules (`h3_controller.py`,
`h3_remote_worker.py`, `h3_budget.py`, `h3_drive_*`,
`h3_shutdown_executor.py`, …) never branch on "which agent is
running me".

## What the adapter does

1. Maps a user's task to an existing `TaskSpec` — natural language
   is accepted only as the `prompt` (or `shots`) string; refs, seed,
   dimensions and frame counts must be explicit and are validated
   fail-closed by `TaskSpec.from_dict` (`adapters/muse/adapter.py:
   build_task_spec`).
2. Calls the standard preflight — the adapter never replaces it.
   Preflight lives in `h3_controller.preflight` and
   `h3_environment.verify_environment`; the adapter's job is to make
   sure it runs (via `scripts/preflight.sh` / the controller) before
   any live call, at 0 CU.
3. Maps an explicit authorization to managed wrapper parameters —
   `Authorization` → `scripts/run_h3_task.sh` args
   (`--confirm-live`, `--production-task-id`, `--task-spec`
   (repeatable) or `--batch-spec`, `--deliver`,
   `--max-task-attempts 1–10`, optional `--authorize-new-task` /
   `--task-deadline-utc` / `--run-id`, queueing
   `--queue-timeout-hours` / `--queue-deadline-utc` /
   `--wave-cooldown-sec` / `--allocation-rounds`, warm pool
   `--keep-warm-ttl` (0 or 60..3600, clamped, never a startup
   refusal) / `--warm-claim-policy strict|attempt-anyway`,
   budget caps `--project-budget-cu` / `--per-session-budget-cu`
   (v0.4.2 M042-4.2: `Authorization.project_budget_cu` /
   `per_session_budget_cu`, `None` omits the flag and the controller
   defaults 30.00 / 25.00 CU apply; a value must be a positive finite
   number and per-session must be <= project — batch semantics:
   per-spec independent ledger cap + shared single-session cap, e.g.
   `--project-budget-cu 40 --per-session-budget-cu 35` for 4+
   same-machine runs), and
   `--restore-local` / `--no-restore-local`).
   Without `confirm_live=True` the mapping refuses.
4. Handles Muse conversation messages and status reports
   (`status_report`): budget constants, run id, delivered MP4
   reference, shutdown result. The whole report is deep-redacted
   first (`redact_value`): credential-shaped strings anywhere —
   notes, nested `shutdown` / `budget` dicts, lists — and any value
   under a credential-named key is replaced wholesale.
5. Locates the correct production directory and external task files
   (`adapters/muse/paths.py`): the production directory must be
   supplied explicitly and must contain `RELEASE_COMMIT`; the
   adapter never guesses it and never writes to it. Task-spec files
   must be external JSON files, not symlinks, and never under the
   repo's `config/tasks/` (denied by manifest policy) — even when no
   repo root is passed explicitly, and even when a parent directory
   is a symlink (the denial is checked on both the resolved and the
   as-addressed path).
6. Reports budget, run id, MP4 and shutdown results (see 4).
7. On Muse agent restart, checks existing task state FIRST
   (`check_existing_task_state`): read-only scan of
   `model_cache/run_manifests/*.json` for the task id. It launches
   nothing and resumes nothing; the newest found state must be
   reviewed with the user before any new attempt. The result is
   tri-state — `FOUND` / `CONFIRMED_ABSENT` / `UNKNOWN`: absence is
   only confirmed when every search root was read cleanly (a missing
   root, an unreadable or corrupt manifest, or incomplete coverage
   all mean `UNKNOWN`, which blocks any new GPU request on the basis
   of the check). Multiple manifests sort newest-first by reliable
   time (`updated_at_utc`, else `created_at_utc`); file mtime is
   never used.
8. Records approvals and audit results, but never writes a
   credential value to a log (`adapters/muse/redact.py`).

## What the adapter does NOT do

- Call bare `colab new` to create a GPU.
- Rewrite the H3 worker.
- Implement a second GPU budget ledger (constants are asserted from
  `h3_budget.py`: 30.00 CU/task, 25.00 CU/session, 0.75 CU cleanup
  reserve, 14400 s max session).
- Implement a second Drive upload protocol.
- Replace `h3_shutdown_executor.py`.
- Bypass the controller's production authorization checks.

## Standard launch templates (v0.4.0)

The adapter emits these through `scripts/run_h3_task.sh` (see
`docs/runbooks/production-run.md` for the full runbook):

1. **Single spec, persistent queue:**

   `./scripts/run_h3_task.sh --confirm-live --deliver --task-spec config/<task>.json --production-task-id <task_id> --authorize-new-task --queue-timeout-hours 24 --wave-cooldown-sec 600 --max-task-attempts 2`

   (`--authorize-new-task` only for a NEW task id with no ledger yet;
   omit it when resuming an existing task.)

2. **Multi-spec batch, one session:** every spec runs in order on
   the GPU the first spec cold-starts; the session stops cleanly 0 s
   after the last spec finishes (default `--keep-warm-ttl 0`). Do NOT
   add `--keep-warm-ttl 3600` here: it would leave the session idling
   warm for up to an hour after the last spec, burning CU for nothing.
   `--keep-warm-ttl` is only for arming a warm pool for a LATER,
   separate task to claim (see `docs/runbooks/production-run.md`,
   "Warm-pool claim").

   `./scripts/run_h3_task.sh --confirm-live --deliver --task-spec config/<task-a>.json --task-spec config/<task-b>.json --production-task-id <batch_id> --authorize-new-task --queue-timeout-hours 24 --wave-cooldown-sec 600 --max-task-attempts 2`

3. **Three-spec collection, one session (v0.4.3)** — e.g. 294f +
   294f + 345f on the same GPU, with explicitly authorised caps
   `--project-budget-cu 35 --per-session-budget-cu 32`. On G4 the
   three specs burn only ~11 CU, but on A100 (13.1 CU/h) they need
   ~22.3 CU + 0.75 CU reserve ~= 23.1 CU; the 32 CU per-session cap
   leaves enough headroom to finish all three on one A100 instead
   of rolling the last spec to a fresh card.

   `./scripts/run_h3_task.sh --confirm-live --deliver --task-spec config/<task-a>.json --task-spec config/<task-b>.json --task-spec config/<task-full>.json --production-task-id <batch_id> --authorize-new-task --queue-timeout-hours 24 --wave-cooldown-sec 600 --max-task-attempts 2 --project-budget-cu 35 --per-session-budget-cu 32`

## Launch scheduling (v0.3.2 R6)

The adapter surfaces the controller's launch rules; it never
implements its own allocation path (see
`docs/runbooks/production-run.md`, "Launch scheduling rules"):

- G4 first, always. A 503 on the first G4 attempt fast-forwards
  within the same round to A100 80GB High-Mem; a transport blip on
  the first G4 attempt retries the same G4 once and never cuts to
  A100. `COLAB_CLI_ASSIGN_RETRIES` defaults to `0` (operator value
  passes through).
- Never launch a bare `colab new` outside the controller, timed or
  otherwise — an untracked GPU burns CU and trips
  `CRITICAL_ORPHAN_GPU_SESSION`.
- Urgent single task: any time, via `--deliver`. Non-urgent or
  batched tasks: prefer Beijing 06:00–11:00 or 14:00–20:00 (North
  America evening / late night, higher G4 hit rate).
- After an extreme-peak exit (all rounds 503, 0.00 CU spent), the
  outer reschedule cools down >= 15 minutes before the next launch,
  to avoid 429 / 412 `TooManyAssignmentsError` on `/tun/m/assign`.

## Enforcement lives outside the prompt

Muse has no equivalent of Antigravity's `.agents/hooks.json`
PreToolUse hook file, and this adapter does not pretend otherwise
(see `adapters/antigravity/COMPATIBILITY.md`). The real gates are:

- `scripts/run_h3_task.sh` — refuses without `--confirm-live`;
- `h3_controller.py` — budget / authorization gates, fail-closed;
- `scripts/manifest_policy.py` + `scripts/secret_scan.py` —
  sensitive paths refused, credentials never in git;
- file permissions on the production directory and credential files.

A conversation prompt alone enforces nothing.

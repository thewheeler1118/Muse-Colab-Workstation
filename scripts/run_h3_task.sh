#!/usr/bin/env bash
# run_h3_task.sh — LIVE GPU RUN for a generic --task-spec task (TASK-007.1).
# The standard entry point for every real run. Refuses to do anything
# unless the operator explicitly passes --confirm-live (plus --run-id
# and --production-task-id and exactly one of --task-spec / --variant).
#
# Standard (generic) usage:
#   ./scripts/run_h3_task.sh --confirm-live --production-task-id <TASK_ID> \
#       --task-spec <spec.json> --run-id h3-YYYYMMDDTHHMMSSZ-xxxxxx
# Legacy A/B fixture usage:
#   ./scripts/run_h3_task.sh --confirm-live --production-task-id h3-ab-20261112 \
#       --variant A --run-id h3-YYYYMMDDTHHMMSSZ-xxxxxx
#   New task (no ledger yet): add --authorize-new-task. Without it the
#   controller refuses to grant a fresh 30 CU budget (TASK-002 §5.2).
# Task-level supervised delivery (TASK-008): --deliver (or run with
#   --auto-recover) runs the deliver loop instead of a single attempt:
#   it reuses a delivered run, recovers an archive-only run, resumes an
#   in-flight run, and only behind the budget/session gates
#   starts a controlled new attempt (default --max-task-attempts 2,
#   max 10). --run-id is optional there (a fresh id is derived per
#   attempt); --task-deadline-utc is the metric deadline and no longer
#   bounds queueing. v0.4.0 M040-3: --deliver self-heals a missing
#   local MP4 from its Drive archive by default in execute mode
#   (0 GPU / 0 CU, hash-checked); --no-restore-local keeps the
#   read-only probe. --restore-local forces it on for a probe run. v0.4.0 M040-1 queueing: --deliver waits for a GPU
#   until --queue-timeout-hours (default 24, 0 = unbounded) or
#   --queue-deadline-utc, in waves separated by --wave-cooldown-sec
#   (default 600 s ±15%); --allocation-rounds takes 1..N, 0 or
#   "unlimited" (unlimited needs a queue bound).
#
# Interpreter resolution (TASK-007.1, fix 1): the script resolves the
# production interpreter itself — prefer $REPO/.venv-colab-cli/bin/python
# (the pinned production venv), then $REPO/.venv/bin/python — and exports
# the matching COLAB_CLI_PATH, so a single script command works with no
# hand-assembled environment variables. The old run_h3_ab.sh hardcoded
# `exec python3 ...`, which called the system python3 (no google libs,
# no COLAB_CLI_PATH) and crashed before doing anything.
#
# Forwards to: <resolved python> h3_controller.py (run | deliver) --execute
#   --confirm-gpu --authorize-task-gpu --allow-g4 --allow-a100-highmem
#   --fresh-inference
#   --task-spec SPEC [--task-spec SPEC ...] | --batch-spec BATCH.json | --variant A|B
#   --run-id ID --production-task-id ID [--authorize-new-task]
#   [--task-deadline-utc UTC] [--auto-recover] [--max-task-attempts N]
#   [--allocation-rounds N|0|unlimited] [--bootstrap-mode bundled|legacy]
#   [--keep-warm-ttl SEC] [--warm-claim-policy strict|attempt-anyway]
#   [--queue-timeout-hours H] [--queue-deadline-utc UTC]
#   [--wave-cooldown-sec SEC] [--restore-local | --no-restore-local]
#   [--project-budget-cu CU] [--per-session-budget-cu CU]
# Multi-spec batch (v0.4.0 M040-2): repeat --task-spec, or pass one
# --batch-spec file (a JSON list of spec paths / inline specs). The
# batch runs on ONE GPU session; --production-task-id names the batch
# and each spec keeps its own task_id / 30 CU ledger / RunManifest.
# v0.4.2 M042-4.2: --project-budget-cu / --per-session-budget-cu
# forward the explicitly authorised caps (defaults 30 / 25 CU).
# Batch semantics: per-spec independent ledger cap
# (--project-budget-cu, default 30 CU) + shared single-session cap
# (--per-session-budget-cu, default 25 CU); e.g. 4+ same-machine runs
# may explicitly pass --project-budget-cu 40 --per-session-budget-cu 35.
# Both must be positive numbers; per-session must be <= project (the
# controller's _validate_task_budgets re-checks against the ledger).
# --keep-warm-ttl (v0.4.0 M040-2, REQ-07): 0 or 60..3600; a larger
# value is clamped to 3600 (and to the session's remaining lifetime by
# the controller) with a requested / cap / effective log, never a
# startup refusal.
# The controller itself enforces: 30 CU task budget, 25 CU per-session cap,
# G4_THEN_A100_HIGHMEM policy, pinned ComfyUI commit, and (TASK-006 P0-B)
# the noninteractive Drive download preflight before allocation. The
# legacy interactive mount path needs --drive-source mount plus
# --approve-interactive-drive-mount and a TTY; this script does not pass
# them, so it runs the download path by default.
# This script creates a PAID GPU session and spends CU. Do not run it from CI.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="$(pwd)"
CONFIRM_LIVE=0; VARIANT=""; TASK_SPECS=(); BATCH_SPEC=""; RUN_ID=""; TASK_ID=""; AUTHORIZE_NEW_TASK=0
DELIVER=0; AUTO_RECOVER=0; MAX_ATTEMPTS=""; TASK_DEADLINE=""; ALLOCATION_ROUNDS=""; BOOTSTRAP_MODE=""; KEEP_WARM_TTL=""
RESTORE_LOCAL=0; NO_RESTORE_LOCAL=0
WARM_CLAIM_POLICY=""
QUEUE_TIMEOUT_HOURS=""; QUEUE_DEADLINE=""; WAVE_COOLDOWN_SEC=""
PROJECT_BUDGET_CU=""; PER_SESSION_BUDGET_CU=""
while [ $# -gt 0 ]; do
  case "$1" in
    --confirm-live) CONFIRM_LIVE=1; shift ;;
    --variant) VARIANT="$2"; shift 2 ;;
    --task-spec) TASK_SPECS+=("$2"); shift 2 ;;
    --batch-spec) BATCH_SPEC="$2"; shift 2 ;;
    --run-id) RUN_ID="$2"; shift 2 ;;
    --production-task-id) TASK_ID="$2"; shift 2 ;;
    --authorize-new-task) AUTHORIZE_NEW_TASK=1; shift ;;
    --deliver) DELIVER=1; shift ;;
    --auto-recover) AUTO_RECOVER=1; shift ;;
    --restore-local) RESTORE_LOCAL=1; shift ;;
    --no-restore-local) NO_RESTORE_LOCAL=1; shift ;;
    --max-task-attempts) MAX_ATTEMPTS="$2"; shift 2 ;;
    --allocation-rounds) ALLOCATION_ROUNDS="$2"; shift 2 ;;
    --bootstrap-mode) BOOTSTRAP_MODE="$2"; shift 2 ;;
    --keep-warm-ttl) KEEP_WARM_TTL="$2"; shift 2 ;;
    --warm-claim-policy) WARM_CLAIM_POLICY="$2"; shift 2 ;;
    --task-deadline-utc) TASK_DEADLINE="$2"; shift 2 ;;
    --queue-timeout-hours) QUEUE_TIMEOUT_HOURS="$2"; shift 2 ;;
    --queue-deadline-utc) QUEUE_DEADLINE="$2"; shift 2 ;;
    --wave-cooldown-sec) WAVE_COOLDOWN_SEC="$2"; shift 2 ;;
    --project-budget-cu) PROJECT_BUDGET_CU="$2"; shift 2 ;;
    --per-session-budget-cu) PER_SESSION_BUDGET_CU="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [ "$CONFIRM_LIVE" -ne 1 ]; then
  echo "REFUSED: run_h3_task.sh requires --confirm-live. This creates a paid GPU session." >&2
  echo "Usage: $0 --confirm-live --production-task-id TASK (--task-spec SPEC | --variant A|B) --run-id h3-... [--deliver | --auto-recover] [--max-task-attempts N] [--task-deadline-utc UTC] [--queue-timeout-hours H] [--queue-deadline-utc UTC] [--wave-cooldown-sec SEC] [--project-budget-cu CU] [--per-session-budget-cu CU] [--allocation-rounds N|0|unlimited]" >&2
  exit 2
fi
if [ -n "$VARIANT" ] && [ "${#TASK_SPECS[@]}" -gt 0 ]; then echo "REFUSED: --variant and --task-spec conflict; pass exactly one" >&2; exit 2; fi
if [ -n "$VARIANT" ] && [ -n "$BATCH_SPEC" ]; then echo "REFUSED: --variant and --batch-spec conflict; pass exactly one" >&2; exit 2; fi
if [ "${#TASK_SPECS[@]}" -gt 0 ] && [ -n "$BATCH_SPEC" ]; then echo "REFUSED: --task-spec and --batch-spec conflict; pass exactly one" >&2; exit 2; fi
if [ -z "$VARIANT" ] && [ "${#TASK_SPECS[@]}" -eq 0 ] && [ -z "$BATCH_SPEC" ]; then echo "REFUSED: --task-spec <spec.json> [--task-spec ...] | --batch-spec <batch.json> | --variant A|B is required" >&2; exit 2; fi
if [ -n "$VARIANT" ] && [ "$VARIANT" != "A" ] && [ "$VARIANT" != "B" ]; then echo "REFUSED: --variant must be A or B" >&2; exit 2; fi
if [ "$DELIVER" -eq 1 ] && [ "$AUTO_RECOVER" -eq 1 ]; then echo "REFUSED: --deliver and --auto-recover conflict; pass at most one" >&2; exit 2; fi
if [ "$RESTORE_LOCAL" -eq 1 ] && [ "$NO_RESTORE_LOCAL" -eq 1 ]; then echo "REFUSED: --restore-local and --no-restore-local conflict; pass at most one" >&2; exit 2; fi
if { [ "$RESTORE_LOCAL" -eq 1 ] || [ "$NO_RESTORE_LOCAL" -eq 1 ]; } && [ "$DELIVER" -ne 1 ] && [ "$AUTO_RECOVER" -ne 1 ]; then echo "REFUSED: --restore-local / --no-restore-local needs --deliver or --auto-recover" >&2; exit 2; fi
if [ -n "$MAX_ATTEMPTS" ] && [ "$DELIVER" -ne 1 ] && [ "$AUTO_RECOVER" -ne 1 ]; then echo "REFUSED: --max-task-attempts needs --deliver or --auto-recover" >&2; exit 2; fi
if [ -n "$MAX_ATTEMPTS" ]; then
  case "$MAX_ATTEMPTS" in
    1|2|3|4|5|6|7|8|9|10) ;;
    *) echo "REFUSED: --max-task-attempts must be 1..10" >&2; exit 2 ;;
  esac
fi
if [ -n "$ALLOCATION_ROUNDS" ]; then
  case "$ALLOCATION_ROUNDS" in
    unlimited|0) ;;
    *) case "$ALLOCATION_ROUNDS" in
         ''|*[!0-9]*|0*) echo "REFUSED: --allocation-rounds must be 1..N, 0 or unlimited" >&2; exit 2 ;;
       esac ;;
  esac
fi
# v0.4.0 M040-1: queue flags need --deliver or --auto-recover, like
# --max-task-attempts: a raw single run does not queue.
if [ -n "$QUEUE_TIMEOUT_HOURS" ] && [ "$DELIVER" -ne 1 ] && [ "$AUTO_RECOVER" -ne 1 ]; then echo "REFUSED: --queue-timeout-hours needs --deliver or --auto-recover" >&2; exit 2; fi
if [ -n "$QUEUE_DEADLINE" ] && [ "$DELIVER" -ne 1 ] && [ "$AUTO_RECOVER" -ne 1 ]; then echo "REFUSED: --queue-deadline-utc needs --deliver or --auto-recover" >&2; exit 2; fi
if [ -n "$WAVE_COOLDOWN_SEC" ] && [ "$DELIVER" -ne 1 ] && [ "$AUTO_RECOVER" -ne 1 ]; then echo "REFUSED: --wave-cooldown-sec needs --deliver or --auto-recover" >&2; exit 2; fi
if [ -n "$QUEUE_TIMEOUT_HOURS" ]; then
  case "$QUEUE_TIMEOUT_HOURS" in
    0|0.0) ;;
    ''|*[!0-9.]*|.*|*..*|.) echo "REFUSED: --queue-timeout-hours must be 0 or a positive number of hours" >&2; exit 2 ;;
    *) if [ "$(echo "$QUEUE_TIMEOUT_HOURS" | awk '{print ($1 > 0)}')" != "1" ]; then echo "REFUSED: --queue-timeout-hours must be 0 or a positive number of hours" >&2; exit 2; fi ;;
  esac
fi
if [ -n "$QUEUE_DEADLINE" ]; then
  case "$QUEUE_DEADLINE" in
    ????-??-??T??:??:??Z) ;;
    *) echo "REFUSED: --queue-deadline-utc must be UTC YYYY-MM-DDTHH:MM:SSZ" >&2; exit 2 ;;
  esac
fi
if [ -n "$WAVE_COOLDOWN_SEC" ]; then
  case "$WAVE_COOLDOWN_SEC" in
    ''|*[!0-9]*) echo "REFUSED: --wave-cooldown-sec must be 60..3600" >&2; exit 2 ;;
    *) if [ "$WAVE_COOLDOWN_SEC" -lt 60 ] 2>/dev/null || [ "$WAVE_COOLDOWN_SEC" -gt 3600 ] 2>/dev/null; then echo "REFUSED: --wave-cooldown-sec must be 60..3600" >&2; exit 2; fi ;;
  esac
fi
# v0.4.2 M042-4.2: budget caps must be positive numbers; when both are
# given, per-session must be <= project (the controller re-checks
# against the task ledger as the final review).
if [ -n "$PROJECT_BUDGET_CU" ]; then
  case "$PROJECT_BUDGET_CU" in
    ''|*[!0-9.]*|.*|*..*|.) echo "REFUSED: --project-budget-cu must be a positive number of CU" >&2; exit 2 ;;
    *) if [ "$(echo "$PROJECT_BUDGET_CU" | awk '{print ($1 > 0)}')" != "1" ]; then echo "REFUSED: --project-budget-cu must be a positive number of CU" >&2; exit 2; fi ;;
  esac
fi
if [ -n "$PER_SESSION_BUDGET_CU" ]; then
  case "$PER_SESSION_BUDGET_CU" in
    ''|*[!0-9.]*|.*|*..*|.) echo "REFUSED: --per-session-budget-cu must be a positive number of CU" >&2; exit 2 ;;
    *) if [ "$(echo "$PER_SESSION_BUDGET_CU" | awk '{print ($1 > 0)}')" != "1" ]; then echo "REFUSED: --per-session-budget-cu must be a positive number of CU" >&2; exit 2; fi ;;
  esac
fi
if [ -n "$PROJECT_BUDGET_CU" ] && [ -n "$PER_SESSION_BUDGET_CU" ]; then
  if [ "$(echo "$PROJECT_BUDGET_CU $PER_SESSION_BUDGET_CU" | awk '{print ($2 > $1)}')" = "1" ]; then
    echo "REFUSED: --per-session-budget-cu must be <= --project-budget-cu (got per-session ${PER_SESSION_BUDGET_CU} CU > project ${PROJECT_BUDGET_CU} CU)" >&2; exit 2
  fi
fi
if [ -n "$BOOTSTRAP_MODE" ]; then
  case "$BOOTSTRAP_MODE" in
    bundled|legacy) ;;
    *) echo "REFUSED: --bootstrap-mode must be bundled or legacy" >&2; exit 2 ;;
  esac
fi
if [ -n "$KEEP_WARM_TTL" ]; then
  case "$KEEP_WARM_TTL" in
    ''|*[!0-9]*) echo "REFUSED: --keep-warm-ttl must be 0 or a number of seconds >= 60" >&2; exit 2 ;;
    0) ;;
    *) if [ "$KEEP_WARM_TTL" -lt 60 ] 2>/dev/null; then
         echo "REFUSED: --keep-warm-ttl must be 0 or 60..3600" >&2; exit 2
       elif [ "$KEEP_WARM_TTL" -gt 3600 ] 2>/dev/null; then
         # v0.4.0 M040-2 (REQ-07): clamp, never refuse at startup.
         echo "keep-warm-ttl requested: ${KEEP_WARM_TTL}s"
         echo "keep-warm-ttl cap: 3600s"
         echo "keep-warm-ttl effective: 3600s"
         KEEP_WARM_TTL=3600
       fi ;;
  esac
fi
if [ -n "$WARM_CLAIM_POLICY" ]; then
  case "$WARM_CLAIM_POLICY" in
    strict|attempt-anyway) ;;
    *) echo "REFUSED: --warm-claim-policy must be strict or attempt-anyway" >&2; exit 2 ;;
  esac
fi
# --run-id is required for a single run; the deliver loop derives a
# fresh id per attempt when none is given.
if [ "$DELIVER" -ne 1 ] && [ "$AUTO_RECOVER" -ne 1 ] && [ -z "$RUN_ID" ]; then echo "REFUSED: --run-id is required" >&2; exit 2; fi
if [ -z "$TASK_ID" ]; then echo "REFUSED: --production-task-id is required (the historical default is never reused silently)" >&2; exit 2; fi
# Resolve the production interpreter and its matching CLI. Gates above
# run first, so the refusal messages work with no venv present.
if [ -x "$REPO/.venv-colab-cli/bin/python" ]; then
  PY="$REPO/.venv-colab-cli/bin/python"
  export COLAB_CLI_PATH="$REPO/.venv-colab-cli/bin/colab"
elif [ -x "$REPO/.venv/bin/python" ]; then
  PY="$REPO/.venv/bin/python"
  export COLAB_CLI_PATH="$REPO/.venv/bin/colab"
else
  echo "REFUSED: no production venv python found (looked for $REPO/.venv-colab-cli/bin/python, then $REPO/.venv/bin/python). Install one with ./scripts/install_colab_cli.sh" >&2
  exit 2
fi
# Fast self-diagnosis: the controller needs all five control-plane
# modules in THIS interpreter (see h3_environment.CONTROL_PLANE_MODULES).
# verify_environment() gates on the same set before allocation; failing
# here names the missing module before any live call.
MISSING="$("$PY" -c "
import importlib.util
mods = ['google.auth', 'googleapiclient', 'requests', 'certifi', 'yaml']
missing = []
for m in mods:
    try:
        ok = importlib.util.find_spec(m) is not None
    except Exception:
        ok = False
    if not ok:
        missing.append(m)
print(' '.join(missing))
" 2>/dev/null || echo IMPORT-CHECK-FAILED)"
if [ -n "$MISSING" ]; then
  if [ "$MISSING" = "IMPORT-CHECK-FAILED" ]; then
    echo "REFUSED: control-plane import check could not run under $PY" >&2
  else
    echo "REFUSED: control-plane modules missing in $PY: $MISSING. Reinstall with ./scripts/install_colab_cli.sh" >&2
  fi
  exit 2
fi
# v0.3.2 R6: disable the CLI's internal /tun/m/assign retries by
# default (the vendored CLI defaults to 3 internal retries, ~minutes
# of hidden waiting on a 503). With 0 the 503 returns to the
# controller at once, which fast-forwards G4 -> A100_HIGH_MEM within
# the same round. An operator may override by exporting
# COLAB_CLI_ASSIGN_RETRIES before invoking this script; the value is
# passed through untouched by h3_controller.run_cli.
export COLAB_CLI_ASSIGN_RETRIES="${COLAB_CLI_ASSIGN_RETRIES:-0}"
EXTRA=()
if [ "$AUTHORIZE_NEW_TASK" -eq 1 ]; then EXTRA+=(--authorize-new-task); fi
if [ "${#TASK_SPECS[@]}" -gt 0 ]; then
  for _spec in "${TASK_SPECS[@]}"; do EXTRA+=(--task-spec "$_spec"); done
elif [ -n "$BATCH_SPEC" ]; then EXTRA+=(--batch-spec "$BATCH_SPEC");
else EXTRA+=(--variant "$VARIANT"); fi
if [ -n "$RUN_ID" ]; then EXTRA+=(--run-id "$RUN_ID"); fi
if [ -n "$TASK_DEADLINE" ]; then EXTRA+=(--task-deadline-utc "$TASK_DEADLINE"); fi
if [ -n "$MAX_ATTEMPTS" ]; then EXTRA+=(--max-task-attempts "$MAX_ATTEMPTS"); fi
if [ "$RESTORE_LOCAL" -eq 1 ]; then EXTRA+=(--restore-local); fi
if [ "$NO_RESTORE_LOCAL" -eq 1 ]; then EXTRA+=(--no-restore-local); fi
if [ -n "$ALLOCATION_ROUNDS" ]; then EXTRA+=(--allocation-rounds "$ALLOCATION_ROUNDS"); fi
if [ -n "$BOOTSTRAP_MODE" ]; then EXTRA+=(--bootstrap-mode "$BOOTSTRAP_MODE"); fi
if [ -n "$KEEP_WARM_TTL" ]; then EXTRA+=(--keep-warm-ttl "$KEEP_WARM_TTL"); fi
if [ -n "$WARM_CLAIM_POLICY" ]; then EXTRA+=(--warm-claim-policy "$WARM_CLAIM_POLICY"); fi
if [ -n "$QUEUE_TIMEOUT_HOURS" ]; then EXTRA+=(--queue-timeout-hours "$QUEUE_TIMEOUT_HOURS"); fi
if [ -n "$QUEUE_DEADLINE" ]; then EXTRA+=(--queue-deadline-utc "$QUEUE_DEADLINE"); fi
if [ -n "$WAVE_COOLDOWN_SEC" ]; then EXTRA+=(--wave-cooldown-sec "$WAVE_COOLDOWN_SEC"); fi
if [ -n "$PROJECT_BUDGET_CU" ]; then EXTRA+=(--project-budget-cu "$PROJECT_BUDGET_CU"); fi
if [ -n "$PER_SESSION_BUDGET_CU" ]; then EXTRA+=(--per-session-budget-cu "$PER_SESSION_BUDGET_CU"); fi
if [ "$DELIVER" -eq 1 ]; then
  exec "$PY" h3_controller.py deliver --execute --confirm-gpu --authorize-task-gpu --allow-g4 --allow-a100-highmem --fresh-inference --production-task-id "$TASK_ID" "${EXTRA[@]}"
fi
if [ "$AUTO_RECOVER" -eq 1 ]; then EXTRA+=(--auto-recover); fi
exec "$PY" h3_controller.py run --execute --confirm-gpu --authorize-task-gpu --allow-g4 --allow-a100-highmem --fresh-inference --production-task-id "$TASK_ID" "${EXTRA[@]}"

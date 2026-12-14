#!/usr/bin/env bash
# ensure_queue_alive.sh — VM-restart-resilient idempotent queue self-heal
# guardian (v0.4.2 M042-5).
#
# A VM restart kills the controller mid-queue; the queue state file
# (model_cache/h3_queue_state_<task>.json) survives, but nothing
# re-enters the queue until an operator re-runs the deliver command.
# This script is the re-entry: it inspects every queue state and, only
# for a queue that is still `queueing`, not past its queue_deadline_utc,
# and whose TaskLock is NOT held by an active controller process,
# background-launches the same deliver command (rebuilt from the
# state's persisted `reentry` block — public scheduling parameters
# only, never a token or secret, never --authorize-new-task, never
# --run-id) and appends to logs/queue_guardian_<task_id>.log.
#
# Usage:
#   ./scripts/ensure_queue_alive.sh --check [--production-task-id TASK_ID]
#   ./scripts/ensure_queue_alive.sh --pause <production_task_id>
#   ./scripts/ensure_queue_alive.sh --unpause <production_task_id>
#
# --check outcomes (all 0-CU; this script never creates a GPU session
# itself, it only relaunches the operator's own deliver command):
#   queueing + deadline in the future (or unbounded) + lock free
#       -> relaunch in the background, log it, exit 0
#   delivered / paused / queue_timeout / failed / awaiting_archive,
#   lock still held,
#   deadline past, or no reentry parameters -> silent return 0
# --pause atomically sets the queue status to "paused": after a manual
# SIGTERM pause the guardian never relaunches that task until
# --unpause restores it to "queueing".
#
# Standard hookup (documented in docs/runbooks/production-run.md):
#   */5 * * * * /path/to/repo/scripts/ensure_queue_alive.sh --check >> /path/to/repo/logs/queue_guardian_cron.log 2>&1
#   @reboot sleep 60 && /path/to/repo/scripts/ensure_queue_alive.sh --check >> /path/to/repo/logs/queue_guardian_cron.log 2>&1
# NOTE: no live cron is mounted by this task — the hookup above is a
# documented example only; the operator mounts it explicitly.
#
# Test hooks (environment only, never used in production):
#   H3_GUARDIAN_ROOT    overrides the repo root (default: this script's parent)
#   H3_GUARDIAN_WRAPPER overrides the wrapper script (default: scripts/run_h3_task.sh)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="${H3_GUARDIAN_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
WRAPPER="${H3_GUARDIAN_WRAPPER:-$REPO/scripts/run_h3_task.sh}"

usage() {
  echo "Usage: $0 --check [--production-task-id TASK_ID]" >&2
  echo "       $0 --pause <production_task_id>" >&2
  echo "       $0 --unpause <production_task_id>" >&2
  exit 2
}

if [ $# -lt 1 ]; then usage; fi
case "$1" in
  --check|--pause|--unpause) ACTION="$1"; shift ;;
  -h|--help) usage ;;
  *) echo "unknown action: $1" >&2; usage ;;
esac

TASK_FILTER=""
if [ "$ACTION" = "--check" ]; then
  while [ $# -gt 0 ]; do
    case "$1" in
      --production-task-id) [ $# -ge 2 ] || usage; TASK_FILTER="$2"; shift 2 ;;
      *) echo "unknown argument: $1" >&2; usage ;;
    esac
  done
else
  [ $# -eq 1 ] || usage
  TASK_FILTER="$1"
fi

export H3_GUARDIAN_REPO="$REPO"
export H3_GUARDIAN_WRAPPER="$WRAPPER"
export H3_GUARDIAN_ACTION="$ACTION"
export H3_GUARDIAN_TASK="$TASK_FILTER"

python3 - <<'PYEOF'
import datetime
import fcntl
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

REPO = Path(os.environ["H3_GUARDIAN_REPO"])
WRAPPER = os.environ["H3_GUARDIAN_WRAPPER"]
ACTION = os.environ["H3_GUARDIAN_ACTION"]
TASK = os.environ.get("H3_GUARDIAN_TASK") or ""

sys.path.insert(0, str(REPO))
from h3_task_lock import _sanitise_task_id, task_lock_path  # noqa: E402


def _utc_now_iso():
    return datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


def _parse_deadline(value):
    try:
        return datetime.datetime.strptime(
            str(value), "%Y-%m-%dT%H:%M:%SZ").replace(
                tzinfo=datetime.timezone.utc)
    except (ValueError, TypeError):
        return None


def _state_path(task_id):
    return REPO / "model_cache" / (
        f"h3_queue_state_{_sanitise_task_id(task_id)}.json")


def _load_state(task_id):
    path = _state_path(task_id)
    if not path.is_file():
        return None, path
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None, path
    return data if isinstance(data, dict) else None, path


def _atomic_write_state(path, data):
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".h3_queue_guardian_",
                                    dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            json.dump(data, fp, sort_keys=True, indent=2)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_name, path)
        os.chmod(path, 0o600)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _lock_held(task_id):
    """True when another controller process holds this task's TaskLock.
    A missing lock file means free; the probe takes (and releases) a
    non-blocking exclusive flock, so it never blocks and never writes
    the lock file's contents."""
    path = task_lock_path(REPO, task_id)
    if not path.is_file():
        return False
    fd = os.open(path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(fd)
    return False


def _build_relaunch_cmd(task_id, reentry):
    """Rebuild the deliver command from the persisted reentry block.
    Returns the argv list, or None when the block is unusable (fail
    closed: never launch a malformed command). --authorize-new-task
    and --run-id are never rebuilt (see _queue_reentry_params)."""
    if not isinstance(reentry, dict):
        return None
    if reentry.get("production_task_id") not in (task_id, None):
        return None
    cmd = [WRAPPER, "--confirm-live", "--deliver",
           "--production-task-id", task_id]
    specs = reentry.get("task_spec")
    batch_spec = reentry.get("batch_spec")
    if specs and batch_spec:
        return None
    if specs:
        if not isinstance(specs, list) or not specs \
                or not all(isinstance(s, str) and s for s in specs):
            return None
        for spec in specs:
            cmd += ["--task-spec", spec]
    elif batch_spec:
        if not isinstance(batch_spec, str) or not batch_spec:
            return None
        cmd += ["--batch-spec", batch_spec]
    else:
        return None
    for flag in ("max_task_attempts", "task_deadline_utc",
                 "queue_timeout_hours", "queue_deadline_utc",
                 "wave_cooldown_sec", "allocation_rounds",
                 "bootstrap_mode", "keep_warm_ttl", "warm_claim_policy",
                 "project_budget_cu", "per_session_budget_cu"):
        value = reentry.get(flag)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(
                value, (int, float, str)):
            return None
        cmd += [f"--{flag.replace('_', '-')}", str(value)]
    if reentry.get("restore_local") is True:
        cmd.append("--restore-local")
    if reentry.get("no_restore_local") is True:
        cmd.append("--no-restore-local")
    return cmd


def _check_one(task_id):
    state, path = _load_state(task_id)
    if state is None:
        return f"skip {task_id}: no readable queue state"
    if state.get("status") != "queueing":
        return (f"skip {task_id}: status "
                f"{state.get('status')!r} is not queueing")
    deadline = state.get("queue_deadline_utc") or (
        state.get("reentry") or {}).get("queue_deadline_utc")
    if deadline:
        parsed = _parse_deadline(deadline)
        if parsed is None:
            return f"skip {task_id}: unparseable queue_deadline_utc"
        if datetime.datetime.now(datetime.timezone.utc) >= parsed:
            # v0.4.3 M043-4: an expired queueing queue is closed
            # atomically as queue_timeout (with one closure log
            # line), never relaunched and never left queueing.
            state["status"] = "queue_timeout"
            state["queue_deadline_utc"] = deadline
            reentry = dict(state.get("reentry") or {})
            reentry["queue_deadline_utc"] = deadline
            if reentry.get("queue_timeout_hours") != 0:
                reentry.pop("queue_timeout_hours", None)
            state["reentry"] = reentry
            state["updated_at_utc"] = _utc_now_iso()
            _atomic_write_state(path, state)
            logs_dir = REPO / "logs"
            logs_dir.mkdir(parents=True, exist_ok=True)
            log_path = logs_dir / (
                f"queue_guardian_{_sanitise_task_id(task_id)}.log")
            with open(log_path, "a", encoding="utf-8") as log_fp:
                log_fp.write(
                    f"{_utc_now_iso()} guardian queue_timeout: "
                    f"{task_id} deadline {deadline} reached; "
                    f"queue closed\n")
            return (f"queue_timeout {task_id}: queue deadline "
                    f"{deadline} reached; status closed")
    reentry = state.get("reentry")
    if not isinstance(reentry, dict) or not reentry:
        return f"skip {task_id}: no reentry parameters persisted"
    if _lock_held(task_id):
        return f"skip {task_id}: TaskLock held by an active controller"
    cmd = _build_relaunch_cmd(task_id, reentry)
    if cmd is None:
        return f"skip {task_id}: reentry parameters unusable"
    logs_dir = REPO / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"queue_guardian_{_sanitise_task_id(task_id)}.log"
    line = (f"{_utc_now_iso()} guardian relaunch: "
            f"{' '.join(shlex.quote(c) for c in cmd)}\n")
    with open(log_path, "a", encoding="utf-8") as log_fp:
        log_fp.write(line)
        log_fp.flush()
    log_fp = open(log_path, "ab")
    subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT,
                     stdin=subprocess.DEVNULL, start_new_session=True,
                     cwd=str(REPO))
    return f"relaunched {task_id} (log {log_path})"


def _set_status(task_id, status):
    state, path = _load_state(task_id)
    if state is None:
        print(f"no queue state for {task_id!r} ({path})", file=sys.stderr)
        return 2
    state["status"] = status
    state["updated_at_utc"] = _utc_now_iso()
    _atomic_write_state(path, state)
    print(f"{task_id}: queue status -> {status}")
    return 0


def main():
    if ACTION == "--check":
        if TASK:
            print(_check_one(TASK))
            return 0
        states = sorted(
            (REPO / "model_cache").glob("h3_queue_state_*.json")) \
            if (REPO / "model_cache").is_dir() else []
        if not states:
            print("no queue states found")
            return 0
        for path in states:
            task_id = path.name[len("h3_queue_state_"):-len(".json")]
            print(_check_one(task_id))
        return 0
    if ACTION == "--pause":
        return _set_status(TASK, "paused")
    if ACTION == "--unpause":
        state, _ = _load_state(TASK)
        if state is None:
            print(f"no queue state for {TASK!r}", file=sys.stderr)
            return 2
        if state.get("status") != "paused":
            print(f"refusing to unpause {TASK!r}: status is "
                  f"{state.get('status')!r}, not 'paused'",
                  file=sys.stderr)
            return 2
        return _set_status(TASK, "queueing")
    print(f"unknown action: {ACTION}", file=sys.stderr)
    return 2


raise SystemExit(main())
PYEOF

"""Muse adapter: natural-language task -> TaskSpec -> audited wrapper.

Stdlib + the existing production core only. The adapter does NOT:

- call bare ``colab new`` to create a GPU;
- rewrite the H3 worker;
- implement a second GPU budget ledger;
- implement a second Drive upload protocol;
- replace ``h3_shutdown_executor.py``;
- bypass the controller's production authorization checks.

Enforcement lives in ``scripts/run_h3_task.sh`` (refuses without
``--confirm-live``), in ``h3_controller.py`` (budget / authorization
gates), and in file permissions / ``scripts/manifest_policy.py`` —
not in a copied upstream hook file. See
``adapters/antigravity/COMPATIBILITY.md`` for the verified Muse
capability table.

Budget constants are read from ``h3_budget.py`` and asserted, never
redefined here: 30.00 CU per task, 25.00 CU per session, 0.75 CU
cleanup reserve, 14400 s maximum session lifetime.
"""
from __future__ import annotations

import datetime
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from h3_budget import (  # noqa: E402
    CLEANUP_RESERVE_CU,
    MAX_SESSION_SECONDS,
    PER_SESSION_BUDGET_CU,
    PROJECT_BUDGET_CU,
)
from h3_task_spec import TaskSpec, load_task_spec  # noqa: E402

from .paths import locate_task_spec_file  # noqa: E402
from .redact import redact_value  # noqa: E402

BUDGET_TASK_CU = PROJECT_BUDGET_CU
BUDGET_SESSION_CU = PER_SESSION_BUDGET_CU
BUDGET_CLEANUP_RESERVE_CU = CLEANUP_RESERVE_CU
BUDGET_MAX_SESSION_SECONDS = MAX_SESSION_SECONDS

# TASK-RELEASE-V032 R5: wrapper-parameter contract for the three
# v0.3.0 M1/M2/M4 options the adapter maps. The bounds are the
# controller's and the wrapper's, duplicated here as literals (same
# practice as assert_budget_constants): h3_controller
# resolve_allocation_rounds (1..N, or 0 / "unlimited" for continuous
# queueing — v0.4.0 M040-1 removed the old 1..5 cap),
# resolve_bootstrap_mode (bundled|legacy, default bundled),
# _validate_keep_warm_ttl (0 or 60..3600, larger values clamped by
# the controller — v0.4.0 M040-2 raised the cap from 900);
# scripts/run_h3_task.sh validates the identical ranges and refuses
# anything else. The adapter is stricter than the controller in two
# deliberate ways: it rejects bools (True == 1 in Python) and it
# never case-folds bootstrap_mode — "Bundled" is refused, not
# silently corrected. The same strictness applies to the v0.4.0
# M040-1 queue options: allocation_rounds accepts only an int or
# the exact string "unlimited", never "Unlimited" or "3".
# v0.4.0 M040-2: keep_warm_ttl has no adapter-side upper bound —
# any value >= 60 passes through and the controller clamps it to
# 3600 (or to the session's remaining lifetime); warm_claim_policy
# is strict|attempt-anyway (default attempt-anyway).
ALLOCATION_ROUNDS_MIN = 1
BOOTSTRAP_MODES = ("bundled", "legacy")
KEEP_WARM_TTL_OFF = 0
KEEP_WARM_TTL_MIN_SEC = 60
KEEP_WARM_TTL_MAX_SEC = 3600
WARM_CLAIM_POLICIES = ("strict", "attempt-anyway")
WARM_CLAIM_POLICY_DEFAULT = "attempt-anyway"
# v0.4.0 M040-1 queue options.
MAX_TASK_ATTEMPTS_MIN = 1
MAX_TASK_ATTEMPTS_MAX = 10
WAVE_COOLDOWN_MIN_SEC = 60
WAVE_COOLDOWN_MAX_SEC = 3600
WAVE_COOLDOWN_DEFAULT_SEC = 600
QUEUE_TIMEOUT_DEFAULT_HOURS = 24.0


def assert_budget_constants() -> dict:
    """Assert the production budget constants are unchanged.

    Returns the constants for status reports. Raises ``AssertionError``
    if any value drifted — a drift must be fixed in ``h3_budget.py``
    with its config mirrors, never papered over here.
    """
    assert PROJECT_BUDGET_CU == 30.0, f"task budget drifted: {PROJECT_BUDGET_CU!r}"
    assert PER_SESSION_BUDGET_CU == 25.0, (
        f"session budget drifted: {PER_SESSION_BUDGET_CU!r}"
    )
    assert CLEANUP_RESERVE_CU == 0.75, f"cleanup reserve drifted: {CLEANUP_RESERVE_CU!r}"
    assert MAX_SESSION_SECONDS == 14400, (
        f"max session seconds drifted: {MAX_SESSION_SECONDS!r}"
    )
    return {
        "project_budget_cu": PROJECT_BUDGET_CU,
        "per_session_budget_cu": PER_SESSION_BUDGET_CU,
        "cleanup_reserve_cu": CLEANUP_RESERVE_CU,
        "max_session_seconds": MAX_SESSION_SECONDS,
    }


@dataclass(frozen=True)
class Authorization:
    """An explicit, single-task authorization record.

    Every field maps to a managed wrapper parameter; nothing here
    invents a new authorization. ``confirm_live`` must be ``True``
    because the user explicitly approved THIS task — the adapter
    never defaults it to true, and ``to_wrapper_args()`` refuses
    without it.
    """

    production_task_id: str
    confirm_live: bool = False
    authorize_new_task: bool = False
    max_task_attempts: int = 2
    task_deadline_utc: str | None = None
    run_id: str | None = None
    # TASK-RELEASE-V032 R5: explicit v0.3.0 M1/M2/M4 wrapper options.
    # allocation_rounds None means "omit the flag": the controller
    # default applies (3 for deliver / --auto-recover, 1 for a raw
    # run). bootstrap_mode None likewise omits the flag (controller
    # default bundled). keep_warm_ttl defaults to 0 — the warm pool
    # is OFF unless a caller explicitly passes >= 60. A warm pool
    # costs CU while idle, so the adapter never defaults it on and
    # always maps the value explicitly (including 0) so the OFF state
    # is visible in the wrapper args, never an omission.
    # v0.4.0 M040-1: allocation_rounds also accepts 0 or the exact
    # string "unlimited" (continuous queueing — the old 1..5 cap is
    # gone); queue_timeout_hours None omits the flag (controller
    # default 24 h for deliver), 0 maps explicitly as the unbounded
    # queue; queue_deadline_utc None omits the flag; wave_cooldown_sec
    # None omits the flag (controller default 600 s).
    # v0.4.0 M040-2: keep_warm_ttl has no upper bound here — the
    # controller clamps anything above 3600 s (or above the session's
    # remaining lifetime) and logs requested / cap / effective.
    # task_spec_paths (extra --task-spec files beyond the one passed
    # to to_wrapper_args) and batch_spec (a --batch-spec file) select
    # multi-spec batch mode; they are mutually exclusive, and
    # batch_spec also excludes any --task-spec. warm_claim_policy
    # selects the warm-pool claim fee gate (default attempt-anyway).
    allocation_rounds: int | str | None = None
    bootstrap_mode: str | None = None
    keep_warm_ttl: int = KEEP_WARM_TTL_OFF
    queue_timeout_hours: float | int | None = None
    queue_deadline_utc: str | None = None
    wave_cooldown_sec: int | None = None
    # v0.4.2 M042-4.2: explicitly authorised budget caps. None omits the
    # flag (controller defaults 30.00 / 25.00 CU apply); a value maps
    # explicitly. Batch semantics: per-spec independent ledger cap
    # (project_budget_cu) + shared single-session cap
    # (per_session_budget_cu).
    project_budget_cu: float | None = None
    per_session_budget_cu: float | None = None
    task_spec_paths: tuple = ()
    batch_spec: str | None = None
    warm_claim_policy: str = WARM_CLAIM_POLICY_DEFAULT

    def __post_init__(self) -> None:
        if not isinstance(self.production_task_id, str) or not self.production_task_id.strip():
            raise ValueError("production_task_id is required (never reused silently)")
        if (isinstance(self.max_task_attempts, bool)
                or not isinstance(self.max_task_attempts, int)
                or not MAX_TASK_ATTEMPTS_MIN <= self.max_task_attempts <= MAX_TASK_ATTEMPTS_MAX):
            raise ValueError(
                "max_task_attempts must be an integer "
                f"{MAX_TASK_ATTEMPTS_MIN}..{MAX_TASK_ATTEMPTS_MAX}")
        if self.allocation_rounds is not None:
            if isinstance(self.allocation_rounds, bool):
                raise ValueError(
                    "allocation_rounds must be None, an integer >= 1, 0, "
                    "or the exact string 'unlimited'")
            if isinstance(self.allocation_rounds, str):
                if self.allocation_rounds != "unlimited":
                    raise ValueError(
                        "allocation_rounds must be None, an integer >= 1, "
                        "0, or the exact string 'unlimited', "
                        f"got {self.allocation_rounds!r}")
            elif not isinstance(self.allocation_rounds, int):
                raise ValueError(
                    "allocation_rounds must be None, an integer >= 1, 0, "
                    "or the exact string 'unlimited', "
                    f"got {self.allocation_rounds!r}")
            elif self.allocation_rounds < 0:
                raise ValueError(
                    "allocation_rounds must be None, an integer >= 1, 0, "
                    "or the exact string 'unlimited', "
                    f"got {self.allocation_rounds!r}")
        if self.bootstrap_mode is not None and self.bootstrap_mode not in BOOTSTRAP_MODES:
            raise ValueError(
                f"bootstrap_mode must be None or one of {BOOTSTRAP_MODES}, "
                f"got {self.bootstrap_mode!r}")
        if isinstance(self.keep_warm_ttl, bool) or not isinstance(self.keep_warm_ttl, int):
            raise ValueError(
                "keep_warm_ttl must be an integer: 0 (warm pool disabled) "
                f"or >= {KEEP_WARM_TTL_MIN_SEC} (the controller clamps "
                f"anything above {KEEP_WARM_TTL_MAX_SEC} seconds)")
        if not (self.keep_warm_ttl == KEEP_WARM_TTL_OFF
                or self.keep_warm_ttl >= KEEP_WARM_TTL_MIN_SEC):
            raise ValueError(
                "keep_warm_ttl must be 0 (warm pool disabled) or "
                f">= {KEEP_WARM_TTL_MIN_SEC} seconds, "
                f"got {self.keep_warm_ttl!r}")
        if self.queue_timeout_hours is not None:
            if (isinstance(self.queue_timeout_hours, bool)
                    or not isinstance(self.queue_timeout_hours, (int, float))):
                raise ValueError(
                    "queue_timeout_hours must be None or a number "
                    "(0 = queue without a time limit), "
                    f"got {self.queue_timeout_hours!r}")
            if (math.isnan(float(self.queue_timeout_hours))
                    or math.isinf(float(self.queue_timeout_hours))
                    or float(self.queue_timeout_hours) < 0):
                raise ValueError(
                    "queue_timeout_hours must be None or a number "
                    "(0 = queue without a time limit), "
                    f"got {self.queue_timeout_hours!r}")
        if self.queue_deadline_utc is not None:
            if not isinstance(self.queue_deadline_utc, str):
                raise ValueError(
                    "queue_deadline_utc must be None or a UTC timestamp "
                    "(YYYY-MM-DDTHH:MM:SSZ), "
                    f"got {self.queue_deadline_utc!r}")
            try:
                datetime.datetime.strptime(
                    self.queue_deadline_utc, "%Y-%m-%dT%H:%M:%SZ")
            except ValueError:
                raise ValueError(
                    "queue_deadline_utc must be None or a UTC timestamp "
                    "(YYYY-MM-DDTHH:MM:SSZ), "
                    f"got {self.queue_deadline_utc!r}") from None
        if self.wave_cooldown_sec is not None:
            if (isinstance(self.wave_cooldown_sec, bool)
                    or not isinstance(self.wave_cooldown_sec, int)
                    or not WAVE_COOLDOWN_MIN_SEC <= self.wave_cooldown_sec <= WAVE_COOLDOWN_MAX_SEC):
                raise ValueError(
                    "wave_cooldown_sec must be None or an integer "
                    f"{WAVE_COOLDOWN_MIN_SEC}..{WAVE_COOLDOWN_MAX_SEC}, "
                    f"got {self.wave_cooldown_sec!r}")
        # v0.4.2 M042-4.2: budget caps. None omits the flag; a value
        # must be a positive finite number (bool and non-numeric
        # rejected), and per_session must be <= project when both are
        # given. The controller re-checks both against the task
        # ledger as the final review.
        for _name in ("project_budget_cu", "per_session_budget_cu"):
            _value = getattr(self, _name)
            if _value is not None:
                if isinstance(_value, bool) \
                        or not isinstance(_value, (int, float)):
                    raise ValueError(
                        f"{_name} must be None or a positive number of CU, "
                        f"got {_value!r}")
                if (math.isnan(float(_value)) or math.isinf(float(_value))
                        or float(_value) <= 0):
                    raise ValueError(
                        f"{_name} must be None or a positive number of CU, "
                        f"got {_value!r}")
        if (self.project_budget_cu is not None
                and self.per_session_budget_cu is not None
                and float(self.per_session_budget_cu)
                > float(self.project_budget_cu)):
            raise ValueError(
                "per_session_budget_cu must be <= project_budget_cu, "
                f"got per-session {self.per_session_budget_cu!r} > "
                f"project {self.project_budget_cu!r}")
        # v0.4.0 M040-2: batch selection + warm-claim policy.
        if self.batch_spec is not None:
            if not isinstance(self.batch_spec, str) or not self.batch_spec.strip():
                raise ValueError(
                    "batch_spec must be None or a non-empty path, "
                    f"got {self.batch_spec!r}")
            if self.task_spec_paths:
                raise ValueError(
                    "batch_spec and task_spec_paths are mutually exclusive: "
                    "pass exactly one batch source")
        if not isinstance(self.task_spec_paths, tuple):
            raise ValueError(
                "task_spec_paths must be a tuple of task-spec paths, "
                f"got {self.task_spec_paths!r}")
        for extra in self.task_spec_paths:
            if not isinstance(extra, str) or not extra.strip():
                raise ValueError(
                    "task_spec_paths entries must be non-empty paths, "
                    f"got {extra!r}")
        if self.warm_claim_policy not in WARM_CLAIM_POLICIES:
            raise ValueError(
                f"warm_claim_policy must be one of {WARM_CLAIM_POLICIES}, "
                f"got {self.warm_claim_policy!r}")


def to_wrapper_args(auth: Authorization, task_spec_path: Path | str | None = None) -> list[str]:
    """Map an explicit authorization to ``scripts/run_h3_task.sh`` args.

    Refuses (raises) unless ``confirm_live`` is explicitly true. The
    wrapper itself re-checks every gate; this mapping adds no new
    permission and removes none.

    Batch mode (v0.4.0 M040-2): ``auth.batch_spec`` maps to a single
    --batch-spec (and then task_spec_path must be None); otherwise
    ``auth.task_spec_paths`` are extra --task-spec files beyond the
    ``task_spec_path`` argument, so the wrapper emits one --task-spec
    per spec in order.
    """
    if not auth.confirm_live:
        raise PermissionError(
            "REFUSED: live GPU run needs explicit user approval for this task "
            "(confirm_live=True); the adapter never auto-confirms"
        )
    if auth.batch_spec is not None:
        if task_spec_path is not None or auth.task_spec_paths:
            raise ValueError(
                "batch_spec excludes --task-spec: pass a batch file or "
                "task-spec files, not both")
        spec = locate_task_spec_file(auth.batch_spec)
        spec_flags = ["--batch-spec", str(spec)]
    else:
        if task_spec_path is None:
            raise ValueError("task_spec_path is required without batch_spec")
        spec = locate_task_spec_file(task_spec_path)
        spec_flags = ["--task-spec", str(spec)]
        for extra in auth.task_spec_paths:
            spec_flags += ["--task-spec", str(locate_task_spec_file(extra))]
    args = [
        "--confirm-live",
        "--production-task-id",
        auth.production_task_id,
        *spec_flags,
        "--deliver",
        "--max-task-attempts",
        str(auth.max_task_attempts),
    ]
    if auth.authorize_new_task:
        args.append("--authorize-new-task")
    if auth.task_deadline_utc:
        args += ["--task-deadline-utc", auth.task_deadline_utc]
    if auth.run_id:
        args += ["--run-id", auth.run_id]
    # TASK-RELEASE-V032 R5: explicit M1/M2/M4 options. None omits the
    # flag (controller default applies); keep_warm_ttl always maps,
    # including the 0 default, so OFF is explicit in the args.
    # v0.4.0 M040-1: the queue options map the same way. None omits
    # the flag (controller defaults: queue 24 h, cooldown 600 s);
    # queue_timeout_hours 0 maps explicitly as the unbounded queue.
    # v0.4.0 M040-2: warm_claim_policy always maps explicitly
    # (default attempt-anyway), so the claim gate in force is visible
    # in the args, never an omission.
    if auth.allocation_rounds is not None:
        args += ["--allocation-rounds", str(auth.allocation_rounds)]
    if auth.bootstrap_mode is not None:
        args += ["--bootstrap-mode", auth.bootstrap_mode]
    args += ["--keep-warm-ttl", str(auth.keep_warm_ttl)]
    args += ["--warm-claim-policy", auth.warm_claim_policy]
    if auth.queue_timeout_hours is not None:
        args += ["--queue-timeout-hours", str(auth.queue_timeout_hours)]
    if auth.queue_deadline_utc is not None:
        args += ["--queue-deadline-utc", auth.queue_deadline_utc]
    if auth.wave_cooldown_sec is not None:
        args += ["--wave-cooldown-sec", str(auth.wave_cooldown_sec)]
    # v0.4.2 M042-4.2: budget caps. None omits the flag (controller
    # defaults 30.00 / 25.00 CU apply); a value maps explicitly.
    if auth.project_budget_cu is not None:
        args += ["--project-budget-cu", str(auth.project_budget_cu)]
    if auth.per_session_budget_cu is not None:
        args += ["--per-session-budget-cu", str(auth.per_session_budget_cu)]
    return args


def build_task_spec(spec_dict: dict) -> TaskSpec:
    """Build a validated TaskSpec from explicit structured fields.

    Natural-language input from the user is accepted ONLY as the
    ``prompt`` (or ``shots``) string inside *spec_dict*; every other
    field (refs, seed, dimensions, frames) must be supplied explicitly
    and is validated fail-closed by ``TaskSpec.from_dict``. Unknown
    keys, a missing ref_image_1, a missing seed, or a frame count
    violating the MiniMax rule all raise ``ValueError`` here, at 0 CU.
    """
    if not isinstance(spec_dict, dict):
        raise ValueError("spec must be a JSON object (dict)")
    return TaskSpec.from_dict(spec_dict)


def load_validated_task_spec(path: Path | str) -> TaskSpec:
    """Load and validate a task-spec file through the production loader."""
    return load_task_spec(locate_task_spec_file(path))


def _parse_manifest_time(data: dict):
    """Reliable time for one manifest: (datetime|None, source).

    The only reliable times are ISO-8601 UTC timestamps inside the
    manifest itself — ``updated_at_utc`` (most recent activity) first,
    then ``created_at_utc``. File mtime is NOT reliable (copies and
    restores change it) and is never used: a manifest with no
    parseable timestamp sorts after every timestamped one and is
    flagged ``time_source="none"``.
    """
    import datetime

    for field in ("updated_at_utc", "created_at_utc"):
        raw = data.get(field)
        if not isinstance(raw, str) or not raw.strip():
            continue
        text = raw.strip()
        try:
            parsed = datetime.datetime.fromisoformat(
                text[:-1] + "+00:00" if text.endswith("Z") else text
            )
        except ValueError:
            continue
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=datetime.timezone.utc)
        return parsed.astimezone(datetime.timezone.utc), field
    return None, "none"


def check_existing_task_state(
    production_task_id: str,
    search_roots: list[Path | str] | None = None,
) -> dict:
    """Read-only restart check: find existing state for a task id.

    Scans ``model_cache/run_manifests/*.json`` under the given roots
    (repo checkout and/or production directory) for manifests whose
    ``production_task_id`` or ``task_id`` matches. Returns what was
    found; launches nothing, resumes nothing, creates no GPU, and
    never reads credential, ledger-balance, or log contents — only
    manifest identity fields (run_id, task id, status, output name).

    The result is tri-state (``state``):

    - ``FOUND`` — at least one matching manifest. Callers must
      present the newest found state to the user before any new
      attempt is authorized.
    - ``CONFIRMED_ABSENT`` — every search root was read cleanly and
      no manifest matches. Only this state allows a new GPU request
      to be considered (still only with explicit user approval).
    - ``UNKNOWN`` — absence cannot be confirmed: no valid search
      root was supplied, a root could not be read, a manifest file
      could not be read or parsed, or coverage was otherwise
      incomplete. ``allow_new_gpu_request`` is False: nothing may
      request a new GPU on the basis of this check until the
      coverage problem is resolved.

    With several matching manifests they are sorted newest-first by
    reliable time (``updated_at_utc``, else ``created_at_utc`` from
    the manifest content); manifests with no parseable timestamp sort
    last, flagged ``time_source="none"``.
    """
    if not production_task_id or not str(production_task_id).strip():
        raise ValueError("production_task_id is required for a restart check")
    roots = [Path(r) for r in (search_roots or [])]
    found: list[dict] = []
    coverage: list[dict] = []
    problems: list[str] = []
    if not roots:
        problems.append(
            "no search roots provided: no directory was searched, so "
            "absence cannot be confirmed"
        )
    for root in roots:
        if not root.is_dir():
            coverage.append(
                {"root": str(root), "status": "unusable",
                 "manifests_read": 0}
            )
            problems.append(f"search root is not a readable directory: {root}")
            continue
        manifest_dir = root / "model_cache" / "run_manifests"
        if manifest_dir.exists() and not manifest_dir.is_dir():
            coverage.append(
                {"root": str(root), "status": "unusable",
                 "manifests_read": 0}
            )
            problems.append(
                f"manifest path is not a directory: {manifest_dir}"
            )
            continue
        if not manifest_dir.is_dir():
            coverage.append(
                {"root": str(root), "status": "no_manifest_dir",
                 "manifests_read": 0}
            )
            continue
        read = 0
        for manifest_path in sorted(manifest_dir.glob("*.json")):
            try:
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (ValueError, OSError) as exc:
                problems.append(
                    f"unreadable manifest {manifest_path.name}: {exc}"
                )
                continue
            if not isinstance(data, dict):
                problems.append(
                    f"manifest is not a JSON object: {manifest_path.name}"
                )
                continue
            read += 1
            task_id = data.get("production_task_id") or data.get("task_id")
            if task_id != production_task_id:
                continue
            sort_time, time_source = _parse_manifest_time(data)
            found.append(
                {
                    "run_id": data.get("run_id"),
                    "production_task_id": task_id,
                    "status": data.get("status"),
                    "manifest": manifest_path.name,
                    "sort_time": (
                        sort_time.strftime("%Y-%m-%dT%H:%M:%SZ")
                        if sort_time is not None else None
                    ),
                    "time_source": time_source,
                }
            )
        coverage.append(
            {"root": str(root), "status": "searched", "manifests_read": read}
        )
    # Newest first by reliable time; untimestamped manifests last,
    # in filename order (deterministic either way).
    timed = sorted(
        (m for m in found if m["sort_time"] is not None),
        key=lambda m: m["manifest"],
    )
    timed.sort(key=lambda m: m["sort_time"], reverse=True)
    untimed = sorted(
        (m for m in found if m["sort_time"] is None),
        key=lambda m: m["manifest"],
    )
    found = timed + untimed
    if found:
        state = "FOUND"
        action = (
            "review the newest manifest with the user before authorizing "
            "any new attempt; never auto-resume a GPU session"
        )
    elif problems:
        state = "UNKNOWN"
        action = (
            "state is UNKNOWN — do NOT request a new GPU on the basis "
            "of this check; resolve first: " + "; ".join(problems)
        )
    else:
        state = "CONFIRMED_ABSENT"
        action = (
            "no existing state found for this task id (all search roots "
            "read clean); a new attempt still needs explicit user approval"
        )
    return {
        "production_task_id": production_task_id,
        "state": state,
        "manifests_found": len(found),
        "manifests": found,
        "coverage": coverage,
        "problems": problems,
        "allow_new_gpu_request": state == "CONFIRMED_ABSENT",
        "action": action,
    }


def status_report(
    *,
    production_task_id: str,
    run_id: str | None,
    budget: dict | None = None,
    mp4_drive_file: str | None = None,
    shutdown: dict | None = None,
    note: str = "",
) -> dict:
    """Build a redacted status report for a Muse conversation message.

    Contains only identifiers and outcomes: budget constants, run id,
    delivered MP4 reference, and shutdown result. The whole report is
    deep-redacted (``redact_value``): credential-shaped substrings
    anywhere — in the note, in nested ``shutdown`` / ``budget``
    dicts, in lists — are replaced, and any value under a
    credential-named key is replaced wholesale. No raw log text is
    ever embedded. ``token_id`` values stay visible by design (they
    are truncated hashes, not tokens).
    """
    report = {
        "production_task_id": production_task_id,
        "run_id": run_id,
        "budget": budget if budget is not None else assert_budget_constants(),
        "mp4_drive_file": mp4_drive_file,
        "shutdown": shutdown,
        "note": note,
    }
    return redact_value(report)


# Backwards-compatible alias used by early drafts of the adapter docs.
check_restart_state = check_existing_task_state

__all__ = [
    "ALLOCATION_ROUNDS_MIN",
    "Authorization",
    "BOOTSTRAP_MODES",
    "BUDGET_CLEANUP_RESERVE_CU",
    "BUDGET_MAX_SESSION_SECONDS",
    "BUDGET_SESSION_CU",
    "BUDGET_TASK_CU",
    "KEEP_WARM_TTL_MAX_SEC",
    "KEEP_WARM_TTL_MIN_SEC",
    "KEEP_WARM_TTL_OFF",
    "WARM_CLAIM_POLICIES",
    "WARM_CLAIM_POLICY_DEFAULT",
    "MAX_TASK_ATTEMPTS_MAX",
    "MAX_TASK_ATTEMPTS_MIN",
    "QUEUE_TIMEOUT_DEFAULT_HOURS",
    "WAVE_COOLDOWN_DEFAULT_SEC",
    "WAVE_COOLDOWN_MAX_SEC",
    "WAVE_COOLDOWN_MIN_SEC",
    "assert_budget_constants",
    "build_task_spec",
    "check_existing_task_state",
    "check_restart_state",
    "load_validated_task_spec",
    "status_report",
    "to_wrapper_args",
]

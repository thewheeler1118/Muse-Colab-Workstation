"""Muse -> official colab CLI -> H3 G4/A100 orchestration.

GPU DISABLED unless explicit flags. One TaskSpec `run` per invocation
(--task-spec <spec.json>; --variant A|B is only the built-in fixture
adapter that builds the equivalent spec). Tasks share one persistent
per-task 30 CU ledger
(model_cache/h3_production_budget_<production_task_id>.json).
The pre-2026-11-11-08:25 ledger (model_cache/h3_production_budget_30cu.json)
is archived read-only and never written again.

Historical constants HIST_REMAIN=11.45 / HARD_STOP=153.82 are audit history
only and are NEVER used as a budget gate in this file. The live gate is
h3_budget.py: PROJECT_BUDGET_CU=30.0, PER_SESSION_BUDGET_CU=25.0 (the
defaults; an explicitly authorised task may carry other caps on its own
ledger, v0.4.0 M040-3).
"""
from __future__ import annotations

import argparse
import datetime
import functools
import json
import math
import os
import random
import shutil
import ssl
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import uuid
from pathlib import Path

from h3_budget import (
    PROJECT_BUDGET_CU,
    PER_SESSION_BUDGET_CU,
    CLEANUP_RESERVE_CU,
    MAX_SESSION_SECONDS,
    DEFAULT_PRODUCTION_TASK_ID,
    GPU_CHOICES,
    GPU_ATTEMPT_PLAN,
    initial_session_wall_seconds,
    ledger_path_for_task,
    effective_hard_stop_cu,
    allocation_command,
    choose_gpu_candidate,
    classify_allocation_error,
    classify_allocation_failure,
    classify_wrapped_allocation_error,
    compute_backoff_delay,
    estimate_unbilled_cu,
    effective_balance_cu,
    extract_http_status,
    is_capacity_failure,
    is_transient_transport_error,
    load_or_create_budget_ledger,
    parse_gpu_probe_output,
    parse_task_deadline,
    parse_usage_text,
    read_live_usage,
    reconcile_budget,
    remaining_project_cu,
    allowed_runtime_seconds,
)
from h3_mount_timeline import (
    build_mount_timeline,
    read_history_events,
    summarize_timeline,
)
from h3_contract import (
    validate_model_cache_manifest,
    validate_poster,
    MODEL_HF_REVISION,
    POSTER_SHA256,
    POSTER_DRIVE_ID,
    STORY_DRIVE_ID,
)
from h3_task_spec import (
    TaskSpec,
    load_task_spec,
    task_spec_for_variant,
    validate_ref_image_file,
)
from auth_support import resolve_colab_executable, audit_user_adc_file
from h3_environment import verify_environment

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "reference_v2"))
from colab_manager import parse_usage_output, parse_sessions_output, redact_sensitive_text

RUNS = ROOT / "logs"
REMOTE = "/content/muse_h3"
OUTPUT_ROOT = ROOT / "output"
# Per-task ledger (user budget rule 2026-11-11 09:12: one independent 30 CU
# ledger per explicitly started production task). main() rebinds this from
# --production-task-id; the default is the current task h3-ab-20261111.
PRODUCTION_TASK_ID = DEFAULT_PRODUCTION_TASK_ID
LEDGER_PATH = ledger_path_for_task(ROOT, PRODUCTION_TASK_ID)
# Prior task's unbilled estimate for the current task (CU). Fixed at the
# new ledger's creation and stored on it; the CLI default only matters
# when the ledger file does not exist yet.
PRIOR_TASK_UNBILLED_RESERVE_CU = 0.14
_COLAB_AUTH = "adc"
# Historical audit values only. Do not use as a gate.
HIST_START = 171.82
HIST_SPENT = 6.55
HARD_STOP = 153.82
HIST_REMAIN = 11.45
COMFY_REF_DEFAULT = "61e524bdba7a4e193b45c2697f1af83c1beb86d6"


def _comfyui_cache_task():
    """ComfyUI source-cache descriptor for the remote worker's task.json,
    from the local manifest built by h3_comfyui_cache.py. None when the
    cache has not been built: the worker then falls back to git clone."""
    manifest_path = ROOT / "model_cache" / "comfyui_source_manifest.json"
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text())
    return {
        "dir": "/content/drive/MyDrive/Muse-H3-ComfyUI-Source",
        "archive": manifest["archive_name"],
        "sha256": manifest["sha256"],
        "commit": manifest["commit"],
    }


def _comfyui_download_task():
    """ComfyUI source-cache descriptor for the NONINTERACTIVE download
    path (TASK-006 P0-B): Drive file ids from the same local manifest
    _comfyui_cache_task reads, so the worker downloads the tarball
    instead of reading it from a mount. None when the cache manifest
    is missing or has no Drive ids: the worker then falls back to git
    clone, exactly as on the mount path."""
    manifest_path = ROOT / "model_cache" / "comfyui_source_manifest.json"
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text())
    files = manifest.get("drive_files") or {}
    archive = manifest.get("archive_name")
    entry = files.get(archive) if archive else None
    if not entry or not entry.get("id"):
        return None
    return {
        "file_id": entry["id"],
        "size": int(entry["size"]),
        "sha256": entry["sha256"],
        "archive": archive,
        "commit": manifest["commit"],
    }


def _wheelhouse_download_task():
    """Offline wheelhouse bundle descriptor for the NONINTERACTIVE
    download path (v0.2.0 F2): Drive file ids from the local
    wheelhouse manifest built by h3_comfyui_cache.py
    publish-wheelhouse, so the worker can download the bundle instead
    of installing from PyPI (worker-side install is F3). None when
    the wheelhouse manifest is missing or has no Drive ids: the
    worker then installs from PyPI exactly as before, and the
    drive_download block carries no ``wheelhouses`` key at all."""
    manifest_path = ROOT / "model_cache" / "comfyui_wheelhouse_manifest.json"
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text())
    files = manifest.get("drive_files") or {}
    archive = manifest.get("archive_name")
    entry = files.get(archive) if archive else None
    if not entry or not entry.get("id"):
        return None
    return {
        "file_id": entry["id"],
        "size": int(entry["size"]),
        "sha256": entry["sha256"],
        "archive": archive,
        "commit": manifest["commit"],
        "python_tag": manifest.get("python_tag"),
    }


# ---------------------------------------------------------------------------
# TASK-007: the generic task engine. One TaskSpec drives a run; --variant
# A|B is only the built-in fixture adapter. These helpers resolve the
# spec for every action and materialise its reference images as local
# files (verified against their SHA-256s) before any GPU exists.
# ---------------------------------------------------------------------------

def resolve_run_spec(args) -> TaskSpec:
    """Resolve the one TaskSpec for this invocation.

    --task-spec wins and must agree with --production-task-id when both
    are given; --task-spec and --variant together is an error. With no
    --task-spec, --variant A|B maps through the built-in fixture
    adapter bound to the repo poster. Neither given is an error (the
    caller decides whether a spec is required for its action).
    A previously resolved spec stashed on args._task_spec is reused.
    """
    cached = getattr(args, "_task_spec", None)
    if isinstance(cached, TaskSpec):
        return cached
    spec_paths = _task_spec_paths(args)
    variant = getattr(args, "variant", None)
    if spec_paths and variant:
        raise ValueError("--task-spec and --variant conflict; pass exactly one")
    if len(spec_paths) > 1:
        raise ValueError(
            f"--task-spec given {len(spec_paths)} times; resolve the batch "
            "with resolve_batch_specs (deliver) instead of a single spec")
    if spec_paths:
        spec = load_task_spec(spec_paths[0])
        task_id = getattr(args, "production_task_id", "") or PRODUCTION_TASK_ID
        if getattr(args, "production_task_id", "") and spec.task_id != task_id:
            raise ValueError(
                f"--task-spec task_id {spec.task_id!r} does not match "
                f"--production-task-id {task_id!r}")
        args._task_spec = spec
        return spec
    if variant in ("A", "B"):
        task_id = getattr(args, "production_task_id", "") or PRODUCTION_TASK_ID
        spec = task_spec_for_variant(variant, task_id, ROOT / "assets" / "original_poster.jpg")
        args._task_spec = spec
        return spec
    raise ValueError("--task-spec <spec.json> or --variant A|B is required")


def resolve_optional_spec(args):
    """Resolve a spec when one was given; None when neither --task-spec
    nor --variant was passed (the caller then runs its legacy path)."""
    if getattr(args, "task_spec", None) or getattr(args, "variant", None):
        return resolve_run_spec(args)
    return getattr(args, "_task_spec", None)


# ---------------------------------------------------------------------------
# v0.4.0 M040-2: native same-session multi-spec batch execution.
#
# A batch is 1+ TaskSpecs run under ONE GPU session: the first
# unfinished spec cold-starts the session (40 GB models into NVMe,
# ComfyUI with --highvram --disable-mmap), and every later spec is
# injected into the SAME session through the warm-stage2 dispatch
# (_dispatch_warm_stage2) — the mechanism warm-pool reuse already
# proves: the launcher reads a fresh task.json per job, so a second
# job in one session needs no new GPU, no ComfyUI restart and no
# watchdog restart. A single spec is a one-element batch, so the
# single-task path below is the batch path with N=1.
#
# Batch identity: --production-task-id names the BATCH (queue state,
# batch state and the session-level watchdog/lease records); each
# sub-task keeps its own task_id, its own 30.00 CU ledger and its own
# RunManifest, so no sub-task can spend another's budget.
# ---------------------------------------------------------------------------

BATCH_STATE_SCHEMA_VERSION = 1


def _task_spec_paths(args) -> list:
    """--task-spec paths as a list. argparse uses action="append"
    (a list), but programmatic callers still pass a single string;
    both spellings normalise here so resolve_run_spec and the batch
    resolver share one source of truth."""
    raw = getattr(args, "task_spec", None)
    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw]
    return list(raw)


def load_batch_spec(path) -> list[TaskSpec]:
    """Load a --batch-spec file: a JSON list whose items are either
    task-spec file paths (strings, resolved relative to the batch
    file's directory) or inline task-spec objects. Returns the
    validated TaskSpecs in file order. Any malformed item, missing
    file or invalid spec raises ValueError naming the file — at 0 CU,
    before any allocation."""
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"TaskSpec invalid: batch-spec file not found: {path}") from None
    except (OSError, ValueError) as e:
        raise ValueError(f"TaskSpec invalid: batch-spec file {path} is not readable JSON: {e}") from None
    if not isinstance(raw, list):
        raise ValueError(
            f"TaskSpec invalid: batch-spec {path} must be a JSON list of "
            "task-spec paths or inline task-spec objects")
    if not raw:
        raise ValueError(f"TaskSpec invalid: batch-spec {path} is an empty list")
    specs: list[TaskSpec] = []
    for i, item in enumerate(raw):
        try:
            if isinstance(item, str):
                spec_path = Path(item)
                if not spec_path.is_absolute():
                    spec_path = path.parent / spec_path
                specs.append(load_task_spec(spec_path))
            elif isinstance(item, dict):
                specs.append(TaskSpec.from_dict(item))
            else:
                raise ValueError(
                    f"TaskSpec invalid: batch-spec item {i} must be a "
                    f"task-spec path or an inline spec object, got "
                    f"{type(item).__name__}")
        except ValueError as e:
            raise ValueError(f"{e} (in batch-spec {path}, item {i})") from None
    return specs


def resolve_batch_specs(args) -> list[TaskSpec]:
    """Resolve the batch for this invocation: --batch-spec wins;
    otherwise every --task-spec path (repeatable); otherwise the
    --variant A|B fixture as a one-spec batch. Exactly one source
    must be given. Validates: non-empty, unique task_ids (a batch
    with two specs for the same task would share one ledger and one
    manifest namespace — refused upfront). A previously resolved
    batch stashed on args._batch_specs is reused."""
    cached = getattr(args, "_batch_specs", None)
    if isinstance(cached, list) and cached and all(isinstance(s, TaskSpec) for s in cached):
        return cached
    batch_path = getattr(args, "batch_spec", None)
    paths = _task_spec_paths(args)
    variant = getattr(args, "variant", None)
    sources = [bool(batch_path), bool(paths), bool(variant)]
    if sum(sources) != 1:
        raise ValueError(
            "--batch-spec, --task-spec or --variant is required for a batch "
            "(pass exactly one source; repeat --task-spec for several specs)")
    if batch_path:
        specs = load_batch_spec(batch_path)
    elif paths:
        specs = [load_task_spec(p) for p in paths]
    else:
        task_id = getattr(args, "production_task_id", "") or PRODUCTION_TASK_ID
        specs = [task_spec_for_variant(variant, task_id, ROOT / "assets" / "original_poster.jpg")]
    seen: dict[str, int] = {}
    for i, spec in enumerate(specs):
        if spec.task_id in seen:
            raise ValueError(
                f"batch has duplicate task_id {spec.task_id!r} "
                f"(specs {seen[spec.task_id]} and {i} share one ledger; "
                "give each spec its own task_id)")
        seen[spec.task_id] = i
    args._batch_specs = specs
    return specs


def preflight_batch_specs(args, specs: list[TaskSpec], drive=None) -> list[dict]:
    """0-CU deterministic preflight for EVERY spec in the batch, run
    BEFORE any GPU is allocated: schema (already proven by load),
    the static ComfyUI workflow check, and the reference-image gate
    (local refs: SHA-256 verified here; Drive refs: existence /
    not-trashed — their SHA-256 is verified at materialisation,
    still pre-GPU). The FIRST failing spec raises, naming it — the
    caller turns that into a deterministic_error verdict with zero
    allocations. Returns one summary dict per spec, in batch order."""
    summaries = []
    for spec in specs:
        try:
            validate_comfy_workflow(args.workflow_api, spec)
            refs = _check_task_spec_refs(spec, drive=drive)
        except Exception as e:  # noqa: BLE001 - the spec identity matters
            raise ValueError(
                f"batch preflight failed for task {spec.task_id!r} "
                f"(output {spec.output_prefix!r}): {e}") from e
        summaries.append({"task_id": spec.task_id,
                          "output_prefix": spec.output_prefix,
                          "refs": refs, "workflow": "ok"})
    return summaries


def batch_state_path(root: Path, batch_id: str) -> Path:
    """Durable per-batch state file (v0.4.0 M040-2): one JSON doc
    with every sub-task's status, so a VM restart re-entering the
    same command resumes the unfinished sub-tasks instead of
    redoing the finished ones."""
    from h3_task_lock import _sanitise_task_id

    return (Path(root) / "model_cache"
            / f"h3_batch_state_{_sanitise_task_id(batch_id)}.json")


def _load_batch_state(batch_id: str) -> dict | None:
    """Load the durable batch state for a batch id, or None. A
    missing file means "never started"; a corrupt / unreadable file
    also returns None (and records the fact) — a damaged state file
    must never block re-entry (same rule as the M040-1 queue state)."""
    path = batch_state_path(ROOT, batch_id)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001 - resume fresh, never block
        record({"event": "batch_state_unreadable", "batch_id": batch_id,
                "path": str(path), "error": str(e)[:200]})
        return None
    if not isinstance(data, dict):
        return None
    return data


def _save_batch_state(batch_id: str, state: dict) -> None:
    """Atomically persist the batch state (tmp file + os.replace,
    0600 — the same durability pattern as the run manifests and the
    M040-1 queue state)."""
    path = batch_state_path(ROOT, batch_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".h3_batch_state_", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            json.dump(state, fp, sort_keys=True, indent=2)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_name, path)
        os.chmod(path, 0o600)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _new_batch_state(batch_id: str, specs: list[TaskSpec]) -> dict:
    """Fresh batch state: every sub-task pending, in batch order."""
    return {
        "schema_version": BATCH_STATE_SCHEMA_VERSION,
        "batch_id": batch_id,
        "specs": [{"task_id": s.task_id, "output_prefix": s.output_prefix,
                   "status": "pending", "run_id": None}
                  for s in specs],
        "updated_at_utc": datetime.datetime.now(
            datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _batch_state_statuses(state: dict | None) -> dict[str, dict]:
    """{task_id: spec-state} for a loaded batch state, or {}."""
    if not isinstance(state, dict):
        return {}
    out = {}
    for entry in state.get("specs") or []:
        if isinstance(entry, dict) and entry.get("task_id"):
            out[entry["task_id"]] = entry
    return out


def _update_batch_state(batch_id: str, task_id: str, status: str,
                       run_id: str | None) -> None:
    """Best-effort per-spec batch state update (v0.4.0 M040-2). The
    state file is a resume aid, never a gate: a missing file is a
    no-op and any failure is recorded, never raised."""
    try:
        state = _load_batch_state(batch_id)
        if state is None:
            return
        for entry in state.get("specs", []):
            if entry.get("task_id") == task_id:
                entry["status"] = status
                entry["run_id"] = run_id
        state["updated_at_utc"] = datetime.datetime.now(
            datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        _save_batch_state(batch_id, state)
    except Exception as e:  # noqa: BLE001 - resume aid, never a gate
        try:
            record({"event": "batch_state_update_failed", "batch_id": batch_id,
                    "task_id": task_id, "error": str(e)[:200]})
        except Exception:  # noqa: BLE001 - never raise from bookkeeping
            pass


def _spec_from_manifest(manifest: dict):
    """Rebuild the TaskSpec a run started with, from its durable
    manifest (artifacts.task_spec, recorded at authorisation). Older
    manifests without one fall back to the A/B fixture adapter when
    their variant is A/B; anything else is None (callers then use the
    frozen A/B delivery shape)."""
    stored = (manifest.get("artifacts") or {}).get("task_spec")
    if isinstance(stored, dict):
        try:
            return TaskSpec.from_dict(stored)
        except ValueError:
            return None
    variant = manifest.get("variant")
    if variant in ("A", "B"):
        try:
            return task_spec_for_variant(
                variant, manifest.get("production_task_id", "legacy"),
                ROOT / "assets" / "original_poster.jpg")
        except ValueError:
            return None
    return None


def _download_drive_file(file_id: str, dest: Path, drive=None) -> Path:
    """Download one Drive file by id to dest (metadata + media read
    only, no writes to Drive). The caller verifies the SHA-256.
    `drive` is a dependency-injection hook for tests."""
    from drive_depot import drive_service

    svc = drive or drive_service()
    data = svc.files().get_media(fileId=file_id).execute()
    if not isinstance(data, (bytes, bytearray)):
        raise RuntimeError(f"Drive download for {file_id} did not return bytes")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(bytes(data))
    return dest


def _file_sha256(path: Path) -> str:
    """SHA-256 hex of a local file (v0.3.0 M4: warm-lease identity —
    the cache manifest's digest must match the lease's)."""
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_transient_network_error(exc: BaseException) -> bool:
    """True for retryable network/TLS failures only (v0.3.0 M3).

    Type-based: ConnectionError (reset/aborted/broken pipe, including
    http.client.RemoteDisconnected) and TimeoutError / ssl.SSLError.
    Message-based: the h3_budget transport classifier (ProxyError,
    SSL EOF, connection reset/refused, HTTP 411, ...) plus the TLS /
    timeout phrases from the upstream M3 spec. Auth, quota, permission
    and input errors are NOT transient and are never retried.
    """
    if isinstance(exc, (ConnectionError, TimeoutError, ssl.SSLError)):
        return True
    text = str(exc).lower()
    if any(x in text for x in ("401", "403", "invalid credentials",
                               "unauthorized", "permission denied", "forbidden")):
        return False
    if is_transient_transport_error(str(exc)):
        return True
    return any(x in text for x in (
        "tls eof", "ssl eof", "eof occurred in violation of protocol",
        "read timed out", "timed out", "connection reset",
        "remotedisconnected", "connection aborted", "connection broken",
    ))


def _call_with_transient_retry(fn, *, max_attempts: int = 5,
                               delays: tuple[float, ...] = (5, 10, 20, 30),
                               sleep_fn=None, on_retry=None):
    """Execute ``fn()`` with bounded backoff retries on transient
    network/TLS errors only (v0.3.0 M3). ``max_attempts`` counts the
    first try plus retries; ``delays`` is the sleep before each retry
    (the last delay repeats when attempts outrun the tuple). A fatal
    error raises on the first attempt; exhaustion raises the last
    error. ``sleep_fn`` / ``on_retry(attempt_num, delay, exc)`` are
    injectable for offline tests."""
    sleeper = sleep_fn if sleep_fn is not None else time.sleep
    attempts = max(1, int(max_attempts))
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - classification decides
            if attempt + 1 >= attempts or not _is_transient_network_error(exc):
                raise
            delay = delays[min(attempt, len(delays) - 1)] if delays else 0
            if on_retry is not None:
                try:
                    on_retry(attempt + 1, delay, exc)
                except Exception:
                    pass
            if delay > 0:
                sleeper(delay)
    raise RuntimeError("_call_with_transient_retry reached unreachable state")


def _materialize_ref_images(spec: TaskSpec, dest_dir: Path, drive=None) -> dict:
    """Make both reference images available as local files, verified
    against the spec SHA-256s, BEFORE any GPU exists.

    Local refs are validated in place and returned as-is. Drive refs
    are downloaded to dest_dir/ref_image_1.jpg (or _2.jpg) and verified
    right after download. Returns {"ref_image_1": Path,
    "ref_image_2": Path}; ref_image_2 reuses ref_image_1's file when
    the spec reuses it. Raises on any missing file or hash mismatch.
    """
    dest_dir = Path(dest_dir)
    out = {}
    for key, ref, fname in (
            ("ref_image_1", spec.ref_image_1, "ref_image_1.jpg"),
            ("ref_image_2", spec.effective_ref_image_2, "ref_image_2.jpg")):
        if ref.local_path is not None:
            validate_ref_image_file(ref.local_path, ref.sha256)
            out[key] = Path(ref.local_path)
        else:
            dest = dest_dir / fname
            _download_drive_file(ref.drive_file_id, dest, drive=drive)
            validate_ref_image_file(dest, ref.sha256)
            out[key] = dest
    return out


def _check_task_spec_refs(spec: TaskSpec, drive=None) -> str:
    """Preflight reference-image gate (0 CU): local refs must exist with
    matching SHA-256; Drive refs must exist and not be trashed (their
    SHA-256 cannot be proven from Drive metadata — it is verified when
    the file is materialised, still before any GPU). Returns a summary.
    """
    from drive_depot import drive_service

    parts = []
    for key, ref in (("ref_image_1", spec.ref_image_1),
                     ("ref_image_2", spec.effective_ref_image_2)):
        if ref.local_path is not None:
            validate_ref_image_file(ref.local_path, ref.sha256)
            parts.append(f"{key}=local:{Path(ref.local_path).name} sha256 ok")
        else:
            svc = drive or drive_service()
            meta = svc.files().get(
                fileId=ref.drive_file_id,
                fields="id,name,trashed,size").execute()
            if not meta or meta.get("trashed"):
                raise RuntimeError(f"{key}: Drive file {ref.drive_file_id} missing or trashed")
            parts.append(f"{key}=drive:{meta.get('name') or ref.drive_file_id} "
                         f"size={meta.get('size')} (sha256 verified at download, pre-GPU)")
    return "; ".join(parts)


def _build_drive_download_block(cache_manifest):
    """Build the drive_download task block from the server-verified
    model manifest (+ the ComfyUI download entry when present).
    The block carries Drive file ids, pinned sizes and SHA-256s only —
    never a token value. Raises when the manifest does not name
    exactly the four pinned model files."""
    manifest = json.loads(Path(cache_manifest).read_text())
    entries = manifest.get("files", [])
    from h3_contract import MODEL_FILES

    if {x.get("path") for x in entries} != set(MODEL_FILES):
        raise RuntimeError("drive_download needs exactly the four pinned model files")
    files = []
    for x in entries:
        if not x.get("drive_file_id") or not x.get("sha256"):
            raise RuntimeError("drive_download entry missing drive id/sha256: " + str(x.get("path")))
        files.append({"file_id": x["drive_file_id"], "path": x["path"],
                      "size": int(x["size"]), "sha256": x["sha256"],
                      "md5": x.get("server_md5")})
    probe_file = min(files, key=lambda f: f["size"])
    block = {
        "files": files,
        "comfyui": _comfyui_download_task(),
        "dest_dir": REMOTE + "/drive_downloads",
        "token_file": REMOTE + "/drive_token.json",
        "probe": {"file_id": probe_file["file_id"]},
    }
    # v0.2.0 F2: optional wheelhouse bundle. Absent when no wheelhouse
    # manifest exists (worker installs from PyPI as before); present
    # as a one-entry list when a bundle was published. The worker
    # ignores unknown keys until F3 teaches it to install from the
    # bundle, so adding the key never changes a run that has none.
    wheelhouse = _wheelhouse_download_task()
    if wheelhouse is not None:
        block["wheelhouses"] = [wheelhouse]
    return block


def verify_drive_download_preflight(args) -> dict:
    """Pre-GPU-allocation proof that the noninteractive download chain
    works: the download module imports, a read-only token mints from
    the user ADC, and that token can read Drive metadata for a pinned
    model file through the host's proven requests + certifi transport
    (TASK-007: the old stdlib-urllib metadata read can fail behind
    this VM's authenticated TLS-intercepting egress proxy; the remote
    worker keeps its urllib implementation). This proves the credential
    chain only; remote throughput is NOT proven here
    (TESTABLE_HYPOTHESIS) and is measured by the remote probe + the
    restore itself. Raises on any failure; nothing is allocated yet,
    so a refusal is clean."""
    import h3_drive_download
    import h3_drive_token
    from h3_drive_transport import build_token_drive_service

    if not hasattr(h3_drive_download, "DriveDownloader") \
            or not hasattr(h3_drive_download, "FileTokenProvider"):
        raise RuntimeError("h3_drive_download module is missing its download API")
    doc = h3_drive_token.mint_readonly_token()
    # Prove the minted token against the live Drive API with a metadata
    # GET only (no media bytes): a token that cannot read metadata
    # cannot download anything either.
    block = _build_drive_download_block(args.cache_manifest)
    service = build_token_drive_service(doc["access_token"])
    meta = service.files().get(
        fileId=block["files"][0]["file_id"],
        fields="id,name,size,md5Checksum",
        supportsAllDrives=True).execute()
    if str(meta.get("size", "")) != str(block["files"][0]["size"]):
        raise RuntimeError("preflight metadata size mismatch for probe file")
    record({"event": "drive_download_preflight_ok",
            "run_id": getattr(args, "run_id", ""),
            "token_id": doc["token_id"],
            "probe_file_id": block["files"][0]["file_id"]})
    return {"preflight": "ok", "token_id": doc["token_id"],
            "probe_file_id": block["files"][0]["file_id"]}


def verify_drive_file_token_archive() -> dict:
    """Pre-GPU-allocation proof for the worker's upload direction
    (TASK-007, TASK-006 P1-A): mint the least-privilege drive.file
    token and prove it can see the archive root the controller
    pre-creates with the full-scope service. Metadata GET only — zero
    writes, no throwaway files. A token that cannot see the folder
    cannot upload into it, which refutes the P1-A drive.file
    hypothesis; that must fail preflight (0 CU), never the run. When
    the archive root does not exist yet the probe is deferred to
    bootstrap (which creates it) instead of failing. Raises on any
    other failure. Returns token_id + folder evidence, never a token
    value."""
    import h3_drive_token
    from drive_depot import drive_service, list_named
    from h3_drive_transport import build_token_drive_service

    file_doc = h3_drive_token.mint_file_token()
    service = drive_service()
    found = list_named(service, "root", "Muse-H3-Video-Outputs")
    if not found:
        return {"token_id": file_doc["token_id"], "archive_folder": None,
                "note": "archive root not yet created; visibility probe "
                        "deferred to bootstrap (the folder is created "
                        "there with the full-scope service)"}
    folder_id = found[0]["id"]
    token_service = build_token_drive_service(file_doc["access_token"])
    meta = token_service.files().get(
        fileId=folder_id, fields="id,name",
        supportsAllDrives=True).execute()
    if meta.get("id") != folder_id:
        raise RuntimeError(
            "drive.file token cannot see the archive folder " + str(folder_id))
    record({"event": "drive_file_token_archive_ok",
            "token_id": file_doc["token_id"],
            "archive_folder": folder_id})
    return {"token_id": file_doc["token_id"], "archive_folder": folder_id,
            "archive_folder_name": meta.get("name")}


def _upload_drive_token(session: str, run_dir, token_doc: dict, remote_name: str) -> dict:
    """Write a token document to a local 0600 file and upload it to
    the remote workdir. Returns {"token_id", "remote_path"}. The token
    value is never logged or returned in the record (only token_id)."""
    import h3_drive_token

    local_path = h3_drive_token.write_token_file(run_dir / remote_name, token_doc)
    run_cli(["upload", "-s", session, str(local_path), REMOTE + "/" + remote_name], timeout=120)
    return {"token_id": token_doc["token_id"], "remote_path": REMOTE + "/" + remote_name}


def _mint_drive_token_doc(mint_fn=None) -> dict:
    """Mint a short-lived Drive token document (no upload).

    The bundled bootstrap (v0.3.0 M2) delivers tokens inside the
    Stage-1 tar instead of uploading them one by one, so minting is a
    separate seam from uploading. The chain harness stubs this the same
    way it stubs _mint_and_upload_drive_token. The token value is never
    logged; only token_id may appear in diagnostics.
    """
    import h3_drive_token

    mint = mint_fn or h3_drive_token.mint_readonly_token
    return mint()


def _mint_and_upload_drive_token(session: str, run_dir, remote_name: str, mint_fn=None) -> dict:
    """Mint a fresh token and upload it as a 0600 file.
    One helper so the token branches have a single boundary (the
    chain harnesses stub this, like mount_drive); the real mint +
    upload are covered by tests/test_drive_download.py. `mint_fn`
    selects the scope: read-only by default, `mint_file_token` for
    the P1-A worker upload token (TASK-006 P1-A)."""
    return _upload_drive_token(session, run_dir, _mint_drive_token_doc(mint_fn), remote_name)


# v0.3.0 M2: bundled bootstrap modes. `bundled` (default) uploads the
# Stage-1 / Stage-2 tars; `legacy` keeps the current one-file-at-a-time
# uploads. Bundled applies to the noninteractive download source only;
# the mount source always uses legacy (it needs the interactive mount).
BOOTSTRAP_MODES = ("bundled", "legacy")
BOOTSTRAP_MODE_DEFAULT = "bundled"


def resolve_bootstrap_mode(args) -> str:
    """Resolve --bootstrap-mode for one run (v0.3.0 M2)."""
    raw = getattr(args, "bootstrap_mode", None) or BOOTSTRAP_MODE_DEFAULT
    mode = str(raw).strip().lower()
    if mode not in BOOTSTRAP_MODES:
        raise ValueError(f"--bootstrap-mode must be one of {BOOTSTRAP_MODES}, got {raw!r}")
    return mode


def build_bootstrap_tar(tar_path, entries, forbidden=frozenset()) -> Path:
    """Build a deterministic Stage-1/Stage-2 bootstrap tar.gz (v0.3.0 M2).

    ``entries`` is a list of ``(local_path, arcname, mode_or_None)``
    (mode defaults to 0o644; token files pass 0o600). The archive is
    deterministic (mtime=0, uid/gid=0, empty uname/gname) so a rebuild
    of the same inputs is byte-identical. Fail-closed: an absolute
    arcname, a ``..`` component, or a forbidden arcname (Stage 1
    refuses ``h3_remote_worker.py``) raises before anything is written.
    Never logs entry contents — token bytes pass through here.
    """
    tar_path = Path(tar_path)
    for _local, arcname, _mode in entries:
        if not arcname or arcname.startswith("/") or Path(arcname).is_absolute():
            raise ValueError(f"Unsafe bootstrap entry (absolute path): {arcname!r}")
        parts = Path(arcname).parts
        if any(part == ".." for part in parts):
            raise ValueError(f"Unsafe bootstrap entry (path traversal): {arcname!r}")
        if arcname in forbidden:
            raise ValueError(f"Forbidden bootstrap entry: {arcname!r}")
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    # Deterministic gzip wrapper: empty filename + mtime 0, so a rebuild
    # of the same inputs is byte-identical regardless of the output path.
    import gzip
    import io

    with open(tar_path, "wb") as raw, \
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for local_path, arcname, mode in entries:
            local_path = Path(local_path)
            data = local_path.read_bytes()
            info = tarfile.TarInfo(arcname)
            info.size = len(data)
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mode = mode if mode is not None else 0o644
            tf.addfile(info, io.BytesIO(data))
    return tar_path


def _build_drive_upload_block(run_id: str, variant: str) -> dict:
    """Pre-create the run's Drive output folder and build the
    drive_upload task block (TASK-006 P1-A). The folder is created with
    the full-scope controller service so the worker's least-privilege
    drive.file token only ever writes into a folder this app created.
    Returns {folder_id, file_name, run_id, variant} — ids only, never
    a token value."""
    from drive_depot import drive_service, ensure_folder

    service = drive_service()
    out_root = ensure_folder(service, None, "Muse-H3-Video-Outputs", allow_write=True)
    run_folder = ensure_folder(service, out_root, run_id, allow_write=True)
    return {"folder_id": run_folder, "file_name": f"{variant}.mp4",
            "run_id": run_id, "variant": variant}


def create_run_id() -> str:
    # 48-bit random suffix (token_hex(6)): the old 24-bit suffix
    # collided at queue-test wave rates — the M040-1 restart test
    # derives ~7000-8000 run ids inside a few second-stamps (mocked
    # sleep compresses thousands of waves into ~8 stamps), and a
    # 24-bit suffix gives a 15-36% collision chance per run (two
    # consecutive main-CI failures on the ac0503e merge, 6720 != 6721
    # and 7935 != 7936, each exactly one duplicate). 48 bits drops
    # that to ~1e-7 at the same rates (Monte Carlo verified).
    return "h3-" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + __import__("secrets").token_hex(6)


def record(data):
    RUNS.mkdir(exist_ok=True)
    data = {"utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), **data}
    with (RUNS / "h3_audit.jsonl").open("a") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")


def run_cli(cmd, timeout=90, check=True):
    exe = resolve_colab_executable()
    args = [exe, "--auth=" + _COLAB_AUTH, *cmd]
    # 2026-11-11: jupyter-kernel-client's REQUEST_TIMEOUT defaults to 10s
    # (env REQUEST_TIMEOUT in its constants.py). A freshly allocated
    # A100-HM runtime's first kernel-start request takes longer than 10s
    # through the egress proxy, so `colab exec` failed with
    # ReadTimeout (read timeout=10) even though the runtime was healthy.
    # Raise it for every CLI subprocess; COLAB_CLI_REQUEST_TIMEOUT does
    # the same for the assign/usage requests in client.py.
    # v0.3.2 R6: COLAB_CLI_ASSIGN_RETRIES defaults to "0". The vendored
    # CLI retries a failed /tun/m/assign internally (default 3, 30s each
    # + 10/20/40s backoff), so a 503 would sit inside the CLI for
    # minutes before the controller ever sees it. With 0 the 503 returns
    # to the controller at once, which fast-forwards G4 -> A100_HIGH_MEM
    # within the same round. An operator-set value is passed through.
    env = {**os.environ, "REQUEST_TIMEOUT": "120", "COLAB_CLI_REQUEST_TIMEOUT": "180",
           "COLAB_CLI_ASSIGN_RETRIES": os.environ.get("COLAB_CLI_ASSIGN_RETRIES", "0")}
    p = subprocess.run(args, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=timeout, check=False, env=env)
    result = {"args": cmd, "returncode": p.returncode, "stdout": redact_sensitive_text(p.stdout), "stderr": redact_sensitive_text(p.stderr)}
    if check and p.returncode != 0:
        err = RuntimeError("CLI failed: " + str(cmd) + "\n" + result["stderr"][-1400:])
        # v0.4.0 M040-3 (REQ-04): the FULL desensitised CLI output rides
        # with the failure, so the allocation loop can preserve it as
        # evidence instead of classifying on a 500-char truncation.
        err._cli_result = result  # noqa: SLF001 - intentional evidence carrier
        raise err
    return result


def _allocation_failure_record(error, *, gpu_model, endpoint="/tun/m/assign",
                               command=None, started_at=None) -> dict:
    """Structured, desensitised allocation-failure record (v0.4.0
    M040-3, REQ-04).

    Combines the full CLI result attached to the exception by run_cli
    (stdout/stderr already redacted there — never raw) with the
    structured fields the classifier needs: HTTP status (extracted
    from the full text, not a truncation), exit code, endpoint and
    GPU model. Falls back to the exception text alone when the caller
    did not go through run_cli (mocked CLI in tests, or a library
    error). The record answers "which endpoint, which status, why
    this classification" for every allocation failure."""
    result = getattr(error, "_cli_result", None) or {}
    stdout = result.get("stdout", "") or ""
    stderr = result.get("stderr", "") or ""
    text = (stderr + "\n" + stdout + "\n" + str(error))
    return {
        "error": str(error),
        "http_status": extract_http_status(text),
        "returncode": result.get("returncode"),
        "endpoint": endpoint,
        "gpu_model": gpu_model,
        "command": list(command) if command else None,
        "stdout": stdout,
        "stderr": stderr,
        "elapsed_sec": (round(time.monotonic() - started_at, 3)
                        if started_at is not None else None),
    }


def _record_allocation_failure(run_id, session, gpu_model, round_idx,
                               failure: dict, err_class: str) -> None:
    """Persist full desensitised allocation-failure evidence (REQ-04):
    one JSON line in runs/<run_id>/allocation_failures.jsonl (the full
    stdout/stderr, returncode, GPU, endpoint, HTTP status, elapsed
    time) plus the structured allocation_failed audit event. The audit
    event truncates stdout/stderr to 4000 chars each (with a flag when
    truncated); the run-dir file keeps them whole. Best effort —
    evidence must never break the run."""
    entry = {"ts_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
             "run_id": run_id, "session": session, "gpu": gpu_model,
             "round": round_idx, "error_class": err_class, **failure}
    try:
        run_dir = RUNS / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / "allocation_failures.jsonl").open("a") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001 - evidence, not a gate
        pass
    try:
        event = {"event": "allocation_failed", "session": session,
                 "gpu": gpu_model, "run_id": run_id, "round": round_idx,
                 "error_class": err_class,
                 "http_status": failure.get("http_status"),
                 "returncode": failure.get("returncode"),
                 "endpoint": failure.get("endpoint"),
                 "elapsed_sec": failure.get("elapsed_sec"),
                 "error": str(failure.get("error") or "")[:500]}
        for key in ("stdout", "stderr"):
            text = failure.get(key) or ""
            event[key] = text[:4000]
            event[key + "_truncated"] = len(text) > 4000
        record(event)
    except Exception:  # noqa: BLE001 - evidence, not a gate
        pass
    try:
        from h3_run_manifest import record_audit_event

        record_audit_event(ROOT, run_id, "allocation_failed", {
            "session": session, "gpu": gpu_model, "round": round_idx,
            "error_class": err_class, "http_status": failure.get("http_status"),
            "returncode": failure.get("returncode"),
            "endpoint": failure.get("endpoint"),
            "elapsed_sec": failure.get("elapsed_sec"),
            "error": str(failure.get("error") or "")[:300]})
    except Exception:  # noqa: BLE001 - evidence, not a gate
        pass


def _probe_credentials_after_auth_error() -> dict:
    """Force a token refresh and probe the live credential once, after
    a suspected 401/403 from `colab new` (v0.4.0 M040-3, REQ-04).

    Returns {"verdict": "valid"|"invalid"|"unverified", "detail": str,
    "refreshed": bool}:
    - "valid": the refresh succeeded AND read_live_usage() returned a
      live balance — the credential works, so the 401/403 was a proxy
      transient / edge token race (AUTH_TRANSIENT, back off and keep
      grabbing cards).
    - "invalid": the refresh (or the probe) failed with explicit
      credential evidence (invalid_grant / persistent 401) — the
      credential is confirmed dead (AUTH_FATAL, fail fast).
    - "unverified": the probe itself could not run, or failed without
      credential evidence (no ADC, network error, ...) — fail closed
      as AUTH_FATAL; a credential that cannot be proven valid is
      never treated as valid.
    The whoami cache is invalidated after a successful refresh, so
    the next account check re-resolves against the fresh token.
    Never raises; never logs token material.
    """
    try:
        import h3_drive_token

        refreshed = h3_drive_token.ensure_token_freshness(min_remaining_sec=900)
    except Exception as e:  # noqa: BLE001 - probe outcome, not a crash
        text = str(e).lower()
        if any(m in text for m in ("invalid_grant", "invalid credentials",
                                   "expired", "reauth")):
            return {"verdict": "invalid",
                    "detail": f"token refresh failed with credential evidence: {e}"[:300],
                    "refreshed": False}
        return {"verdict": "unverified",
                "detail": f"token refresh probe failed: {type(e).__name__}: {e}"[:300],
                "refreshed": False}
    try:
        from drive_depot import invalidate_cli_email_cache

        invalidate_cli_email_cache()
    except Exception:  # noqa: BLE001 - cache is best-effort
        pass
    try:
        live = read_live_usage(_COLAB_AUTH)
    except Exception as e:  # noqa: BLE001 - probe outcome, not a crash
        text = str(e).lower()
        if any(m in text for m in ("401", "403", "invalid_grant",
                                   "invalid credentials", "unauthorized")):
            return {"verdict": "invalid",
                    "detail": f"live usage probe still 401/403 after refresh: {e}"[:300],
                    "refreshed": bool((refreshed or {}).get("refreshed"))}
        return {"verdict": "unverified",
                "detail": f"live usage probe failed: {type(e).__name__}: {e}"[:300],
                "refreshed": bool((refreshed or {}).get("refreshed"))}
    if live.get("balance") is None:
        return {"verdict": "unverified",
                "detail": "live usage probe returned no balance",
                "refreshed": bool((refreshed or {}).get("refreshed"))}
    return {"verdict": "valid",
            "detail": "token refreshed; live usage probe returned a balance",
            "refreshed": bool((refreshed or {}).get("refreshed"))}


def mount_drive_interactive(session: str, timeout: float = 300, run_id: str = "", timeline_path=None) -> dict:
    """Run the official `colab drivemount` interactively and capture a
    structured mount timeline (see h3_mount_timeline.py).

    Stdout/stderr are piped and forwarded verbatim to the controller's own
    stdout (so the 20s log monitor still sees the authorization link), with
    each line stamped on arrival. Stdin stays inherited from the PTY: the
    CLI's credential hook reads /dev/tty directly for the Enter keypress.
    Chunked reads are used because the CLI prints "Press Enter..." with no
    trailing newline — line iteration would delay that prompt.

    Returns the timeline dict. Raises on any non-mounted outcome; the
    timeline JSON is written before raising so the failure is diagnosable.
    """
    if not sys.stdin.isatty():
        raise RuntimeError("Interactive terminal required for Drive authorization")
    exe = resolve_colab_executable()
    started_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
    lines: list = []
    lock = threading.Lock()
    proc = subprocess.Popen(
        [exe, '--auth=' + _COLAB_AUTH, 'drivemount', '-s', session],
        stdin=None, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )

    def _reader():
        buf = b""
        try:
            while True:
                chunk = os.read(proc.stdout.fileno(), 4096)
                if not chunk:
                    break
                with lock:
                    sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                    sys.stdout.flush()
                buf += chunk
                while b"\n" in buf:
                    raw, buf = buf.split(b"\n", 1)
                    lines.append((datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                  raw.decode("utf-8", errors="replace")))
        except OSError:
            pass
        if buf:
            lines.append((datetime.datetime.now(datetime.timezone.utc).isoformat(),
                          buf.decode("utf-8", errors="replace")))

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()
    timed_out = False
    try:
        returncode = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
        returncode = proc.wait()
    reader.join(timeout=10)
    finished_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
    timeline = build_mount_timeline(
        session, run_id, lines, read_history_events(session), returncode,
        started_at, finished_at, timed_out=timed_out,
    )
    target = Path(timeline_path) if timeline_path else RUNS / f"mount_timeline_{session}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(timeline, ensure_ascii=False, indent=2))
    record({"event": "mount_timeline", "session": session, "run_id": run_id,
            "summary": summarize_timeline(timeline), "timeline_file": str(target)})
    if timeline["outcome"] != "mounted":
        raise RuntimeError("Official Colab Drive mount failed; halt and release GPU -- " + summarize_timeline(timeline))
    return timeline


def mount_drive(session: str, deadline_sec: int, run_id: str = "", timeline_path=None) -> dict:
    # 2026-11-11: floor 720s = 600s remote mount timeout + 120s margin, so
    # the controller never kills a mount that still has remote time left.
    # The 900s cap is unchanged and is a LOCAL ceiling only; the remote fix
    # is timeout_ms=600000 in the injected drivemount code, not this wait.
    return mount_drive_interactive(session, timeout=min(900, max(720, deadline_sec // 3)),
                                   run_id=run_id, timeline_path=timeline_path)


def check_mount_signature(exec_result: dict) -> bool:
    """Fail-closed check that the remote google.colab.drive.mount accepts
    timeout_ms. Returns True when the probe printed a signature containing
    it; raises when the probe produced no signature line at all."""
    text = (exec_result or {}).get("stdout", "") + "\n" + (exec_result or {}).get("stderr", "")
    for line in text.splitlines():
        if "MOUNT_SIGNATURE:" in line:
            return "timeout_ms" in line
    raise RuntimeError("Mount signature probe produced no MOUNT_SIGNATURE line; cannot verify remote drive.mount timeout_ms")


def persist_exec_result(run_dir, name: str, result: dict) -> Path:
    """Persist a remote exec result (stdout/stderr/returncode) to the run
    dir. 2026-11-11 lesson: run A failed at the final download and the
    worker's own progress output had been discarded, so the failure stage
    could not be identified after the session was stopped. Every exec
    result is now kept on disk. Repeated calls with the same name (e.g.
    probe retries) get _2, _3 suffixes instead of overwriting."""
    run_dir = Path(run_dir)
    base = run_dir / f"exec_{name}.json"
    path = base
    n = 2
    while path.exists():
        path = run_dir / f"exec_{name}_{n}.json"
        n += 1
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def download_remote_comfyui_log(session: str, run_dir: Path) -> str | None:
    """Best-effort download of the remote ComfyUI server log after a worker
    failure. The server logs its /prompt validation rejections there (the
    400 body alone does not always name the node), and the runtime disk is
    ephemeral — once the session stops, the log is gone. Returns the local
    path, or None when the download fails (never raises)."""
    local = run_dir / "comfyui_remote.log"
    try:
        run_cli(["download", "-s", session, REMOTE + "/comfyui.log", str(local)], timeout=180)
        return str(local) if local.is_file() and local.stat().st_size > 0 else None
    except Exception:
        return None


def check_worker_done_marker(exec_result: dict, variant: str) -> dict:
    """Fail-closed check that the remote worker finished the variant: it
    only prints MUSE_H3_DONE_JSON after assemble_video wrote the final
    MP4. `colab exec` may return 0 even when the remote cell raised, so a
    bare returncode is NOT proof the worker succeeded — the marker is.
    Returns the parsed done-info dict. Raises with the tail of the worker
    output so the failure stage stays diagnosable after the session stops."""
    text = (exec_result or {}).get("stdout", "") or ""
    for line in text.splitlines():
        if line.startswith("MUSE_H3_DONE_JSON:"):
            return json.loads(line.split("MUSE_H3_DONE_JSON:", 1)[1].strip())
    tail = (text + "\n" + ((exec_result or {}).get("stderr", "") or ""))[-1500:]
    raise RuntimeError(
        f"Remote worker for variant {variant} did not print MUSE_H3_DONE_JSON; "
        f"the output file was never produced. Worker output tail:\n{tail}")


def parse_coldstart_metrics(text: str) -> dict | None:
    """Extract the worker's ``COLDSTART_METRICS_JSON`` report from exec
    or log text (v0.2.0 F5). The last such line wins. Returns the
    validated report, or None when no line exists or the line is not a
    valid report — a missing or corrupt report is never an error here:
    the run proceeds without cold-start telemetry and the manifest
    simply has no coldstart_metrics. The validator is the manifest's
    own (h3_run_manifest.validate_coldstart_metrics), so the parser
    and the persister can never disagree about what a report is."""
    from h3_run_manifest import validate_coldstart_metrics

    metrics = None
    for line in (text or "").splitlines():
        if line.startswith("COLDSTART_METRICS_JSON"):
            try:
                candidate = json.loads(line.split("COLDSTART_METRICS_JSON", 1)[1].strip())
                metrics = validate_coldstart_metrics(candidate)
            except Exception:  # noqa: BLE001 - corrupt line is skipped
                continue
    return metrics


def check_remote_output(exec_result: dict, variant: str, spec=None) -> dict:
    """Fail-closed gate on the remote MP4 BEFORE any download: the remote
    output-check script must report OUTPUT_CHECK_JSON with ok=true, the
    file existing, and ffprobe reading the spec's total frames at the
    spec fps and output size (fps within a 0.5 tolerance for container
    rounding). The worker's MUSE_H3_DONE_JSON marker alone is a claim;
    this is the independent remote evidence the file is real and
    decodable. Raises with the check output tail otherwise. Only the
    spec-less legacy path falls back to the frozen A/B shape
    (274 / 24 / 1080x1920)."""
    expected_frames = spec.total_frames if spec is not None else 274
    expected_fps = spec.fps if spec is not None else 24
    expected_width = spec.output_width if spec is not None else 1080
    expected_height = spec.output_height if spec is not None else 1920
    text = (exec_result or {}).get("stdout", "") or ""
    for line in text.splitlines():
        if line.startswith("OUTPUT_CHECK_JSON:"):
            info = json.loads(line.split("OUTPUT_CHECK_JSON:", 1)[1].strip())
            fps = info.get("fps")
            fps_ok = isinstance(fps, (int, float)) and abs(fps - expected_fps) <= 0.5
            if info.get("ok") and info.get("exists") and info.get("frames") == expected_frames \
                    and fps_ok and info.get("width") == expected_width and info.get("height") == expected_height:
                return info
            raise RuntimeError(
                f"Remote output check failed for variant {variant}: expected "
                f"{expected_frames} frames at {expected_fps}fps "
                f"{expected_width}x{expected_height}, got {json.dumps(info, ensure_ascii=False)[:800]}")
    tail = (text + "\n" + ((exec_result or {}).get("stderr", "") or ""))[-1500:]
    raise RuntimeError(
        f"Remote output check for variant {variant} produced no OUTPUT_CHECK_JSON; "
        f"the MP4 was not verified on the remote. Output tail:\n{tail}")


def _strip_cli_notice(text: str) -> str:
    """Drop the Colab CLI's intermittent update-check notice. It is printed
    to stdout before the real output and contains 'available: 0.8.0'."""
    return "\n".join(
        line for line in (text or "").splitlines()
        if "new version of Colab CLI" not in line
        and "colab update" not in line
        and "enable_update_check" not in line
    )


def inspect():
    usage = run_cli(["usage"])
    sessions = run_cli(["sessions"])
    # 2026-11-11: the loose reference parser read the update notice
    # ('available: 0.8.0') as a CU balance of 0.8, which falsely tripped
    # the hard-stop gate and killed a healthy G4 run. Use the strict
    # parser (exact 'Current balance:' line) and strip the notice first.
    usage_text = _strip_cli_notice(usage["stdout"] + "\n" + usage["stderr"])
    parsed = parse_usage_text(usage_text)
    ses = parse_sessions_output(_strip_cli_notice(sessions["stdout"] + "\n" + sessions["stderr"]))
    return {"cu_balance": parsed["balance"], "rate": parsed["rate"],
            "sessions": [{"name": s.session_id, "gpu": s.gpu_type} for s in ses]}


def validate_local(api, proof, spec=None):
    """Static + contract validation of the API workflow.

    With a TaskSpec the workflow is patched once with that spec and the
    node values must equal the spec values. Without one (legacy callers)
    the old A/B loop runs: both variants must patch cleanly against
    the frozen constants.
    """
    manifest = json.loads(Path(proof).read_text())
    validate_model_cache_manifest(manifest)
    from h3_contract import patch_api_workflow, patch_api_workflow_for_spec

    raw = json.loads(Path(api).read_text())
    if "nodes" in raw:
        raise ValueError("Expected ComfyUI API format, not UI-format workflow (nodes/links)")
    if spec is None:
        validate_poster(ROOT / "assets" / "original_poster.jpg")
        for variant in ("A", "B"):
            patched = patch_api_workflow(raw, variant)
            node = patched["136"]["inputs"]
            assert node["width"] == 736 and node["height"] == 1312 and node["length"] == 226
            assert patched["124"]["inputs"]["steps"] == 25
            assert patched["124"]["inputs"]["scheduler"] == "beta"
            assert patched["146"]["inputs"]["value"] is False
        return manifest
    patched = patch_api_workflow_for_spec(raw, spec)
    node = patched["136"]["inputs"]
    assert node["width"] == spec.width and node["height"] == spec.height \
        and node["length"] == spec.animation_frames
    assert patched["124"]["inputs"]["steps"] == spec.steps
    assert patched["124"]["inputs"]["scheduler"] == "beta"
    assert patched["146"]["inputs"]["value"] is False
    assert node["prompt"] == spec.prompt
    return manifest


def exec_script(sess, path, timeout, env=None):
    cmd = ["exec", "-s", sess, "-f", str(path), "--timeout", "600"]
    if env:
        for k, v in env.items():
            cmd += ["--env", f"{k}={v}"]
    result = run_cli(cmd, timeout=timeout)
    # Every remote exec's stdout/stderr/returncode is persisted to the
    # current run dir (user requirement 2026-11-11 09:12). _EXEC_LOG_DIR is
    # set by run_variant (and by the acceptance driver) before any exec.
    if _EXEC_LOG_DIR is not None:
        try:
            persist_exec_result(_EXEC_LOG_DIR, Path(path).stem, result)
        except Exception:
            pass
    return result


# Run dir for exec-result persistence; set by run_variant / acceptance
# driver, cleared in their finally blocks. None means "do not persist".
_EXEC_LOG_DIR = None


def ensure_no_foreign_sessions(pre):
    if pre["sessions"]:
        raise RuntimeError("Existing Colab sessions present; fail closed. Check remote sessions manually.")


def initialize_project_budget(run_id: str, prior_unbilled_reserve_cu: float = PRIOR_TASK_UNBILLED_RESERVE_CU,
                              authorize_new_task: bool = False,
                              deadline_utc: str | None = None,
                              project_budget_cu: float | None = None,
                              per_session_budget_cu: float | None = None) -> dict:
    live = read_live_usage(_COLAB_AUTH)
    if live.get("balance") is None:
        raise RuntimeError("Cannot parse CU balance; abort")
    return load_or_create_budget_ledger(LEDGER_PATH, live["balance"], run_id,
                                        prior_unbilled_reserve_cu=prior_unbilled_reserve_cu,
                                        authorize_new_task=authorize_new_task,
                                        deadline_utc=deadline_utc,
                                        project_budget_cu=project_budget_cu,
                                        per_session_budget_cu=per_session_budget_cu)


def _validate_task_budgets(args, ledger: dict | None = None) -> tuple[float, float]:
    """Authorised task budgets (v0.4.0 M040-3).

    The 30.00 CU project / 25.00 CU per-session defaults still apply
    unless the user explicitly authorises other caps
    (--project-budget-cu / --per-session-budget-cu). The caps must be
    positive with per-session <= project, and — when a ledger already
    exists for the task — must match that ledger's own authorised
    record. A mismatch refuses instead of silently re-baselining the
    task's budget. Returns (project_cu, per_session_cu)."""
    try:
        project = float(getattr(args, "project_budget_cu", PROJECT_BUDGET_CU))
        per_session = float(getattr(args, "per_session_budget_cu", PER_SESSION_BUDGET_CU))
    except (TypeError, ValueError):
        raise RuntimeError("project/per-session budget must be numbers (CU)") from None
    if project <= 0 or per_session <= 0 or per_session > project:
        raise RuntimeError(
            f"Authorised budgets must be positive with per-session <= project; "
            f"got project {project:.2f} CU, per-session {per_session:.2f} CU "
            f"(defaults {PROJECT_BUDGET_CU:.2f}/{PER_SESSION_BUDGET_CU:.2f} CU)")
    if isinstance(ledger, dict) and ledger:
        if ledger.get("project_budget_cu") is not None \
                and abs(float(ledger["project_budget_cu"]) - project) > 0.001:
            raise RuntimeError(
                f"Budget mismatch: task ledger authorises "
                f"{float(ledger['project_budget_cu']):.2f} CU/project, got "
                f"{project:.2f} CU; pass the ledger's authorised budgets explicitly")
        if ledger.get("per_session_budget_cu") is not None \
                and abs(float(ledger["per_session_budget_cu"]) - per_session) > 0.001:
            raise RuntimeError(
                f"Budget mismatch: task ledger authorises "
                f"{float(ledger['per_session_budget_cu']):.2f} CU/session, got "
                f"{per_session:.2f} CU; pass the ledger's authorised budgets explicitly")
    return project, per_session


# v0.4.3 M043-3: deterministic GPU-probe rejections — the hardware
# evidence itself says the card is wrong / too small / unauthorised.
# Retrying those can never help, so they fail immediately; every other
# cold-start exec channel failure (timeout, non-zero exit, empty or
# incomplete output) is transient and retried.
_GPU_PROBE_DETERMINISTIC_MARKERS = (
    "GPU hardware mismatch",
    "VRAM insufficient",
    "GPU_NOT_AUTHORIZED",
)


def _is_deterministic_gpu_probe_error(exc: BaseException) -> bool:
    text = str(exc)
    return any(marker in text for marker in _GPU_PROBE_DETERMINISTIC_MARKERS)


def probe_actual_gpu(session: str, choice_key: str) -> dict:
    """GPU probe with bounded retries for cold-start transients.

    The first exec after allocation can fail while the runtime kernel
    is still starting (2026-11-11: A100-HM allocated fine, probe exec
    failed with read timeout=10; v0.4.3: non-ReadTimeout channel
    errors killed a fresh session the same way). A deterministic
    hardware rejection from parse_gpu_probe_output (wrong model,
    insufficient VRAM, unauthorised choice) raises immediately and is
    never retried. Every other exec failure — timeout, transport,
    non-zero exit, empty/incomplete output — retries the same session
    up to 4 attempts total, 10 s / 15 s / 25 s apart, recording a
    gpu_probe_transient_retry audit event per retry."""
    last_error = None
    for attempt in range(4):
        try:
            result = exec_script(session, ROOT / "h3_gpu_probe.py", timeout=180, env={"H3_GPU_CHOICE": choice_key})
            return parse_gpu_probe_output(result["stdout"] + "\n" + result["stderr"], choice_key)
        except Exception as e:  # noqa: BLE001
            last_error = e
            if _is_deterministic_gpu_probe_error(e):
                raise
            if attempt >= 3:
                break
            delay = (10, 15, 25)[attempt]
            record({"event": "gpu_probe_transient_retry", "session": session,
                    "attempt": attempt + 1, "next_attempt": attempt + 2,
                    "delay_sec": delay, "error": str(e)[:300]})
            time.sleep(delay)
    raise RuntimeError(f"GPU probe failed after 4 attempts: {last_error}")


def validate_comfy_workflow(api_path: Path, spec_or_variant) -> dict:
    """Static + contract validation of the API workflow for one task.

    Accepts a TaskSpec, or a legacy "A"/"B" string (mapped through the
    fixture adapter). The patched workflow's node values must equal the
    spec's values.
    """
    raw = json.loads(Path(api_path).read_text())
    if "nodes" in raw:
        raise ValueError("Expected ComfyUI API format, not UI-format workflow (nodes/links)")
    from h3_contract import patch_api_workflow_for_spec

    if isinstance(spec_or_variant, TaskSpec):
        spec = spec_or_variant
    else:
        spec = task_spec_for_variant(
            spec_or_variant, PRODUCTION_TASK_ID,
            ROOT / "assets" / "original_poster.jpg")
    api = patch_api_workflow_for_spec(raw, spec, "muse_ref_1.jpg", "muse_ref_2.jpg")
    node = api["136"]["inputs"]
    assert node["width"] == spec.width and node["height"] == spec.height \
        and node["length"] == spec.animation_frames
    assert node["ref_image_size"] == "match"
    assert node["prompt"] == spec.prompt
    assert api["124"]["inputs"]["steps"] == spec.steps and api["124"]["inputs"]["scheduler"] == "beta"
    assert api["146"]["inputs"]["value"] is False
    return api


def preflight(args) -> dict:
    """Fully read-only. Never creates a GPU. Returns a checks dict; raises on failure.

    With a --task-spec (or --variant) the TaskSpec is resolved first:
    its schema, reference images and workflow patch are all validated
    here, at 0 CU. Without one the legacy A/B checks run.
    """
    checks = {}
    spec = resolve_optional_spec(args)
    drive_source = getattr(args, "drive_source", "download")

    def check(name, fn, blocking=True):
        # v0.4.0 M040-3: blocking=False records a non-blocking
        # diagnostic — visible in the result, never a preflight
        # failure. Only mount-path gates use it (see below).
        try:
            checks[name] = {"pass": True, "detail": fn(), "blocking": blocking}
        except Exception as e:  # noqa: BLE001 - preflight must record, not hide
            checks[name] = {"pass": False, "detail": str(e)[:500], "blocking": blocking}

    # 1. source files + existing tests (files exist; full unittest is run by the caller before preflight)
    def _sources():
        required = ["h3_controller.py", "h3_contract.py", "h3_remote_worker.py", "h3_gpu_probe.py",
                    "h3_drive_probe.py", "h3_init_remote.py", "assemble.py", "build_api_candidate.py",
                    "drive_depot.py", "drive_api.py", "drive_resumable.py", "auth_support.py",
                    "workflow_api.json", "model_cache/verified_manifest.json", "h3_budget.py",
                    "h3_session_watchdog.py", "h3_video_qa.py", "h3_mount_timeline.py",
                    "h3_mount_signature_probe.py", "h3_comfyui_cache.py",
                    "V3_DRIVEMOUNT_TIMEOUT_PATCH.md"]
        missing = [f for f in required if not (ROOT / f).exists()]
        if missing:
            raise RuntimeError("Missing project files: " + ", ".join(missing))
        return f"{len(required)} files present"

    check("project_sources", _sources)

    def _comfyui_cache():
        # Informational only, never a gate: a missing cache means the
        # worker falls back to git clone (atomic, bounded retry).
        cache = _comfyui_cache_task()
        if cache is None:
            return "not built; worker falls back to git clone"
        return ("ready: " + cache["archive"] + " sha256=" + cache["sha256"][:16]
                + "... commit=" + cache["commit"][:12])

    check("comfyui_source_cache", _comfyui_cache)
    check("adc_valid", lambda: audit_user_adc_file())

    def _token_freshness():
        import unittest.mock
        import h3_drive_token

        fn = h3_drive_token.ensure_token_freshness
        # Offline unit tests that stub audit_user_adc_file to a string
        # ("adc ok") without mocking ensure_token_freshness must never
        # touch live host ADC.
        if (
            not isinstance(fn, unittest.mock.Base)
            and checks.get("adc_valid", {}).get("detail") == "adc ok"
        ):
            return {"refreshed": False, "remaining_sec": 900, "expires_at_utc": "stubbed"}
        result = fn(min_remaining_sec=900)
        # v0.4.0 M040-3 (REQ-03): a credential refresh invalidates
        # the cached whoami account — the next account check
        # re-resolves against the fresh token.
        if isinstance(result, dict) and result.get("refreshed"):
            try:
                from drive_depot import invalidate_cli_email_cache

                invalidate_cli_email_cache()
            except Exception:  # noqa: BLE001 - cache is best-effort
                pass
        return result

    check("token_freshness", _token_freshness)
    # 2-4. same account + Drive READY (live)
    def _drive_ready():
        from drive_depot import drive_service, account_matches, verify_ready

        drive = drive_service()
        same = account_matches(drive, _COLAB_AUTH)
        if not same:
            raise RuntimeError("ACCOUNT_MISMATCH")
        result = verify_ready(drive, same, Path(args.cache_manifest))
        return result

    check("same_account_and_drive_ready", _drive_ready)

    def _drive_download_preflight():
        # TASK-007: the dual-token gate. The readonly token is minted
        # and proven against live Drive metadata (requests transport)
        # before any GPU exists; an invalid_scope surfaces here, at
        # 0 CU, never after allocation.
        result = verify_drive_download_preflight(args)
        return {"token_id": result["token_id"],
                "probe_file_id": result["probe_file_id"]}

    def _drive_file_token_archive():
        # TASK-007: the drive.file token the worker will upload with
        # is minted and proven against the archive root (metadata
        # only, zero writes). See verify_drive_file_token_archive.
        return verify_drive_file_token_archive()

    if getattr(args, "drive_source", "download") == "download":
        check("drive_download_preflight", _drive_download_preflight)
        check("drive_file_token_archive", _drive_file_token_archive)

    if spec is None:
        check("poster_sha256", lambda: (validate_poster(ROOT / "assets" / "original_poster.jpg"), "sha256 ok")[1])
    else:
        # TASK-007 Task 3: the spec's reference images are proven here,
        # at 0 CU — local files by SHA-256, Drive files by metadata
        # existence (their SHA-256 is verified at materialisation,
        # still before any GPU).
        check("task_spec_ref_images", lambda: _check_task_spec_refs(spec))
    def _storyboard_id():
        # v0.3.2 R4: the real storyboard ID is no longer committed, so
        # there is no hardcoded value to lock against. The check now
        # asserts an ID is present and reports whether it is the offline
        # EXAMPLE_* default (a live run must configure H3_DRIVE_ID_STORY
        # or model_cache/local_drive_ids.json first) or a configured
        # value. The value itself is never printed.
        if not STORY_DRIVE_ID:
            raise RuntimeError("Storyboard Drive ID is not configured")
        if STORY_DRIVE_ID.startswith("EXAMPLE_"):
            return ("EXAMPLE_* offline default; configure H3_DRIVE_ID_STORY "
                    "or model_cache/local_drive_ids.json for live runs")
        return "configured storyboard Drive ID present"

    check("storyboard_drive_id", _storyboard_id)

    def _drive_acl_audit():
        # Live-only gate (TASK-RELEASE-V032 R4): the read-only ACL audit
        # runs only when the depot is locally configured
        # (model_cache/depot_config.json exists). Without local config
        # there is nothing to audit, so the check passes with an explicit
        # SKIPPED detail instead of failing offline/mock preflight for
        # lack of credentials. In a live run the
        # same_account_and_drive_ready check above already proved Drive
        # is reachable, so a skip here means "no local depot config"
        # and the operator must run `python drive_depot.py audit-acl`
        # on the depot machine. An exposure raises here, which the
        # check() wrapper records as a failed check and preflight then
        # raises on (fail-closed, like every other gate).
        import drive_depot as _drive_depot
        if not _drive_depot.CFG.exists():
            return ("ACL_AUDIT_SKIPPED: no local depot config "
                    "(model_cache/depot_config.json); run "
                    "`python drive_depot.py audit-acl` on the operator machine")
        report = _drive_depot.audit_acl(_drive_depot.drive_service())
        return (f"ACL_PRIVATE_VERIFIED: {report['targets']} target(s) "
                f"checked, 0 exposed")

    check("drive_acl_audit", _drive_acl_audit)

    def _workflow():
        if spec is None:
            validate_local(args.workflow_api, args.cache_manifest)
            return "API workflow A/B patch ok, 736x1312, 226 frames, 25 steps, non-Turbo"
        validate_local(args.workflow_api, args.cache_manifest, spec)
        validate_comfy_workflow(args.workflow_api, spec)
        return (f"task-spec patch ok, {spec.width}x{spec.height}, "
                f"{spec.animation_frames} frames + {spec.tail_card_frames} tail, "
                f"{spec.steps} steps, seed {spec.seed}, "
                f"total {spec.total_frames} frames {spec.duration_sec:.2f}s")

    check("comfy_api_candidate_static", _workflow)
    check("comfy_ref_pinned", lambda: args.comfy_ref == COMFY_REF_DEFAULT or (_ for _ in ()).throw(RuntimeError("ComfyUI ref is not the pinned commit")))

    def _cli():
        probe = run_cli(['drivemount','--help'], timeout=20, check=False)
        if probe["returncode"] != 0:
            raise RuntimeError("Official Colab drivemount unavailable")
        ver = run_cli(["version"], timeout=20, check=False)
        if "0.7.5" not in ver["stdout"] + ver["stderr"]:
            raise RuntimeError("Colab CLI is not 0.7.5")
        return "colab 0.7.5, drivemount --help ok"

    check("cli_0_7_5_commands", _cli)

    def _cli_post_patch():
        if not cli_post_body_patch_present():
            raise RuntimeError("Colab CLI POST-body patch missing: empty POSTs get 411 from the egress proxy; reinstall the patch before GPU")
        return "colab_cli client.py sends data=b'{}' on POSTs (411 workaround, verified live)"

    check("cli_post_body_patch", _cli_post_patch)

    def _cli_drivemount_patch():
        if not cli_drivemount_timeout_patch_present():
            raise RuntimeError("Colab CLI drivemount timeout patch missing: remote drive.mount would use the 120s default; reinstall the patch before GPU")
        return "colab_cli automation.py injects drive.mount(..., timeout_ms=600000), local ceiling 660s"

    # v0.4.0 M040-3: the drivemount timeout patch and PTY capability
    # are /dev/tty + interactive-mount gates. The default
    # non-interactive download path never mounts and never needs a
    # TTY (TASK-006 P0-B), so in download mode a missing patch / PTY
    # is a non-blocking diagnostic, not a preflight failure; in mount
    # mode both still block, as before.
    _download_mode = drive_source == "download"
    check("cli_drivemount_timeout_patch", _cli_drivemount_patch,
          blocking=not _download_mode)

    def _environment_contract():
        # TASK-005 §6 (Issue #29): the full environment gate — CLI
        # version + client hash + both patches + ffmpeg/ffprobe + the
        # allowed Python list — against the checked-in manifest. The two
        # patch checks above stay as granular diagnostics.
        from h3_environment import verify_environment

        return verify_environment()

    check("environment_contract", _environment_contract)

    def _pty():
        # sys.executable, not bare `python`: the check must pass in any launch
        # environment (the exec sandbox has python3 but no `python` alias).
        p = subprocess.run(
            ["script", "-qec", f'{sys.executable} -c "import os,sys; assert sys.stdin.isatty(); fd=os.open(\\"/dev/tty\\",os.O_RDONLY); os.close(fd); print(\\"TTY_OK\\")"',
             "/dev/null"],
            capture_output=True, text=True, timeout=30,
        )
        if "TTY_OK" not in p.stdout + p.stderr:
            raise RuntimeError("PTY capability failed")
        return "script PTY + /dev/tty ok"

    check("pty_capability", _pty, blocking=not _download_mode)

    def _budget():
        live = read_live_usage(_COLAB_AUTH)
        if LEDGER_PATH.exists():
            ledger = json.loads(LEDGER_PATH.read_text())
            reconcile_budget(ledger, live["balance"], LEDGER_PATH)
            return {"production_task_id": ledger.get("production_task_id"),
                    "initial_balance_cu": ledger["initial_balance_cu"], "hard_stop_balance_cu": ledger["hard_stop_balance_cu"],
                    "prior_task_unbilled_reserve_cu": ledger.get("prior_task_unbilled_reserve_cu", 0.0),
                    "effective_hard_stop_balance_cu": effective_hard_stop_cu(ledger),
                    "max_observed_spent_cu": ledger["max_observed_spent_cu"], "live_balance_cu": live["balance"]}
        return {"production_task_id": PRODUCTION_TASK_ID,
                "initial_balance_cu": live["balance"], "hard_stop_balance_cu": live["balance"] - PROJECT_BUDGET_CU,
                "live_balance_cu": live["balance"], "ledger": "not yet created; will be created before first GPU"}

    check("budget_ledger_task", _budget)

    def _restore_capacity():
        # Local planning estimate only: the real gate runs remotely in the
        # worker (shutil.disk_usage + measured throughput on the first 256MB).
        # No Drive->VM copy throughput has ever been measured (the mount
        # never succeeded), so the 50-150 MB/s range is an assumption,
        # labelled as such — the remote worker replaces it with a measurement.
        manifest = json.loads(Path(args.cache_manifest).read_text())
        total = sum(int(f["size"]) for f in manifest["files"])
        reserve = 5 * 1024 ** 3
        lo_s = round(total / (150 * 1_000_000))
        hi_s = round(total / (50 * 1_000_000))
        return {"total_bytes": total, "required_free_bytes": total + reserve,
                "eta_sec_at_50_150_mbps": [hi_s, lo_s],
                "eta_cost_cu_at_50_150_mbps_10cu_h": [round(hi_s / 3600 * 10.05, 2), round(lo_s / 3600 * 10.05, 2)],
                "note": "assumed throughput range, unmeasured; remote worker measures it"}

    check("restore_capacity_estimate", _restore_capacity)

    def _sessions():
        pre = inspect()
        if pre["sessions"]:
            raise RuntimeError(f"Active sessions present: {pre['sessions']}")
        if pre["cu_balance"] is None:
            raise RuntimeError("Cannot parse CU balance")
        return {"cu_balance": pre["cu_balance"], "rate": pre["rate"], "sessions": []}

    check("no_active_sessions", _sessions)

    def _policy():
        if args.gpu_policy != "G4_THEN_A100_HIGHMEM":
            raise RuntimeError("gpu-policy must be G4_THEN_A100_HIGHMEM")
        # v0.4.0 M040-3: budgets are the explicitly authorised caps
        # (defaults 30.00/25.00 CU); they must match the task ledger's
        # own authorised record when one already exists.
        ledger = None
        try:
            task_id = getattr(args, "production_task_id", "") or ""
            if task_id:
                ledger = _read_task_ledger(task_id)
        except Exception:  # noqa: BLE001 - no ledger is not a policy failure
            ledger = None
        project_cu, per_session_cu = _validate_task_budgets(args, ledger)
        return (f"G4_THEN_A100_HIGHMEM, {project_cu:.2f} CU project, "
                f"{per_session_cu:.2f} CU per session")

    check("gpu_policy_and_budget", _policy)

    failed = [k for k, v in checks.items() if not v["pass"] and v.get("blocking", True)]
    non_blocking_failed = [k for k, v in checks.items()
                           if not v["pass"] and not v.get("blocking", True)]
    result = {"run_id": args.run_id, "checks": checks, "passed": not failed, "failed": failed,
              "non_blocking_failed": non_blocking_failed}
    if spec is not None:
        result["task_spec"] = {
            "task_id": spec.task_id, "output_prefix": spec.output_prefix,
            "origin": spec.origin,
            "ref_image_1_sha256": spec.ref_image_1.sha256,
            "ref_image_2_sha256": spec.effective_ref_image_2.sha256,
            "prompt_chars": len(spec.prompt),
            "width": spec.width, "height": spec.height, "fps": spec.fps,
            "animation_frames": spec.animation_frames,
            "tail_card_frames": spec.tail_card_frames,
            "total_frames": spec.total_frames,
            "duration_sec": round(spec.duration_sec, 4),
            "steps": spec.steps, "seed": spec.seed,
            "output_width": spec.output_width, "output_height": spec.output_height,
        }
    if failed:
        raise RuntimeError("Preflight failed: " + ", ".join(failed) + " -- " + json.dumps(checks, ensure_ascii=False)[:2000])
    return result


def cli_drivemount_timeout_patch_present(search_roots=None) -> bool:
    """Fail-closed check for the 2026-11-11 drivemount timeout patch in the
    vendored Colab CLI: automation.py must inject timeout_ms=600000 into the
    remote drive.mount() call, and the local automation ceiling must be 660s
    so the local execute deadline never cuts the remote 600s mount short.
    If the venv is rebuilt, this check fails before any GPU is requested.

    `search_roots` is a dependency-injection hook for tests: a list of
    site-packages-like directories to scan instead of the interpreter's own
    site-packages. Production preflight always calls it with no argument.
    """
    import site

    roots = search_roots if search_roots is not None else site.getsitepackages()
    for base in roots:
        candidate = Path(base) / "colab_cli" / "commands" / "automation.py"
        if candidate.exists():
            text = candidate.read_text(encoding="utf-8", errors="ignore")
            return "timeout_ms=600000" in text and "INTERACTIVE_AUTOMATION_TIMEOUT_SEC = 660" in text
    return False


def cli_post_body_patch_present(search_roots=None) -> bool:
    """Fail-closed check for the 2026-11-11 VM transport workaround in the
    vendored Colab CLI: _issue_request must send a non-empty body on POSTs,
    otherwise the egress proxy strips Content-Length: 0 and Google returns
    411 for /tun/m/assign and /tun/m/unassign. If the venv is rebuilt, this
    check fails before any GPU is requested.

    `search_roots` is a dependency-injection hook for tests (see
    cli_drivemount_timeout_patch_present). Production preflight always
    calls it with no argument.
    """
    import site

    roots = search_roots if search_roots is not None else site.getsitepackages()
    for base in roots:
        candidate = Path(base) / "colab_cli" / "client.py"
        if candidate.exists():
            text = candidate.read_text(encoding="utf-8", errors="ignore")
            return 'kwargs["data"] = b"{}"' in text and 'if method == "POST"' in text
    return False


def allocate_managed_session(gpu_choice: dict, run_id: str) -> str:
    return "muse-h3-" + uuid.uuid4().hex[:10]


def download_and_validate_variant(session: str, variant: str, run_id: str, spec=None) -> dict:
    from h3_video_qa import validate_final_video

    out_dir = OUTPUT_ROOT / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remote worker writes output/shao_nian_h3_<output_prefix>.mp4 (already assembled)
    target = out_dir / f"{variant}.mp4"
    run_cli(["download", "-s", session, REMOTE + f"/output/shao_nian_h3_{variant}.mp4", str(target)], timeout=600)
    info = validate_final_video(
        target,
        expected_frames=spec.total_frames if spec is not None else 274,
        expected_fps=spec.fps if spec is not None else 24,
        expected_width=spec.output_width if spec is not None else 1080,
        expected_height=spec.output_height if spec is not None else 1920)
    # Also download the worker metadata json if present.
    meta_target = out_dir / f"{variant}.json"
    try:
        run_cli(["download", "-s", session, REMOTE + f"/output/{variant}.json", str(meta_target)], timeout=120)
    except Exception:
        pass
    return info


def check_archive_metadata(meta: dict, expected_parent: str) -> bool:
    """Drive output parent verification: file must exist, not be trashed,
    and its parents must be exactly the RUN_ID output folder."""
    if not meta or meta.get("trashed"):
        return False
    return expected_parent in (meta.get("parents") or [])


def archive_variant_to_drive(variant: str, run_id: str, qa_files: list | None = None) -> dict:
    """Upload MP4 (+ QA files) to Muse-H3-Video-Outputs/<RUN_ID>/ and
    re-query each file's server metadata. Returns Drive ids."""
    from drive_depot import drive_service, ensure_folder, upload_one, get_file_evidence
    from drive_api import file_digests
    from h3_contract import sha256_file

    service = drive_service()
    out_root = ensure_folder(service, None, "Muse-H3-Video-Outputs", allow_write=True)
    run_folder = ensure_folder(service, out_root, run_id, allow_write=True)
    uploaded = {}
    files = [(OUTPUT_ROOT / run_id / f"{variant}.mp4", f"{variant}.mp4")]
    for extra in (qa_files or []):
        files.append((Path(extra), Path(extra).name))
    for local_path, name in files:
        local_path = Path(local_path)
        if not local_path.is_file():
            raise RuntimeError(f"Archive file missing: {local_path}")
        sha = sha256_file(local_path)
        entry = upload_one(service, local_path, run_folder, name, name, sha, MODEL_HF_REVISION)
        meta = get_file_evidence(service, entry["drive_file_id"])
        if not check_archive_metadata(meta, run_folder):
            raise RuntimeError(f"Drive archive parent/trash check failed for {name}")
        uploaded[name] = {"drive_file_id": entry["drive_file_id"], "size": entry["size"],
                          "server_md5": entry["server_md5"], "sha256": sha, "parent": run_folder}
    return {"output_folder_id": run_folder, "files": uploaded}


def _validate_delivery_inputs(variant: str, run_id: str, video_info: dict, spec=None) -> Path:
    """Fail-closed pre-check shared by deliver_variant_to_drive and the
    idempotent wrapper: the local file must exist and be exactly the
    validated final video video_info describes, with the spec's total
    frames, output size and fps (fps within a 0.5 tolerance). When no
    spec is passed, the run's durable manifest is consulted for its
    recorded TaskSpec; only a manifest with no usable spec falls back
    to the frozen A/B delivery shape (274 / 24 / 1080x1920)."""
    from h3_contract import sha256_file

    if spec is None:
        try:
            from h3_run_manifest import load_run_manifest

            spec = _spec_from_manifest(load_run_manifest(ROOT, run_id) or {})
        except Exception:
            spec = None
    expected_frames = spec.total_frames if spec is not None else 274
    expected_fps = spec.fps if spec is not None else 24
    expected_width = spec.output_width if spec is not None else 1080
    expected_height = spec.output_height if spec is not None else 1920
    local_path = OUTPUT_ROOT / run_id / f"{variant}.mp4"
    if not local_path.is_file():
        raise RuntimeError(f"Delivery refused: local MP4 missing: {local_path}")
    for key in ("frame_count", "width", "height", "fps", "sha256"):
        if key not in video_info:
            raise RuntimeError(f"Delivery refused: video_info lacks {key}")
    if (video_info["frame_count"], video_info["width"], video_info["height"]) != (expected_frames, expected_width, expected_height):
        raise RuntimeError(
            f"Delivery refused: local video is {video_info['frame_count']} frames "
            f"{video_info['width']}x{video_info['height']}, expected {expected_frames} frames "
            f"{expected_width}x{expected_height}")
    fps = video_info.get("fps")
    if not isinstance(fps, (int, float)) or abs(fps - expected_fps) > 0.5:
        raise RuntimeError(
            f"Delivery refused: local video fps={fps!r}, expected {expected_fps}")
    if sha256_file(local_path) != video_info["sha256"]:
        raise RuntimeError(f"Delivery refused: local MP4 SHA-256 does not match validated video_info: {local_path}")
    return local_path


def _recorded_delivery(run_id: str) -> str | None:
    """Manifest-recorded Drive file id for this run, if a previous
    delivery already recorded one. Best-effort: no manifest (or no id)
    simply means 'nothing recorded'."""
    try:
        from h3_run_manifest import load_run_manifest

        artifacts = load_run_manifest(ROOT, run_id).get("artifacts") or {}
        return artifacts.get("drive_file_id") or None
    except Exception:
        return None


def _existing_delivery_evidence(variant: str, run_id: str, video_info: dict,
                                 drive_file_id: str, drive_output_folder_id: str | None,
                                 reused_via: str) -> dict:
    """Delivery evidence for a server-verified file that already exists:
    same shape as a fresh upload, plus reuse markers so callers and
    tests can tell no new upload happened.

    v0.4.0 M040-3 (REQ-10): `reused_existing` does NOT mean a previous
    run's video was reused. It means THIS run's own already-uploaded
    file (recorded in the manifest — the upload succeeded but the
    client never got the receipt, or the worker already uploaded it)
    was server-verified and reused instead of uploading again. The
    inference in this run is fresh. `reused_prior_run` is False here
    and is only ever True when a genuinely earlier run's completed
    video is reused (no such path exists in the current code);
    `worker_upload_verified` records that this run's worker-side
    upload was server-verified. `reuse_note` says the same in plain
    language so a delivery report needs no follow-up question."""
    return {
        "variant": variant, "run_id": run_id,
        "local_video_validated": True,
        "drive_file_id": drive_file_id,
        "drive_upload_verified": True,
        "frames": video_info["frame_count"], "width": video_info["width"],
        "height": video_info["height"], "fps": video_info["fps"],
        "sha256": video_info["sha256"],
        "drive_output_folder_id": drive_output_folder_id,
        "state": "DELIVERY_COMPLETED",
        "reused_existing": True,
        "reused_via": reused_via,
        "worker_upload_verified": True,
        "reused_prior_run": False,
        "reuse_note": ("Same-run delivery: this run's own already-uploaded "
                       "file was server-verified and reused instead of "
                       "uploading again. The inference in this run is "
                       "fresh; no earlier run's video was reused."),
    }


def deliver_variant_to_drive_idempotent(variant: str, run_id: str, video_info: dict,
                                        archive_fn=None, max_attempts: int = 3, spec=None) -> dict:
    """Idempotent delivery (TASK-005 §5, Issue #28). Before uploading, a
    manifest-recorded drive_file_id is server-verified (size + MD5
    against the local file via drive_api.verify_uploaded_file) and reused
    when it matches — this covers the 'upload succeeded but the client
    never got the receipt' case, where the manifest already holds the id
    but the run was never marked delivered.

    A recorded id that does NOT verify is an explicit error, never a
    silent re-upload (the recorded file may be a different video, or the
    manifest may be stale). With no recorded id, the upload path runs:
    upload_one itself reuses a same-name/same-MD5 file in the run folder
    and refuses to overwrite different content, so a retry never creates
    a duplicate or clobbers a correct file."""
    from drive_api import verify_uploaded_file
    from drive_depot import drive_service

    local_path = _validate_delivery_inputs(variant, run_id, video_info, spec)
    recorded_id = _recorded_delivery(run_id)
    if recorded_id:
        service = drive_service()
        try:
            verify_uploaded_file(service, recorded_id, local_path)
        except Exception as e:  # noqa: BLE001 - explicit, never silent
            raise RuntimeError(
                f"Recorded Drive file {recorded_id} for run {run_id} does not "
                f"verify against the local MP4 ({e}); refusing to silently "
                f"re-upload. Inspect the Drive file before re-delivering.") from e
        manifest_artifacts = {}
        try:
            from h3_run_manifest import load_run_manifest

            manifest_artifacts = load_run_manifest(ROOT, run_id).get("artifacts") or {}
        except Exception:
            pass
        # R2: the recorded file just re-verified against the validated
        # local MP4 — persist the trusted output identity now, so a
        # later re-verification can prove the bytes, not just the id.
        trusted = _record_trusted_output(run_id, local_path, video_info)
        evidence = _existing_delivery_evidence(
            variant, run_id, video_info, recorded_id,
            manifest_artifacts.get("drive_output_folder_id"), "recorded_id")
        if trusted:
            evidence.update({"output_size": trusted["output_size"],
                             "output_md5": trusted["output_md5"],
                             "output_sha256": trusted["output_sha256"]})
        return evidence
    return deliver_variant_to_drive(variant, run_id, video_info,
                                    archive_fn=archive_fn, max_attempts=max_attempts, spec=spec)


def deliver_variant_to_drive(variant: str, run_id: str, video_info: dict,
                             archive_fn=None, max_attempts: int = 3, spec=None) -> dict:
    """Archive a locally validated MP4 to Drive AFTER the GPU is stopped.

    Call this only after download_and_validate_variant() has already run
    validate_final_video() on the local file. This helper re-proves the
    file on disk is that validated file (it must exist and its SHA-256
    must match video_info), then uploads with bounded retries and returns
    the delivery evidence. The server-side parent/trash check inside
    archive_variant_to_drive() is what makes drive_upload_verified true —
    a bare upload return is never enough.

    Delivery states (TASK-002 §4.5, TASK-005 §5): INFERENCE_COMPLETED /
    REMOTE_MP4_VALIDATED / LOCAL_MP4_DOWNLOADED / LOCAL_MP4_VALIDATED are
    recorded by run_variant before this call; this helper covers
    DURABLE_UPLOAD_STARTED (first attempt) / DURABLE_UPLOAD_VERIFIED
    (server-confirmed) in the manifest, and the caller records DELIVERED
    when it marks DRIVE_VERIFIED.

    On failure after max_attempts it raises RuntimeError stating the
    local MP4 path: the GPU is already stopped, so the correct recovery
    is an archive-only retry — never a re-run of the inference.
    """
    archive_fn = archive_fn or archive_variant_to_drive
    local_path = _validate_delivery_inputs(variant, run_id, video_info, spec)
    _manifest_update(run_id, artifacts={"delivery_state": "DURABLE_UPLOAD_STARTED"})
    last_error = None
    for attempt in range(1, max_attempts + 1):
        record({"event": "drive_upload_started", "variant": variant, "run_id": run_id, "attempt": attempt})
        try:
            result = archive_fn(variant, run_id)
            entry = (result.get("files") or {}).get(f"{variant}.mp4")
            if not entry or not entry.get("drive_file_id"):
                raise RuntimeError("Archive returned no Drive file id for the MP4")
            # R2: the local MP4 was just re-proven against video_info and
            # the Drive archive succeeded — persist the trusted output
            # identity (size / MD5 / SHA-256 of the validated bytes) so a
            # later re-verification can prove the bytes, not just the id.
            trusted = _record_trusted_output(run_id, local_path, video_info)
            evidence = {
                "variant": variant, "run_id": run_id,
                "local_video_validated": True,
                "drive_file_id": entry["drive_file_id"],
                "drive_upload_verified": True,
                "frames": video_info["frame_count"], "width": video_info["width"],
                "height": video_info["height"], "fps": video_info["fps"],
                "sha256": video_info["sha256"],
                "drive_output_folder_id": result.get("output_folder_id"),
                "state": "DELIVERY_COMPLETED",
            }
            if trusted:
                evidence.update({"output_size": trusted["output_size"],
                                 "output_md5": trusted["output_md5"],
                                 "output_sha256": trusted["output_sha256"]})
            record({"event": "drive_upload_verified", "variant": variant, "run_id": run_id,
                    "drive_file_id": entry["drive_file_id"]})
            _manifest_update(run_id, artifacts={"delivery_state": "DURABLE_UPLOAD_VERIFIED"})
            return evidence
        except Exception as e:  # noqa: BLE001 - retry, then report the last error
            last_error = e
            record({"event": "drive_upload_failed", "variant": variant, "run_id": run_id,
                    "attempt": attempt, "error": str(e)[:300]})
            if attempt < max_attempts:
                time.sleep(5)
    raise RuntimeError(
        f"Drive delivery failed after {max_attempts} attempts; local MP4 preserved at {local_path} "
        f"(sha256 {video_info['sha256'][:16]}...). Re-run archive only, do NOT re-run inference. "
        f"Last error: {last_error}")


def stop_and_verify_session(session: str) -> dict:
    """Stop a managed session and verify it is gone. The stop verdict
    comes only from the three-state query (TASK-005 §3, Issue #24):
    STOPPED = confirmed gone; ACTIVE = still there, retry the stop;
    UNKNOWN = cannot confirm — record a stop_error, retry bounded, and
    never report stopped_confirmed. Balance/rate for the audit record is
    best-effort and never decides the verdict.

    TASK-006 P0-A (Issue #42): this function is the single place that
    marks the managed record stopped, and only on a confirmed STOPPED
    verdict. A marking failure never overturns a confirmed stop — the
    record stays stale-active, which reconcile repairs from live
    evidence. On an unconfirmed stop the record is deliberately left
    `active` (session id, run id, task id, deadline all retained), so
    no later path can mistake the GPU for released."""
    from h3_session_watchdog import SessionState, mark_session_stopped, query_session_state

    stop_ok = False
    last_state = SessionState.UNKNOWN
    for attempt in range(3):
        try:
            state = query_session_state(session)
            last_state = state
            if state is SessionState.STOPPED:
                stop_ok = True
                break
            if state is SessionState.UNKNOWN:
                record({"event": "stop_error", "session": session, "attempt": attempt + 1,
                        "error": "session state UNKNOWN after stop query; not treating as stopped"})
                time.sleep(3)
                continue
            run_cli(["stop", "-s", session], timeout=65)
            state = query_session_state(session)
            last_state = state
            if state is SessionState.STOPPED:
                stop_ok = True
                try:
                    live = read_live_usage(_COLAB_AUTH)
                    record({"event": "stopped", "session": session,
                            "balance": live.get("balance"), "rate": live.get("rate")})
                except Exception:  # noqa: BLE001 - audit record is best-effort
                    record({"event": "stopped", "session": session})
                break
            if state is SessionState.UNKNOWN:
                record({"event": "stop_error", "session": session, "attempt": attempt + 1,
                        "error": "session state UNKNOWN after stop; not treating as stopped"})
        except Exception as e:  # noqa: BLE001
            record({"event": "stop_error", "session": session, "attempt": attempt + 1, "error": str(e)[-250:]})
        time.sleep(3)
    record_marked = False
    if stop_ok:
        try:
            record_marked = mark_session_stopped(session, SessionState.STOPPED)
        except Exception:  # noqa: BLE001 - marking is best-effort, never overturns a confirmed stop
            record_marked = False
        _confirm_gpu_lease_stopped(session)
    if not stop_ok:
        record({"event": "CRITICAL_ORPHAN_RISK", "session": session})
    return {"session": session, "stopped_confirmed": stop_ok, "state": last_state.value,
            "record_marked": record_marked}


def _lease_registry():
    """Lease registry with the Drive mirror (TASK-006 P0-C). The Drive
    service is built lazily inside the mirror backend, so constructing
    the registry never needs google libs up front."""
    from h3_gpu_lease_registry import DriveMirrorBackend, LeaseRegistry

    return LeaseRegistry(mirror=DriveMirrorBackend())


def _register_gpu_lease(session: str, gpu_model: str, run_id: str,
                        production_task_id: str, stop_deadline_utc: str,
                        budget_cap_cu: float, max_wall_sec=None) -> dict:
    """Register the lease for a just-allocated session (TASK-006 P0-C).
    Raises on local registry failure: the caller lets the exception
    propagate so the outer finally stops the session — an unregistered
    lease is invisible to the backup executor, so the run must not
    proceed. The mirror write is best-effort inside register_lease.
    `max_wall_sec` (TASK-007) sets the lease's absolute physical cap
    `emergency_deadline_utc` (started + max_wall + 900 s), past which
    the executor may stop even an unfinalised lease."""
    from h3_gpu_lease_registry import current_owner_id

    registry = _lease_registry()
    return registry.register_lease(
        session, run_id, production_task_id, gpu_model,
        stop_deadline_utc, budget_cap_cu, current_owner_id(),
        max_wall_sec=max_wall_sec)


def _update_gpu_lease_deadline(session: str, stop_deadline_utc: str) -> None:
    """Fail-closed lease deadline finalisation, 3 attempts (TASK-007).
    A local registry write failure raises after the retries: the caller
    lets it propagate so the outer finally stops the session — an
    unfinalised lease is invisible to the backup executor except past
    its emergency cap. Only a Drive mirror failure degrades to a
    warning event (the registry records mirror_pending and retries on
    the next mutation). A lease that no longer exists is a warning,
    not a raise: there is nothing to finalise."""
    registry = _lease_registry()
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            updated = registry.update_deadline(session, stop_deadline_utc,
                                               final=True)
            if updated is None:
                record({"event": "lease_deadline_missing", "session": session,
                        "deadline_utc": stop_deadline_utc})
                return
            if registry.mirror_pending():
                record({"event": "lease_mirror_pending", "session": session,
                        "deadline_utc": stop_deadline_utc})
            return
        except Exception as e:  # noqa: BLE001 - retried, then raised
            last_error = e
            if attempt < 2:
                time.sleep(2)
    record({"event": "lease_deadline_sync_failed", "session": session,
            "deadline_utc": stop_deadline_utc,
            "error": type(last_error).__name__ if last_error else "unknown"})
    if last_error is not None:
        raise last_error


def _maybe_refresh_session_deadline(ctx: dict, *, live_rate, live_balance_cu,
                                    session_spent_cu: float = 0.0) -> str | None:
    """Dynamically refresh the watchdog + lease session deadline once a
    real positive burn rate appears (v0.4.2 M042-3).

    The session was built while the billing table had not ticked yet, so
    its initial deadline used the conservative rate ceiling (the GPU's
    max_rate_cu_h, 14.0 CU/h) — a hard deadline ~2h05m in, far earlier
    than the budget allows at the real rate. Once the first real
    positive rate ``0 < live_rate <= args.max_rate_cu_h`` is read, the
    legal remaining time is recomputed from that rate, the CU already
    spent, the per-session budget cap, the current subtask ledger
    hard-stop, and the session physical lifetime cap (started_at +
    MAX_SESSION_SECONDS = 14400 s); the watchdog record and the GPU
    lease are then updated synchronously, plus the in-memory and ledger
    session_deadline_utc, so the controller poll window and the watchdog
    hard deadline stay in sync and never cross any budget or 4 h
    lifetime red line.

    ``ctx`` is the mutable refresh context _run_variant_inner builds
    after allocation: {"session", "args", "ledger", "ledger_path",
    "session_started_at_utc", "current_deadline_utc", "lagging",
    "refreshed"}. Returns the new deadline ISO string, or None when no
    refresh applies (not lagging, already refreshed, no real rate, or
    the recompute refuses). A failed refresh never raises and never
    kills the run: the old (conservative) deadline still stands, and
    the failure is recorded."""
    if not isinstance(ctx, dict) or ctx.get("refreshed") \
            or not ctx.get("lagging"):
        return None
    try:
        rate = float(live_rate)
    except (TypeError, ValueError):
        return None
    args = ctx.get("args")
    max_rate = float(getattr(args, "max_rate_cu_h", 14.0)) \
        if args is not None else 14.0
    if rate <= 0 or rate > max_rate:
        return None
    session = ctx.get("session")
    if not session:
        return None
    ledger = ctx.get("ledger") or {}
    try:
        budget_sec = allowed_runtime_seconds(
            rate, live_balance_cu, ledger,
            session_spent_cu=float(session_spent_cu or 0.0), unbilled_cu=0.0)
    except Exception as e:  # noqa: BLE001 - the recompute refuses; keep the old deadline
        record({"event": "session_deadline_refresh_skipped",
                "session": session, "rate_cu_h": rate,
                "error": str(e)[:200]})
        return None
    max_wall = int(getattr(args, "max_wall_sec", MAX_SESSION_SECONDS)) \
        if args is not None else MAX_SESSION_SECONDS
    budget_sec = min(budget_sec, max_wall)
    started = ctx.get("session_started_at_utc")
    if started:
        try:
            st_dt = datetime.datetime.fromisoformat(
                str(started).replace("Z", "+00:00"))
            if st_dt.tzinfo is None:
                st_dt = st_dt.replace(tzinfo=datetime.timezone.utc)
            remaining_lifetime = int(
                MAX_SESSION_SECONDS
                - (datetime.datetime.now(datetime.timezone.utc) - st_dt).total_seconds())
            budget_sec = min(budget_sec, remaining_lifetime)
        except ValueError:
            pass
    if budget_sec < 300:
        record({"event": "session_deadline_refresh_skipped",
                "session": session, "rate_cu_h": rate,
                "error": f"recomputed wall time {budget_sec}s < 300s floor"})
        return None
    old_deadline = ctx.get("current_deadline_utc")
    new_deadline = (datetime.datetime.now(datetime.timezone.utc)
                    + datetime.timedelta(seconds=budget_sec))
    new_iso = new_deadline.isoformat()
    if old_deadline is not None and new_iso == str(old_deadline):
        ctx["refreshed"] = True
        return None
    try:
        from h3_session_watchdog import update_session_deadline

        update_session_deadline(session, new_iso)
    except Exception as e:  # noqa: BLE001 - refresh must not kill the run
        record({"event": "session_deadline_refresh_failed",
                "session": session, "rate_cu_h": rate,
                "error": str(e)[:200]})
        return None
    try:
        _update_gpu_lease_deadline(session, new_iso)
    except Exception as e:  # noqa: BLE001 - watchdog moved; lease divergence is recorded
        record({"event": "session_deadline_lease_refresh_failed",
                "session": session, "rate_cu_h": rate,
                "deadline_utc": new_iso, "error": str(e)[:200]})
        return None
    try:
        ledger["session_deadline_utc"] = new_iso
    except Exception:  # noqa: BLE001 - in-memory ledger annotation is best-effort
        pass
    _record_queue_deadlines_in_ledger(
        getattr(args, "production_task_id", "") if args is not None else "",
        session_deadline_utc=new_iso)
    ctx["current_deadline_utc"] = new_iso
    ctx["refreshed"] = True
    record({"event": "session_deadline_refreshed",
            "session": session, "rate_cu_h": rate,
            "old_deadline_utc": old_deadline, "new_deadline_utc": new_iso,
            "budget_sec": budget_sec})
    return new_iso


def _confirm_gpu_lease_stopped(session: str) -> None:
    """Best-effort: mark the lease stopped after a confirmed stop
    (TASK-006 P0-C). Never raises; a failure is an audit event only —
    the confirmed stop stands, and reconcile repairs the lease from
    live evidence."""
    try:
        _lease_registry().confirm_stopped(session, "STOPPED")
    except Exception as e:  # noqa: BLE001 - marking is best-effort only
        record({"event": "lease_confirm_failed", "session": session,
                "error": type(e).__name__})


def reconcile_run_state(run_id: str) -> dict:
    from h3_session_watchdog import reconcile_on_startup

    ledger = None
    if LEDGER_PATH.exists():
        ledger = json.loads(LEDGER_PATH.read_text())
        try:
            live = read_live_usage(_COLAB_AUTH)
            reconcile_budget(ledger, live["balance"], LEDGER_PATH)
        except Exception as e:  # noqa: BLE001
            ledger = {**ledger, "reconcile_error": str(e)[:300]}
    return {"run_id": run_id, "ledger": ledger, "watchdog": reconcile_on_startup(_COLAB_AUTH)}


def _wait_watchdog_ready(proc, ready_path: Path, session: str, production_task_id: str,
                         timeout_sec: float = 15.0) -> dict:
    """Fail-closed watchdog startup gate (TASK-002 §6.1). Wait until the
    watchdog process proves it is ready — alive, holding this session's
    record, bound to the same production task — by writing `ready_path`.
    Any other outcome (early exit, readiness mismatch, timeout) raises
    WATCHDOG_NOT_RUNNING so the caller aborts before inference and the
    outer finally releases the just-created GPU session."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"WATCHDOG_NOT_RUNNING: watchdog exited with code {proc.returncode} "
                f"before signalling readiness for session {session}")
        if ready_path.exists():
            try:
                ready = json.loads(ready_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001 - partial write; keep waiting
                pass
            else:
                if ready.get("session_id") == session and ready.get("production_task_id") == production_task_id:
                    return ready
                raise RuntimeError(
                    "WATCHDOG_NOT_RUNNING: watchdog readiness mismatch for session "
                    f"{session}: got {ready}")
        time.sleep(0.25)
    raise RuntimeError(
        f"WATCHDOG_NOT_RUNNING: watchdog did not signal readiness for session {session} "
        f"within {timeout_sec:g}s")


def _start_watchdog(args, session: str, run_dir: Path, variant: str,
                    *, max_attempts: int = 2) -> object:
    """Start the session watchdog and wait for its readiness proof
    (v0.4.0 M040-2, REQ-06).

    The first readiness failure is retried in place: the dead proc is
    terminated, any stale readiness file is removed (a leftover proof
    from the failed attempt must never satisfy the next attempt's
    wait), and a fresh watchdog is started once. Only a second
    consecutive failure raises WATCHDOG_NOT_RUNNING — the DUAL run
    lost its warm session on the FIRST probe failure with no retry,
    even though the session itself was healthy. Returns the running
    Popen object; the caller owns it (terminate only after a
    confirmed stop, per the outer finally)."""
    ready_path = run_dir / f"watchdog_{variant}_ready.json"
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            ready_path.unlink(missing_ok=True)
        except OSError:
            pass
        proc = subprocess.Popen(
            [sys.executable, str(ROOT / "h3_session_watchdog.py"), "watch", "--session", session,
             "--production-task-id", getattr(args, "production_task_id", PRODUCTION_TASK_ID),
             "--ready-file", str(ready_path)],
            stdout=open(run_dir / f"watchdog_{variant}.log", "a"),
            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
        )
        try:
            ready = _wait_watchdog_ready(proc, ready_path, session, args.production_task_id)
            record({"event": "watchdog_ready", "session": session, "ready_file": str(ready_path),
                    "attempt": attempt})
            return proc
        except Exception as e:  # noqa: BLE001 - retry once, then raise
            last_exc = e
            record({"event": "watchdog_ready_failed", "session": session,
                    "attempt": attempt, "error": str(e)[:300]})
            try:
                if proc.poll() is None:
                    proc.terminate()
            except Exception:  # noqa: BLE001 - already failing; do not mask it
                pass
            if attempt < max_attempts:
                record({"event": "watchdog_ready_retry", "session": session,
                        "attempt": attempt, "error": str(e)[:300],
                        "detail": "first readiness probe failed; "
                                  "relaunching the watchdog in place"})
                continue
            raise
    raise RuntimeError(f"WATCHDOG_NOT_RUNNING: watchdog failed to start: {last_exc}") from last_exc


def _manifest_update(run_id: str, **kwargs) -> None:
    """Best-effort durable-manifest update (TASK-005 §4.1). Never raises
    into the run: the manifest is observability, and GPU/budget safety
    never depends on it. A failure is recorded as a manifest_error event."""
    try:
        from h3_run_manifest import update_run

        update_run(ROOT, run_id, **kwargs)
    except Exception as e:  # noqa: BLE001 - manifest must not break the run
        try:
            record({"event": "manifest_error", "run_id": run_id, "error": str(e)[:300]})
        except Exception:
            pass


def _manifest_update_strict(run_id: str, **kwargs) -> None:
    """Strict durable-manifest update (TASK-HOTFIX-016 P0-B).

    Unlike `_manifest_update` this RAISES on failure, and when a
    session_id is written it re-reads the manifest and verifies the
    value landed. Use it only where the run's recovery identity depends
    on the write: the pre-allocation session pre-registration and the
    post-allocation GPU_ALLOCATED move. A failed strict write must
    refuse the GPU (pre-allocation) or fail the run (post-allocation),
    never proceed as if the identity had been recorded."""
    from h3_run_manifest import load_run_manifest, update_run

    update_run(ROOT, run_id, **kwargs)
    session_id = kwargs.get("session_id")
    if session_id:
        landed = load_run_manifest(ROOT, run_id).get("session_id")
        if landed != session_id:
            raise RuntimeError(
                f"manifest session id did not land for run {run_id}: "
                f"wrote {session_id!r}, read back {landed!r}")


# Delivery states at or after the worker's remote upload: a local
# TEMPORARY / COMPLETE_LOCAL write against one of these is a stale
# double-writer write-back (REQ-09).
_DELIVERY_AT_LEAST_REMOTE_VERIFIED = (
    "REMOTE_UPLOAD_VERIFIED", "DURABLE_UPLOAD_STARTED",
    "DURABLE_UPLOAD_VERIFIED", "DELIVERED")


def _manifest_update_delivery_state(run_id: str, **kwargs) -> bool:
    """_manifest_update with a forward-only delivery_state write
    (v0.4.0 M040-3, REQ-09).

    Callers pass the same kwargs as _manifest_update, with the
    intended delivery_state inside artifacts. When the manifest is
    already at REMOTE_UPLOAD_VERIFIED or later and the requested
    state is the local TEMPORARY / COMPLETE_LOCAL, the
    delivery_state write is dropped (the other kwargs — task_state,
    local hashes — still apply) and a
    delivery_state_stale_write_skipped event is recorded. The DUAL
    run's worker/controller double-writer therefore no longer
    produces a backward write at all; the manifest's own guard
    (DELIVERY_STATE_STALE_WRITE warning) stays as the last line of
    defence for any other writer. Returns True when the
    delivery_state was written (or was not requested), False when it
    was skipped."""
    artifacts = kwargs.get("artifacts") or {}
    new_state = artifacts.get("delivery_state")
    if new_state in ("TEMPORARY", "COMPLETE_LOCAL"):
        try:
            from h3_run_manifest import load_run_manifest

            current = ((load_run_manifest(ROOT, run_id) or {}).get("artifacts")
                       or {}).get("delivery_state")
        except Exception:  # noqa: BLE001 - unreadable manifest: fall through
            current = None
        if current in _DELIVERY_AT_LEAST_REMOTE_VERIFIED:
            record({"event": "delivery_state_stale_write_skipped",
                    "run_id": run_id,
                    "current_delivery_state": current,
                    "skipped_delivery_state": new_state})
            remaining = {k: v for k, v in artifacts.items()
                         if k != "delivery_state"}
            _manifest_update(run_id, **{**kwargs, "artifacts": remaining})
            return False
    _manifest_update(run_id, **kwargs)
    return True


def _current_source_commit() -> str:
    """The commit this controller code came from (TASK-007.1, fix 3).
    Delegates to h3_environment.resolve_source_commit: git HEAD in a
    checkout, else the sync's RELEASE_COMMIT file in a non-git
    production dir, else "". The old code ran `git rev-parse HEAD`
    inline here and in _resume_run, which returned "" in production
    (no .git) — run manifests recorded an empty code_commit and the
    resume version check silently skipped."""
    try:
        from h3_environment import resolve_source_commit

        return resolve_source_commit(ROOT)
    except Exception:
        return ""


def _manifest_create(args, ledger, spec=None) -> None:
    """Best-effort manifest creation at task authorization (TASK-005
    §4.1). Never raises into the run. The TaskSpec (when given) is
    recorded in artifacts.task_spec so resume can rebuild the exact
    task the run started with; the manifest's variant field carries
    the spec output_prefix."""
    try:
        import hashlib

        from h3_run_manifest import create_run_manifest, update_run

        code_commit = _current_source_commit()

        def _sha(path):
            try:
                return hashlib.sha256(Path(path).read_bytes()).hexdigest()
            except Exception:
                return ""

        budget = {}
        if ledger:
            budget = {"project_budget_cu": ledger.get("project_budget_cu"),
                      "spent_cu": ledger.get("max_observed_spent_cu"),
                      "hard_stop_balance_cu": ledger.get("hard_stop_balance_cu")}
        create_run_manifest(ROOT, args.production_task_id, args.run_id,
                            variant=spec.output_prefix if spec is not None else args.variant, code_commit=code_commit,
                            workflow_sha256=_sha(args.workflow_api),
                            model_manifest_sha256=_sha(args.cache_manifest),
                            budget=budget)
        if spec is not None:
            update_run(ROOT, args.run_id, artifacts={"task_spec": spec.to_dict()})
    except Exception as e:  # noqa: BLE001
        try:
            record({"event": "manifest_error", "run_id": args.run_id, "error": str(e)[:300]})
        except Exception:
            pass


# ---------------------------------------------------------------------------
# TASK-005 §4.2 (Issue #27): recoverable control plane.
#
# The old controller held ONE long blocking `colab exec` of the remote
# worker script as its only control channel. When the Muse VM
# restarted on 2026-11-12 (B run, ~09:48 UTC) that exec died with the
# controller and nobody could tell where the worker had got to — the
# orphaned A100 had to be stopped blind and the run was lost.
#
# The new shape: the worker runs DETACHED (launcher starts it and returns
# immediately), writes a durable job state file on the VM after every
# phase, and the controller polls that file with short exec calls. A
# controller restart is recovered by `resume`, which reconciles the
# manifest, the real session state, the worker state, the ledger, local
# outputs and Drive evidence before doing anything.
# ---------------------------------------------------------------------------

class WorkerPollError(RuntimeError):
    """One worker-state poll failed (exec error, timeout, missing or
    corrupt state file). The worker may still be alive; callers retry a
    bounded number of times, then fail closed."""


# Job stages (h3_job_state) -> manifest stages (h3_run_manifest).
# None means "heartbeat only": the manifest already sits at that stage.
JOB_STAGE_TO_MANIFEST_STAGE = {
    "JOB_STARTED": None,
    "RESTORING_MODELS": None,
    "MODELS_READY": "MODELS_READY",
    "INFERENCE_RUNNING": None,
    "INFERENCE_COMPLETED": "INFERENCE_COMPLETED",
    "VIDEO_READY": None,  # handled by the caller (download path)
    "FAILED": None,  # handled by the caller (raises)
}


def _upload_wall_seconds(evidence: dict) -> float | None:
    """Elapsed upload wall time in seconds from the worker evidence
    timestamps (ISO UTC, Z-suffixed). None when either timestamp is
    missing or unparsable — the evidence is still recorded; only the
    derived wall time is absent."""
    try:
        import datetime

        fmt = "%Y-%m-%dT%H:%M:%SZ"
        start = datetime.datetime.strptime(
            evidence["upload_started_at_utc"], fmt).replace(
                tzinfo=datetime.timezone.utc)
        finish = datetime.datetime.strptime(
            evidence["upload_finished_at_utc"], fmt).replace(
                tzinfo=datetime.timezone.utc)
        return round((finish - start).total_seconds(), 3)
    except Exception:
        return None


def _record_remote_upload(run_id: str, state: dict) -> dict | None:
    """Record worker-side remote-upload evidence in the durable manifest
    (TASK-006 P1-A). The worker's job state carries `remote_upload`
    (evidence) or `remote_upload_failed` (error type) as top-level keys.
    A verified worker upload means a Drive copy existed BEFORE the GPU
    stop, so drive_verified_before_stop is recorded honestly; the task
    axis still reaches DRIVE_VERIFIED only after the stop, when the
    tail re-verifies the recorded id server-side against the local MP4
    (deliver_variant_to_drive_idempotent reuses a recorded id only
    after that verify). Returns the evidence dict or None.
    Best-effort: never raises."""
    try:
        evidence = (state or {}).get("remote_upload")
        if isinstance(evidence, dict) and evidence.get("drive_file_id"):
            already_recorded = _recorded_delivery(run_id) == evidence["drive_file_id"]
            artifacts = {
                "delivery_state": "REMOTE_UPLOAD_VERIFIED",
                "remote_upload": evidence,
                "drive_file_id": evidence["drive_file_id"],
                "drive_verified_before_stop": True,
            }
            if evidence.get("drive_output_folder_id"):
                artifacts["drive_output_folder_id"] = evidence["drive_output_folder_id"]
            # GPU cost of the worker-side upload: the wall time is
            # recorded here from the evidence timestamps. The CU cost
            # is wall_seconds x live session rate / 3600; the rate
            # lives in the ledger/live inspect, so the CU attribution
            # is derived by the operator from these two numbers, not
            # computed in this helper.
            wall = _upload_wall_seconds(evidence)
            if wall is not None:
                artifacts["upload_wall_seconds"] = wall
            _manifest_update(run_id, artifacts=artifacts)
            if not already_recorded:
                record({"event": "remote_upload_verified", "run_id": run_id,
                        "drive_file_id": evidence["drive_file_id"],
                        "size": evidence.get("size"),
                        "sha256": (evidence.get("sha256") or "")[:16],
                        "reused": bool(evidence.get("reused"))})
            return evidence
        failed = (state or {}).get("remote_upload_failed")
        if isinstance(failed, dict):
            record({"event": "remote_upload_failed", "run_id": run_id,
                    "error_type": failed.get("error_type"),
                    "error": str(failed.get("error", ""))[:300]})
    except Exception:
        pass
    return None


def _record_coldstart_metrics(run_id: str, state: dict) -> dict | None:
    """Persist the worker's cold-start report from a polled job state
    (v0.2.0 F5). The worker writes it via write_job_state's ``extra``
    when setup succeeds, so it appears in the state dict the
    controller polls. Returns the validated report or None (absent or
    invalid). Best-effort: never raises — telemetry must not break a
    run. A corrupt report is logged, never persisted."""
    try:
        metrics = (state or {}).get("coldstart_metrics")
        if metrics is None:
            return None
        from h3_run_manifest import validate_coldstart_metrics

        validated = validate_coldstart_metrics(metrics)
        # v0.2.1 P3: a cold-start report proves setup completed, so
        # MODELS_READY was crossed even if no poll caught it.
        _backfill_models_ready_if_needed(run_id)
        _manifest_update(run_id, coldstart_metrics=validated)
        try:
            from h3_run_manifest import record_audit_event

            record_audit_event(ROOT, run_id, "COLDSTART_METRICS",
                               {"setup_seconds": validated.get("setup_seconds")})
        except Exception:
            pass
        return validated
    except Exception as e:  # noqa: BLE001 - telemetry only
        try:
            record({"event": "coldstart_metrics_invalid", "run_id": run_id,
                    "error": str(e)[:200]})
        except Exception:
            pass
        return None


# Remote worker stages that can only be reached after ComfyUI models
# and /object_info validation have succeeded. Because the worker moves
# from MODELS_READY -> INFERENCE_RUNNING in milliseconds while the
# controller polls every 60s, seeing any of these stages (or
# coldstart_metrics) proves MODELS_READY was crossed and triggers a
# monotonic backfill (v0.2.1 P3).
_STAGES_IMPLYING_MODELS_READY = {
    "INFERENCE_RUNNING",
    "INFERENCE_COMPLETED",
    "VIDEO_READY",
}


def _backfill_models_ready_if_needed(run_id: str) -> bool:
    """Monotonically backfill MODELS_READY if the run manifest is still
    prior to MODELS_READY in TASK_STAGES (v0.2.1 P3). Never attempts a
    backward move and never raises."""
    try:
        from h3_run_manifest import TASK_STAGES, load_run_manifest

        manifest = load_run_manifest(ROOT, run_id)
        if not manifest:
            return False
        current = manifest.get("task_state", "")
        if current in TASK_STAGES and TASK_STAGES.index(current) < TASK_STAGES.index("MODELS_READY"):
            _manifest_update(run_id, task_state="MODELS_READY",
                             last_verified_stage="MODELS_READY")
            return True
    except Exception:
        pass
    return False


def _manifest_worker_state(run_id: str, state: dict) -> None:
    """Record a polled worker state in the durable manifest (best-effort).
    Forward-only enforcement lives in update_run: a stale or out-of-order
    poll is refused and logged as an anomaly, never applied."""
    stage = (state or {}).get("stage")
    has_coldstart = isinstance((state or {}).get("coldstart_metrics"), dict) and bool(
        (state or {}).get("coldstart_metrics")
    )
    if stage in _STAGES_IMPLYING_MODELS_READY or has_coldstart:
        _backfill_models_ready_if_needed(run_id)
    manifest_stage = JOB_STAGE_TO_MANIFEST_STAGE.get(stage)
    if manifest_stage:
        _manifest_update(run_id, task_state=manifest_stage,
                         last_verified_stage=manifest_stage)
    else:
        _manifest_update(run_id, heartbeat=True)
    # TASK-006 P1-A: a poll that catches the worker's upload evidence
    # records it immediately, so a controller restart after VIDEO_READY
    # still finds the Drive id in the manifest.
    _record_remote_upload(run_id, state)
    # v0.2.0 F5: the same poll catches the cold-start report.
    _record_coldstart_metrics(run_id, state)


def _handle_token_refresh_request(session: str, run_id: str, run_dir,
                                  renewal_state: dict, state: dict) -> None:
    """Serve one worker token-renewal request (TASK-006 P0-B).

    The worker asks through its durable job state
    (``token_refresh_requested``: token id + timestamp) when its
    short-lived Drive token is inside the renewal margin. The
    controller mints a fresh read-only token and uploads it as a new
    0600 file; the worker's provider picks it up on its next
    get_token() call. Bounded by MAX_TOKEN_RENEWALS per run; a
    renewal failure is recorded but never raises here — the worker
    fails closed on token expiry, and a renewal failure must not kill
    an otherwise healthy poll loop. Only token ids are recorded,
    never token values."""
    from h3_drive_download import MAX_TOKEN_RENEWALS
    import h3_drive_token

    req = (state or {}).get("token_refresh_requested")
    if not isinstance(req, dict):
        return
    token_id = req.get("token_id")
    if not token_id or token_id == renewal_state.get("last_token_id"):
        return  # already served this token, or nothing to serve
    if renewal_state.get("count", 0) >= MAX_TOKEN_RENEWALS:
        record({"event": "token_renewal_refused", "session": session,
                "run_id": run_id, "token_id": token_id,
                "reason": f"max renewals reached ({MAX_TOKEN_RENEWALS})"})
        renewal_state["last_token_id"] = token_id
        return
    # TASK-006 P1-A: the scope tells the controller which token to mint
    # and which remote file to replace. drive.file renews the worker
    # upload token; anything else (including a missing scope, for
    # backward compatibility) renews the read-only download token.
    if req.get("scope") == "drive.file":
        remote_name = "drive_upload_token.json"
        mint_fn = h3_drive_token.mint_file_token
    else:
        remote_name = "drive_token.json"
        mint_fn = h3_drive_token.mint_readonly_token
    try:
        doc = mint_fn()
        _upload_drive_token(session, run_dir, doc, remote_name)
        renewal_state["count"] = renewal_state.get("count", 0) + 1
        renewal_state["last_token_id"] = token_id
        record({"event": "token_renewed", "session": session,
                "run_id": run_id, "token_id": doc["token_id"],
                "remote_name": remote_name,
                "renewals_used": renewal_state["count"]})
    except Exception as e:  # noqa: BLE001 - recorded, worker fails closed
        record({"event": "token_renewal_failed", "session": session,
                "run_id": run_id, "token_id": token_id,
                "error_type": type(e).__name__})


def _make_worker_state_handler(run_id: str, session: str, run_dir,
                               renewal_state: dict):
    """Combine the manifest heartbeat with token-renewal service into
    the single on_state callback wait_for_worker expects."""
    def _handler(state: dict) -> None:
        _manifest_worker_state(run_id, state)
        _handle_token_refresh_request(session, run_id, run_dir,
                                      renewal_state, state)

    return _handler


def launch_worker(session: str, bundled: bool = False) -> dict:
    """Short-start the detached worker. Returns the launch record
    (run_id, variant, pid, state_file, log_file). Raises on any launch
    failure: a launch that cannot be observed fails fast here instead of
    leaving an untracked worker behind on a paid GPU.

    With ``bundled=True`` (v0.3.0 M2) the launch execs
    ``h3_bootstrap_stage2.py``, which extracts the Stage-2 tar and then
    invokes the same ``h3_worker_launcher.main()``; the launch JSON it
    prints is parsed the same way.
    """
    script = ROOT / ("h3_bootstrap_stage2.py" if bundled else "h3_worker_launcher.py")
    result = exec_script(session, script, timeout=180)
    text = (result or {}).get("stdout", "") or ""
    for line in text.splitlines():
        if line.startswith("MUSE_H3_LAUNCH_JSON:"):
            return json.loads(line.split("MUSE_H3_LAUNCH_JSON:", 1)[1].strip())
    tail = (text + "\n" + ((result or {}).get("stderr", "") or ""))[-1500:]
    raise RuntimeError(
        f"Worker launcher did not print MUSE_H3_LAUNCH_JSON; launcher output tail:\n{tail}")


def poll_worker(session: str) -> dict:
    """One short probe of the worker's durable job state. Returns the
    state dict. Raises WorkerPollError on exec failure, timeout, a
    missing/corrupt state file, or an incomplete record — never a silent
    'no worker' answer."""
    try:
        result = _call_with_transient_retry(
            lambda: exec_script(session, ROOT / "h3_job_probe.py", timeout=90),
            max_attempts=5,
            delays=(5, 10, 20, 30),
        )
    except Exception as e:  # noqa: BLE001 - any exec failure is a poll failure
        raise WorkerPollError(f"probe exec failed: {e}") from e
    text = (result or {}).get("stdout", "") or ""
    for line in text.splitlines():
        if line.startswith("MUSE_H3_JOB_STATE_JSON:"):
            try:
                state = json.loads(line.split("MUSE_H3_JOB_STATE_JSON:", 1)[1].strip())
            except json.JSONDecodeError as e:
                raise WorkerPollError(f"probe returned unparseable state JSON: {e}") from e
            if not isinstance(state, dict) or not state.get("run_id") \
                    or not state.get("variant") or not state.get("stage"):
                raise WorkerPollError(f"probe returned an incomplete state record: {state!r}"[:300])
            return state
        if line.startswith("MUSE_H3_JOB_STATE_MISSING"):
            raise WorkerPollError(
                "job state file missing on the remote (worker never started or the VM lost the workdir)")
        if line.startswith("MUSE_H3_JOB_STATE_CORRUPT"):
            raise WorkerPollError(f"job state file corrupt on the remote: {line[:300]}")
    tail = (text + "\n" + ((result or {}).get("stderr", "") or ""))[-1000:]
    raise WorkerPollError(f"probe printed no job state marker; probe output tail:\n{tail}")


def check_job_done_info(done_info, variant: str, spec=None) -> dict:
    """Fail-closed validation of a VIDEO_READY output record, mirroring
    check_worker_done_marker's contract for the detached path: the record
    must name a final MP4 with the spec's total frames and a SHA-256
    (only the spec-less legacy path expects the frozen 274-frame shape).
    The remote ffprobe check and the local validation after download are
    still the real gates; this only proves the worker claims a complete
    output."""
    if not isinstance(done_info, dict):
        raise RuntimeError(
            f"Worker VIDEO_READY record is not an object for variant {variant}: {done_info!r}"[:300])
    expected_frames = spec.total_frames if spec is not None else 274
    if done_info.get("frames") != expected_frames:
        raise RuntimeError(
            f"Worker VIDEO_READY record has frames={done_info.get('frames')!r}, expected {expected_frames}")
    if not done_info.get("file") or not done_info.get("sha256"):
        raise RuntimeError(
            f"Worker VIDEO_READY record is missing file/sha256: {done_info!r}"[:300])
    return done_info


def _inspect_live(run_id: str | None = None, retries: int = 3) -> dict:
    """inspect() with bounded retries for transient CLI/network failures
    (TASK-006 P1-B + v0.3.0 M3). A transient failure is recorded on the manifest
    (never a task failure by itself); only a failure on every attempt
    raises. Pre-allocation callers do NOT use this: before any GPU
    exists, an unverifiable balance still refuses outright."""
    max_attempts = max(int(retries), 5)

    def _on_retry(attempt_num: int, delay: float, exc: BaseException) -> None:
        if run_id is not None:
            _manifest_update(
                run_id,
                transient_error=f"inspect() transient failure "
                                f"(attempt {attempt_num}/{max_attempts}, retry in {delay}s): {exc}"[:500])

    try:
        return _call_with_transient_retry(
            inspect,
            max_attempts=max_attempts,
            delays=(5, 10, 20, 30),
            on_retry=_on_retry,
        )
    except Exception as first_exc:  # noqa: BLE001
        if _is_transient_network_error(first_exc) or retries <= 1:
            raise
        # Preserve the legacy bounded retry for non-network CLI errors
        # when retries > 1: a CLI parsing failure is not a network
        # failure, but it used to get `retries` attempts with 2 s sleeps.
        last = first_exc
        for attempt in range(retries):
            try:
                return inspect()
            except Exception as e:  # noqa: BLE001 - retried, then raised
                last = e
                if run_id is not None:
                    _manifest_update(
                        run_id,
                        transient_error=f"inspect() transient failure "
                                        f"(attempt {attempt + 1}/{retries}): {e}"[:500])
                if attempt < retries - 1:
                    time.sleep(2)
        raise last


def wait_for_worker(session: str, run_id: str, variant: str,
                    deadline_monotonic: float, poll_interval_sec: int = 60,
                    degraded_after_failures: int = 3,
                    on_state=None, spec=None) -> dict:
    """Poll the detached worker until VIDEO_READY. Returns the final
    worker state. Raises on worker FAILED, on the budget wall time, on
    an unknown stage, or on a state record that belongs to another run.
    A failed poll never means 'the worker is dead' (TASK-006 P1-B):
    after `degraded_after_failures` consecutive poll failures the run
    is marked degraded (audit event + manifest transient error) and
    polling CONTINUES until the budget wall time — a network timeout
    is not a task failure. The watchdog still enforces the deadline
    on its own poll loop while the channel is down, so the extended
    retry cannot burn past the deadline.

    v0.4.2 M042-2: once degraded, before each retry the two
    control-plane escape checks in _degraded_poll_escape run (they
    never depend on `colab exec`): a confirmed STOPPED session raises
    at once instead of spinning until the budget wall time, and a
    worker direct-upload already on Drive raises DegradedPollRecovered
    carrying the validated local MP4. `spec` (when given) supplies
    the expected frames / fps / output size for that validation."""
    failures = 0
    degraded = False
    last_stage = None
    while True:
        if time.monotonic() > deadline_monotonic:
            raise TimeoutError(
                f"Worker for run {run_id} did not finish before the budget wall time")
        try:
            state = poll_worker(session)
        except WorkerPollError as e:
            failures += 1
            if failures >= degraded_after_failures and not degraded:
                degraded = True
                record({"event": "poll_degraded", "session": session,
                        "run_id": run_id,
                        "consecutive_failures": failures,
                        "error": str(e)[:300]})
                _manifest_update(
                    run_id,
                    transient_error=f"worker poll degraded after {failures} "
                                    f"consecutive failures: {e}"[:500])
            if degraded:
                _degraded_poll_escape(session, run_id, variant, spec,
                                      last_stage)
            time.sleep(poll_interval_sec)
            continue
        failures = 0
        degraded = False
        if state.get("run_id") != run_id or state.get("variant") != variant:
            raise RuntimeError(
                f"Worker state belongs to another run: {state.get('run_id')!r}/"
                f"{state.get('variant')!r}, expected {run_id}/{variant}")
        last_stage = state.get("stage")
        if on_state is not None:
            on_state(state)
        stage = state.get("stage")
        if stage == "VIDEO_READY":
            return state
        if stage == "FAILED":
            err = state.get("error") or {}
            raise RuntimeError(
                f"Remote worker failed at stage {err.get('stage')}: "
                f"{err.get('error_type')}: {err.get('error')}")
        if stage not in JOB_STAGE_TO_MANIFEST_STAGE:
            raise RuntimeError(f"Unknown worker job stage: {stage!r}")
        time.sleep(poll_interval_sec)


class DegradedPollRecovered(RuntimeError):
    """The worker poll channel is lost, but the finished MP4 was
    already recovered 0-CU from the worker's Drive direct-upload
    (v0.4.2 M042-2). Carries the validated local video info plus the
    Drive identity so the caller can finish the run without any
    further colab-exec-dependent check or download."""

    def __init__(self, run_id: str, variant: str, recovered: dict):
        super().__init__(
            f"Worker poll degraded but the finished MP4 was recovered "
            f"from Drive for run {run_id} (0 GPU, no new session)")
        self.run_id = run_id
        self.variant = variant
        self.recovered = recovered or {}
        self.video = self.recovered.get("video") or {}
        self.drive_file_id = self.recovered.get("drive_file_id")
        self.drive_output_folder_id = self.recovered.get(
            "drive_output_folder_id")


def _poll_session_liveness(session: str):
    """One control-plane session query for the degraded-poll escape
    (v0.4.2 M042-2). Never a `colab exec`: query_session_state reads
    the server session list. Returns a SessionState (ACTIVE / STOPPED
    / UNKNOWN). Kept as a module-level seam so offline tests can
    script it without a CLI."""
    from h3_session_watchdog import query_session_state

    return query_session_state(session, colab_auth=_COLAB_AUTH)


def _run_passed_models_ready(run_id: str, last_stage) -> bool:
    """True when the run provably passed MODELS_READY — from the last
    worker stage this poll loop observed, or from the durable manifest
    (v0.4.2 M042-2). The Drive bypass probe only runs then: before
    the models are ready no finished MP4 can exist on Drive."""
    if last_stage in _STAGES_IMPLYING_MODELS_READY \
            or last_stage == "MODELS_READY":
        return True
    try:
        from h3_run_manifest import TASK_STAGES, load_run_manifest

        manifest = load_run_manifest(ROOT, run_id) or {}
        stage = manifest.get("last_verified_stage") or manifest.get("task_state")
        if stage in TASK_STAGES and TASK_STAGES.index(stage) >= TASK_STAGES.index("MODELS_READY"):
            return True
    except Exception:  # noqa: BLE001 - unreadable manifest means "not proven"
        pass
    return False


def _probe_drive_direct_upload(run_id: str, variant: str, spec=None):
    """Control-plane Drive probe for a worker direct-upload (v0.4.2
    M042-2). Read-only Drive API check whether
    Muse-H3-Video-Outputs/<run_id>/<variant>.mp4 already landed (not
    trashed); on finding it, download to a temp file, run the full
    validate_final_video() (frames / resolution / FPS — the authority,
    with the spec's shape when one is given), and atomically land it
    at OUTPUT_ROOT/<run_id>/<variant>.mp4. Returns {"video": info,
    "drive_file_id": ..., "drive_output_folder_id": ...} on a pass,
    None when nothing usable is there. Never raises, never allocates
    a GPU, never leaves a partial file at the destination."""
    from drive_depot import drive_service, list_named
    from h3_video_qa import validate_final_video

    try:
        svc = _call_with_transient_retry(drive_service)
        roots = _call_with_transient_retry(
            lambda: list_named(svc, "root", "Muse-H3-Video-Outputs"))
        root_folders = [
            r for r in (roots or [])
            if not r.get("trashed")
            and r.get("mimeType") == "application/vnd.google-apps.folder"
        ]
        if not root_folders:
            return None
        run_folders = _call_with_transient_retry(
            lambda: list_named(svc, root_folders[0]["id"], run_id))
        run_folders = [
            r for r in (run_folders or [])
            if not r.get("trashed")
            and r.get("mimeType") == "application/vnd.google-apps.folder"
        ]
        if not run_folders:
            return None
        folder_id = run_folders[0]["id"]
        files = _call_with_transient_retry(
            lambda: list_named(svc, folder_id, f"{variant}.mp4"))
        valid_files = [f for f in (files or []) if not f.get("trashed")]
        if not valid_files:
            return None
        file_id = valid_files[0].get("id")
        if not file_id:
            return None
        dest_dir = OUTPUT_ROOT / run_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / f"{variant}.mp4"
        fd, tmp_name = tempfile.mkstemp(prefix=f".degraded_{variant}_",
                                        suffix=".mp4", dir=str(dest_dir))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            _call_with_transient_retry(
                lambda: _download_drive_file(file_id, tmp_path, drive=svc))
            info = validate_final_video(
                tmp_path,
                expected_frames=spec.total_frames if spec is not None else 274,
                expected_fps=spec.fps if spec is not None else 24,
                expected_width=spec.output_width if spec is not None else 1080,
                expected_height=spec.output_height if spec is not None else 1920)
            os.replace(tmp_path, dest_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
        return {"video": info, "drive_file_id": file_id,
                "drive_output_folder_id": folder_id}
    except Exception as e:  # noqa: BLE001 - a failed probe is "not found"
        record({"event": "degraded_poll_drive_probe_failed",
                "run_id": run_id, "variant": variant,
                "error": str(e)[:300]})
        return None


def _degraded_poll_escape(session: str, run_id: str, variant: str,
                          spec, last_stage) -> None:
    """The two control-plane fast escapes for a degraded worker poll
    (v0.4.2 M042-2). Neither depends on `colab exec`.

    1. Session liveness: a confirmed STOPPED session raises at once —
       polling a stopped session until the budget wall time is the
       53-minute idle spin this removes.
    2. Drive direct-upload bypass: when the run passed MODELS_READY,
       a finished MP4 already on Drive is pulled back 0-CU and raised
       as DegradedPollRecovered, so the caller finishes from the local
       validated file instead of the dead exec channel.

    Returns None to keep polling (session alive/unknown and no Drive
    file yet)."""
    from h3_session_watchdog import SessionState

    try:
        live = _call_with_transient_retry(
            lambda: _poll_session_liveness(session),
            max_attempts=3, delays=(2, 5, 10))
    except Exception:  # noqa: BLE001 - an unconfirmable session is UNKNOWN
        live = SessionState.UNKNOWN
    if live is SessionState.STOPPED:
        raise RuntimeError(
            f"Worker poll degraded and session {session} is STOPPED for "
            f"run {run_id}; refusing to keep polling a stopped session")
    if not _run_passed_models_ready(run_id, last_stage):
        return None
    found = _probe_drive_direct_upload(run_id, variant, spec)
    if found is None:
        return None
    record({"event": "recovered_during_degraded_poll",
            "run_id": run_id, "variant": variant,
            "drive_file_id": found.get("drive_file_id"),
            "sha256": (found.get("video") or {}).get("sha256")})
    try:
        from h3_run_manifest import record_audit_event

        record_audit_event(ROOT, run_id, "RECOVERED_DURING_DEGRADED_POLL",
                           {"variant": variant,
                            "drive_file_id": found.get("drive_file_id"),
                            "sha256": (found.get("video") or {}).get("sha256")})
    except Exception:  # noqa: BLE001 - the record event above stands
        pass
    raise DegradedPollRecovered(run_id, variant, found)


def _mark_local_video_validated(run_id: str, info: dict) -> bool:
    """Advance the manifest to VIDEO_VALIDATED / ARTIFACT_DURABLE for
    a locally validated MP4 (v0.4.2 M042-2 recovery tail). A task_state
    move is only requested when it is forward — a manifest already at
    or past the target keeps its state and only gains the artifacts,
    so this never produces a refused-backward-move ANOMALY. Always
    returns True."""
    from h3_run_manifest import TASK_STAGES, load_run_manifest

    try:
        current = (load_run_manifest(ROOT, run_id) or {}).get("task_state") or ""
        idx = TASK_STAGES.index(current) if current in TASK_STAGES else -1
    except Exception:  # noqa: BLE001 - unreadable manifest: write forward
        idx = -1
    artifacts = {"local_sha256": info.get("sha256"),
                 "local_frames": info.get("frame_count"),
                 "delivery_state": "COMPLETE_LOCAL"}
    if idx < TASK_STAGES.index("VIDEO_VALIDATED"):
        _manifest_update_delivery_state(
            run_id, task_state="VIDEO_VALIDATED",
            last_verified_stage="VIDEO_VALIDATED",
            artifacts=dict(artifacts))
    else:
        _manifest_update_delivery_state(run_id, artifacts=dict(artifacts))
    if idx < TASK_STAGES.index("ARTIFACT_DURABLE"):
        _manifest_update(run_id, task_state="ARTIFACT_DURABLE")
    return True


def _archive_local_mp4(variant: str, run_id: str, spec=None) -> dict:
    """Archive-only delivery (TASK-003 §1, shared by the `archive` action
    and by `resume`): re-validate the local MP4 and upload it with
    bounded retries. No GPU, no session, no ledger, never a re-run of
    the inference. The MP4 is validated against the spec when one is
    given, else against the frozen A/B delivery shape."""
    from h3_video_qa import validate_final_video

    info = validate_final_video(
        OUTPUT_ROOT / run_id / f"{variant}.mp4",
        expected_frames=spec.total_frames if spec is not None else 274,
        expected_fps=spec.fps if spec is not None else 24,
        expected_width=spec.output_width if spec is not None else 1080,
        expected_height=spec.output_height if spec is not None else 1920)
    return deliver_variant_to_drive_idempotent(variant, run_id, info, spec=spec)


def _resume_archive_only(args, manifest: dict) -> dict:
    """COMPLETED_AWAITING_ARCHIVE: the local MP4 is durable; only the
    Drive upload is missing. Archive it and complete the run."""
    run_id = manifest["run_id"]
    variant = manifest["variant"]
    spec = _spec_from_manifest(manifest)
    try:
        delivery = _archive_local_mp4(variant, run_id, spec)
    except Exception as e:  # noqa: BLE001 - stays awaiting archive
        return {"resumed": False, "run_id": run_id,
                "reason": f"archive-only retry failed, still awaiting archive: {e}",
                "manifest_task_state": "COMPLETED_AWAITING_ARCHIVE"}
    _manifest_update(run_id, task_state="DRIVE_VERIFIED",
                     last_verified_stage="DRIVE_VERIFIED",
                     session_state="STOPPED",
                     artifacts={"drive_file_id": delivery.get("drive_file_id"),
                                "drive_output_folder_id": delivery.get("drive_output_folder_id"),
                                "delivery_state": "DELIVERED"},
                     reopen=True)  # COMPLETED_AWAITING_ARCHIVE is terminal; resume reopens it.
    _manifest_update(run_id, task_state="TASK_COMPLETED")
    return {"resumed": True, "run_id": run_id, "variant": variant,
            "outcome": "archive-only retry succeeded", "delivery": delivery}


def recover_from_drive_archive(
    run_id: str,
    variant: str,
    manifest: dict,
    spec=None,
    drive=None,
) -> dict | None:
    """0-GPU recovery from Drive archive when GPU is STOPPED and local MP4 is
    missing or invalid (v0.3.0 M3).

    Resolves the candidate Drive file from either
    ``manifest["artifacts"]["drive_file_id"]`` or
    ``Muse-H3-Video-Outputs/<run_id>/<variant>.mp4`` (via ``list_named``,
    not trashed), downloads to a temp file, atomically moves it to
    ``OUTPUT_ROOT/<run_id>/<variant>.mp4``, validates via
    ``validate_final_video``, and advances the manifest to
    ``TASK_COMPLETED``. Returns ``None`` on missing/corrupt/unrecoverable
    archive (never allocates a GPU). A failed validation never leaves a
    partial file at the destination.
    """
    from drive_depot import drive_service, list_named
    from h3_video_qa import validate_final_video

    artifacts = manifest.get("artifacts") or {}
    try:
        svc = drive or _call_with_transient_retry(drive_service)
    except Exception:  # noqa: BLE001
        return None
    file_id = artifacts.get("drive_file_id")
    folder_id = artifacts.get("drive_output_folder_id")

    if file_id:
        try:
            meta = _call_with_transient_retry(
                lambda: svc.files().get(
                    fileId=file_id,
                    fields="id,name,size,trashed,md5Checksum,parents",
                ).execute()
            )
            if not meta or meta.get("id") != file_id or meta.get("trashed"):
                file_id = None
            else:
                # R2: check the server metadata against the trusted
                # manifest identity (canonical output_* first, worker
                # remote_upload evidence as fallback) — an id alone is
                # not proof the right bytes are there.
                trusted = _trusted_output_identity(artifacts)
                if _meta_mismatch_reason(meta, trusted, file_id, run_id) is not None:
                    file_id = None
                if file_id and not folder_id:
                    parents = meta.get("parents") or []
                    if parents:
                        folder_id = parents[0]
        except Exception:  # noqa: BLE001
            file_id = None

    if not file_id:
        try:
            roots = _call_with_transient_retry(
                lambda: list_named(svc, "root", "Muse-H3-Video-Outputs")
            )
            root_folders = [
                r for r in (roots or [])
                if not r.get("trashed")
                and r.get("mimeType") == "application/vnd.google-apps.folder"
            ]
            if root_folders:
                run_folders = _call_with_transient_retry(
                    lambda: list_named(svc, root_folders[0]["id"], run_id)
                )
                run_folders = [
                    r for r in (run_folders or [])
                    if not r.get("trashed")
                    and r.get("mimeType") == "application/vnd.google-apps.folder"
                ]
                if run_folders:
                    folder_id = run_folders[0]["id"]
                    files = _call_with_transient_retry(
                        lambda: list_named(svc, folder_id, f"{variant}.mp4")
                    )
                    valid_files = [f for f in (files or []) if not f.get("trashed")]
                    if valid_files:
                        file_id = valid_files[0].get("id")
        except Exception:  # noqa: BLE001
            return None

    if not file_id:
        return None

    dest_dir = OUTPUT_ROOT / run_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / f"{variant}.mp4"
    fd, tmp_name = tempfile.mkstemp(prefix=f".recover_{variant}_", suffix=".mp4", dir=str(dest_dir))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        _call_with_transient_retry(lambda: _download_drive_file(file_id, tmp_path, drive=svc))
        # R2: hash-check the downloaded bytes against the trusted
        # manifest identity before trusting them — the metadata check
        # above proves what Drive stores, not the bytes that arrived.
        # A mismatch raises into the handler below: no landing, no
        # partial file at the destination.
        from drive_api import file_digests

        downloaded = file_digests(tmp_path)
        downloaded_trusted = _trusted_output_identity(artifacts)
        if downloaded_trusted.get("size") is not None and downloaded["size"] != downloaded_trusted["size"]:
            raise RuntimeError(
                f"recovered bytes size mismatch: downloaded {downloaded['size']}, "
                f"trusted {downloaded_trusted['size']}")
        if downloaded_trusted.get("md5") is not None and downloaded["md5"] != downloaded_trusted["md5"]:
            raise RuntimeError(
                f"recovered bytes md5 mismatch: downloaded {downloaded['md5']}, "
                f"trusted {downloaded_trusted['md5']}")
        if downloaded_trusted.get("sha256") is not None and downloaded["sha256"] != downloaded_trusted["sha256"]:
            raise RuntimeError(
                f"recovered bytes sha256 mismatch: downloaded {downloaded['sha256']}, "
                f"trusted {downloaded_trusted['sha256']}")
        info = validate_final_video(
            tmp_path,
            expected_frames=spec.total_frames if spec is not None else 274,
            expected_fps=spec.fps if spec is not None else 24,
            expected_width=spec.output_width if spec is not None else 1080,
            expected_height=spec.output_height if spec is not None else 1920,
        )
        os.replace(tmp_path, dest_path)
    except Exception as exc:  # noqa: BLE001
        record({
            "event": "drive_archive_recovery_failed",
            "run_id": run_id,
            "variant": variant,
            "drive_file_id": file_id,
            "error": str(exc)[:300],
        })
        return None
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    # R2: the restored bytes passed the full local validation — persist
    # the trusted output identity so later re-verification can prove
    # the bytes, not just the Drive id.
    restored_trusted = _record_trusted_output(run_id, dest_path, info)

    # v0.4.2 M042-1 de-noise: a run already at GPU_STOP_CONFIRMED (or
    # later) must NOT be moved back to VIDEO_VALIDATED / ARTIFACT_DURABLE
    # — the manifest refuses backward moves as ANOMALY, and the DUAL /
    # Hua Di Wei Long recoveries logged exactly that noise on the benign
    # path. Only the artifacts and the confirmed stop are written; the
    # forward DRIVE_VERIFIED / TASK_COMPLETED moves below still apply.
    from h3_run_manifest import TASK_STAGES, load_run_manifest

    try:
        _current_state = (load_run_manifest(ROOT, run_id) or {}).get("task_state") or ""
        _current_idx = TASK_STAGES.index(_current_state) if _current_state in TASK_STAGES else -1
    except Exception:  # noqa: BLE001 - unreadable manifest: take the old path
        _current_idx = -1
    _already_stopped = _current_idx >= TASK_STAGES.index("GPU_STOP_CONFIRMED")
    _validated_artifacts = {
        "local_sha256": info.get("sha256"),
        "local_frames": info.get("frame_count"),
        "delivery_state": "COMPLETE_LOCAL",
    }
    if _already_stopped:
        _manifest_update_delivery_state(
            run_id, session_state="STOPPED",
            artifacts=dict(_validated_artifacts))
    else:
        _manifest_update_delivery_state(
            run_id,
            task_state="VIDEO_VALIDATED",
            last_verified_stage="VIDEO_VALIDATED",
            session_state="STOPPED",
            artifacts=dict(_validated_artifacts),
        )
        _manifest_update(run_id, task_state="ARTIFACT_DURABLE", session_state="STOPPED")
    _manifest_update(
        run_id,
        task_state="DRIVE_VERIFIED",
        last_verified_stage="DRIVE_VERIFIED",
        session_state="STOPPED",
        artifacts={
            "drive_file_id": file_id,
            "drive_output_folder_id": folder_id,
            "local_sha256": info.get("sha256"),
            "local_frames": info.get("frame_count"),
            "delivery_state": "DELIVERED",
        },
    )
    _manifest_update(run_id, task_state="TASK_COMPLETED", session_state="STOPPED")
    delivery = {
        "state": "DELIVERED",
        "variant": variant,
        "run_id": run_id,
        "drive_file_id": file_id,
        "drive_output_folder_id": folder_id,
        "local_sha256": info.get("sha256"),
        "local_frames": info.get("frame_count"),
        "recovered_from_drive_archive": True,
    }
    if restored_trusted:
        delivery.update({"output_size": restored_trusted["output_size"],
                         "output_md5": restored_trusted["output_md5"],
                         "output_sha256": restored_trusted["output_sha256"]})
    record({
        "event": "drive_archive_recovered_0gpu",
        "run_id": run_id,
        "variant": variant,
        "drive_file_id": file_id,
        "sha256": info.get("sha256"),
    })
    return {
        "resumed": True,
        "outcome": "recovered_from_drive_archive_0gpu",
        "run_id": run_id,
        "variant": variant,
        "drive_file_id": file_id,
        "delivery": delivery,
    }


def _resume_stopped_session(args, manifest: dict) -> dict:
    """The session is gone, so the remote temp disk is gone with it.
    Recover only from durable copies: a validated local MP4 (archive it),
    or a Drive archive (0-GPU download + validate, or server-side verify).
    Never re-infer, never allocate a new GPU here."""
    from h3_run_manifest import update_run

    run_id = manifest["run_id"]
    variant = manifest["variant"]
    spec = _spec_from_manifest(manifest)
    local_mp4 = OUTPUT_ROOT / run_id / f"{variant}.mp4"
    if local_mp4.is_file():
        try:
            delivery = _archive_local_mp4(variant, run_id, spec)
        except Exception as e:  # noqa: BLE001 - local copy unusable; try Drive 0-GPU recovery
            recovered = recover_from_drive_archive(run_id, variant, manifest, spec=spec)
            if recovered is not None:
                return recovered
            return {"resumed": False, "run_id": run_id,
                    "reason": f"session stopped and the local MP4 cannot be archived: {e}"}
        # TASK-006 P1-A: the session is known STOPPED here (the tristate
        # query said so); record it with the DRIVE_VERIFIED move so the
        # TASK_COMPLETED gate (which requires a STOPPED session) can pass.
        _manifest_update(run_id, task_state="DRIVE_VERIFIED",
                         last_verified_stage="DRIVE_VERIFIED",
                         session_state="STOPPED",
                         artifacts={"drive_file_id": delivery.get("drive_file_id"),
                                    "drive_output_folder_id": delivery.get("drive_output_folder_id"),
                                    "delivery_state": "DELIVERED"})
        _manifest_update(run_id, task_state="TASK_COMPLETED")
        return {"resumed": True, "run_id": run_id, "variant": variant,
                "outcome": "session stopped; validated local MP4 archived",
                "delivery": delivery}
    # v0.3.0 M3: 0-GPU Drive archive fast-path recovery when local MP4 is missing.
    recovered = recover_from_drive_archive(run_id, variant, manifest, spec=spec)
    if recovered is not None:
        return recovered
    drive_file_id = (manifest.get("artifacts") or {}).get("drive_file_id")
    if drive_file_id:
        try:
            from drive_depot import drive_service

            drive = drive_service()
            meta = drive.files().get(fileId=drive_file_id,
                                     fields="id,name,size,trashed,md5Checksum").execute()
            # TASK-006 P1-A: when the worker's remote-upload evidence is
            # on record, the metadata check also compares size + MD5
            # against it — an id alone is not proof the right bytes are
            # there. R2: the trusted manifest identity (canonical
            # output_* first, remote_upload as fallback) is the
            # comparison source. Without that evidence the id +
            # not-trashed check keeps its previous meaning.
            trusted = _trusted_output_identity((manifest.get("artifacts") or {}))
            ok = meta.get("id") == drive_file_id and not meta.get("trashed")
            if ok and trusted.get("size") is not None:
                ok = int(meta.get("size", -1)) == int(trusted["size"])
            if ok and trusted.get("md5"):
                ok = (meta.get("md5Checksum") or "").lower() == str(trusted["md5"]).lower()
            if ok:
                # TASK-006 P1-A: the session is known STOPPED here (the
                # tristate query said so); record it with the
                # DRIVE_VERIFIED move so the TASK_COMPLETED gate can pass.
                _manifest_update(run_id, task_state="DRIVE_VERIFIED",
                                 last_verified_stage="DRIVE_VERIFIED",
                                 session_state="STOPPED")
                _manifest_update(run_id, task_state="TASK_COMPLETED")
                return {"resumed": True, "run_id": run_id, "variant": variant,
                        "outcome": "session stopped; Drive file already verified server-side",
                        "drive_file_id": drive_file_id}
            # Recorded id does not verify: fall through to FAILED below
            # (no durable artifact). The mismatch is recorded in the
            # audit event above, not silently re-uploaded.
            record({"event": "recorded_drive_file_unverified", "run_id": run_id,
                    "drive_file_id": drive_file_id})
        except Exception as e:  # noqa: BLE001 - Drive check unavailable
            return {"resumed": False, "run_id": run_id,
                    "reason": f"session stopped; Drive verification unavailable: {e}"}
    # TASK-006 P1-A: the runtime is gone, so the remote temp disk is gone
    # with it. When a worker upload was in flight (or verified) this is
    # a lost artifact, recorded as such; the task FAILS and counts in
    # the P1-C denominator. Never re-infer silently.
    artifacts = manifest.get("artifacts") or {}
    upload_in_flight = bool(artifacts.get("remote_upload")) or \
        artifacts.get("delivery_state") in ("REMOTE_UPLOAD_STARTED",
                                            "REMOTE_UPLOAD_VERIFIED")
    update_run(ROOT, run_id, task_state="FAILED",
               artifacts={"artifact_lost": True} if upload_in_flight else None,
               last_error="Session stopped with no durable artifact: no validated "
                          "local MP4 and no verified Drive file")
    return {"resumed": False, "run_id": run_id,
            "reason": "session stopped and no durable artifact (no validated local "
                      "MP4, no verified Drive file); nothing recoverable — start a new run"}


def _parse_utc_dt(value):
    """Parse an ISO/Z UTC timestamp to an aware datetime, or None."""
    if not value:
        return None
    try:
        dt = datetime.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt


def _session_lease(session_id: str) -> dict | None:
    """The lease-registry record for a session, or None."""
    try:
        for lease in _lease_registry().list_leases():
            if lease.get("session_id") == session_id:
                return lease
    except Exception:  # noqa: BLE001 - caller fails closed on None
        return None
    return None


def _managed_state_path() -> Path:
    """Managed-session state file under the controller ROOT (the
    production layout; tests re-root it with ROOT)."""
    return ROOT / "model_cache" / "h3_managed_sessions.json"


def _managed_record(session_id: str) -> dict | None:
    """The managed-session record for a session, or None."""
    try:
        from h3_session_watchdog import load_managed_sessions

        for rec in load_managed_sessions(_managed_state_path()):
            if rec.get("session_id") == session_id:
                return rec
    except Exception:  # noqa: BLE001 - caller fails closed on None
        return None
    return None


def _session_started_at_utc(session_id: str, manifest: dict | None = None):
    """Best durable evidence of when a session started: managed
    record, then lease, then the run manifest's creation time."""
    rec = _managed_record(session_id) or {}
    if rec.get("started_at_utc"):
        return rec["started_at_utc"]
    lease = _session_lease(session_id) or {}
    for key in ("started_at_utc", "created_at_utc"):
        if lease.get(key):
            return lease[key]
    if manifest and manifest.get("created_at_utc"):
        return manifest["created_at_utc"]
    return None


def _watchdog_pid_alive(pid, session_id: str) -> bool:
    """True when `pid` is a live h3_session_watchdog for this
    session (cmdline evidence, not just a recycled pid)."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().decode(
            "utf-8", "replace")
    except OSError:
        return False
    return "h3_session_watchdog" in cmdline and session_id in cmdline


def _ensure_resume_watchdog(args, manifest: dict, session_id: str,
                            budget_sec: int) -> None:
    """Re-arm the local watchdog before re-entering wait_for_worker
    on a still-running session (v0.4.3 M043-2).

    A host restart kills the original watchdog with the controller;
    polling a live billing GPU with no watchdog is naked. If the
    recorded watchdog_pid is still that session's live watchdog,
    nothing changes. Otherwise the managed record is atomically
    ensured active and a fresh watchdog is started (readiness-gated
    by _start_watchdog). Raises when no watchdog can be armed — the
    caller must not poll unprotected."""
    rec = _managed_record(session_id)
    if rec is not None and _watchdog_pid_alive(
            rec.get("watchdog_pid"), session_id):
        return
    from h3_session_watchdog import ensure_active_managed_record

    run_id = manifest.get("run_id") or getattr(args, "run_id", "")
    task_id = (manifest.get("production_task_id")
               or getattr(args, "production_task_id", ""))
    deadline_utc = (datetime.datetime.now(datetime.timezone.utc)
                    + datetime.timedelta(seconds=max(60, int(budget_sec)))
                    ).strftime("%Y-%m-%dT%H:%M:%SZ")
    ensure_active_managed_record(
        session_id, production_task_id=task_id, run_id=run_id,
        deadline_utc=deadline_utc,
        started_at_utc=_session_started_at_utc(session_id, manifest) or "",
        path=_managed_state_path())
    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    wd_args = argparse.Namespace(**vars(args)) \
        if hasattr(args, "__dict__") else argparse.Namespace()
    wd_args.production_task_id = task_id
    wd_args.run_id = run_id
    _start_watchdog(wd_args, session_id, run_dir,
                    manifest.get("variant") or "A")
    record({"event": "resume_watchdog_rearmed", "session": session_id,
            "run_id": run_id, "production_task_id": task_id,
            "deadline_utc": deadline_utc})


def _resume_finish_preserve_warm(args, manifest: dict,
                                 production_result: dict, info: dict,
                                 spec) -> dict:
    """Batch-aware resume finish (v0.4.3 M043-2): archive the
    finished spec ONLINE while its session stays ACTIVE, then park
    the healthy session in the warm pool for the batch's remaining
    specs instead of stopping it.

    Fail-closed: any preservation precondition failing (or raising)
    stops and verifies the session and completes the run as
    TASK_COMPLETED (STOPPED) — the archived video is already safe
    either way. Preconditions: session still ACTIVE; remaining
    physical lifetime >= WARM_MIN_ATTEMPT_WALL_SEC; remote :8188
    health probe OK; managed active record ensured and a lease
    exists."""
    from h3_session_watchdog import (SessionState,
                                     ensure_active_managed_record,
                                     query_session_state,
                                     update_session_deadline)

    run_id = manifest["run_id"]
    variant = manifest["variant"]
    session_id = manifest["session_id"]
    task_id = manifest.get("production_task_id") or ""
    # (a) Online idempotent archive FIRST, session still ACTIVE.
    try:
        delivery = deliver_variant_to_drive_idempotent(
            variant, run_id, info, spec=spec)
    except Exception as e:  # noqa: BLE001 - video durable locally
        _manifest_update(run_id, task_state="COMPLETED_AWAITING_ARCHIVE",
                         last_error=str(e)[:500])
        stop_and_verify_session(session_id)
        raise
    production_result["delivery"] = delivery
    _manifest_update(run_id, task_state="DRIVE_VERIFIED",
                     last_verified_stage="DRIVE_VERIFIED",
                     artifacts={"drive_file_id": delivery.get("drive_file_id"),
                                "drive_output_folder_id": delivery.get(
                                    "drive_output_folder_id"),
                                "delivery_state": "DELIVERED"})

    def _fail_closed(reason: str) -> dict:
        record({"event": "batch_resume_warm_preserve_failed",
                "session": session_id, "run_id": run_id,
                "reason": reason[:300]})
        stop_result = stop_and_verify_session(session_id)
        if not stop_result["stopped_confirmed"]:
            _manifest_update(
                run_id, task_state="FAILED", session_state="UNKNOWN",
                last_error="Stop not verified; run FAILED regardless "
                           "of generated files")
            raise RuntimeError(
                "Stop not verified; run FAILED regardless of generated files")
        _manifest_update(run_id, task_state="TASK_COMPLETED",
                         session_state="STOPPED")
        production_result["warm_pooled"] = False
        return production_result

    # (b) Preservation preconditions, fail-closed.
    try:
        if query_session_state(session_id,
                               colab_auth=_COLAB_AUTH) is not SessionState.ACTIVE:
            return _fail_closed("session no longer ACTIVE")
        started_raw = _session_started_at_utc(session_id, manifest)
        started_dt = _parse_utc_dt(started_raw)
        if started_dt is None:
            return _fail_closed("session start time unprovable")
        now_dt = datetime.datetime.now(datetime.timezone.utc)
        remaining_lifetime = MAX_SESSION_SECONDS - (
            now_dt - started_dt).total_seconds()
        if remaining_lifetime < WARM_MIN_ATTEMPT_WALL_SEC:
            return _fail_closed(
                f"remaining session lifetime {remaining_lifetime:.0f}s "
                f"< {WARM_MIN_ATTEMPT_WALL_SEC}s warm minimum")
        probe = exec_script(session_id, ROOT / "h3_warm_health_probe.py",
                            timeout=60)
        if "MUSE_WARM_HEALTH_OK" not in (probe or {}).get("stdout", ""):
            return _fail_closed("warm health probe did not report OK")
        lease = _session_lease(session_id)
        if lease is None:
            return _fail_closed("no lease-registry record for session")
        ensure_active_managed_record(
            session_id, production_task_id=task_id, run_id=run_id,
            deadline_utc=lease.get("stop_deadline_utc") or "",
            gpu=lease.get("gpu_model") or "",
            started_at_utc=str(started_raw),
            path=_managed_state_path())
        # (c) Park warm for a short window, clipped by the session's
        # remaining lifetime and its budget deadline.
        warm_ttl_sec = int(min(600, remaining_lifetime))
        budget_deadline_dt = _parse_utc_dt(lease.get("stop_deadline_utc"))
        if budget_deadline_dt is not None:
            budget_left = (budget_deadline_dt - now_dt).total_seconds()
            if budget_left > 0:
                warm_ttl_sec = int(min(warm_ttl_sec, budget_left))
        if warm_ttl_sec < WARM_TTL_MIN_SEC:
            return _fail_closed(
                f"warm window {warm_ttl_sec}s below {WARM_TTL_MIN_SEC}s floor")
        warm_expires_at_utc = (now_dt + datetime.timedelta(
            seconds=warm_ttl_sec)).strftime("%Y-%m-%dT%H:%M:%SZ")
        rate = production_result.get("live_rate_cu_h") \
            or lease.get("rate_cu_h")
        try:
            spent_cu = float(lease.get("session_budget_spent_cu") or 0.0)
        except (TypeError, ValueError):
            spent_cu = 0.0
        if spent_cu <= 0 and rate:
            try:
                spent_cu = round(float(estimate_unbilled_cu(
                    started_raw, float(rate), now=now_dt)), 4)
            except Exception:  # noqa: BLE001 - estimate is best-effort
                spent_cu = 0.0
        comfy_ref = getattr(args, "comfy_ref", None) \
            or lease.get("comfy_ref")
        manifest_sha = lease.get("model_manifest_sha256")
        cache_manifest = getattr(args, "cache_manifest", None)
        if not manifest_sha and cache_manifest \
                and Path(cache_manifest).is_file():
            manifest_sha = _file_sha256(Path(cache_manifest))
        marked = _lease_registry().mark_warm_idle(
            session_id,
            warm_ttl_sec=warm_ttl_sec,
            warm_expires_at_utc=warm_expires_at_utc,
            session_budget_spent_cu=spent_cu,
            run_id=run_id,
            comfy_ref=comfy_ref,
            model_manifest_sha256=manifest_sha,
            rate_cu_h=float(rate) if rate else None,
        )
        if marked is None:
            return _fail_closed("mark_warm_idle returned None")
        update_session_deadline(session_id, warm_expires_at_utc,
                                path=_managed_state_path())
    except RuntimeError:
        raise
    except Exception as e:  # noqa: BLE001 - fail closed to a stop
        return _fail_closed(f"{type(e).__name__}: {e}")
    _manifest_update(run_id, task_state="TASK_COMPLETED",
                     session_state="WARM_POOLED",
                     artifacts={"warm_lease_armed": True,
                                "warm_expires_at_utc": warm_expires_at_utc})
    record({"event": "batch_resume_warm_preserved",
            "session": session_id, "run_id": run_id,
            "production_task_id": task_id,
            "warm_ttl_sec": warm_ttl_sec,
            "warm_expires_at_utc": warm_expires_at_utc})
    production_result["warm_pooled"] = True
    production_result["warm_expires_at_utc"] = warm_expires_at_utc
    production_result["session_state"] = "WARM_POOLED"
    return production_result


def _resume_finish(args, manifest: dict, worker_state: dict,
                   preserve_warm_for_batch: bool = False) -> dict:
    """Complete a run whose worker reached VIDEO_READY. Mirrors
    run_variant's post-worker section in the same order: remote output
    check, download (skipped when the local MP4 already validates —
    never re-download a validated file), stop, Drive deliver. Never
    re-infers.

    v0.4.3 M043-2: with preserve_warm_for_batch (batch self-heal with
    siblings still pending), the archive happens online while the
    session stays ACTIVE and a healthy session is parked warm for
    the next spec instead of stopped. Default False keeps the
    historical stop-then-archive order byte-for-byte."""
    run_id = manifest["run_id"]
    variant = manifest["variant"]
    session_id = manifest["session_id"]
    spec = _spec_from_manifest(manifest)
    done_info = check_job_done_info(worker_state.get("output"), variant, spec)
    output_check = exec_script(session_id, ROOT / "h3_output_check.py", timeout=180,
                               env={"H3_VARIANT": variant,
                                    "H3_EXPECTED_FRAMES": str(spec.total_frames) if spec is not None else "274",
                                    "H3_EXPECTED_FPS": str(spec.fps) if spec is not None else "24",
                                    "H3_OUTPUT_WIDTH": str(spec.output_width) if spec is not None else "1080",
                                    "H3_OUTPUT_HEIGHT": str(spec.output_height) if spec is not None else "1920"})
    check_remote_output(output_check, variant, spec)
    record({"event": "resume_remote_output_checked", "variant": variant,
            "session": session_id, "done": done_info})
    from h3_video_qa import validate_final_video

    info = None
    local_mp4 = OUTPUT_ROOT / run_id / f"{variant}.mp4"
    if local_mp4.is_file():
        try:
            info = validate_final_video(
                local_mp4,
                expected_frames=spec.total_frames if spec is not None else 274,
                expected_fps=spec.fps if spec is not None else 24,
                expected_width=spec.output_width if spec is not None else 1080,
                expected_height=spec.output_height if spec is not None else 1920)
            record({"event": "resume_local_mp4_reused", "variant": variant,
                    "run_id": run_id, "sha256": info["sha256"]})
        except Exception:
            info = None  # re-download below; a stale local file is never trusted
    if info is None:
        info = download_and_validate_variant(session_id, variant, run_id, spec)
    # v0.4.0 M040-3 (REQ-09): same stale-write skip as the live tail
    # — a worker upload already on record must not be written back
    # to COMPLETE_LOCAL here.
    _manifest_update_delivery_state(run_id, task_state="VIDEO_VALIDATED",
                     last_verified_stage="VIDEO_VALIDATED",
                     artifacts={"local_sha256": info["sha256"],
                                "local_frames": info["frame_count"],
                                "delivery_state": "COMPLETE_LOCAL"})
    _manifest_update(run_id, task_state="ARTIFACT_DURABLE")
    # TASK-006 P1-A: record any worker-side remote-upload evidence the
    # resumed worker state carries AFTER the COMPLETE_LOCAL update, so
    # a worker upload is not clobbered back to COMPLETE_LOCAL by it.
    # The tail below re-verifies the recorded id server-side before
    # marking DRIVE_VERIFIED.
    _record_remote_upload(run_id, worker_state)
    live = _inspect_live(run_id)
    production_result = {
        "variant": variant, "run_id": run_id, "session": session_id,
        "video": info, "live_balance_cu": live["cu_balance"],
        "live_rate_cu_h": live["rate"],
        "delivery": {"state": "LOCAL_MP4_VALIDATED", "variant": variant,
                     "run_id": run_id, "local_video_validated": True},
        "resumed": True,
    }
    if preserve_warm_for_batch:
        return _resume_finish_preserve_warm(
            args, manifest, production_result, info, spec)
    # The GPU is stopped and verified BEFORE any Drive upload, exactly as
    # in run_variant's tail.
    stop_result = stop_and_verify_session(session_id)
    stop_ok = stop_result["stopped_confirmed"]
    if not stop_ok:
        _manifest_update(run_id, task_state="FAILED", session_state="UNKNOWN",
                         last_error="Stop not verified; run FAILED regardless of generated files")
        raise RuntimeError("Stop not verified; run FAILED regardless of generated files")
    _manifest_update(run_id, task_state="GPU_STOP_CONFIRMED", session_state="STOPPED")
    try:
        delivery = deliver_variant_to_drive_idempotent(variant, run_id, info, spec=spec)
    except Exception as e:  # noqa: BLE001 - video is durable locally
        _manifest_update(run_id, task_state="COMPLETED_AWAITING_ARCHIVE",
                         last_error=str(e)[:500])
        raise
    production_result["delivery"] = delivery
    _manifest_update(run_id, task_state="DRIVE_VERIFIED",
                     last_verified_stage="DRIVE_VERIFIED",
                     artifacts={"drive_file_id": delivery.get("drive_file_id"),
                                "drive_output_folder_id": delivery.get("drive_output_folder_id"),
                                "delivery_state": "DELIVERED"})
    _manifest_update(run_id, task_state="TASK_COMPLETED")
    return production_result


def _with_task_lock(fn):
    """Serialise one controller per production task (TASK-006 P1-B,
    Issue #50). The task id comes from args.production_task_id
    (run / reconcile) or from the run's manifest (resume / stop). When
    no task id can be resolved, the function runs unlocked — its own
    validation raises. A second controller for the same task refuses
    immediately (TaskLockBusy) without allocating anything."""
    @functools.wraps(fn)
    def wrapper(args, *a, **kw):
        task_id = getattr(args, "production_task_id", "") or ""
        if not task_id and fn.__name__ in ("_resume_run", "_resume_run_inner", "_stop_run"):
            try:
                from h3_run_manifest import load_run_manifest

                manifest = load_run_manifest(ROOT, getattr(args, "run_id", ""))
                task_id = (manifest or {}).get("production_task_id") or ""
            except Exception:
                task_id = ""
        if not task_id:
            return fn(args, *a, **kw)
        from h3_task_lock import TaskLock

        with TaskLock(ROOT, task_id):
            return fn(args, *a, **kw)

    return wrapper


def _worker_launched(manifest: dict) -> bool:
    """True when the remote worker was (almost certainly) already
    launched for this run. The bootstrap step record is the primary
    signal; the task state is the fallback for manifests written before
    P1-B (no ``bootstrap`` field) — a run at or past WORKER_STARTED was
    launched, because the old controller recorded WORKER_STARTED only
    after the task was built and immediately before launching. The
    sub-second window between that record and the launch is resolved
    fail-closed (refuse, never double-launch)."""
    steps = ((manifest.get("bootstrap") or {}).get("steps") or {})
    if (steps.get("launch_worker") or {}).get("state") == "done":
        return True
    try:
        from h3_run_manifest import TASK_STAGES
        return (TASK_STAGES.index(manifest.get("task_state", "")) >=
                TASK_STAGES.index("WORKER_STARTED"))
    except ValueError:
        return False


def _resume_bootstrap(args, manifest: dict,
                      preserve_warm_for_batch: bool = False) -> dict:
    """Resume a run whose controller died mid-bootstrap (TASK-006 P1-B).

    Only entered when the worker was never launched (no `launch_worker`
    step in the manifest). Re-runs the bootstrap idempotently from the
    recorded step, launches the worker, and finishes the run the same
    way as run_variant. Never allocates a GPU, never re-runs inference
    (none ever ran). The remaining budget is recomputed from the live
    rate + ledger, with the same 300 s floor as the poll-loop resume."""
    run_id = manifest["run_id"]
    variant = manifest["variant"]
    session_id = manifest["session_id"]
    task_id = manifest["production_task_id"]
    ledger_path = ledger_path_for_task(ROOT, task_id)
    if not ledger_path.is_file():
        return {"resumed": False, "run_id": run_id,
                "reason": f"no budget ledger for task {task_id}; resume never "
                          f"creates a 30 CU ledger"}
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    live = _inspect_live(run_id)
    if live["rate"] is None or live["rate"] <= 0:
        # v0.4.0 M040-3: same billing-table lag as the post-allocation
        # probe — rate 0/None right after allocation is normal, not a
        # reason to refuse the resume. Budget at the conservative
        # ceiling (14.0 CU/h); later polls read the real rate.
        effective_rate = float(getattr(args, "max_rate_cu_h", 14.0))
        record({"event": "live_rate_lagging", "run_id": run_id,
                "live_rate": live["rate"],
                "fallback_rate_cu_h": effective_rate,
                "detail": "billing table not yet ticked; budgeting a resumed "
                          "bootstrap at the GPU rate ceiling"})
    else:
        effective_rate = float(live["rate"])
    budget_sec = allowed_runtime_seconds(effective_rate, live["cu_balance"], ledger)
    budget_sec = min(budget_sec, getattr(args, "max_wall_sec", MAX_SESSION_SECONDS))
    if budget_sec < 300:
        return {"resumed": False, "run_id": run_id,
                "reason": "remaining budget cannot cover a minimal resumed run + cleanup reserve"}
    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    # TASK-007: rebuild the run's TaskSpec from the manifest (recorded
    # at authorisation) so the resumed bootstrap uploads the same
    # reference images and task.json as the original run. The session
    # already exists, so this materialisation spends no new GPU.
    spec = _spec_from_manifest(manifest)
    if spec is not None:
        args._task_spec = spec
        args.variant = spec.output_prefix
        refs = _materialize_ref_images(spec, run_dir)
        args._ref_image_1_path = refs["ref_image_1"]
        args._ref_image_2_path = refs["ref_image_2"]
    start = time.monotonic()
    boot = _run_bootstrap(args, session_id, run_dir, budget_sec, effective_rate, start)
    launch = launch_worker(session_id, bundled=bool(boot.get("bundled")))
    record({"event": "worker_launched", "variant": variant, "session": session_id, "launch": launch})
    _manifest_update(run_id, bootstrap={
        "steps": {"launch_worker": {"state": "done", "at_utc": _utc_now_iso()}}})
    # v0.4.3 M043-2: never poll a live session watchdog-naked after
    # a host restart.
    _ensure_resume_watchdog(args, manifest, session_id, budget_sec)
    try:
        worker_state = wait_for_worker(
            session_id, run_id, variant,
            deadline_monotonic=start + budget_sec,
            poll_interval_sec=getattr(args, "poll_interval_sec", 60),
            on_state=_make_worker_state_handler(
                run_id, session_id, run_dir, boot["renewal_state"]))
        done_info = check_job_done_info(worker_state.get("output"), variant, spec)
    except Exception:
        # Pull the server log before the session stops: it holds the
        # /prompt rejection detail the worker output may lack.
        download_remote_comfyui_log(session_id, run_dir)
        raise
    return _resume_finish(args, manifest, worker_state,
                          preserve_warm_for_batch=preserve_warm_for_batch)


@_with_task_lock
def _resume_run(args) -> dict:
    """Locked entry point; the body is _resume_run_inner so the deliver
    loop (which already holds the task lock) can call it directly."""
    return _resume_run_inner(args)


def _find_interrupted_session_candidates(task_id: str, run_id: str) -> dict:
    """Registry evidence for a run whose manifest has no session id
    (TASK-HOTFIX-016 P0-B, ownership rules hardened by TASK-HOTFIX-016B).
    Gathers candidate sessions from the local registries that already
    record the allocation, in priority order:

    1. the GPU lease registry (local file),
    2. the managed-session file (watchdog state),
    3. the Drive lease mirror — ONLY when the local sources yield zero
       records for this run at all.

    A record is a candidate only when run_id and production_task_id
    match exactly AND its ownership is proven. Ownership proof is
    decided per session across ALL trusted sources (lease registry and
    Drive mirror — the only sources that record owner_id):

    - the current account owner must be verifiable first: a failed
      current_owner_id() lookup, or a None/empty identity, refuses the
      whole recovery with owner_error "OWNER_ID_UNVERIFIABLE" (no
      record is classified at all);
    - a session is a candidate only when every explicit owner on its
      trusted records is the current owner;
    - a session with no explicit owner anywhere is "unattributable":
      the managed file never carries owner_id, so a managed-only record
      proves nothing — it may corroborate a session a trusted source
      already proves, but never proves ownership itself;
    - a session whose trusted records disagree about its owner (one
      says us, another says someone else) is "conflicting";
    - a session whose trusted records all name another account is
      "foreign" and is never a candidate: claiming another account's
      GPU would be a cross-account takeover.

    Nothing here queries the server or mutates any state —
    classification happens in the caller. Returns {"candidates": [...],
    "foreign": [...], "unattributable": [...], "conflicting": [...],
    "owner_error": str | None, "mirror_used": bool,
    "mirror_error": str | None}. Each entry carries session_id,
    gpu_model, sources, run_id, production_task_id and owner_id
    (None for unattributable sessions).
    """
    from h3_gpu_lease_registry import current_owner_id

    # TASK-HOTFIX-016B: the current owner MUST be verifiable before any
    # record can be classified. A failed lookup (or an empty identity)
    # is not a reason to treat every record as ours — it refuses the
    # whole recovery; the caller reports OWNER_ID_UNVERIFIABLE.
    try:
        owner = current_owner_id()
    except Exception:  # noqa: BLE001 - owner unverifiable: fail closed
        owner = None
    if not isinstance(owner, str) or not owner.strip():
        return {"candidates": [], "foreign": [], "unattributable": [],
                "conflicting": [], "owner_error": "OWNER_ID_UNVERIFIABLE",
                "mirror_used": False, "mirror_error": None}
    owner = owner.strip()
    by_session: dict[str, dict] = {}

    def _note(rec, source, trusted_owner):
        # trusted_owner is True for the lease registry and the Drive
        # mirror (the sources that record owner_id by design) and False
        # for the managed file: record_session never writes owner_id, so
        # a managed record can only corroborate a session whose
        # ownership a trusted source already proves.
        sid = rec.get("session_id")
        if not sid or rec.get("run_id") != run_id:
            return
        if rec.get("production_task_id") != task_id:
            return
        entry = by_session.setdefault(sid, {
            "session_id": sid, "gpu_model": rec.get("gpu_model"),
            "run_id": run_id, "production_task_id": task_id,
            "owners": set(), "sources": []})
        if source not in entry["sources"]:
            entry["sources"].append(source)
        if entry["gpu_model"] is None:
            entry["gpu_model"] = rec.get("gpu_model")
        if trusted_owner:
            rec_owner = rec.get("owner_id")
            if isinstance(rec_owner, str) and rec_owner.strip():
                entry["owners"].add(rec_owner.strip())

    try:
        registry = _lease_registry()
    except Exception as e:  # noqa: BLE001 - registry unreadable: fail closed
        raise RuntimeError(
            f"cannot recover sessionless run {run_id}: lease registry "
            f"unreadable: {e}") from e
    for lease in registry.list_leases():
        _note(lease, "lease", True)
    try:
        from h3_session_watchdog import load_managed_sessions

        for rec in load_managed_sessions():
            _note({"session_id": rec.get("session_id"),
                   "run_id": rec.get("run_id"),
                   "production_task_id": rec.get("production_task_id"),
                   "gpu_model": rec.get("gpu"),
                   "owner_id": rec.get("owner_id")}, "managed", False)
    except Exception:
        # The managed file is a secondary source: a corrupt or missing
        # file must not hide the lease evidence gathered above.
        pass
    mirror_used = False
    mirror_error = None
    if not by_session:
        # No local record for this run at all: the mirror is the last
        # resort. When local evidence exists — even unattributable — the
        # mirror is not consulted to overturn the local verdict.
        try:
            mirror_doc = registry.mirror.read_mirror() if registry.mirror else None
        except Exception as e:  # noqa: BLE001 - mirror is best-effort only
            mirror_doc = None
            mirror_error = str(e)[:200]
        if mirror_doc:
            mirror_used = True
            for lease in mirror_doc.get("leases") or []:
                _note(lease, "mirror", True)
    # Ownership is decided per session across ALL trusted sources.
    # An explicit foreign owner in ANY trusted source poisons the
    # session — never let a second source re-admit it as a candidate —
    # and a session with no explicit owner anywhere proves nothing.
    candidates: list[dict] = []
    foreign: list[dict] = []
    unattributable: list[dict] = []
    conflicting: list[dict] = []
    for entry in by_session.values():
        owners = entry.pop("owners")
        base = {"session_id": entry["session_id"],
                "gpu_model": entry["gpu_model"],
                "run_id": run_id, "production_task_id": task_id,
                "sources": entry["sources"]}
        if not owners:
            unattributable.append({**base, "owner_id": None})
        elif owners == {owner}:
            candidates.append({**base, "owner_id": owner})
        elif owner in owners:
            conflicting.append({**base, "owner_id": None,
                                "owners": sorted(owners)})
        else:
            foreign.append({**base, "owner_id": sorted(owners)[0],
                            "owners": sorted(owners)})
    by_sid = lambda items: sorted(items, key=lambda c: c["session_id"])
    return {"candidates": by_sid(candidates),
            "foreign": by_sid(foreign),
            "unattributable": by_sid(unattributable),
            "conflicting": by_sid(conflicting),
            "owner_error": None, "mirror_used": mirror_used,
            "mirror_error": mirror_error}


def _resume_sessionless_run(args, manifest: dict) -> tuple:
    """Resume a run whose manifest has no session id (TASK-HOTFIX-016
    P0-B). Returns ("adopt", session_id) — the adoption already landed
    in the manifest via the strict write, so the caller re-reads the
    manifest and continues into the existing session-state flow — or
    ("return", result_dict) to return directly.

    Branches (all fail closed; none allocates or stops blindly):
    - current owner unverifiable: refuse ("OWNER_ID_UNVERIFIABLE").
    - conflicting ownership evidence for a session: refuse.
    - unattributable session evidence: refuse (never claim, close, or
      allocate on evidence whose owner cannot be proven).
    - foreign-only evidence: refuse ("different account").
    - no evidence at all: close FAILED only after the live server
      confirms no session exists for this account; an unreadable server
      list, or any live session that cannot be attributed, refuses.
    - any candidate UNKNOWN: refuse (one unconfirmed fate poisons all).
    - two or more ACTIVE: refuse ("conflicting") — never pick one.
    - exactly one ACTIVE: adopt it (strict write + audit event).
    - all STOPPED: confirm each in the registries, record the identity
      for the audit trail, then delegate to _resume_stopped_session
      (0-GPU recovery or an audited FAILED close).
    """
    from h3_run_manifest import record_audit_event

    run_id = manifest["run_id"]
    task_id = manifest.get("production_task_id")
    found = _find_interrupted_session_candidates(task_id, run_id)
    if found.get("owner_error"):
        # TASK-HOTFIX-016B: the current account owner could not be
        # verified, so no record can be classified as ours. Refuse the
        # whole recovery — never claim, close, or allocate on an
        # unverified identity.
        return ("return", {"resumed": False, "run_id": run_id,
                           "reason": "OWNER_ID_UNVERIFIABLE: current account owner could not "
                                     "be verified; refusing to claim or allocate"})
    candidates = found["candidates"]
    if found["conflicting"]:
        # Trusted sources disagree about this session's owner: it may
        # be ours, it may not be — never claim a disputed session.
        disputed = sorted(c["session_id"] for c in found["conflicting"])
        return ("return", {"resumed": False, "run_id": run_id,
                           "reason": f"conflicting ownership evidence for {disputed}; "
                                     f"refusing to claim or allocate a second GPU"})
    if found["unattributable"]:
        # Allocation evidence exists but no trusted source proves it is
        # ours — the run may still hold a live GPU we cannot attribute.
        # Neither claim it, close the run, nor allocate: an operator
        # must resolve the orphan first.
        unknown = sorted(u["session_id"] for u in found["unattributable"])
        return ("return", {"resumed": False, "run_id": run_id,
                           "reason": f"session ownership unverifiable for {unknown}; "
                                     f"refusing to claim or allocate a second GPU"})
    if found["foreign"] and not candidates:
        return ("return", {"resumed": False, "run_id": run_id,
                           "reason": "interrupted session belongs to a different account; "
                                     "refusing to claim it"})
    if not candidates:
        try:
            live = _call_with_transient_retry(inspect, max_attempts=5,
                                              delays=(5, 10, 20, 30))
        except Exception as e:  # noqa: BLE001 - live data is the gate input
            return ("return", {"resumed": False, "run_id": run_id,
                               "reason": f"session state UNKNOWN: live session list unreadable "
                                         f"({e}); refusing to close or allocate"})
        if live.get("sessions"):
            return ("return", {"resumed": False, "run_id": run_id,
                               "reason": "live sessions exist but none can be attributed to this "
                                         "run; refusing to guess or allocate a second GPU"})
        from h3_run_manifest import update_run

        update_run(ROOT, run_id, task_state="FAILED", session_state="UNKNOWN",
                   last_error="run interrupted before any GPU allocation was recorded "
                              "in the manifest or registries; no live session exists")
        record_audit_event(ROOT, run_id, "SESSIONLESS_RUN_CLOSED_NO_EVIDENCE",
                           {"mirror_used": found["mirror_used"]})
        return ("return", {"resumed": False, "run_id": run_id,
                           "outcome": "run interrupted before allocation; closed as FAILED",
                           "reason": "run interrupted before any GPU allocation was recorded"})
    from h3_session_watchdog import SessionQueryError, query_session_state
    from h3_session_watchdog import SessionState

    states: dict[str, SessionState] = {}
    for cand in candidates:
        sid = cand["session_id"]
        try:
            states[sid] = _call_with_transient_retry(
                lambda sid=sid: query_session_state(sid, colab_auth=_COLAB_AUTH),
                max_attempts=5, delays=(5, 10, 20, 30))
        except SessionQueryError:
            states[sid] = SessionState.UNKNOWN
    if any(s == SessionState.UNKNOWN for s in states.values()):
        unknown = sorted(sid for sid, s in states.items()
                         if s == SessionState.UNKNOWN)
        return ("return", {"resumed": False, "run_id": run_id,
                           "reason": f"session state UNKNOWN for {unknown}; refusing to allocate "
                                     f"a second GPU or stop blindly"})
    active = sorted(sid for sid, s in states.items() if s == SessionState.ACTIVE)
    if len(active) > 1:
        return ("return", {"resumed": False, "run_id": run_id,
                           "reason": f"conflicting ACTIVE sessions for this run: {active}; "
                                     f"refusing to choose one automatically"})
    if len(active) == 1:
        sid = active[0]
        _manifest_update_strict(run_id, session_id=sid)
        record_audit_event(ROOT, run_id, "SESSION_RECOVERED_FROM_REGISTRY",
                           {"session": sid,
                            "gpu": next(c["gpu_model"] for c in candidates
                                        if c["session_id"] == sid),
                            "candidates": [c["session_id"] for c in candidates]})
        return ("adopt", sid)
    for cand in candidates:
        sid = cand["session_id"]
        try:
            _confirm_gpu_lease_stopped(sid)
        except Exception:
            pass
        try:
            from h3_session_watchdog import mark_session_stopped

            mark_session_stopped(sid, "STOPPED")
        except Exception:
            pass
    _manifest_update(run_id, session_id=candidates[0]["session_id"])
    from h3_run_manifest import load_run_manifest

    return ("return", _resume_stopped_session(
        args, load_run_manifest(ROOT, run_id)))


def _resume_run_inner(args, preserve_warm_for_batch: bool = False) -> dict:
    """Reconcile a run from its durable manifest and resume it if it is
    safe to do so. The checklist (TASK-005 §4.3), in order:
    terminal states, code version, task ledger, real session state,
    worker state, local outputs, Drive evidence.
    Refusals never allocate a GPU, never stop a session blindly, never
    re-generate a completed video, never re-upload into a conflicting
    deliverable, and never create a 30 CU ledger."""
    from h3_run_manifest import resume_run

    # Environment contract (TASK-005 §6): resume drives the same CLI
    # (queries, polls, and — for the stop — an empty POST that needs the
    # patched client), so the gate runs before any side effect, including
    # the recovery-generation bump.
    verify_environment()
    run_id = args.run_id
    view = resume_run(ROOT, run_id)
    manifest = view["manifest"]
    state = manifest.get("task_state")
    if state == "TASK_COMPLETED":
        return {"resumed": False, "run_id": run_id,
                "reason": "already completed", "view": view}
    if state == "FAILED":
        return {"resumed": False, "run_id": run_id,
                "reason": view.get("reason") or "run FAILED; start a new run id",
                "view": view}
    if state == "COMPLETED_AWAITING_ARCHIVE":
        return _resume_archive_only(args, manifest)
    # Code version: resume only with the exact code the run started with.
    # A synced newer controller is a new decision, not a silent upgrade
    # of a half-finished run. The current commit resolves through
    # _current_source_commit(), so the check also works in a non-git
    # production dir (RELEASE_COMMIT), where the old inline git call
    # returned "" and the check silently skipped.
    current_commit = _current_source_commit()
    started_commit = manifest.get("code_commit") or ""
    if started_commit and current_commit and started_commit != current_commit:
        return {"resumed": False, "run_id": run_id,
                "reason": f"code mismatch: run started at {started_commit}, "
                          f"current HEAD is {current_commit}; refusing to resume "
                          f"with different controller code",
                "view": view}
    # Ledger must already exist: resume never creates a 30 CU ledger.
    task_id = manifest.get("production_task_id")
    ledger_path = ledger_path_for_task(ROOT, task_id)
    if not ledger_path.is_file():
        return {"resumed": False, "run_id": run_id,
                "reason": f"no budget ledger for task {task_id}; resume never "
                          f"creates a 30 CU ledger",
                "view": view}
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    session_id = manifest.get("session_id")
    if not session_id:
        # TASK-HOTFIX-016 P0-B: the manifest lost its session id (the
        # v0.3.0 allocation window, or a failed pre-allocation write).
        # Recover the identity from registry evidence instead of
        # refusing outright — but only under the same gates: the version
        # and ledger checks above already passed, and the helper refuses
        # on any uncertainty (UNKNOWN, conflicting ACTIVE, foreign
        # account) without allocating or stopping anything.
        adopted = _resume_sessionless_run(args, manifest)
        if adopted[0] == "return":
            return adopted[1]
        session_id = adopted[1]
        from h3_run_manifest import load_run_manifest

        manifest = load_run_manifest(ROOT, run_id)
    # Real session state (tristate, PR-1). UNKNOWN refuses everything.
    from h3_session_watchdog import SessionQueryError, query_session_state
    from h3_session_watchdog import SessionState

    try:
        session_state = _call_with_transient_retry(
            lambda: query_session_state(session_id, colab_auth=_COLAB_AUTH),
            max_attempts=5,
            delays=(5, 10, 20, 30),
        )
    except SessionQueryError as e:
        return {"resumed": False, "run_id": run_id,
                "reason": f"session state UNKNOWN ({e}); refusing to allocate "
                          f"a second GPU or stop blindly",
                "view": view}
    if session_state == SessionState.STOPPED:
        return _resume_stopped_session(args, manifest)
    if session_state == SessionState.UNKNOWN:
        return {"resumed": False, "run_id": run_id,
                "reason": "session state UNKNOWN; refusing to allocate a "
                          "second GPU or stop blindly",
                "view": view}
    # Session ACTIVE: probe the worker (a single unobservable probe here
    # refuses instead of guessing; the session is left running).
    try:
        worker_state = poll_worker(session_id)
    except WorkerPollError as e:
        # TASK-006 P1-B: the worker may never have launched — the
        # controller died mid-bootstrap. The manifest decides: no launch
        # signal means resume the bootstrap; a launch signal with no
        # observable state means refuse (never double-launch a worker).
        if _worker_launched(manifest):
            return {"resumed": False, "run_id": run_id,
                    "reason": f"worker launched but state unobservable ({e}); session left "
                              f"running — stop it explicitly with the stop action "
                              f"if it should not continue",
                    "view": view}
        return _resume_bootstrap(args, manifest,
                                 preserve_warm_for_batch=preserve_warm_for_batch)
    if worker_state.get("run_id") != run_id \
            or worker_state.get("variant") != manifest.get("variant"):
        return {"resumed": False, "run_id": run_id,
                "reason": f"worker state belongs to another run: "
                          f"{worker_state.get('run_id')!r}/{worker_state.get('variant')!r}",
                "view": view}
    variant = manifest["variant"]
    if worker_state.get("stage") == "FAILED":
        err = worker_state.get("error") or {}
        stop_result = stop_and_verify_session(session_id)
        stop_ok = stop_result["stopped_confirmed"]
        _manifest_update(run_id, task_state="FAILED",
                         session_state="STOPPED" if stop_ok else "UNKNOWN",
                         last_error=f"Remote worker failed at stage {err.get('stage')}: "
                                    f"{err.get('error_type')}: {err.get('error')}"[:500])
        return {"resumed": True, "run_id": run_id,
                "outcome": "worker failed; session stopped and run marked FAILED",
                "stop_verified": stop_ok}
    if worker_state.get("stage") == "VIDEO_READY":
        return _resume_finish(args, manifest, worker_state,
                              preserve_warm_for_batch=preserve_warm_for_batch)
    # Still running: re-enter the poll loop under the remaining budget,
    # then finish the run the same way.
    live = _inspect_live(run_id)
    if live["rate"] is None or live["rate"] <= 0:
        # v0.4.0 M040-3: same billing-table lag as the post-allocation
        # probe — budget at the conservative ceiling (14.0 CU/h)
        # instead of refusing the resume.
        effective_rate = float(getattr(args, "max_rate_cu_h", 14.0))
        record({"event": "live_rate_lagging", "run_id": run_id,
                "live_rate": live["rate"],
                "fallback_rate_cu_h": effective_rate,
                "detail": "billing table not yet ticked; budgeting a resumed "
                          "poll loop at the GPU rate ceiling"})
    else:
        effective_rate = float(live["rate"])
    budget_sec = allowed_runtime_seconds(effective_rate, live["cu_balance"], ledger)
    budget_sec = min(budget_sec, getattr(args, "max_wall_sec", MAX_SESSION_SECONDS))
    if budget_sec < 300:
        return {"resumed": False, "run_id": run_id,
                "reason": "remaining budget cannot cover a minimal resumed run + cleanup reserve",
                "view": view}
    # v0.4.2 M042-2: the poll loop's Drive probe validates against the
    # run's own shape when it is recoverable from the manifest.
    spec = _spec_from_manifest(manifest)
    # v0.4.3 M043-2: re-arm the local watchdog if the host restart
    # took the original one — never re-enter the poll loop naked.
    _ensure_resume_watchdog(args, manifest, session_id, budget_sec)
    try:
        worker_state = wait_for_worker(
            session_id, run_id, variant,
            deadline_monotonic=time.monotonic() + budget_sec,
            poll_interval_sec=getattr(args, "poll_interval_sec", 60),
            on_state=_make_worker_state_handler(
                run_id, session_id, RUNS / run_id,
                {"count": 0, "last_token_id": None}),
            spec=spec)
    except DegradedPollRecovered as rec:
        # v0.4.2 M042-2: the poll channel died but the finished MP4 was
        # already pulled back 0-CU from the worker's Drive upload and
        # validated locally. The run still needs a confirmed session
        # stop before TASK_COMPLETED, so the manifest advances only to
        # the durable local video here; the next resume (or the
        # deliver loop's stopped-session path) completes it from the
        # local file — never a re-inference, never a new GPU.
        _mark_local_video_validated(run_id, rec.video)
        return {"resumed": True, "run_id": run_id, "variant": variant,
                "outcome": "recovered_from_drive_archive_during_degraded_poll",
                "video": rec.video, "drive_file_id": rec.drive_file_id,
                "detail": "local MP4 recovered 0-CU from the worker Drive "
                          "upload during a degraded poll; the run still "
                          "needs a confirmed session stop before "
                          "TASK_COMPLETED"}
    return _resume_finish(args, manifest, worker_state,
                          preserve_warm_for_batch=preserve_warm_for_batch)


@_with_task_lock
def _stop_run(args) -> dict:
    """Stop a run's managed session via the structured stop contract
    (PR-2). Refuses when the manifest has no session, or the session is
    not in the managed file — a non-project session is never stopped."""
    from h3_run_manifest import load_run_manifest, update_run
    from h3_session_watchdog import stop_managed_session

    if not args.run_id:
        raise ValueError("--run-id is required for stop")
    # Environment contract (TASK-005 §6): the stop path issues an empty
    # POST (unassign) that needs the patched CLI; gate before touching
    # any session.
    verify_environment()
    manifest = load_run_manifest(ROOT, args.run_id)
    session_id = manifest.get("session_id")
    if not session_id:
        raise ValueError(f"manifest for run {args.run_id} has no session id; nothing to stop")
    result = stop_managed_session(session_id, colab_auth=_COLAB_AUTH)
    if result.get("state") == "STOPPED":
        update_run(ROOT, args.run_id, session_state="STOPPED")
    return result


@_with_task_lock
def _reconcile_task(args) -> dict:
    """Reconcile every manifest of one production task against the real
    session state. Corrects a manifest's session_state only from a
    definitive tristate answer; UNKNOWN is reported and left alone.
    Never stops anything, never allocates anything."""
    from h3_run_manifest import list_runs, update_run
    from h3_session_watchdog import SessionQueryError, query_session_state

    if not args.production_task_id:
        raise ValueError("--production-task-id is required for reconcile")
    report = {"production_task_id": args.production_task_id, "runs": [],
              "corrections": 0, "unknown": []}
    for manifest in list_runs(ROOT):
        if manifest.get("production_task_id") != args.production_task_id:
            continue
        entry = {"run_id": manifest["run_id"],
                 "task_state": manifest.get("task_state"),
                 "manifest_session_state": manifest.get("session_state"),
                 "session_id": manifest.get("session_id"),
                 "live_session_state": None}
        session_id = manifest.get("session_id")
        if session_id:
            try:
                live = query_session_state(session_id, colab_auth=_COLAB_AUTH)
            except SessionQueryError as e:
                entry["live_session_state"] = "UNKNOWN"
                entry["error"] = str(e)[:300]
                report["unknown"].append(manifest["run_id"])
                report["runs"].append(entry)
                continue
            entry["live_session_state"] = live.value
            if live.value != manifest.get("session_state"):
                update_run(ROOT, manifest["run_id"], session_state=live)
                entry["corrected_to"] = live.value
                report["corrections"] += 1
        else:
            # TASK-HOTFIX-016 P0-B: a sessionless manifest is reported
            # with its registry evidence (read-only — reconcile never
            # queries the server, stops, or allocates here; the resume
            # path owns classification). An unreadable registry is
            # reported, not hidden.
            try:
                found = _find_interrupted_session_candidates(
                    args.production_task_id, manifest["run_id"])
                entry["registry_candidates"] = [
                    c["session_id"] for c in found["candidates"]]
                entry["registry_sources"] = {
                    c["session_id"]: c["sources"] for c in found["candidates"]}
                entry["foreign_sessions"] = [
                    f["session_id"] for f in found["foreign"]]
                entry["unattributable_sessions"] = [
                    u["session_id"] for u in found["unattributable"]]
                entry["conflicting_sessions"] = [
                    c["session_id"] for c in found["conflicting"]]
                if found.get("owner_error"):
                    entry["owner_error"] = found["owner_error"]
                entry["mirror_used"] = found["mirror_used"]
            except Exception as e:  # noqa: BLE001 - report, don't hide
                entry["registry_error"] = str(e)[:300]
        report["runs"].append(entry)
    return report


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _bootstrap_state(run_id: str) -> dict:
    """The durable bootstrap record for a run (empty when absent).
    Best-effort: a missing/unreadable manifest means 'nothing done'."""
    try:
        from h3_run_manifest import load_run_manifest

        manifest = load_run_manifest(ROOT, run_id)
        return (manifest or {}).get("bootstrap") or {"steps": {}, "current_step": None}
    except Exception:
        return {"steps": {}, "current_step": None}


def _run_bootstrap(args, session: str, run_dir: Path, budget_sec: int,
                   live_rate: float, start: float) -> dict:
    """Run (or re-run, idempotently) the bootstrap sequence between
    GPU_ALLOCATED and WORKER_STARTED (TASK-006 P1-B, Issue #50).

    Steps are recorded in the manifest's `bootstrap` field before they
    are attempted (`current_step`) and after they succeed (`done`). A
    controller restart mid-bootstrap leaves an exact pointer at the
    interrupted step; a resume re-runs from there, skipping steps
    already `done` (uploads overwrite the same remote paths, so
    re-running a step is idempotent). The drive download probe and the
    mount probe always re-run: they are cheap and re-prove the remote
    still holds the token files / the mount. The task upload always
    re-runs too: budget_sec / rate are fresh on a resume.

    Returns {"drive_download", "drive_upload", "task", "renewal_state"}.
    Raises on any hard failure (the caller's finally stops the GPU).
    The drive_upload_block step is fail-soft: it records `skipped` and
    the run falls back to controller-side delivery.
    """
    run_id = args.run_id
    # TASK-007: the bootstrap runs one TaskSpec. run_variant resolves
    # and materialises it before allocation; _resume_bootstrap rebuilds
    # it from the manifest. A direct caller falls back to resolving
    # from args (--task-spec / --variant) and materialising here.
    spec = getattr(args, "_task_spec", None) or resolve_optional_spec(args)
    if spec is None:
        raise ValueError("bootstrap needs a TaskSpec (--task-spec or --variant)")
    args._task_spec = spec
    variant = spec.output_prefix
    ref1_path = getattr(args, "_ref_image_1_path", None)
    ref2_path = getattr(args, "_ref_image_2_path", None)
    if ref1_path is None or ref2_path is None:
        refs = _materialize_ref_images(spec, run_dir)
        ref1_path, ref2_path = refs["ref_image_1"], refs["ref_image_2"]
        args._ref_image_1_path, args._ref_image_2_path = ref1_path, ref2_path
    drive_source = getattr(args, "drive_source", "download")
    # v0.3.0 M2: the bundled bootstrap replaces the one-file-at-a-time
    # uploads for the noninteractive download source. The mount source
    # always uses the legacy path (it needs the interactive mount).
    if drive_source == "download" and resolve_bootstrap_mode(args) == "bundled":
        return _run_bootstrap_bundled(args, session, run_dir, budget_sec,
                                      live_rate, start, spec,
                                      ref1_path, ref2_path)
    legacy_t0 = time.monotonic()
    bootstrap = _bootstrap_state(run_id)
    done_steps = dict(bootstrap.get("steps") or {})

    def _is_done(step: str) -> bool:
        return (done_steps.get(step) or {}).get("state") == "done"

    def _begin(step: str) -> None:
        _manifest_update(run_id, bootstrap={"current_step": step})

    def _finish(step: str, state: str = "done") -> None:
        _manifest_update(run_id, bootstrap={
            "current_step": None,
            "steps": {step: {"state": state, "at_utc": _utc_now_iso()}}})
        done_steps[step] = {"state": state}

    drive_download = None
    drive_upload = None
    renewal_state = {"count": 0, "last_token_id": None}
    if drive_source == "mount":
        if not _is_done("mount_drive"):
            _begin("mount_drive")
            # Remote signature probe: verify drive.mount accepts timeout_ms
            # before spending the mount window on a patched call the remote
            # runtime would reject with TypeError.
            sig = exec_script(session, ROOT / "h3_mount_signature_probe.py", timeout=120)
            if not check_mount_signature(sig):
                raise RuntimeError("Remote drive.mount does not accept timeout_ms; abort before drivemount")
            # Official interactive Drive mount (patched remote timeout 600s).
            mount_drive(session, deadline_sec=budget_sec, run_id=run_id,
                        timeline_path=run_dir / "mount_timeline.json")
            _finish("mount_drive")
    if not _is_done("init_remote"):
        _begin("init_remote")
        exec_script(session, ROOT / "h3_init_remote.py", timeout=60)
        _finish("init_remote")
    if not _is_done("upload_contract_files"):
        _begin("upload_contract_files")
        # Upload the spec's reference images, the contract, assemble,
        # manifest, workflow, submitted workflow. ref_image_1.jpg /
        # ref_image_2.jpg are what the worker verifies and injects;
        # poster.jpg carries ref_image_1 under the legacy name so a
        # legacy worker fallback (task.json without task_spec) still
        # finds its poster.
        api = validate_comfy_workflow(args.workflow_api, spec)
        submitted_path = run_dir / f"workflow_{variant}_submitted.json"
        submitted_path.write_text(json.dumps(api, ensure_ascii=False, indent=2))
        for source, target in [
            (Path(ref1_path), REMOTE + "/poster.jpg"),
            (Path(ref1_path), REMOTE + "/ref_image_1.jpg"),
            (Path(ref2_path), REMOTE + "/ref_image_2.jpg"),
            (ROOT / "h3_contract.py", REMOTE + "/h3_contract.py"),
            (ROOT / "h3_task_spec.py", REMOTE + "/h3_task_spec.py"),
            (ROOT / "assemble.py", REMOTE + "/assemble.py"),
            (Path(args.cache_manifest), REMOTE + "/model_manifest.json"),
            (Path(args.workflow_api), REMOTE + "/workflow_api.json"),
            (submitted_path, REMOTE + "/workflow_submitted.json"),
        ]:
            run_cli(["upload", "-s", session, str(source), target], timeout=300)
        _finish("upload_contract_files")
    if drive_source == "mount":
        # The mount probe always re-runs: cheap, and it re-proves the
        # mount is still live. mount_drive itself is skipped when done
        # (it needs a TTY and must never be re-entered blindly).
        _begin("mount_probe")
        mount_cfg = RUNS / f"mount_{session}.json"
        mount_cfg.write_text(json.dumps({"drive_cache_dir": args.drive_cache_dir}))
        run_cli(["upload", "-s", session, str(mount_cfg), REMOTE + "/drive_mount_config.json"], timeout=120)
        mount_probe = exec_script(session, ROOT / "h3_drive_probe.py", timeout=180)
        persist_exec_result(run_dir, f"drive_probe_{variant}", mount_probe)
        if "MUSE_DRIVE_MOUNT_MODELS_VISIBLE 4" not in mount_probe["stdout"]:
            raise RuntimeError("Mounted Drive model cache not visible; release GPU")
        _finish("mount_probe")
    else:
        # The download probe always re-runs: fresh tokens are minted
        # each time, and the probe re-proves the remote transport with
        # a 1 MiB Range probe before the worker starts. The worker
        # token file is deleted by the worker on first read.
        _begin("drive_download_probe")
        drive_download = _build_drive_download_block(args.cache_manifest)
        _mint_and_upload_drive_token(session, run_dir, "drive_token.json")
        _mint_and_upload_drive_token(session, run_dir, "drive_token_probe.json")
        probe_spec_path = run_dir / "drive_download_probe.json"
        probe_spec_path.write_text(json.dumps(drive_download["probe"]))
        run_cli(["upload", "-s", session, str(probe_spec_path),
                 REMOTE + "/drive_download_probe.json"], timeout=120)
        run_cli(["upload", "-s", session, str(ROOT / "h3_drive_download.py"),
                 REMOTE + "/h3_drive_download.py"], timeout=120)
        run_cli(["upload", "-s", session, str(ROOT / "h3_drive_download_probe.py"),
                 REMOTE + "/h3_drive_download_probe.py"], timeout=120)
        download_probe = exec_script(session, ROOT / "h3_drive_download_probe.py", timeout=180)
        persist_exec_result(run_dir, f"drive_download_probe_{variant}", download_probe)
        if "MUSE_DRIVE_DOWNLOAD_PROBE_OK" not in download_probe["stdout"]:
            raise RuntimeError("Remote Drive download probe failed; release GPU")
        record({"event": "drive_download_probe_ok", "session": session,
                "run_id": run_id,
                "probe_file_id": drive_download["probe"]["file_id"]})
        _finish("drive_download_probe")
        if not _is_done("drive_upload_block"):
            _begin("drive_upload_block")
            # TASK-006 P1-A: worker-side durable upload. Pre-create
            # the run folder, mint the least-privilege drive.file
            # token, and upload the stdlib uploader module. Any
            # failure here is fail-soft: the worker simply gets no
            # drive_upload block and the run falls back to the
            # controller-side download + idempotent delivery.
            try:
                drive_upload = _build_drive_upload_block(run_id, variant)
                import h3_drive_token

                _mint_and_upload_drive_token(
                    session, run_dir, "drive_upload_token.json",
                    mint_fn=h3_drive_token.mint_file_token)
                run_cli(["upload", "-s", session, str(ROOT / "h3_drive_upload.py"),
                         REMOTE + "/h3_drive_upload.py"], timeout=120)
                record({"event": "drive_upload_block_ready", "session": session,
                        "run_id": run_id,
                        "folder_id": drive_upload["folder_id"]})
                _finish("drive_upload_block")
            except Exception as e:  # noqa: BLE001 - fail-soft to controller delivery
                drive_upload = None
                record({"event": "drive_upload_block_failed", "session": session,
                        "run_id": run_id, "error_type": type(e).__name__,
                        "error": str(e)[:300]})
                _finish("drive_upload_block", state="skipped")
    if not _is_done("upload_worker_files"):
        _begin("upload_worker_files")
        # Worker files go up only after the cache probe passed:
        # the probe must run before the remote worker that does H3
        # inference (and the test in test_auth_and_transport enforces
        # this order). The launcher needs both files on the remote disk.
        worker_uploads = [
            (ROOT / "h3_job_state.py", REMOTE + "/h3_job_state.py"),
            (ROOT / "h3_remote_worker.py", REMOTE + "/h3_remote_worker.py"),
        ]
        if drive_source == "download":
            worker_uploads.append(
                (ROOT / "h3_drive_download.py", REMOTE + "/h3_drive_download.py"))
        for source, target in worker_uploads:
            run_cli(["upload", "-s", session, str(source), target], timeout=300)
        _finish("upload_worker_files")
    # Single-variant remote worker. The task is always rebuilt: the
    # budget wall time and rate are fresh on a resume.
    _begin("upload_task")
    elapsed = time.monotonic() - start
    if elapsed > budget_sec:
        raise TimeoutError("Budget wall time reached before " + variant)
    task = {"variant": variant, "run_id": run_id, "drive_cache_dir": args.drive_cache_dir, "comfy_ref": args.comfy_ref,
            "production_task_id": getattr(args, "production_task_id", PRODUCTION_TASK_ID),
            "task_spec": spec.to_dict(),
            "inference_timeout_sec": _inference_timeout_sec(budget_sec, elapsed),
            "rate_cu_h": live_rate,
            "session_budget_cu": round(budget_sec * float(live_rate) / 3600.0, 3),
            "comfyui_cache": _comfyui_cache_task(),
            "drive_source": drive_source,
            "keep_warm_ttl_sec": _effective_task_keep_warm_ttl(args)}
    _record_spec_timeout_budget(
        run_id=run_id, variant=variant, spec=spec,
        gpu_model=getattr(args, "_gpu_model", None),
        budget_sec=budget_sec, elapsed_sec=elapsed,
        timeout_sec=task["inference_timeout_sec"], rate_cu_h=live_rate,
        session_spent_cu=getattr(args, "_session_spent_cu", None))
    if drive_source == "download":
        # The worker downloads from Drive with the delivered
        # short-lived token; drive_cache_dir is kept as the
        # download staging dir for the worker's path handling.
        task["drive_cache_dir"] = drive_download["dest_dir"]
        task["drive_download"] = drive_download
        # TASK-006 P1-A: the worker uploads the finished MP4
        # itself when this block is present; absent, the run
        # falls back to controller-side delivery.
        if drive_upload is not None:
            task["drive_upload"] = drive_upload
    task_path = RUNS / f"task_{session}.json"
    task_path.write_text(json.dumps(task))
    run_cli(["upload", "-s", session, str(task_path), REMOTE + "/task.json"], timeout=120)
    _finish("upload_task")
    _manifest_update(run_id, task_state="WORKER_STARTED", heartbeat=True,
                     bootstrap={"mode": "legacy",
                                "bootstrap_wall_sec": round(time.monotonic() - legacy_t0, 3)})
    return {"drive_download": drive_download, "drive_upload": drive_upload,
            "task": task, "renewal_state": renewal_state}


def _run_bootstrap_bundled(args, session: str, run_dir: Path, budget_sec: int,
                           live_rate: float, start: float, spec,
                           ref1_path, ref2_path) -> dict:
    """Two-stage bundled bootstrap for the noninteractive download source
    (v0.3.0 M2). Stage 1 uploads ONE tar (contract files, refs, manifest,
    workflow, probe spec + scripts, and 0600 downscoped tokens — NEVER
    ``h3_remote_worker.py``) plus the Stage-1 extractor, then runs the
    Drive download probe: it must print ``MUSE_DRIVE_DOWNLOAD_PROBE_OK``
    before Stage 2 is built or uploaded. Stage 2 uploads ONE tar
    (``h3_job_state.py``, ``h3_remote_worker.py``,
    ``h3_worker_launcher.py``, ``task.json``); the actual launch happens
    in ``launch_worker(session, bundled=True)``. Both stages always
    re-run (fresh tokens each time; the task is rebuilt with a fresh
    budget/rate), so a resume re-proves the remote from scratch.
    Local token files and tars are unlinked after use. Returns the same
    dict as the legacy path plus ``"bundled": True`` and
    ``"cli_round_trips"`` (the 4 bundled calls: stage-1 upload + exec,
    stage-2 upload + launch exec).
    """
    import h3_drive_token

    run_id = args.run_id
    variant = spec.output_prefix
    boot_t0 = time.monotonic()
    cli_round_trips = 0
    renewal_state = {"count": 0, "last_token_id": None}

    def _begin(step: str) -> None:
        _manifest_update(run_id, bootstrap={"current_step": step})

    def _finish(step: str, state: str = "done") -> None:
        _manifest_update(run_id, bootstrap={
            "current_step": None,
            "steps": {step: {"state": state, "at_utc": _utc_now_iso()}}})

    _begin("bundled_stage1")
    drive_download = _build_drive_download_block(args.cache_manifest)
    api = validate_comfy_workflow(args.workflow_api, spec)
    submitted_path = run_dir / f"workflow_{variant}_submitted.json"
    submitted_path.write_text(json.dumps(api, ensure_ascii=False, indent=2))
    probe_spec_path = run_dir / "drive_download_probe.json"
    probe_spec_path.write_text(json.dumps(drive_download["probe"]))

    # Mint the ephemeral tokens locally (0600) and unlink in finally.
    # The worker token and the probe token are read-only; the upload
    # token is drive.file (TASK-006 P1-A) and only joins the bundle
    # when the upload block builds (fail-soft, as in the legacy path).
    local_token_paths: list[Path] = []
    stage1_tar = run_dir / "bootstrap_stage1.tar.gz"
    drive_upload = None
    try:
        tok_worker_doc = _mint_drive_token_doc()
        tok_worker_path = run_dir / "drive_token.json"
        h3_drive_token.write_token_file(tok_worker_path, tok_worker_doc)
        local_token_paths.append(tok_worker_path)

        tok_probe_doc = _mint_drive_token_doc()
        tok_probe_path = run_dir / "drive_token_probe.json"
        h3_drive_token.write_token_file(tok_probe_path, tok_probe_doc)
        local_token_paths.append(tok_probe_path)

        stage1_entries = [
            (ROOT / "h3_contract.py", "h3_contract.py", None),
            (ROOT / "h3_task_spec.py", "h3_task_spec.py", None),
            (ROOT / "assemble.py", "assemble.py", None),
            (ROOT / "h3_drive_download.py", "h3_drive_download.py", None),
            (ROOT / "h3_drive_download_probe.py", "h3_drive_download_probe.py", None),
            (Path(ref1_path), "poster.jpg", None),
            (Path(ref1_path), "ref_image_1.jpg", None),
            (Path(ref2_path), "ref_image_2.jpg", None),
            (Path(args.cache_manifest), "model_manifest.json", None),
            (Path(args.workflow_api), "workflow_api.json", None),
            (submitted_path, "workflow_submitted.json", None),
            (probe_spec_path, "drive_download_probe.json", None),
            (tok_worker_path, "drive_token.json", 0o600),
            (tok_probe_path, "drive_token_probe.json", 0o600),
        ]
        try:
            drive_upload = _build_drive_upload_block(run_id, variant)
            tok_upload_doc = _mint_drive_token_doc(mint_fn=h3_drive_token.mint_file_token)
            tok_upload_path = run_dir / "drive_upload_token.json"
            h3_drive_token.write_token_file(tok_upload_path, tok_upload_doc)
            local_token_paths.append(tok_upload_path)
            stage1_entries.append((ROOT / "h3_drive_upload.py", "h3_drive_upload.py", None))
            stage1_entries.append((tok_upload_path, "drive_upload_token.json", 0o600))
            record({"event": "drive_upload_block_ready", "session": session,
                    "run_id": run_id, "folder_id": drive_upload["folder_id"]})
        except Exception as e:  # noqa: BLE001 - fail-soft to controller delivery
            drive_upload = None
            record({"event": "drive_upload_block_failed", "session": session,
                    "run_id": run_id, "error_type": type(e).__name__,
                    "error": str(e)[:300]})

        build_bootstrap_tar(stage1_tar, stage1_entries,
                            forbidden=frozenset({"h3_remote_worker.py"}))
        run_cli(["upload", "-s", session, str(stage1_tar),
                 "/content/bootstrap_stage1.tar.gz"], timeout=300)
        cli_round_trips += 1
    finally:
        if stage1_tar.exists():
            try:
                stage1_tar.unlink()
            except OSError:
                pass
        for tp in local_token_paths:
            if tp.exists():
                try:
                    tp.unlink()
                except OSError:
                    pass

    download_probe = exec_script(session, ROOT / "h3_bootstrap_stage1.py", timeout=180)
    cli_round_trips += 1
    persist_exec_result(run_dir, f"drive_download_probe_{variant}", download_probe)
    if "MUSE_DRIVE_DOWNLOAD_PROBE_OK" not in (download_probe or {}).get("stdout", ""):
        raise RuntimeError("Remote Drive download probe failed; release GPU")
    record({"event": "drive_download_probe_ok", "session": session,
            "run_id": run_id,
            "probe_file_id": drive_download["probe"]["file_id"]})
    _finish("bundled_stage1")
    _finish("drive_download_probe")

    # Stage 2: ONLY built and uploaded AFTER Stage 1 probe passes.
    _begin("bundled_stage2")
    elapsed = time.monotonic() - start
    if elapsed > budget_sec:
        raise TimeoutError("Budget wall time reached before " + variant)
    task = {"variant": variant, "run_id": run_id, "drive_cache_dir": drive_download["dest_dir"],
            "comfy_ref": args.comfy_ref,
            "production_task_id": getattr(args, "production_task_id", PRODUCTION_TASK_ID),
            "task_spec": spec.to_dict(),
            "inference_timeout_sec": _inference_timeout_sec(budget_sec, elapsed),
            "rate_cu_h": live_rate,
            "session_budget_cu": round(budget_sec * float(live_rate) / 3600.0, 3),
            "comfyui_cache": _comfyui_cache_task(),
            "drive_source": "download",
            "drive_download": drive_download,
            "keep_warm_ttl_sec": _effective_task_keep_warm_ttl(args)}
    _record_spec_timeout_budget(
        run_id=run_id, variant=variant, spec=spec,
        gpu_model=getattr(args, "_gpu_model", None),
        budget_sec=budget_sec, elapsed_sec=elapsed,
        timeout_sec=task["inference_timeout_sec"], rate_cu_h=live_rate,
        session_spent_cu=getattr(args, "_session_spent_cu", None))
    if drive_upload is not None:
        task["drive_upload"] = drive_upload
    task_path = RUNS / f"task_{session}.json"
    task_path.write_text(json.dumps(task))

    stage2_tar = run_dir / "bootstrap_stage2.tar.gz"
    try:
        stage2_entries = [
            (ROOT / "h3_job_state.py", "h3_job_state.py", None),
            (ROOT / "h3_remote_worker.py", "h3_remote_worker.py", None),
            (ROOT / "h3_worker_launcher.py", "h3_worker_launcher.py", None),
            (task_path, "task.json", None),
        ]
        build_bootstrap_tar(stage2_tar, stage2_entries)
        run_cli(["upload", "-s", session, str(stage2_tar),
                 REMOTE + "/bootstrap_stage2.tar.gz"], timeout=300)
        cli_round_trips += 1
    finally:
        if stage2_tar.exists():
            try:
                stage2_tar.unlink()
            except OSError:
                pass

    _finish("bundled_stage2")
    _finish("upload_task")
    boot_wall = round(time.monotonic() - boot_t0, 3)
    # +1 round trip accounts for launch_worker(session, bundled=True).
    _manifest_update(run_id, task_state="WORKER_STARTED", heartbeat=True,
                     bootstrap={"mode": "bundled",
                                "bootstrap_wall_sec": boot_wall,
                                "cli_round_trips": cli_round_trips + 1})
    return {"drive_download": drive_download, "drive_upload": drive_upload,
            "task": task, "renewal_state": renewal_state,
            "bundled": True, "cli_round_trips": cli_round_trips + 1}


@_with_task_lock
def run_variant(args) -> dict:
    """Locked entry point; the body is _run_variant_inner so the deliver
    loop (which already holds the task lock) can call it directly."""
    return _run_variant_inner(args)


# ---------------------------------------------------------------------------
# TASK-008: task-level automatic recovery loop (`deliver` action and
# `run --auto-recover`).
#
# A single `run` is one GPU attempt. `deliver` supervises a whole
# production task inside one TaskLock, one 30 CU task budget and an
# optional task_deadline_utc: it reuses an already-delivered run (0 CU),
# recovers an archive-only run (0 GPU / 0 CU), resumes an in-flight
# run, and — only behind the gates below — starts a controlled new
# attempt with a derived run_id. It never re-infers a completed video,
# never opens a second GPU while the previous session may be alive,
# and never retries a deterministic error. Every outcome is a result
# dict (like `resume`); a refusal is a verdict, not a crash.
# ---------------------------------------------------------------------------

DEFAULT_MAX_TASK_ATTEMPTS = 2
MAX_TASK_ATTEMPTS_LIMIT = 10
# v0.4.0 M040-1 (REQ-01/02/11/13): persistent queueing for GPU capacity.
# A deliver / --auto-recover run waits for a GPU instead of giving up
# after one wave of attempts. The queue is bounded by a queue deadline
# (default 24 h) and the 30 CU budget, never by the task (metric)
# deadline or the 2700 s new-attempt margin — those only ever bound a
# run that already holds a GPU. The single-session 14400 s lifetime cap
# (MAX_SESSION_SECONDS) is untouched: it bounds an in-flight session,
# never the queue.
DEFAULT_QUEUE_TIMEOUT_HOURS = 24.0
WAVE_COOLDOWN_DEFAULT_SEC = 600
WAVE_COOLDOWN_MIN_SEC = 60
WAVE_COOLDOWN_MAX_SEC = 3600
WAVE_COOLDOWN_JITTER = 0.15
QUEUE_GUARD_ITERATIONS = 100000
QUEUE_STATE_SCHEMA_VERSION = 1
# v0.4.0 M040-3: no-progress guard for the deliver loops. The
# iteration-count guard above cannot tell a legitimately long queue
# (waves sleeping 600 s apart for 24 h) from a tight spin, so the
# PRIMARY guard is progress: each loop iteration must advance the
# observable state (a new attempt started, a wave advanced, an
# invocation counted, or a run/batch manifest state changed).
# DELIVER_NO_PROGRESS_LIMIT consecutive iterations with an identical
# fingerprint trip the guard. QUEUE_GUARD_ITERATIONS stays only as
# an absolute backstop behind it — the loop can never be unbounded.
DELIVER_NO_PROGRESS_LIMIT = 3


class _NoProgressGuard:
    """Trips when `limit` consecutive observations show no progress.

    `observe(fingerprint)` returns True the moment the streak of
    identical fingerprints reaches the limit; any different
    fingerprint resets the streak. The fingerprint is whatever the
    caller treats as observable progress (see
    _deliver_progress_fingerprint / _batch_progress_fingerprint)."""

    def __init__(self, limit: int = DELIVER_NO_PROGRESS_LIMIT):
        self.limit = max(1, int(limit))
        self._last = None
        self.streak = 0

    def observe(self, fingerprint) -> bool:
        if fingerprint == self._last:
            self.streak += 1
        else:
            self._last = fingerprint
            self.streak = 0
        return self.streak >= self.limit


def resolve_restore_local(args) -> bool:
    """Whether --deliver self-heals a missing local MP4 from Drive
    (v0.4.0 M040-3).

    Default ON in execute mode (--execute, the real deliver run): a
    TASK_COMPLETED run whose local copy is missing is pulled back
    from its Drive archive (0 GPU / 0 CU, hash-checked and fully
    validated before it lands). --no-restore-local turns it off, and
    a non-execute (probe) invocation stays read-only unless
    --restore-local is passed explicitly. Precedence:
    --no-restore-local > --restore-local > execute-mode default."""
    if getattr(args, "no_restore_local", False):
        return False
    if getattr(args, "restore_local", False):
        return True
    return bool(getattr(args, "execute", False))
# v0.3.0 M1: elastic backoff rounds for GPU allocation. A deliver /
# --auto-recover run retries capacity failures across rounds (default 3);
# a raw single run does not (default 1). --allocation-rounds overrides
# either (1..N, or 0 / "unlimited" for continuous queueing).
DEFAULT_ALLOCATION_ROUNDS_DELIVER = 3
DEFAULT_ALLOCATION_ROUNDS_RUN = 1
# Backoff sleep indirection: tests patch hc.sleep_fn instead of sleeping.
sleep_fn = time.sleep


def resolve_allocation_rounds(args) -> int | None:
    """Resolve --allocation-rounds for one run (v0.3.0 M1, v0.4.0 M040-1).

    Returns an int (any positive number of rounds — the old
    MAX_ALLOCATION_ROUNDS = 5 hard cap is removed) or None for
    unlimited queueing (0 or the string "unlimited"). An explicit
    value must be an integer >= 1, 0, or "unlimited" (a numeric string
    is accepted, as argparse passes strings). Otherwise deliver /
    --auto-recover default to DEFAULT_ALLOCATION_ROUNDS_DELIVER and a
    raw run to DEFAULT_ALLOCATION_ROUNDS_RUN. Unlimited rounds without
    a queue deadline are refused later, in _run_variant_inner: an
    unbounded raw run must never spin forever."""
    raw = getattr(args, "allocation_rounds", None)
    if raw is None:
        if getattr(args, "action", None) == "deliver" or getattr(args, "auto_recover", False):
            return DEFAULT_ALLOCATION_ROUNDS_DELIVER
        return DEFAULT_ALLOCATION_ROUNDS_RUN
    if isinstance(raw, bool):
        raise ValueError(
            f"--allocation-rounds must be an integer >= 1, 0, or "
            f"'unlimited', got {raw!r}")
    if isinstance(raw, str):
        if raw.strip().lower() == "unlimited":
            return None
        try:
            raw = int(raw.strip())
        except (TypeError, ValueError):
            raise ValueError(
                f"--allocation-rounds must be an integer >= 1, 0, or "
                f"'unlimited', got {raw!r}") from None
    if isinstance(raw, float):
        if not raw.is_integer():
            raise ValueError(
                f"--allocation-rounds must be an integer >= 1, 0, or "
                f"'unlimited', got {raw!r}")
        raw = int(raw)
    try:
        rounds = int(raw)
    except (TypeError, ValueError):
        raise ValueError(
            f"--allocation-rounds must be an integer >= 1, 0, or "
            f"'unlimited', got {raw!r}") from None
    if rounds == 0:
        return None
    if rounds < 1:
        raise ValueError(
            f"--allocation-rounds must be an integer >= 1, 0, or "
            f"'unlimited', got {raw!r}")
    return rounds


def resolve_queue_timeout_hours(args) -> float | None:
    """Validate --queue-timeout-hours (v0.4.0 M040-1).

    Returns None when not given, 0.0 for an unbounded queue (bounded
    only by the 30 CU budget and an explicit cancellation), or a finite
    positive number of hours. Anything else raises ValueError — a queue
    length must never be silently repaired."""
    raw = getattr(args, "queue_timeout_hours", None)
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError(
            "--queue-timeout-hours must be a number (0 = queue without "
            f"a time limit), got {raw!r}")
    try:
        hours = float(raw)
    except (TypeError, ValueError):
        raise ValueError(
            "--queue-timeout-hours must be a number (0 = queue without "
            f"a time limit), got {raw!r}") from None
    if math.isnan(hours) or math.isinf(hours) or hours < 0:
        raise ValueError(
            "--queue-timeout-hours must be 0 or a positive number of "
            f"hours, got {raw!r}")
    return hours


def resolve_queue_deadline(args, *, now: datetime.datetime | None = None,
                           default_hours: float | None = None) -> str | None:
    """Effective queue deadline (UTC YYYY-MM-DDTHH:MM:SSZ) or None for
    an unbounded queue (v0.4.0 M040-1).

    --queue-timeout-hours and --queue-deadline-utc combine: each, when
    given, contributes a candidate deadline and the earlier one wins;
    --queue-timeout-hours 0 contributes no candidate (infinite). A
    candidate already in the past is a conflict and raises ValueError —
    a queue that is over before it starts must never silently run as
    unbounded. With neither given, default_hours (deliver: 24.0)
    applies; with default_hours None too, there is no queue deadline.
    """
    now_dt = now or datetime.datetime.now(datetime.timezone.utc)
    candidates: list[datetime.datetime] = []
    hours = resolve_queue_timeout_hours(args)
    if hours is not None and hours > 0:
        candidates.append(now_dt + datetime.timedelta(hours=hours))
    raw_deadline = getattr(args, "queue_deadline_utc", "") or ""
    if str(raw_deadline).strip() != "":
        try:
            explicit = parse_task_deadline(raw_deadline)
        except ValueError:
            raise ValueError(
                f"queue deadline {str(raw_deadline).strip()!r} is not a UTC "
                "timestamp (expected YYYY-MM-DDTHH:MM:SSZ)") from None
        explicit_dt = datetime.datetime.strptime(
            explicit, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)
        candidates.append(explicit_dt)
    if not candidates and default_hours is not None and default_hours > 0:
        candidates.append(now_dt + datetime.timedelta(hours=default_hours))
    if not candidates:
        return None
    effective = min(candidates)
    if effective <= now_dt:
        raise ValueError(
            "queue deadline "
            f"{effective.strftime('%Y-%m-%dT%H:%M:%SZ')} is already in the "
            "past; refusing to queue")
    return effective.strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_wave_cooldown_sec(args) -> int:
    """Validate --wave-cooldown-sec (v0.4.0 M040-1): an integer
    60..3600 s, default 600. Raises ValueError otherwise."""
    raw = getattr(args, "wave_cooldown_sec", None)
    if raw is None:
        return WAVE_COOLDOWN_DEFAULT_SEC
    if isinstance(raw, bool):
        raise ValueError(
            "--wave-cooldown-sec must be an integer "
            f"{WAVE_COOLDOWN_MIN_SEC}..{WAVE_COOLDOWN_MAX_SEC}, got {raw!r}")
    if isinstance(raw, float):
        if not raw.is_integer():
            raise ValueError(
                "--wave-cooldown-sec must be an integer "
                f"{WAVE_COOLDOWN_MIN_SEC}..{WAVE_COOLDOWN_MAX_SEC}, got {raw!r}")
        raw = int(raw)
    try:
        sec = int(raw)
    except (TypeError, ValueError):
        raise ValueError(
            "--wave-cooldown-sec must be an integer "
            f"{WAVE_COOLDOWN_MIN_SEC}..{WAVE_COOLDOWN_MAX_SEC}, got {raw!r}") from None
    if not WAVE_COOLDOWN_MIN_SEC <= sec <= WAVE_COOLDOWN_MAX_SEC:
        raise ValueError(
            "--wave-cooldown-sec must be an integer "
            f"{WAVE_COOLDOWN_MIN_SEC}..{WAVE_COOLDOWN_MAX_SEC}, got {sec}")
    return sec


def compute_wave_cooldown(base_sec: int, *, jitter_fn=None) -> float:
    """Steady inter-wave cooldown with ±15% jitter (v0.4.0 M040-1).

    A fixed 600 s cadence would synchronise retries against Google's
    /tun/m/assign rate control; the jitter spreads waves. ``jitter_fn``
    returns the multiplicative factor (injectable for deterministic
    tests); production draws uniform(0.85, 1.15)."""
    if jitter_fn is not None:
        factor = float(jitter_fn())
    else:
        factor = random.uniform(1.0 - WAVE_COOLDOWN_JITTER,
                                1.0 + WAVE_COOLDOWN_JITTER)
    return round(max(0.0, float(base_sec) * factor), 3)


def _queue_sleep(args, seconds: float) -> None:
    """Inter-wave cooldown sleep: an injected args.sleep_fn wins (the
    fault-injection harness passes one); otherwise time.sleep, which
    the deliver tests patch. Never sleeps a negative duration."""
    fn = getattr(args, "sleep_fn", None) or time.sleep
    fn(max(0.0, float(seconds)))
# Minimum viable wall time for a fresh attempt (40 min): model restore
# plus ~22 min inference plus download/stop margin. The actual wall is
# whatever allowed_runtime_seconds() grants from the live rate and the
# remaining budget; a grant below this floor refuses the attempt.
MIN_ATTEMPT_WALL_SEC = 2400
DEADLINE_MARGIN_SEC = 300
SESSION_STOP_WAIT_ATTEMPTS = 3
SESSION_STOP_WAIT_INTERVAL_SEC = 10

# v0.3.0 M4: warm-pool TTL bounds (seconds). 0 disables the pool;
# a live TTL is 60..3600 s (v0.4.0 M040-2, REQ-07: raised from 900 —
# the DUAL task book asked for 1800 s and the old 900 s cap made the
# controller refuse at startup). A value above the cap is CLAMPED
# down to the cap, never a startup error (see clamp_keep_warm_ttl).
# The session's 14400 s lifetime cap and the 25.0 CU per-session
# budget always bound the actual expiry.
WARM_TTL_MIN_SEC = 60
WARM_TTL_MAX_SEC = 3600

# v0.4.0 M040-2 (REQ-08): minimum viable wall time for a WARM
# attempt. A warm session already holds the 40 GB models in NVMe and
# a live ComfyUI, so it needs no cold-start restore: 1200 s (20 min,
# ~one inference) instead of the cold MIN_ATTEMPT_WALL_SEC (2400 s).
WARM_MIN_ATTEMPT_WALL_SEC = 1200

# v0.4.3 M043-1: single-spec inference timeout cap. The old 1800 s cap
# sat 22 s above the measured A100 294-frame inference (1766-1778 s)
# and below a 345-frame A100 inference (~2080 s), so it killed valid
# long specs by construction. 3600 s leaves the outer budget_sec /
# watchdog hard-stop lines as the real bound.
INFERENCE_TIMEOUT_MAX_SEC = 3600

# v0.4.3 M043-3: a run that obtained a GPU but died before the worker
# launched (probe / early channel failure, session confirmed STOPPED)
# is exempt from the business attempt count — at most this many times
# per task_id, so a broken environment cannot open cards forever.
MAX_PRE_WORKER_INFRA_EXEMPTIONS = 2


def required_spec_wall_seconds(spec: TaskSpec, gpu_model: str | None) -> int:
    """Wall seconds a warm/shared session must still hold to admit
    `spec` (v0.4.3 M043-1), by GPU class and animation frames.

    G4 (Blackwell FP4): max(1200, ceil(frames * 4.5) + 300)
    (294 frames -> 1623 s, 345 -> 1853 s).
    A100 / A100_HIGH_MEM / other / unknown (conservative; measured
    294-frame inference ~1778 s): max(1800, ceil(frames * 7.2) + 360)
    (294 frames -> 2477 s, 345 -> 2844 s)."""
    frames = int(getattr(spec, "animation_frames", 0) or 0)
    if str(gpu_model or "").upper() == "G4":
        return max(WARM_MIN_ATTEMPT_WALL_SEC, math.ceil(frames * 4.5) + 300)
    return max(1800, math.ceil(frames * 7.2) + 360)


def _inference_timeout_sec(budget_sec: float, elapsed_sec: float) -> int:
    """inference_timeout_sec for a remote task.json (v0.4.3 M043-1):
    the remaining budget minus a 120 s cleanup margin, floored at
    100 s and capped at INFERENCE_TIMEOUT_MAX_SEC. `elapsed_sec` is
    measured from the instant `budget_sec` was computed — never from
    an earlier wave start, or prior specs' time is deducted twice."""
    return min(INFERENCE_TIMEOUT_MAX_SEC,
               max(100, int(budget_sec - elapsed_sec - 120)))


def _record_spec_timeout_budget(*, run_id, variant, spec, gpu_model,
                                budget_sec, elapsed_sec, timeout_sec,
                                rate_cu_h, session_spent_cu=None) -> None:
    """Audit one task.json timeout decision (v0.4.3 M043-1) so a
    future inference_submit TimeoutError can be diagnosed from the
    numbers alone. Best-effort: observability never blocks a run."""
    try:
        record({
            "event": "spec_timeout_budget_computed",
            "run_id": run_id,
            "variant": variant,
            "gpu_model": gpu_model,
            "animation_frames": int(getattr(spec, "animation_frames", 0) or 0),
            "budget_sec": int(budget_sec),
            "elapsed_sec": round(float(elapsed_sec), 3),
            "inference_timeout_sec": int(timeout_sec),
            "required_wall_sec": required_spec_wall_seconds(spec, gpu_model),
            "rate_cu_h": rate_cu_h,
            "session_spent_cu": session_spent_cu,
        })
    except Exception:  # noqa: BLE001 - audit is evidence, not a gate
        pass

# v0.4.0 M040-2 (REQ-08): warm-claim fee-gate policy.
# "attempt-anyway" (default, the user's DUAL instruction): the claim
# gate is computed from the CLAIMING task's own ledger + the live
# account balance + the session's remaining physical lifetime — the
# previous task's session spend never deducts from the new task's
# single-inference 25.00 CU limit, even past ~14.9 CU on A100.
# "strict": the old v0.3.0 M4 arithmetic gate (prior session spend +
# estimated new-task CU + 0.75 CU reserve <= 25.00 CU/session).
WARM_CLAIM_POLICIES = ("strict", "attempt-anyway")
WARM_CLAIM_POLICY_DEFAULT = "attempt-anyway"


def resolve_warm_claim_policy(args) -> str:
    """Validate --warm-claim-policy: 'strict' or 'attempt-anyway'
    (default). Any other value is a startup error, never a silent
    fallback — the policy decides whether a prior task's spend can
    block a claim, so an unknown policy must not guess."""
    policy = getattr(args, "warm_claim_policy", None) or WARM_CLAIM_POLICY_DEFAULT
    if policy not in WARM_CLAIM_POLICIES:
        raise ValueError(
            f"--warm-claim-policy must be one of {WARM_CLAIM_POLICIES}, got {policy!r}")
    return policy


def clamp_keep_warm_ttl(value, session_remaining_sec=None) -> dict:
    """Clamp --keep-warm-ttl to its compliant maximum (v0.4.0 M040-2,
    REQ-07). Pure: returns {"requested", "cap", "effective",
    "clamped"} and never logs — callers that own the decision log it
    with log_keep_warm_ttl_decision.

    Rules: 0 disables the pool; 60..3600 is used as given; above 3600
    clamps to 3600; when session_remaining_sec is given the cap is
    also min(3600, remaining lifetime) — a pool that outlives its
    session is meaningless, so a remaining lifetime under 60 s
    clamps the effective TTL to 0 (pool disabled). Non-integers,
    negatives and 1..59 s still raise: those are malformed input, not
    an over-large request, and must fail at startup, not guess."""
    try:
        ttl = int(0 if value is None else value)
    except (TypeError, ValueError):
        raise ValueError(f"--keep-warm-ttl must be an integer (0 or {WARM_TTL_MIN_SEC}..{WARM_TTL_MAX_SEC}), got {value!r}") from None
    if ttl < 0 or (0 < ttl < WARM_TTL_MIN_SEC):
        raise ValueError(f"--keep-warm-ttl must be 0 or {WARM_TTL_MIN_SEC}..{WARM_TTL_MAX_SEC}, got {ttl}")
    cap = WARM_TTL_MAX_SEC
    if session_remaining_sec is not None:
        cap = min(cap, max(0, int(session_remaining_sec)))
    if cap < WARM_TTL_MIN_SEC:
        effective = 0
    else:
        effective = min(ttl, cap)
    return {"requested": ttl, "cap": cap, "effective": effective,
            "clamped": effective != ttl}


def log_keep_warm_ttl_decision(decision: dict) -> None:
    """Emit the REQ-07 three-line TTL decision (requested / cap /
    effective) to stdout and to the audit log. Called only when a
    clamp actually happened, so a compliant value stays silent."""
    print(f"keep-warm-ttl requested: {decision['requested']}s")
    print(f"keep-warm-ttl cap: {decision['cap']}s")
    print(f"keep-warm-ttl effective: {decision['effective']}s")
    record({"event": "keep_warm_ttl_clamped",
            "requested_sec": decision["requested"],
            "cap_sec": decision["cap"],
            "effective_sec": decision["effective"]})


def _batch_keep_warm_ttl_for_spec(args, idx: int, count: int) -> int:
    """Remote keep_warm_ttl_sec for one batch spec's task.json
    (v0.4.2 M042-4.1). In a multi-spec batch the first N-1 subtasks
    keep the resident ComfyUI + VRAM weights alive for at least 300 s
    (max(user TTL, 300)) so the next spec skips the ~80 s reload of
    the 40 GB models; the last subtask strictly keeps the user-set
    value (default 0, immediate stop). A single-spec batch is the
    last spec, so it always keeps the user value."""
    user = _validate_keep_warm_ttl(getattr(args, "keep_warm_ttl", 0))
    if count > 1 and idx < count - 1:
        return max(user, 300)
    return user


def _effective_task_keep_warm_ttl(args) -> int:
    """The keep_warm_ttl_sec a bootstrap / warm stage-2 dispatch
    writes into task.json (v0.4.2 M042-4.1). _run_variant_inner sets
    args._batch_keep_warm_ttl_sec per spec before dispatching it; when
    absent (single-spec runs, resume paths) the user-set value
    applies unchanged."""
    override = getattr(args, "_batch_keep_warm_ttl_sec", None)
    if isinstance(override, int) and not isinstance(override, bool):
        return override
    return _validate_keep_warm_ttl(getattr(args, "keep_warm_ttl", 0))


def _validate_keep_warm_ttl(value) -> int:
    """Validate --keep-warm-ttl: 0 (pool disabled) or 60..3600 seconds.

    Values above the cap are clamped to the cap (v0.4.0 M040-2,
    REQ-07) instead of raising — a task book that asks for 1800 s or
    7200 s must never crash at startup. Use clamp_keep_warm_ttl when
    the three-line decision (requested / cap / effective) must be
    logged; this wrapper returns only the effective value."""
    return clamp_keep_warm_ttl(value)["effective"]

# Substrings that mark an error as deterministic — retrying it would
# only burn CU: account/permission problems, reference/model SHA-256
# mismatches, a missing reference image, a bad model depot, an
# exhausted budget, or a task that was never authorised. ValueError is
# deterministic by construction (bad input/config, never transient).
DETERMINISTIC_ERROR_MARKERS = (
    "ACCOUNT_MISMATCH",
    "Colab account != Drive account",
    "NEW_TASK_REQUIRES_AUTHORIZATION",
    "invalid_scope",
    "HTTP 403",
    "Forbidden",
    "INSUFFICIENT_CU",
    "Not enough paid time",
    "SHA-256 mismatch",
    "SHA256 mismatch",
    "SHA-256 does not match",
    "Reference image missing",
    "Wrong depot folder",
    "Four model files required",
    "No server-verified READY document",
    "Missing/invalid verified manifest",
    "READY document size mismatch",
)

# Resume-refusal reasons that mean the previous session may still be
# alive: opening a second GPU under any of them is forbidden.
# TASK-HOTFIX-016 P0-B adds the two sessionless-resume refusal classes:
# "conflicting" (two or more ACTIVE candidates for one run) and
# "different account" (the only evidence belongs to another account).
# TASK-HOTFIX-016B adds "OWNER_ID_UNVERIFIABLE" (the current account
# owner could not be verified) and "ownership unverifiable" (a session
# whose owner no trusted source proves): both mean the previous session
# may still be alive under an identity we cannot attribute, so deliver
# must block a second GPU on them too.
_RESUME_LIVE_SESSION_MARKERS = (
    "UNKNOWN",
    "unobservable",
    "left running",
    "belongs to another run",
    "conflicting",
    "different account",
    "OWNER_ID_UNVERIFIABLE",
    "ownership unverifiable",
)


def _is_deterministic_error(exc: BaseException) -> bool:
    """True when retrying this error cannot help (see
    DETERMINISTIC_ERROR_MARKERS)."""
    if isinstance(exc, ValueError):
        return True
    text = str(exc)
    return any(marker in text for marker in DETERMINISTIC_ERROR_MARKERS)


def _resume_refusal_blocks_new_attempt(reason: str) -> bool:
    """True when a resume refusal means the previous session may still
    be alive (see _RESUME_LIVE_SESSION_MARKERS)."""
    return any(marker in (reason or "") for marker in _RESUME_LIVE_SESSION_MARKERS)


def _task_runs(root: Path, production_task_id: str) -> list[dict]:
    """Durable manifests for one production task, oldest first."""
    from h3_run_manifest import list_runs

    return [m for m in list_runs(root)
            if m.get("production_task_id") == production_task_id]


def _stage_reached_gpu(stage, allocated_index: int) -> bool:
    """True when a manifest stage proves the run obtained a GPU.

    A stage at or beyond GPU_ALLOCATED proves it. A missing or unknown
    stage proves nothing either way, so the run counts (fail-closed:
    an unverifiable run must not be undercounted).
    """
    from h3_run_manifest import TASK_STAGES

    if stage is None or stage not in TASK_STAGES:
        return True
    return TASK_STAGES.index(stage) >= allocated_index


def _attempts_used(task_id: str) -> int:
    """GPU attempts actually spent on this task: runs that obtained a GPU.

    A run counts only with verified allocation evidence: its durable
    manifest records last_verified_stage at or beyond GPU_ALLOCATED
    (the stage the controller sets, strictly, only after `colab new`
    returns successfully), or its lease-registry record was finalised
    post-allocation (deadline_final, set only by the post-allocation
    deadline update). A run that only pre-registered a session id and
    then failed allocation (capacity / auth / transport) never reached
    GPU_ALLOCATED, its lease was never finalised, and it counts zero —
    this is the task-book rule that a 0-GPU抢卡 failure is not a real
    GPU execution attempt (user order 2026-12-05 14:19 UTC, cancelling
    the attempt limit for TASK-LIVE-E2E-016-DUAL; the old "core code
    frozen" rule is overridden by that order for this change).

    The two sources stay complementary, as before: the manifest is
    authoritative when present; a finalised lease counts a run whose
    manifest was lost. One run counts once no matter how many
    G4 -> G4 -> A100 rounds it ran; a run that never reached allocation
    counts zero. An unreadable lease registry raises: the count cannot
    be certified, so the attempt must not be undercounted by silently
    falling back to manifests only.

    v0.4.0 M040-1 exclusion: a warm-pool claim whose handover failed
    before the local watchdog became ready (WARM_HANDOVER_FAILED audit
    event) counts zero — the session was already counted under the run
    that first obtained it, and this run never executed. A cold run
    that fails at watchdog startup still counts: its GPU was obtained
    and billed (see the "拿到 GPU 后在模型就绪前失败" rule).

    Residual (documented, bounded by the resume / live-session gates):
    a controller death in the instant between `colab new` succeeding
    and the GPU_ALLOCATED manifest write would leave a run that
    obtained a GPU uncounted; that run is non-terminal, so the next
    deliver resumes it (and the live-session checks refuse a second GPU
    on top of it) instead of starting a new attempt.
    """
    from h3_run_manifest import TASK_STAGES

    allocated_index = TASK_STAGES.index("GPU_ALLOCATED")
    counted = {m["run_id"] for m in _task_runs(ROOT, task_id)
               if m.get("run_id")
               and _stage_reached_gpu(m.get("last_verified_stage"),
                                      allocated_index)}
    try:
        registry = _lease_registry()
        leases = registry.list_leases()
    except Exception as e:  # noqa: BLE001 - count cannot be certified
        raise RuntimeError(
            f"cannot certify attempt count for task {task_id}: lease "
            f"registry unreadable: {e}") from e
    for lease in leases:
        if (lease.get("production_task_id") == task_id
                and lease.get("run_id") and lease.get("deadline_final")):
            counted.add(lease["run_id"])
    # v0.4.0 M040-1: a warm-pool claim that failed handover before the
    # local watchdog was ready never executed — it counts zero on
    # either source (the session was already counted under the run
    # that first obtained it).
    counted = {run_id for run_id in counted
               if not _warm_handover_failed(run_id)}
    # v0.4.3 M043-3: pre-worker infra early death (GPU obtained, worker
    # never launched, session confirmed STOPPED — the durable
    # PRE_WORKER_INFRA_FAILED audit marker) is exempt, at most
    # MAX_PRE_WORKER_INFRA_EXEMPTIONS runs per task_id (oldest first);
    # the third such run counts normally.
    exemptible = sorted(run_id for run_id in counted
                         if _pre_worker_infra_failed(run_id))
    counted -= set(exemptible[:MAX_PRE_WORKER_INFRA_EXEMPTIONS])
    return len(counted)


def _warm_handover_failed(run_id: str) -> bool:
    """True when a run claimed a warm session but the handover failed
    before the local watchdog became ready (v0.4.0 M040-1).

    The marker is the durable WARM_HANDOVER_FAILED audit event the
    controller writes in that path; an unreadable audit log is treated
    as no marker (fail-open on the marker only — the run still needs
    its own allocation evidence to count at all)."""
    from h3_run_manifest import read_audit_log

    try:
        events = read_audit_log(ROOT, run_id)
    except Exception:  # noqa: BLE001 - no durable marker readable
        return False
    return any(isinstance(e, dict) and e.get("event") == "WARM_HANDOVER_FAILED"
               for e in events)


def _pre_worker_infra_failed(run_id: str) -> bool:
    """True when a run died after GPU_ALLOCATED but before the worker
    launched, with the session confirmed STOPPED (v0.4.3 M043-3).
    The marker is the durable PRE_WORKER_INFRA_FAILED audit event the
    outer finally writes in exactly that case; an unreadable audit
    log is treated as no marker (the run still needs allocation
    evidence to count at all)."""
    from h3_run_manifest import read_audit_log

    try:
        events = read_audit_log(ROOT, run_id)
    except Exception:  # noqa: BLE001 - no durable marker readable
        return False
    return any(isinstance(e, dict)
               and e.get("event") == "PRE_WORKER_INFRA_FAILED"
               for e in events)


def gpu_execution_attempts(task_id: str) -> int:
    """GPU execution attempts for a task (v0.4.0 M040-1, REQ-01).

    Runs that actually obtained a GPU and passed the local watchdog
    readiness gate — i.e. _attempts_used. A 0-GPU capacity failure
    counts zero here; see allocation_attempts_0cu for those."""
    return _attempts_used(task_id)


def allocation_attempts_0cu(task_id: str) -> int:
    """0-CU allocation probes for a task (v0.4.0 M040-1, REQ-01).

    Every allocation probe registers exactly one lease (one session
    id) before `colab new` runs, so the distinct leases for the task
    are the probe count; subtracting the runs that actually obtained
    a GPU leaves the probes that never got a billable machine. A warm
    claim registers no lease, so it is neither a probe nor a 0-CU
    attempt here — it is counted in invocation_attempts only. Like
    _attempts_used, an unreadable lease registry raises instead of
    undercounting silently."""
    try:
        registry = _lease_registry()
        leases = registry.list_leases()
    except Exception as e:  # noqa: BLE001 - count cannot be certified
        raise RuntimeError(
            f"cannot certify 0-CU attempt count for task {task_id}: lease "
            f"registry unreadable: {e}") from e
    probes = {lease.get("session_id") for lease in leases
              if lease.get("production_task_id") == task_id
              and lease.get("session_id")}
    return max(0, len(probes) - gpu_execution_attempts(task_id))


def queue_state_path(root: Path, production_task_id: str) -> Path:
    """Durable per-task queue state file (v0.4.0 M040-1, REQ-02/13)."""
    from h3_task_lock import _sanitise_task_id

    return (Path(root) / "model_cache"
            / f"h3_queue_state_{_sanitise_task_id(production_task_id)}.json")


def queue_metrics_path(root: Path, production_task_id: str) -> Path:
    """Append-only per-task queue metrics (v0.4.0 M040-1, REQ-13):
    one JSON line per wave, for capacity-timeslot analysis."""
    from h3_task_lock import _sanitise_task_id

    return (Path(root) / "model_cache"
            / f"h3_queue_metrics_{_sanitise_task_id(production_task_id)}.jsonl")


def _load_queue_state(task_id: str) -> dict | None:
    """Load the durable queue state for a task, or None.

    A missing file means "never queued"; a corrupt / unreadable file
    also returns None (and records the fact) — a damaged state file
    must never block re-entry (REQ-02: resume, never refuse)."""
    path = queue_state_path(ROOT, task_id)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001 - resume fresh, never block
        record({"event": "queue_state_unreadable", "production_task_id": task_id,
                "path": str(path), "error": str(e)[:200]})
        return None
    if not isinstance(data, dict):
        return None
    return data


def _queue_reentry_params(args, queue_deadline: str | None = None) -> dict:
    """Idempotent re-entry parameters for a --deliver queue (v0.4.2
    M042-5). Persisted inside the queue state so the guardian script
    (scripts/ensure_queue_alive.sh) can resume the same queue after a
    VM restart with the same public scheduling parameters — paths and
    numbers only, NEVER any token or secret. Two deliberate omissions:

    - ``--authorize-new-task`` is never persisted: on re-entry the
      task ledger already exists, so authorisation is unnecessary and
      omitting the flag keeps re-entry safe-idempotent under that
      ledger instead of re-granting a budget.
    - ``--run-id`` is never persisted: the deliver loop derives a
      fresh run id per attempt; reusing the first attempt's id would
      collide with its manifest.

    A missing/None value is omitted, so an old state file without
    this block simply has no re-entry parameters.

    v0.4.3 M043-4: when the caller passes the resolved absolute
    `queue_deadline`, the reentry block locks THAT instant
    (queue_deadline_utc) and omits the relative queue_timeout_hours —
    a guardian re-entry must resume the original window, never
    restart a fresh 24 h. Only an unbounded queue
    (queue_timeout_hours == 0, deadline None) keeps the relative 0."""
    params: dict = {}
    task_id = getattr(args, "production_task_id", "") or ""
    if task_id:
        params["production_task_id"] = str(task_id)
    spec_paths = _task_spec_paths(args)
    if spec_paths:
        params["task_spec"] = [str(p) for p in spec_paths]
    batch_spec = getattr(args, "batch_spec", None)
    if batch_spec:
        params["batch_spec"] = str(batch_spec)
    for name in ("max_task_attempts", "wave_cooldown_sec",
                 "allocation_rounds", "bootstrap_mode", "keep_warm_ttl",
                 "warm_claim_policy", "task_deadline_utc",
                 "project_budget_cu", "per_session_budget_cu"):
        value = getattr(args, name, None)
        if value is None:
            continue
        params[name] = value
    if queue_deadline is not None:
        params["queue_deadline_utc"] = queue_deadline
    else:
        # No resolved deadline supplied (direct callers / unbounded):
        # preserve the caller's own queue parameters as given.
        timeout_hours = getattr(args, "queue_timeout_hours", None)
        deadline_utc = getattr(args, "queue_deadline_utc", None)
        if deadline_utc:
            params["queue_deadline_utc"] = deadline_utc
        if timeout_hours is not None:
            params["queue_timeout_hours"] = timeout_hours
    if getattr(args, "restore_local", False):
        params["restore_local"] = True
    if getattr(args, "no_restore_local", False):
        params["no_restore_local"] = True
    return params


def _save_queue_state(task_id: str, state: dict) -> None:
    """Atomically persist the queue state (tmp file + os.replace,
    0600 — the same durability pattern as the run manifests)."""
    path = queue_state_path(ROOT, task_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".h3_queue_state_", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            json.dump(state, fp, sort_keys=True, indent=2)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_name, path)
        os.chmod(path, 0o600)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _append_queue_metric(task_id: str, entry: dict) -> None:
    """Append one wave record to the per-task queue metrics JSONL
    (REQ-13 capacity-timeslot data). Best-effort: a metrics write
    failure must never fail the queue itself."""
    try:
        path = queue_metrics_path(ROOT, task_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(
                {"utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 "production_task_id": task_id, **entry},
                ensure_ascii=False, sort_keys=True) + "\n")
            fp.flush()
            os.fsync(fp.fileno())
    except Exception:  # noqa: BLE001 - metrics are evidence, not a gate
        pass


def _record_queue_deadlines_in_ledger(task_id: str,
                                      queue_deadline_utc: str | None = None,
                                      session_deadline_utc: str | None = None) -> None:
    """Record the queue cutoff and the in-flight session cutoff as
    separate fields on the task ledger (v0.4.0 M040-1, REQ-02).

    ``queue_deadline_utc`` bounds waiting for a GPU;
    ``session_deadline_utc`` bounds the session that already holds one
    (the lease deadline after allocation). Both are distinct from the
    task's metric ``deadline_utc``, which never moves. Best-effort: a
    task with no ledger file yet (provisional ledger) records nothing,
    and a write failure is logged, never raised into the run."""
    from h3_budget import _atomic_write_json

    if queue_deadline_utc is None and session_deadline_utc is None:
        return
    try:
        path = ledger_path_for_task(ROOT, task_id)
        if not path.is_file():
            return
        ledger = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(ledger, dict):
            return
        if queue_deadline_utc is not None:
            ledger["queue_deadline_utc"] = parse_task_deadline(queue_deadline_utc)
        if session_deadline_utc is not None:
            ledger["session_deadline_utc"] = str(session_deadline_utc)
        ledger["updated_at_utc"] = datetime.datetime.now(
            datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        _atomic_write_json(path, {k: v for k, v in ledger.items()
                                  if not k.startswith("_")})
    except Exception as e:  # noqa: BLE001 - ledger annotation is not a gate
        record({"event": "queue_ledger_annotate_failed",
                "production_task_id": task_id, "error": str(e)[:200]})


def _annotate_spec_ledger_delta(ledger_path, run_id: str, delta_cu) -> bool:
    """Best-effort per-spec session-increment observation (v0.4.2
    M042-4.3): record the CU this spec observed being spent on the
    shared session (live-balance delta across the spec) on its own
    ledger, next to the hard-stop fields — without touching
    hard_stop_balance_cu or any safety semantic. Returns True when
    the annotation landed; never raises."""
    try:
        from h3_budget import _atomic_write_json

        path = Path(ledger_path)
        if not path.is_file():
            return False
        ledger = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(ledger, dict):
            return False
        ledger["spec_observed_delta_cu"] = round(float(delta_cu), 4)
        ledger["spec_observed_run_id"] = run_id
        ledger["updated_at_utc"] = datetime.datetime.now(
            datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        _atomic_write_json(path, {k: v for k, v in ledger.items()
                                  if not k.startswith("_")})
        return True
    except Exception as e:  # noqa: BLE001 - observation, not a gate
        record({"event": "spec_ledger_delta_annotate_failed",
                "run_id": run_id, "error": str(e)[:200]})
        return False


def _read_task_ledger(task_id: str) -> dict | None:
    """The task's budget ledger, or None when no ledger exists yet."""
    path = ledger_path_for_task(ROOT, task_id)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _provisional_ledger(live_balance_cu: float,
                        project_budget_cu: float | None = None,
                        per_session_budget_cu: float | None = None) -> dict:
    """Ledger-shaped dict for a task with no ledger file yet: the
    creation-time baseline is the live balance right now, exactly as
    load_or_create_budget_ledger would record it. Used only for the
    deliver budget gate; never written to disk.

    The caps are the task's authorised budgets (None means the
    30.00/25.00 defaults)."""
    project = PROJECT_BUDGET_CU if project_budget_cu is None else float(project_budget_cu)
    per_session = PER_SESSION_BUDGET_CU if per_session_budget_cu is None else float(per_session_budget_cu)
    return {
        "project_budget_cu": project,
        "per_session_budget_cu": per_session,
        "max_observed_spent_cu": 0.0,
        "hard_stop_balance_cu": round(float(live_balance_cu) - project, 2),
        "prior_task_unbilled_reserve_cu": PRIOR_TASK_UNBILLED_RESERVE_CU,
    }


def _normalize_md5(value) -> str | None:
    """Normalised MD5: 32 lowercase hex chars, or None when absent /
    malformed. Drive returns lowercase hex, but callers and stored
    evidence must never depend on case."""
    if value is None:
        return None
    norm = str(value).strip().lower()
    if len(norm) != 32 or any(c not in "0123456789abcdef" for c in norm):
        return None
    return norm


def _normalize_sha256(value) -> str | None:
    """Normalised SHA-256: 64 lowercase hex chars, or None."""
    if value is None:
        return None
    norm = str(value).strip().lower()
    if len(norm) != 64 or any(c not in "0123456789abcdef" for c in norm):
        return None
    return norm


def _trusted_output_identity(artifacts: dict) -> dict:
    """The trusted identity of the delivered MP4, from the manifest.

    Priority: the canonical output_size / output_md5 / output_sha256
    (TASK-RELEASE-V032 R2, written at first local acceptance + Drive
    archive), then the worker-side remote_upload evidence, then the
    legacy local_sha256. A field is None when no source records it —
    the caller then cannot check that field and must say so, never
    invent a value."""
    artifacts = artifacts or {}
    remote = artifacts.get("remote_upload") or {}

    def _size(raw):
        if raw is None:
            return None
        try:
            return int(raw)
        except (TypeError, ValueError):
            return None

    size = _size(artifacts.get("output_size"))
    if size is None:
        size = _size(remote.get("size"))
    md5 = _normalize_md5(artifacts.get("output_md5"))
    if md5 is None:
        md5 = _normalize_md5(remote.get("md5"))
    sha256 = _normalize_sha256(artifacts.get("output_sha256"))
    if sha256 is None:
        sha256 = _normalize_sha256(remote.get("sha256"))
    if sha256 is None:
        sha256 = _normalize_sha256(artifacts.get("local_sha256"))
    return {"size": size, "md5": md5, "sha256": sha256}


def _recorded_output_identity_corrupt(artifacts: dict) -> str | None:
    """Fail-closed check on the canonical output_* record itself: a
    present-but-malformed value means the trusted record cannot be
    relied on, so the delivery is lost, not merely unverifiable.
    Returns the reason, or None when the record is usable."""
    artifacts = artifacts or {}
    if artifacts.get("output_md5") is not None and _normalize_md5(artifacts.get("output_md5")) is None:
        return "recorded output_md5 is malformed (expected 32 lowercase hex chars)"
    if artifacts.get("output_sha256") is not None and _normalize_sha256(artifacts.get("output_sha256")) is None:
        return "recorded output_sha256 is malformed (expected 64 lowercase hex chars)"
    if artifacts.get("output_size") is not None:
        try:
            int(artifacts.get("output_size"))
        except (TypeError, ValueError):
            return "recorded output_size is malformed (expected an integer byte count)"
    return None


def _meta_mismatch_reason(meta: dict, trusted: dict, drive_file_id: str,
                          run_id: str) -> str | None:
    """Compare Drive server metadata against the trusted manifest
    identity. Any mismatch (or a missing checksum the trusted record
    requires) is tamper/loss, not a transient error. Returns the
    reason, or None when every recorded field matches. Fields the
    trusted record does not have are not checked here."""
    if trusted.get("size") is not None:
        try:
            remote_size = int(meta.get("size"))
        except (TypeError, ValueError):
            remote_size = -1
        if remote_size != trusted["size"]:
            return (f"Drive file {drive_file_id} for run {run_id} size mismatch: "
                    f"server {remote_size}, trusted {trusted['size']}")
    if trusted.get("md5") is not None:
        remote_md5 = _normalize_md5(meta.get("md5Checksum"))
        if remote_md5 is None:
            return (f"Drive file {drive_file_id} for run {run_id} has no "
                    f"md5Checksum but the trusted record requires md5 "
                    f"{trusted['md5']}")
        if remote_md5 != trusted["md5"]:
            return (f"Drive file {drive_file_id} for run {run_id} md5 mismatch: "
                    f"server {remote_md5}, trusted {trusted['md5']}")
    if trusted.get("sha256") is not None:
        remote_sha256 = _normalize_sha256(meta.get("sha256Checksum"))
        if remote_sha256 is not None and remote_sha256 != trusted["sha256"]:
            return (f"Drive file {drive_file_id} for run {run_id} sha256 mismatch: "
                    f"server {remote_sha256}, trusted {trusted['sha256']}")
    return None


def _output_identity_artifacts(local_path: Path, info: dict | None) -> dict:
    """Canonical trusted-output artifacts for a locally validated MP4:
    output_size / output_md5 / output_sha256 computed from the file on
    disk, plus the legacy local_sha256 / local_frames fields. The MD5
    is always the normalised 32-char lowercase hex of the file bytes."""
    from drive_api import file_digests

    info = info or {}
    digests = file_digests(Path(local_path))
    sha256 = _normalize_sha256(info.get("sha256")) or digests["sha256"]
    artifacts = {
        "output_size": digests["size"],
        "output_md5": digests["md5"],
        "output_sha256": sha256,
        "local_sha256": sha256,
    }
    if info.get("frame_count") is not None:
        artifacts["local_frames"] = info["frame_count"]
    return artifacts


def _record_trusted_output(run_id: str, local_path: Path,
                           info: dict | None = None) -> dict | None:
    """Best-effort persistence of the trusted output identity into
    run_manifest.json["artifacts"] (TASK-RELEASE-V032 R2). Never raises
    into the delivery flow: a manifest write failure is recorded and
    the caller keeps its own delivery verdict."""
    try:
        artifacts = _output_identity_artifacts(local_path, info)
    except Exception as e:  # noqa: BLE001 - manifest must not break delivery
        try:
            record({"event": "trusted_output_record_failed", "run_id": run_id,
                    "error": str(e)[:200]})
        except Exception:
            pass
        return None
    _manifest_update(run_id, artifacts=artifacts)
    return artifacts


def _restore_local_from_drive(manifest: dict, *, drive=None,
                              validate_fn=None, meta=None):
    """0-GPU / 0-CU restore of a missing local MP4 from its Drive
    archive. Downloads to a temp file in the run output dir (reusing
    the existing _download_drive_file read-only path — no new transport
    layer), hash-checks the downloaded bytes against the trusted
    manifest identity (size / MD5 / SHA-256 when recorded, else the
    Drive metadata MD5), runs the full validate_final_video check
    (frames / resolution / fps), and only then atomically replaces the
    destination. Returns ("restored", info), ("lost", reason), or
    ("unverifiable", reason). A failed validation or hash check never
    leaves a partial file at the destination. This helper never
    allocates a GPU and never retries: the caller (deliver_task's
    transient retry) owns the retry policy."""
    artifacts = manifest.get("artifacts") or {}
    run_id = manifest.get("run_id") or ""
    variant = manifest.get("variant") or ""
    drive_file_id = artifacts.get("drive_file_id")
    if not drive_file_id:
        return "lost", f"run {run_id} records no drive_file_id; nothing to restore from"
    try:
        from drive_depot import drive_service, get_file_evidence

        service = drive or drive_service()
        if meta is None:
            meta = get_file_evidence(service, drive_file_id)
    except Exception as e:  # noqa: BLE001 - classified below
        text = str(e)
        if "404" in text or "notFound" in text:
            return "lost", f"Drive file {drive_file_id} for run {run_id} is gone ({text[:200]})"
        return "unverifiable", (f"Drive evidence lookup failed for run {run_id}: "
                                f"{type(e).__name__}: {text[:200]}")
    if not meta or meta.get("trashed"):
        return "lost", f"Drive file {drive_file_id} for run {run_id} is missing or trashed"
    trusted = _trusted_output_identity(artifacts)
    mismatch = _meta_mismatch_reason(meta, trusted, drive_file_id, run_id)
    if mismatch:
        return "lost", mismatch
    dest_dir = OUTPUT_ROOT / run_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / f"{variant}.mp4"
    fd, tmp_name = tempfile.mkstemp(prefix=f".recover_{variant}_", suffix=".mp4",
                                    dir=str(dest_dir))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        try:
            _download_drive_file(drive_file_id, tmp_path, drive=service)
        except Exception as e:  # noqa: BLE001 - classified below
            text = str(e)
            if "404" in text or "notFound" in text:
                return "lost", (f"Drive download for {drive_file_id} (run {run_id}) "
                               f"failed: file gone ({text[:200]})")
            return "unverifiable", (f"Drive download for {drive_file_id} (run {run_id}) "
                                    f"failed: {type(e).__name__}: {text[:200]}")
        from drive_api import file_digests

        digests = file_digests(tmp_path)
        if trusted.get("size") is not None and digests["size"] != trusted["size"]:
            return "lost", (f"restored bytes for run {run_id} size mismatch: "
                           f"downloaded {digests['size']}, trusted {trusted['size']}")
        if trusted.get("md5") is not None and digests["md5"] != trusted["md5"]:
            return "lost", (f"restored bytes for run {run_id} md5 mismatch: "
                           f"downloaded {digests['md5']}, trusted {trusted['md5']}")
        if trusted.get("sha256") is not None and digests["sha256"] != trusted["sha256"]:
            return "lost", (f"restored bytes for run {run_id} sha256 mismatch: "
                           f"downloaded {digests['sha256']}, trusted {trusted['sha256']}")
        if trusted.get("md5") is None:
            remote_md5 = _normalize_md5(meta.get("md5Checksum"))
            if remote_md5 is not None and digests["md5"] != remote_md5:
                return "lost", (f"restored bytes for run {run_id} md5 mismatch against "
                               f"Drive metadata: downloaded {digests['md5']}, "
                               f"server {remote_md5}")
        spec = _spec_from_manifest(manifest)
        validator = validate_fn
        if validator is None:
            from h3_video_qa import validate_final_video

            validator = validate_final_video
        try:
            info = validator(
                tmp_path,
                expected_frames=spec.total_frames if spec is not None else 274,
                expected_fps=spec.fps if spec is not None else 24,
                expected_width=spec.output_width if spec is not None else 1080,
                expected_height=spec.output_height if spec is not None else 1920)
        except Exception as e:  # noqa: BLE001 - a failed QA is definitive
            return "lost", (f"restored video for run {run_id} failed final validation: {e}")
        os.replace(tmp_path, dest_path)
        _record_trusted_output(run_id, dest_path, info)
        try:
            record({"event": "drive_archive_restored_0gpu", "run_id": run_id,
                    "variant": variant, "drive_file_id": drive_file_id,
                    "sha256": (info.get("sha256") or "")[:16]})
        except Exception:
            pass
        return "restored", info
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _verify_completed_delivery(manifest: dict, restore_local: bool = False,
                               drive=None, validate_fn=None) -> tuple[str, dict | str | None]:
    """Re-prove a TASK_COMPLETED run's recorded delivery (0 CU).
    Returns ("verified", evidence), ("lost", reason), or
    ("unverifiable", reason). The Drive file is always queried and
    checked against the trusted manifest identity (not trashed, size
    and normalised md5Checksum): any mismatch or tampering is "lost",
    a transiently unreachable Drive query is "unverifiable". When the
    local MP4 is present it must also verify against the recorded file
    (size + MD5) and against the trusted identity. When the local MP4
    is missing, restore_local=True downloads it back from Drive (0 GPU
    / 0 CU, hash-checked and fully validated before it lands) and only
    then may local_video_validated be True; restore_local=False (the
    read-only probe default) never claims the local copy verified."""
    artifacts = manifest.get("artifacts") or {}
    drive_file_id = artifacts.get("drive_file_id")
    run_id = manifest.get("run_id") or ""
    if not drive_file_id:
        return "lost", f"run {run_id} is TASK_COMPLETED but records no drive_file_id"
    corrupt = _recorded_output_identity_corrupt(artifacts)
    if corrupt:
        return "lost", f"run {run_id}: {corrupt}"
    try:
        from drive_depot import drive_service, get_file_evidence

        service = drive or drive_service()
        meta = get_file_evidence(service, drive_file_id)
    except Exception as e:  # noqa: BLE001 - classified below
        text = str(e)
        if "404" in text or "notFound" in text:
            return "lost", f"Drive file {drive_file_id} for run {run_id} is gone ({text[:200]})"
        return "unverifiable", f"Drive evidence lookup failed for run {run_id}: {type(e).__name__}: {text[:200]}"
    if not meta or meta.get("trashed"):
        return "lost", f"Drive file {drive_file_id} for run {run_id} is missing or trashed"
    trusted = _trusted_output_identity(artifacts)
    mismatch = _meta_mismatch_reason(meta, trusted, drive_file_id, run_id)
    if mismatch:
        return "lost", mismatch
    local_path = OUTPUT_ROOT / run_id / f"{manifest.get('variant') or ''}.mp4"
    if local_path.is_file():
        try:
            from drive_api import file_digests, verify_uploaded_file

            verify_uploaded_file(service, drive_file_id, local_path)
            local_digests = file_digests(local_path)
        except Exception as e:  # noqa: BLE001 - a mismatch is definitive
            return "lost", (f"recorded Drive file {drive_file_id} does not verify "
                           f"against the local MP4 for run {run_id}: {e}")
        if trusted.get("size") is not None and local_digests["size"] != trusted["size"]:
            return "lost", (f"local MP4 for run {run_id} size mismatch: "
                           f"local {local_digests['size']}, trusted {trusted['size']}")
        if trusted.get("md5") is not None and local_digests["md5"] != trusted["md5"]:
            return "lost", (f"local MP4 for run {run_id} md5 mismatch: "
                           f"local {local_digests['md5']}, trusted {trusted['md5']}")
        if trusted.get("sha256") is not None and local_digests["sha256"] != trusted["sha256"]:
            return "lost", (f"local MP4 for run {run_id} sha256 mismatch: "
                           f"local {local_digests['sha256']}, trusted {trusted['sha256']}")
        return "verified", {
            "variant": manifest.get("variant"), "run_id": run_id,
            "local_video_validated": True,
            "drive_file_id": drive_file_id,
            "drive_upload_verified": True,
            "frames": artifacts.get("local_frames"),
            "sha256": artifacts.get("local_sha256"),
            "drive_output_folder_id": artifacts.get("drive_output_folder_id"),
            "state": "DELIVERY_COMPLETED",
            "reused_existing": True,
            "reused_via": "task_completed_manifest",
            # v0.4.0 M040-3 (REQ-10): this is the SAME run's own
            # recorded delivery re-verified server-side, not a prior
            # run's video. See _existing_delivery_evidence.
            "worker_upload_verified": True,
            "reused_prior_run": False,
            "reuse_note": ("Same-run delivery: this run's recorded Drive "
                           "file was re-verified server-side. The "
                           "inference in this run is fresh; no earlier "
                           "run's video was reused."),
        }
    if not restore_local:
        return "unverifiable", (
            f"local MP4 missing for run {run_id} ({local_path}): the Drive file "
            f"{drive_file_id} matches the trusted manifest identity, but the local "
            f"copy was not restored (restore_local=False, read-only probe); "
            f"local_video_validated is not claimed")
    status, payload = _restore_local_from_drive(
        manifest, drive=service, validate_fn=validate_fn, meta=meta)
    if status == "restored":
        info = payload
        return "verified", {
            "variant": manifest.get("variant"), "run_id": run_id,
            "local_video_validated": True,
            "drive_file_id": drive_file_id,
            "drive_upload_verified": True,
            "frames": info.get("frame_count", artifacts.get("local_frames")),
            "sha256": info.get("sha256", artifacts.get("local_sha256")),
            "drive_output_folder_id": artifacts.get("drive_output_folder_id"),
            "state": "DELIVERY_COMPLETED",
            "reused_existing": True,
            "reused_via": "task_completed_manifest",
            "restored_from_drive": True,
            # v0.4.0 M040-3 (REQ-10): same-run delivery, restored from
            # this run's own Drive archive — not a prior run's video.
            "worker_upload_verified": True,
            "reused_prior_run": False,
            "reuse_note": ("Same-run delivery: the local copy was restored "
                           "from this run's own Drive archive and fully "
                           "validated. The inference in this run is fresh; "
                           "no earlier run's video was reused."),
        }
    return status, payload


def _wait_for_session_stopped(session_id: str,
                              attempts: int = SESSION_STOP_WAIT_ATTEMPTS,
                              interval_sec: float = SESSION_STOP_WAIT_INTERVAL_SEC):
    """Bounded re-check for a previous attempt's session: returns the
    last observed SessionState (STOPPED / ACTIVE / UNKNOWN). UNKNOWN is
    never treated as STOPPED."""
    from h3_session_watchdog import SessionState, query_session_state

    last = SessionState.UNKNOWN
    for i in range(attempts):
        last = query_session_state(session_id, colab_auth=_COLAB_AUTH)
        if last == SessionState.STOPPED:
            return last
        if i < attempts - 1:
            time.sleep(interval_sec)
    return last


def _fresh_run_id() -> str:
    """A derived run_id in the established timestamped format.

    48-bit random suffix (token_hex(6)): see create_run_id — the old
    24-bit suffix collided at queue-test wave rates (two consecutive
    main-CI failures on the ac0503e merge, each exactly one duplicate
    run id across ~7000 waves).
    """
    import secrets

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"h3-{stamp}-{secrets.token_hex(6)}"


def _deliver_resume_args(task_id: str, run_id: str) -> argparse.Namespace:
    """A minimal resume invocation for one run. Built fresh every time:
    _resume_bootstrap stashes the manifest's spec on args._task_spec,
    which must never leak into the deliver args' own spec cache."""
    return argparse.Namespace(
        run_id=run_id, production_task_id=task_id,
        max_wall_sec=MAX_SESSION_SECONDS, poll_interval_sec=60,
        variant=None, task_spec=None)


def _deliver_attempt_args(args, run_id: str, queue_deadline_utc: str | None = None,
                          queue_timeout_hours: float | None = None) -> argparse.Namespace:
    """A run_variant invocation for one controlled attempt: a copy of
    the deliver args with the derived run_id. The copy keeps the
    resolved TaskSpec cache and the live-run confirmation flags. It
    also carries the call's resolved queue deadline (v0.4.0 M040-1),
    so the in-run allocation backoff aborts on the QUEUE deadline
    instead of the task deadline; an unbounded queue (timeout 0) is
    carried as queue_timeout_hours=0 so the attempt can tell "infinite
    queue" apart from "no queue at all"."""
    run_args = argparse.Namespace(**vars(args))
    run_args.action = "run"
    run_args.run_id = run_id
    if queue_deadline_utc is not None:
        run_args.queue_deadline_utc = queue_deadline_utc
    if queue_timeout_hours is not None:
        run_args.queue_timeout_hours = queue_timeout_hours
    return run_args


def _deliver_result(delivered: bool, outcome: str, task_id: str, run_id: str | None,
                    delivery: dict | None, attempts_used: int, max_attempts: int,
                    steps: list, reason: str = "") -> dict:
    """A deliver verdict. Besides the legacy ``attempts_used`` (GPU
    execution attempts, REQ-01) it reports the three separated counts:
    ``gpu_execution_attempts`` (= attempts_used), ``allocation_attempts_0cu``
    (probes that never got a billable machine, best-effort — an
    unreadable lease registry reports None rather than a fabricated
    zero), ``invocation_attempts`` (attempts started by this deliver
    call, counted from the new_attempt steps), and the effective
    ``queue_deadline_utc`` (from the queue_started step, or None for an
    unbounded queue)."""
    try:
        zero_cu = allocation_attempts_0cu(task_id)
    except Exception:  # noqa: BLE001 - verdict must not fail on metrics
        zero_cu = None
    queue_deadline = None
    for step in reversed(steps or []):
        if step.get("step") == "queue_started":
            queue_deadline = step.get("queue_deadline_utc")
            break
    return {
        "delivered": delivered,
        "production_task_id": task_id,
        "outcome": outcome,
        "reason": reason,
        "run_id": run_id,
        "delivery": delivery,
        "attempts_used": attempts_used,
        "gpu_execution_attempts": attempts_used,
        "allocation_attempts_0cu": zero_cu,
        "invocation_attempts": sum(
            1 for s in (steps or []) if s.get("step") == "new_attempt"),
        "queue_deadline_utc": queue_deadline,
        "max_task_attempts": max_attempts,
        "steps": steps,
    }


def _resume_one(task_id: str, run_id: str,
                preserve_warm_for_batch: bool = False):
    """One resume attempt; returns (result_dict_or_None, error_or_None).
    The caller re-reads the manifest to decide what actually happened —
    the return shape alone does not say whether the run progressed.
    preserve_warm_for_batch (v0.4.3 M043-2) is batch self-heal only;
    single-task and manual resume keep the default False."""
    try:
        return _resume_run_inner(
            _deliver_resume_args(task_id, run_id),
            preserve_warm_for_batch=preserve_warm_for_batch), None
    except Exception as e:  # noqa: BLE001 - the manifest decides what happened
        return None, e


# v0.4.0 M040-2: batch deliver driver (see the batch section above
# resolve_batch_specs). One queue for the whole batch; each sub-task
# keeps its own ledger, manifest and GPU-attempt cap.
_BATCH_PENDING_STATUSES = ("pending", "session_exhausted")
_BATCH_DONE_STATUSES = ("completed", "skipped")


def _is_batch_args(args) -> bool:
    """True when this invocation is a multi-spec batch: --batch-spec
    given, --task-spec repeated, or _batch_specs pre-set (tests /
    the driver itself). A single --task-spec stays single-task."""
    return (bool(getattr(args, "batch_spec", None))
            or len(_task_spec_paths(args)) > 1
            or bool(getattr(args, "_batch_specs", None)))


def _promote_batch_completed(batch_id: str, specs: list[TaskSpec]) -> list[str]:
    """Promote DRIVE_VERIFIED batch specs to TASK_COMPLETED after an
    attempt that ended without the post-finally tail (a crash, a
    mid-batch failure, a deterministic raise): the video is archived
    and the local MP4 is durable, only the TASK_COMPLETED stamp is
    missing — and its gate needs the session confirmed STOPPED, which
    is checked here per spec. Returns the promoted task_ids.
    Best-effort; never raises."""
    from h3_session_watchdog import SessionState

    promoted: list[str] = []
    try:
        state = _load_batch_state(batch_id)
        statuses = _batch_state_statuses(state)
        for spec in specs:
            entry = statuses.get(spec.task_id) or {}
            if entry.get("status") != "completed":
                continue
            run_id = entry.get("run_id")
            if not run_id:
                continue
            try:
                from h3_run_manifest import load_run_manifest

                manifest = load_run_manifest(ROOT, run_id) or {}
            except Exception:  # noqa: BLE001 - promotion is best-effort
                continue
            if manifest.get("task_state") != "DRIVE_VERIFIED":
                continue
            session_id = manifest.get("session_id")
            if not session_id:
                continue
            if _wait_for_session_stopped(session_id) is not SessionState.STOPPED:
                continue
            try:
                _manifest_update(run_id, task_state="TASK_COMPLETED",
                                 session_state="STOPPED")
                promoted.append(spec.task_id)
            except Exception:  # noqa: BLE001 - promotion is best-effort
                continue
    except Exception:  # noqa: BLE001 - promotion is best-effort
        pass
    return promoted


def _deliver_progress_fingerprint(task_id, started_this_call, wave,
                                  invocations_total):
    """Observable deliver-loop progress (v0.4.0 M040-3): attempts
    started in this call, wave number, cumulative invocations, and
    every run manifest's (run_id, task_state, session_state). Two
    iterations with an identical fingerprint did nothing observable —
    the _NoProgressGuard trips on a streak of them."""
    try:
        states = tuple(sorted(
            (str(m.get("run_id")), str(m.get("task_state")),
             str(m.get("session_state")))
            for m in _task_runs(ROOT, task_id)))
    except Exception:  # noqa: BLE001 - unreadable manifests are no progress
        states = ()
    return (started_this_call, wave, invocations_total, states)


def _batch_progress_fingerprint(batch_id, started_this_call, wave):
    """Observable batch-deliver-loop progress (v0.4.0 M040-3):
    attempts started in this call, wave number, and every spec's
    batch status. Same trip rule as _deliver_progress_fingerprint."""
    try:
        state = _load_batch_state(batch_id) or {}
        statuses = tuple(sorted(
            (str(e.get("task_id")), str(e.get("status")))
            for e in (state.get("specs") or [])))
    except Exception:  # noqa: BLE001 - unreadable state is no progress
        statuses = ()
    return (started_this_call, wave, statuses)


def _run_has_execution_evidence(manifest: dict) -> bool:
    """True when a non-terminal Run manifest proves the run really
    executed (v0.4.2 M042-1): it names a session, or its
    last_verified_stage reached GPU_ALLOCATED or later. A bare
    TASK_AUTHORIZED manifest with no session id is only an
    authorisation, not an execution — it must never trigger a resume
    or count as an attempt."""
    from h3_run_manifest import TASK_STAGES

    if manifest.get("session_id"):
        return True
    stage = manifest.get("last_verified_stage")
    return stage in TASK_STAGES \
        and TASK_STAGES.index(stage) >= TASK_STAGES.index("GPU_ALLOCATED")


def _close_zero_gpu_authorized_orphans(specs: list, detail: str = "") -> list[str]:
    """Close 0-GPU TASK_AUTHORIZED orphan Manifests as FAILED
    (v0.4.2 M042-1). A wave that fails before a real GPU (0-GPU
    capacity, auth, transport) leaves the batch prologue's pre-built
    TASK_AUTHORIZED manifests behind — no session_id, never reached
    GPU_ALLOCATED. They must not remain as non-terminal orphans
    blocking a later _resume_one or audit: they close here with the
    0-GPU note. _attempts_used still counts 0 for them, since
    last_verified_stage never reached GPU_ALLOCATED. Returns the
    closed run ids. Never raises."""
    from h3_run_manifest import TASK_STAGES

    closed: list[str] = []
    try:
        for spec in specs:
            for m in _task_runs(ROOT, spec.task_id):
                if m.get("task_state") != "TASK_AUTHORIZED":
                    continue
                if m.get("session_id"):
                    continue
                stage = m.get("last_verified_stage")
                if stage in TASK_STAGES and TASK_STAGES.index(stage) >= TASK_STAGES.index("GPU_ALLOCATED"):
                    continue
                run_id = m.get("run_id")
                if not run_id:
                    continue
                note = "0-GPU allocation failed before session creation"
                if detail:
                    note += f": {detail}"
                _manifest_update(run_id, task_state="FAILED",
                                 session_state="UNKNOWN",
                                 last_error=note[:500])
                closed.append(run_id)
    except Exception as e:  # noqa: BLE001 - orphan cleanup is best-effort
        record({"event": "zero_gpu_orphan_close_failed",
                "error": str(e)[:200]})
        return closed
    if closed:
        record({"event": "zero_gpu_authorized_orphans_closed",
                "run_ids": closed,
                "detail": detail[:200]})
    return closed


def _queue_status_for_outcome(outcome: str) -> str | None:
    """Durable queue status for a terminal deliver outcome (v0.4.3
    M043-4). Every terminal return persists a non-"queueing" status
    so the guardian (ensure_queue_alive.sh --check) silently exits
    instead of relaunching a finished queue every 5 minutes.
    live_unreadable is the one exception: it is transient (the live
    plane may recover), so the queue stays "queueing" for the
    guardian to retry. Unknown outcomes fail closed to "failed"."""
    if outcome in ("batch_completed", "reused_completed",
                   "new_attempt_succeeded"):
        return "delivered"
    if outcome == "queue_timeout":
        return "queue_timeout"
    if outcome == "batch_archive_pending":
        return "awaiting_archive"
    if outcome == "live_unreadable":
        return None
    return "failed"


def _queue_deadline_expired(deadline: str | None) -> bool:
    """True when an absolute queue deadline is parseable and past."""
    if not deadline:
        return False
    try:
        dt = datetime.datetime.strptime(
            str(deadline), "%Y-%m-%dT%H:%M:%SZ").replace(
                tzinfo=datetime.timezone.utc)
    except (ValueError, TypeError):
        return False
    return datetime.datetime.now(datetime.timezone.utc) >= dt


def _deliver_batch(args, specs: list[TaskSpec], max_attempts: int,
                   queue_deadline: str | None, queue_timeout,
                   wave_cooldown: int) -> dict:
    """Batch deliver driver (v0.4.0 M040-2).

    0-CU first: the whole batch is preflighted (schema / workflow /
    refs) and every already-delivered sub-task is verified and
    skipped before any GPU exists. Then the batch queues ONCE (the
    M040-1 queue parameters are the batch's, not per spec's) and each
    attempt runs _run_variant_inner over the still-pending specs on
    ONE session; a session that runs out of lifetime rolls the rest
    to a fresh GPU on the next attempt. Each spec has its own
    30.00 CU ledger and its own GPU-attempt cap, so no spec can spend
    another's budget or attempts. A VM restart re-entering the same
    command resumes from the durable batch state (completed / skipped
    specs are never re-run)."""
    from h3_run_manifest import TERMINAL_STATES, load_run_manifest

    batch_id = getattr(args, "production_task_id", "") or ""
    steps: list[dict] = []
    wave = 1
    started_this_call = 0
    initial_run_id_used = False
    last_wave_failure = "unknown"
    # v0.4.3 M043-2: (session_id, warm_expires_at_utc) parked by
    # batch self-heal resume. If this call exits without the session
    # being claimed (lease still warm_idle under that exact expiry),
    # _batch_verdict stops it — never an orphan warm card burning CU.
    preserved_warm: list[tuple[str, str]] = []
    wave_started_at = datetime.datetime.now(datetime.timezone.utc)
    wave_started_mono = time.monotonic()

    def _total_gpu_attempts() -> int:
        total = 0
        for s in specs:
            try:
                total += gpu_execution_attempts(s.task_id)
            except Exception:  # noqa: BLE001 - verdict metrics, not a gate
                pass
        return total

    def _batch_verdict(delivered: bool, outcome: str, reason: str = "") -> dict:
        try:
            state = _load_batch_state(batch_id) or {}
            results = []
            for entry in state.get("specs", []) or []:
                results.append({"task_id": entry.get("task_id"),
                                "output_prefix": entry.get("output_prefix"),
                                "status": entry.get("status"),
                                "run_id": entry.get("run_id")})
        except Exception:  # noqa: BLE001 - verdict must not fail on metrics
            results = []
        verdict = _deliver_result(
            delivered, outcome, batch_id,
            results[-1].get("run_id") if results else None,
            None,
            _total_gpu_attempts(), max_attempts, steps, reason)
        verdict["batch_id"] = batch_id
        verdict["batch_results"] = results
        verdict["batch_task_ids"] = [s.task_id for s in specs]
        # v0.4.3 M043-4: every terminal batch verdict persists its
        # queue status (batch_partial/deterministic/loop_guard ->
        # failed, batch_archive_pending -> awaiting_archive, ...)
        # so the guardian never relaunches a finished batch.
        # v0.4.3 M043-2 orphan fallback: a self-heal-parked warm
        # session that was never claimed (still warm_idle under the
        # resume expiry) is stopped before this call exits. A claimed
        # session (warm_idle False) or one re-pooled later under a
        # different expiry is owned by that later lifecycle.
        for _sid, _expiry in preserved_warm:
            try:
                _lease = _session_lease(_sid)
                if (_lease is not None and _lease.get("warm_idle") is True
                        and _lease.get("warm_expires_at_utc") == _expiry):
                    record({"event": "batch_resume_warm_orphan_stopped",
                            "session": _sid, "batch_id": batch_id,
                            "warm_expires_at_utc": _expiry})
                    stop_and_verify_session(_sid)
            except Exception:  # noqa: BLE001 - verdict must still return
                pass
        _status = _queue_status_for_outcome(outcome)
        if _status is not None:
            _persist_batch_queue(_status)
        return verdict

    def _persist_batch_queue(status: str) -> None:
        try:
            _save_queue_state(batch_id, {
                "schema_version": QUEUE_STATE_SCHEMA_VERSION,
                "production_task_id": batch_id,
                "queue_deadline_utc": queue_deadline,
                "queue_timeout_hours": queue_timeout,
                "wave": wave,
                "allocation_attempts_0cu": None,
                "gpu_execution_attempts": _total_gpu_attempts(),
                "invocation_attempts": started_this_call,
                "invocation_attempts_this_call": started_this_call,
                "status": status,
                "reentry": _queue_reentry_params(args, queue_deadline),
                "updated_at_utc": datetime.datetime.now(
                    datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            })
        except Exception:  # noqa: BLE001 - state is a resume aid, not a gate
            pass

    # 0-CU batch preflight: ANY deterministic error refuses the whole
    # batch before any allocation.
    try:
        preflight_batch_specs(args, specs)
    except Exception as e:  # noqa: BLE001 - a bad spec is deterministic
        return _batch_verdict(False, "deterministic_error",
                              f"batch preflight failed: {e}")
    steps.append({"step": "batch_preflight",
                  "specs": [s.task_id for s in specs]})
    state = _load_batch_state(batch_id)
    if state is None:
        state = _new_batch_state(batch_id, specs)
        try:
            _save_batch_state(batch_id, state)
        except Exception:  # noqa: BLE001 - resume aid, never a gate
            pass
    statuses = _batch_state_statuses(state)
    # Archive-only recovery for specs whose video is durable locally
    # but whose Drive archive never landed (0 GPU / 0 CU).
    for spec in specs:
        entry = statuses.get(spec.task_id) or {}
        if entry.get("status") == "awaiting_archive" and entry.get("run_id"):
            run_id = entry["run_id"]
            _result, _error = _resume_one(spec.task_id, run_id)
            after = (load_run_manifest(ROOT, run_id) or {}).get("task_state")
            steps.append({"step": "archive_recovery", "task_id": spec.task_id,
                          "run_id": run_id, "detail": f"state {after}"})
            if after == "TASK_COMPLETED":
                entry["status"] = "completed"
                try:
                    _save_batch_state(batch_id, state)
                except Exception:  # noqa: BLE001 - resume aid, never a gate
                    pass
    # Skip check: a TASK_COMPLETED sub-task whose delivery still
    # verifies (the deliver step-1 rule, per spec) is never re-run.
    # "lost" means the delivery is gone — the spec is re-run; an
    # unverifiable delivery (e.g. a transient Drive error) fails
    # that spec without burning a GPU on it or blocking its siblings.
    # v0.4.0 M040-3: execute mode restores a missing local MP4 by
    # default (resolve_restore_local); --no-restore-local disables it.
    restore_local = resolve_restore_local(args)
    for spec in specs:
        entry = statuses.get(spec.task_id) or {}
        if entry.get("status") in _BATCH_DONE_STATUSES:
            continue
        if entry.get("status") in ("failed", "awaiting_archive"):
            continue
        completed = [m for m in _task_runs(ROOT, spec.task_id)
                     if m.get("task_state") == "TASK_COMPLETED"]
        for manifest in sorted(completed,
                               key=lambda m: m.get("created_at_utc", ""),
                               reverse=True):
            status, payload = _call_with_transient_retry(
                lambda m=manifest: _verify_completed_delivery(
                    m, restore_local=restore_local),
                max_attempts=5, delays=(5, 10, 20, 30))
            if status == "verified":
                entry["status"] = "skipped"
                steps.append({"step": "batch_spec_skipped", "task_id": spec.task_id,
                              "run_id": manifest.get("run_id")})
                try:
                    _save_batch_state(batch_id, state)
                except Exception:  # noqa: BLE001 - resume aid, never a gate
                    pass
                break
            if status == "lost":
                break  # delivery is gone: re-run this spec
            entry["status"] = "failed"
            entry["reason"] = str(payload)[:300]
            steps.append({"step": "batch_spec_failed", "task_id": spec.task_id,
                          "run_id": manifest.get("run_id"),
                          "detail": f"delivery_unverifiable: {str(payload)[:200]}"})
            try:
                _save_batch_state(batch_id, state)
            except Exception:  # noqa: BLE001 - resume aid, never a gate
                pass
            break
    # v0.4.2 M042-1: self-heal non-terminal runs with real execution
    # evidence BEFORE queueing a new GPU. The Hua Di Wei Long Full case:
    # the worker had already direct-uploaded to Drive and the session
    # had stopped, but the batch still queued a fresh GPU — _resume_one
    # recovers that run 0-CU from the Drive archive instead (session
    # STOPPED + Drive file -> recover_from_drive_archive -> TASK_COMPLETED).
    # Runs without execution evidence (bare TASK_AUTHORIZED orphans)
    # are not resumed here; they are closed by the wave-failure path.
    for spec in specs:
        entry = statuses.get(spec.task_id) or {}
        if entry.get("status") not in _BATCH_PENDING_STATUSES:
            continue
        for manifest in _task_runs(ROOT, spec.task_id):
            if manifest.get("task_state") in TERMINAL_STATES:
                continue
            if not _run_has_execution_evidence(manifest):
                continue
            run_id = manifest.get("run_id")
            if not run_id:
                continue
            # v0.4.3 M043-2: preserve the live session warm when
            # siblings are still pending with attempts left — the
            # old unconditional stop severed A->B same-session
            # continuation after every host restart.
            preserve_warm = False
            for _other in specs:
                if _other.task_id == spec.task_id:
                    continue
                if (statuses.get(_other.task_id) or {}).get(
                        "status") not in _BATCH_PENDING_STATUSES:
                    continue
                try:
                    if _attempts_used(_other.task_id) < max_attempts:
                        preserve_warm = True
                        break
                except Exception:  # noqa: BLE001 - uncertifiable: no preserve
                    preserve_warm = False
                    break
            _result, _error = _resume_one(
                spec.task_id, run_id,
                preserve_warm_for_batch=preserve_warm)
            if isinstance(_result, dict) and _result.get("warm_pooled"):
                preserved_warm.append((
                    _result.get("session") or manifest.get("session_id"),
                    _result.get("warm_expires_at_utc")))
            after = (load_run_manifest(ROOT, run_id) or {}).get("task_state")
            steps.append({"step": "batch_self_heal_resume",
                          "task_id": spec.task_id, "run_id": run_id,
                          "detail": f"state {after}"})
            if after == "TASK_COMPLETED":
                entry["status"] = "completed"
                try:
                    _save_batch_state(batch_id, state)
                except Exception:  # noqa: BLE001 - resume aid, never a gate
                    pass
                break
    # A crashed attempt may have left archived specs at
    # DRIVE_VERIFIED; promote them now that no session is running.
    _promote_batch_completed(batch_id, specs)
    steps.append({"step": "queue_started",
                  "queue_deadline_utc": queue_deadline, "wave": wave,
                  "detail": "batch queueing for a GPU until "
                            f"{queue_deadline or 'no time limit (budget-bound)'}; "
                            f"wave cooldown {wave_cooldown}s ±15%"})
    _persist_batch_queue("queueing")
    _record_queue_deadlines_in_ledger(batch_id, queue_deadline_utc=queue_deadline)
    record({"event": "batch_queue_started", "batch_id": batch_id,
            "queue_deadline_utc": queue_deadline, "wave": wave,
            "specs": [s.task_id for s in specs]})
    guard = 0
    no_progress = _NoProgressGuard()
    while True:
        guard += 1
        if guard > QUEUE_GUARD_ITERATIONS:
            return _batch_verdict(False, "loop_guard",
                                  "batch deliver loop exceeded its iteration guard; refusing to continue")
        if no_progress.observe(_batch_progress_fingerprint(
                batch_id, started_this_call, wave)):
            return _batch_verdict(
                False, "loop_guard",
                f"batch deliver loop made no observable progress for "
                f"{DELIVER_NO_PROGRESS_LIMIT} consecutive iterations "
                f"(no new attempt, wave or batch status change); refusing to continue")
        state = _load_batch_state(batch_id) or _new_batch_state(batch_id, specs)
        statuses = _batch_state_statuses(state)
        pending = [s for s in specs
                   if (statuses.get(s.task_id) or {}).get("status", "pending")
                   in _BATCH_PENDING_STATUSES]
        done = [s for s in specs
                if (statuses.get(s.task_id) or {}).get("status")
                in _BATCH_DONE_STATUSES]
        failed = [s for s in specs
                  if (statuses.get(s.task_id) or {}).get("status") == "failed"]
        awaiting = [s for s in specs
                    if (statuses.get(s.task_id) or {}).get("status") == "awaiting_archive"]
        if len(done) == len(specs):
            _persist_batch_queue("delivered")
            return _batch_verdict(True, "batch_completed",
                                  f"batch {batch_id}: all {len(specs)} specs delivered")
        if not pending:
            if awaiting and not failed:
                return _batch_verdict(False, "batch_archive_pending",
                                      "batch specs awaiting archive: "
                                      + ", ".join(s.task_id for s in awaiting))
            return _batch_verdict(False, "batch_partial",
                                  "batch specs failed: "
                                  + ", ".join(s.task_id for s in failed)
                                  + (("; awaiting archive: "
                                      + ", ".join(s.task_id for s in awaiting))
                                     if awaiting else ""))
        if queue_deadline is not None:
            queue_dt = datetime.datetime.strptime(
                queue_deadline, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)
            if datetime.datetime.now(datetime.timezone.utc) >= queue_dt:
                _persist_batch_queue("queue_timeout")
                return _batch_verdict(False, "queue_timeout",
                                      f"queue deadline {queue_deadline} reached with "
                                      f"{len(done)}/{len(specs)} specs delivered")
        spec = pending[0]
        # Per-sub-task GPU-attempt cap (each spec has its own budget
        # and its own cap — one spec's failures never consume
        # another's attempts).
        try:
            used = _attempts_used(spec.task_id)
        except Exception:  # noqa: BLE001 - the cap cannot be certified
            return _batch_verdict(False, "live_unreadable",
                                  f"cannot certify attempt count for task {spec.task_id}")
        if used >= max_attempts:
            entry = statuses.get(spec.task_id) or {}
            entry["status"] = "failed"
            entry["reason"] = f"attempts_exhausted: {used}/{max_attempts} GPU attempts"
            steps.append({"step": "batch_spec_failed", "task_id": spec.task_id,
                          "detail": entry["reason"]})
            try:
                _save_batch_state(batch_id, state)
            except Exception:  # noqa: BLE001 - resume aid, never a gate
                pass
            continue
        # Budget gate for this spec (the deliver step-4 gate, per
        # spec ledger): a spec whose own budget cannot cover a
        # minimal attempt fails without consuming a GPU.
        try:
            live = _call_with_transient_retry(inspect, max_attempts=5, delays=(5, 10, 20, 30))
        except Exception as e:  # noqa: BLE001 - live data is the gate input
            return _batch_verdict(False, "live_unreadable",
                                  f"live usage/sessions unreadable; cannot bound a new attempt: {e}")
        if live.get("cu_balance") is None:
            return _batch_verdict(False, "live_unreadable",
                                  "live CU balance unreadable; cannot bound a new attempt")
        rate = live.get("rate")
        if rate is None or float(rate or 0) <= 0:
            rate = float(getattr(args, "max_rate_cu_h", 14.0))
        ledger = _read_task_ledger(spec.task_id)
        if ledger is None:
            ledger = _provisional_ledger(
                live["cu_balance"],
                getattr(args, "project_budget_cu", None),
                getattr(args, "per_session_budget_cu", None))
        try:
            wall = allowed_runtime_seconds(rate, live["cu_balance"], ledger)
        except Exception as e:  # noqa: BLE001 - BLOCKED / insufficient CU
            entry = statuses.get(spec.task_id) or {}
            entry["status"] = "failed"
            entry["reason"] = f"budget_insufficient: {str(e)[:200]}"
            steps.append({"step": "batch_spec_failed", "task_id": spec.task_id,
                          "detail": entry["reason"]})
            try:
                _save_batch_state(batch_id, state)
            except Exception:  # noqa: BLE001 - resume aid, never a gate
                pass
            continue
        if wall < MIN_ATTEMPT_WALL_SEC:
            entry = statuses.get(spec.task_id) or {}
            entry["status"] = "failed"
            entry["reason"] = (f"budget_insufficient: remaining budget grants only "
                               f"{wall}s of wall time; a minimal attempt needs "
                               f"{MIN_ATTEMPT_WALL_SEC}s")
            steps.append({"step": "batch_spec_failed", "task_id": spec.task_id,
                          "detail": entry["reason"]})
            try:
                _save_batch_state(batch_id, state)
            except Exception:  # noqa: BLE001 - resume aid, never a gate
                pass
            continue
        # One attempt: the still-pending specs, in batch order, on
        # one session. Run ids are fixed here so a restart re-entering
        # the same command reuses the same ids instead of minting new
        # ones (the attempt itself persists per-spec outcomes).
        run_ids: dict[str, str] = {}
        for s in pending:
            if (s is spec and getattr(args, "run_id", "")
                    and not initial_run_id_used):
                run_ids[s.task_id] = args.run_id
                initial_run_id_used = True
            else:
                run_ids[s.task_id] = _fresh_run_id()
        attempt_args = _deliver_attempt_args(
            args, run_ids[spec.task_id], queue_deadline_utc=queue_deadline,
            queue_timeout_hours=queue_timeout)
        attempt_args._batch_specs = pending
        attempt_args._batch_run_ids = run_ids
        steps.append({"step": "batch_attempt", "run_id": run_ids[spec.task_id],
                      "specs": [s.task_id for s in pending],
                      "detail": f"attempt {started_this_call + 1} in this call "
                                f"(prior GPU attempts for {spec.task_id}: "
                                f"{used}/{max_attempts}), wall {wall}s at {rate} CU/h"})
        started_this_call += 1
        try:
            result = _run_variant_inner(attempt_args)
        except Exception as e:  # noqa: BLE001 - deterministic vs transient split
            _promote_batch_completed(batch_id, specs)
            # v0.4.2 M042-1: a failed wave leaves the prologue's
            # pre-built TASK_AUTHORIZED manifests as non-terminal
            # orphans when no GPU was ever obtained — close them now
            # (0 GPU, attempts still count 0) instead of letting them
            # block a later _resume_one or audit.
            _close_zero_gpu_authorized_orphans(
                pending, detail=f"{type(e).__name__}: {e}"[:200])
            if _is_deterministic_error(e):
                return _batch_verdict(False, "deterministic_error",
                                      f"deterministic failure, refusing to retry: {e}")
            # v0.4.2 M042-4.3: unwrap the allocation-loop wrapper
            # ("GPU allocation failed (...): ...; exhausted N round(s)")
            # to the real error class — the metrics must not read
            # UNKNOWN_FATAL for a plain capacity failure.
            last_wave_failure = classify_wrapped_allocation_error(str(e))
            steps.append({"step": "batch_attempt_failed_transient",
                          "run_id": run_ids[spec.task_id],
                          "detail": f"{type(e).__name__}: {str(e)[:300]}"})
            cooldown = compute_wave_cooldown(
                wave_cooldown, jitter_fn=getattr(args, "jitter_fn", None))
            steps.append({"step": "queue_wave_cooldown", "wave": wave,
                          "detail": f"wave {wave} ended ({last_wave_failure}); "
                                    f"cooling down {cooldown}s before wave {wave + 1}"})
            record({"event": "batch_queue_wave_cooldown",
                    "batch_id": batch_id, "wave": wave,
                    "cooldown_sec": cooldown,
                    "queue_deadline_utc": queue_deadline})
            try:
                _append_queue_metric(batch_id, {
                    "wave": wave,
                    "started_at_utc": wave_started_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "ended_at_utc": datetime.datetime.now(
                        datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "duration_sec": round(time.monotonic() - wave_started_mono, 3),
                    "allocation_attempts_0cu": None,
                    "gpu_execution_attempts": _total_gpu_attempts(),
                    "invocation_attempts": started_this_call,
                    "gpu_model": None,
                    "result": last_wave_failure,
                })
            except Exception:  # noqa: BLE001 - metrics, not a gate
                pass
            wave += 1
            wave_started_at = datetime.datetime.now(datetime.timezone.utc)
            wave_started_mono = time.monotonic()
            _persist_batch_queue("queueing")
            _queue_sleep(args, cooldown)
            continue
        steps.append({"step": "batch_attempt_succeeded",
                      "run_id": run_ids[spec.task_id],
                      "results": (result or {}).get("results")})
        _promote_batch_completed(batch_id, specs)
        continue


@_with_task_lock
def deliver_task(args) -> dict:
    """Task-level supervised delivery (TASK-008). See the section header
    above. Never allocates a second GPU while the previous session may
    be alive; never re-infers a completed video; never retries a
    deterministic error. Returns a result dict; refusals are verdicts."""
    from h3_run_manifest import TERMINAL_STATES, load_run_manifest
    from h3_session_watchdog import SessionState

    task_id = getattr(args, "production_task_id", "") or ""
    if not task_id:
        raise RuntimeError("--production-task-id is required for deliver")
    try:
        max_attempts = int(getattr(args, "max_task_attempts", DEFAULT_MAX_TASK_ATTEMPTS))
    except (TypeError, ValueError):
        raise RuntimeError("--max-task-attempts must be an integer") from None
    if not 1 <= max_attempts <= MAX_TASK_ATTEMPTS_LIMIT:
        raise RuntimeError(
            f"--max-task-attempts must be 1..{MAX_TASK_ATTEMPTS_LIMIT}, got {max_attempts}")
    # The task (metric) deadline is validated but no longer gates
    # queueing: a task whose metric deadline is near still queues
    # (v0.4.0 M040-1, REQ-02 — the 2700 s new-attempt margin refusal
    # is abolished for queue tasks; it still bounds a run that already
    # holds a GPU, inside _run_variant_inner).
    deadline = parse_task_deadline(getattr(args, "task_deadline_utc", "") or "")
    # v0.4.3 M043-4: re-entry into an existing "queueing" queue whose
    # absolute deadline has just passed closes gracefully as
    # queue_timeout (persisted), instead of raising on the past
    # explicit deadline or restarting the window. A FRESH queue with
    # a past explicit deadline still raises below, as before.
    _prior_queue_state = _load_queue_state(task_id)
    if (_prior_queue_state or {}).get("status") == "queueing":
        _prior_deadline = (
            str(getattr(args, "queue_deadline_utc", "") or "").strip()
            or (_prior_queue_state or {}).get("queue_deadline_utc")
            or ((_prior_queue_state or {}).get("reentry") or {}).get(
                "queue_deadline_utc"))
        if _queue_deadline_expired(_prior_deadline):
            _closed = dict(_prior_queue_state)
            _closed["status"] = "queue_timeout"
            _closed["queue_deadline_utc"] = _prior_deadline
            _reentry = dict(_closed.get("reentry") or {})
            _reentry["queue_deadline_utc"] = _prior_deadline
            if _reentry.get("queue_timeout_hours") != 0:
                _reentry.pop("queue_timeout_hours", None)
            _closed["reentry"] = _reentry
            _closed["updated_at_utc"] = datetime.datetime.now(
                datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            try:
                _save_queue_state(task_id, _closed)
            except Exception:  # noqa: BLE001 - verdict still returned
                pass
            try:
                _used = _attempts_used(task_id)
            except Exception:  # noqa: BLE001 - verdict metrics only
                _used = 0
            return _deliver_result(
                False, "queue_timeout", task_id, None, None,
                _used, max_attempts,
                [{"step": "queue_started",
                  "queue_deadline_utc": _prior_deadline}],
                f"queue deadline {_prior_deadline} reached on re-entry; "
                f"queue closed as queue_timeout")
    # v0.4.0 M040-1: persistent queue. An explicit --queue-deadline-utc
    # / --queue-timeout-hours wins; with neither given, a stored queue
    # deadline for the same production_task_id is inherited (a re-entry
    # after a VM restart resumes the queue instead of restarting its
    # clock); with no stored deadline either, the 24 h default applies.
    # --queue-timeout-hours 0 is an unbounded queue (None deadline).
    try:
        queue_timeout = resolve_queue_timeout_hours(args)
        queue_deadline = resolve_queue_deadline(args)
        wave_cooldown = resolve_wave_cooldown_sec(args)
    except ValueError as e:
        raise RuntimeError(str(e)) from None
    queue_explicit = (
        queue_timeout is not None
        or str(getattr(args, "queue_deadline_utc", "") or "").strip() != "")
    queue_state = _load_queue_state(task_id)
    if queue_deadline is None and not queue_explicit:
        stored_deadline = (queue_state or {}).get("queue_deadline_utc")
        if isinstance(stored_deadline, str) and stored_deadline.strip():
            try:
                parse_task_deadline(stored_deadline)
                queue_deadline = stored_deadline
            except ValueError:
                queue_deadline = None
        if queue_deadline is None:
            queue_deadline = resolve_queue_deadline(
                args, default_hours=DEFAULT_QUEUE_TIMEOUT_HOURS)
    # v0.4.0 M040-2: batch mode — several specs under one GPU session.
    # The batch driver owns the queue loop (one queue for the whole
    # batch, M040-1 parameters reused); the single-task loop below is
    # untouched.
    if _is_batch_args(args):
        try:
            batch_specs = resolve_batch_specs(args)
        except Exception as e:  # noqa: BLE001 - a bad spec is deterministic
            # v0.4.3 M043-4: terminal outcome persists "failed" so a
            # guardian never relaunches this batch.
            try:
                _save_queue_state(task_id, {
                    "schema_version": QUEUE_STATE_SCHEMA_VERSION,
                    "production_task_id": task_id,
                    "queue_deadline_utc": queue_deadline,
                    "queue_timeout_hours": queue_timeout,
                    "status": "failed",
                    "reentry": _queue_reentry_params(args, queue_deadline),
                    "updated_at_utc": datetime.datetime.now(
                        datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                })
            except Exception:  # noqa: BLE001 - state is a resume aid
                pass
            return _deliver_result(False, "deterministic_error", task_id, None, None,
                                   0, max_attempts, [],
                                   f"cannot resolve the batch TaskSpecs: {e}")
        return _deliver_batch(args, batch_specs, max_attempts, queue_deadline,
                              queue_timeout, wave_cooldown)
    steps: list[dict] = []
    guard = 0
    # v0.4.0 M040-3: the no-progress guard is the primary loop guard
    # (see _NoProgressGuard): the iteration-count guard below is only
    # an absolute backstop. A legitimate queue runs many waves; a
    # tight spin shows the same fingerprint three times in a row.
    no_progress = _NoProgressGuard()
    # Attempts started by THIS deliver call. The persistent count
    # (_attempts_used) only moves when a run actually obtains a GPU, so
    # without this a call that keeps failing allocation would loop to
    # the iteration guard; the per-call bound keeps one WAVE to at most
    # max_attempts new attempts, while the persistent gate below still
    # caps total GPU-obtained attempts at max_attempts. In queue mode
    # the bound resets each wave (see step 4) until the queue deadline.
    started_this_call = 0
    gpu_at_call_start = _attempts_used(task_id)
    wave = 1
    if queue_state and isinstance(queue_state.get("wave"), int):
        wave = max(1, int(queue_state["wave"]))
    # Cumulative invocations across re-entries (the result dict keeps
    # the per-call count; the state file keeps the running total so a
    # restart loses nothing). invocations_total advances on every new
    # attempt start and is never reset by a wave boundary.
    invocation_base = 0
    if queue_state and isinstance(queue_state.get("invocation_attempts"), int):
        invocation_base = max(0, int(queue_state["invocation_attempts"]))
    invocations_total = invocation_base
    wave_started_at = datetime.datetime.now(datetime.timezone.utc)
    wave_started_mono = time.monotonic()
    last_wave_failure = "unknown"
    queue_announced = False

    def _persist_queue(status: str) -> None:
        """Persist the queue state (best-effort; never a gate)."""
        try:
            try:
                zero_cu = allocation_attempts_0cu(task_id)
            except Exception:  # noqa: BLE001 - metrics, not a gate
                zero_cu = None
            try:
                gpu_now = gpu_execution_attempts(task_id)
            except Exception:  # noqa: BLE001 - metrics, not a gate
                gpu_now = None
            _save_queue_state(task_id, {
                "schema_version": QUEUE_STATE_SCHEMA_VERSION,
                "production_task_id": task_id,
                "queue_deadline_utc": queue_deadline,
                "queue_timeout_hours": queue_timeout,
                "wave": wave,
                "allocation_attempts_0cu": zero_cu,
                "gpu_execution_attempts": gpu_now,
                "invocation_attempts": invocations_total,
                "invocation_attempts_this_call": started_this_call,
                "status": status,
                "reentry": _queue_reentry_params(args, queue_deadline),
                "updated_at_utc": datetime.datetime.now(
                    datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            })
        except Exception:  # noqa: BLE001 - state is a resume aid, not a gate
            pass

    def _terminal_result(delivered, outcome, *rest, **kw) -> dict:
        """Every terminal single-task verdict persists its queue
        status first (v0.4.3 M043-4): delivered / queue_timeout /
        failed — never left "queueing" for the guardian to relaunch.
        live_unreadable stays queueing (transient; guardian retries)."""
        _status = _queue_status_for_outcome(outcome)
        if _status is not None:
            _persist_queue(_status)
        return _deliver_result(delivered, outcome, *rest, **kw)

    def _finish_wave(result: str) -> dict:
        """Close the current wave: one structured record to the
        per-task queue metrics JSONL (REQ-13) for capacity-timeslot
        analysis, and the wave summary for the audit log."""
        try:
            zero_cu = allocation_attempts_0cu(task_id)
        except Exception:  # noqa: BLE001 - metrics, not a gate
            zero_cu = None
        try:
            gpu_now = gpu_execution_attempts(task_id)
        except Exception:  # noqa: BLE001 - metrics, not a gate
            gpu_now = None
        ended_at = datetime.datetime.now(datetime.timezone.utc)
        summary = {
            "wave": wave,
            "started_at_utc": wave_started_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ended_at_utc": ended_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "duration_sec": round(time.monotonic() - wave_started_mono, 3),
            "allocation_attempts_0cu": zero_cu,
            "gpu_execution_attempts": gpu_now,
            "invocation_attempts": started_this_call,
            "gpu_model": None,
            "result": result,
        }
        _append_queue_metric(task_id, summary)
        return summary
    # TASK-008.1: the caller's --run-id is attempt 1 only. Once a new
    # attempt has been started in this deliver call, later attempts must
    # derive a fresh run_id — reusing the first id would collide with
    # the manifest the first attempt already created.
    initial_run_id_used = False
    while True:
        guard += 1
        if guard > QUEUE_GUARD_ITERATIONS:
            return _terminal_result(False, "loop_guard", task_id, None, None,
                                   _attempts_used(task_id), max_attempts, steps,
                                   "deliver loop exceeded its iteration guard; refusing to continue")
        if no_progress.observe(_deliver_progress_fingerprint(
                task_id, started_this_call, wave, invocations_total)):
            return _terminal_result(False, "loop_guard", task_id, None, None,
                                   _attempts_used(task_id), max_attempts, steps,
                                   f"deliver loop made no observable progress for "
                                   f"{DELIVER_NO_PROGRESS_LIMIT} consecutive iterations "
                                   f"(no new attempt, wave, invocation or manifest state change); "
                                   f"refusing to continue")
        runs = _task_runs(ROOT, task_id)
        # 1. Reuse an already-delivered run (0 CU). R2 + v0.4.0 M040-3:
        # execute mode restores a missing local MP4 from Drive by
        # default (resolve_restore_local); --no-restore-local keeps
        # the read-only probe, which never claims a missing local
        # copy verified. The restore is 0 GPU / 0 CU, hash-checked
        # and fully validated before it lands.
        restore_local = resolve_restore_local(args)
        completed = [m for m in runs if m.get("task_state") == "TASK_COMPLETED"]
        for manifest in sorted(completed, key=lambda m: m.get("created_at_utc", ""), reverse=True):
            status, payload = _call_with_transient_retry(
                lambda m=manifest: _verify_completed_delivery(
                    m, restore_local=restore_local),
                max_attempts=5,
                delays=(5, 10, 20, 30),
            )
            if status == "verified":
                steps.append({"step": "reused_completed", "run_id": manifest.get("run_id")})
                return _terminal_result(True, "reused_completed", task_id, manifest.get("run_id"),
                                       payload, _attempts_used(task_id), max_attempts, steps)
            if status == "lost":
                return _terminal_result(False, "delivery_evidence_lost", task_id,
                                       manifest.get("run_id"), None,
                                       _attempts_used(task_id), max_attempts, steps, str(payload))
            steps.append({"step": "delivery_unverifiable", "run_id": manifest.get("run_id"),
                          "detail": str(payload)})
            return _terminal_result(False, "delivery_unverifiable", task_id,
                                   manifest.get("run_id"), None,
                                   _attempts_used(task_id), max_attempts, steps, str(payload))
        # 2. Archive-only recovery for COMPLETED_AWAITING_ARCHIVE (0 GPU / 0 CU).
        awaiting = [m for m in runs if m.get("task_state") == "COMPLETED_AWAITING_ARCHIVE"]
        if awaiting:
            manifest = sorted(awaiting, key=lambda m: m.get("created_at_utc", ""), reverse=True)[0]
            run_id = manifest.get("run_id") or ""
            result, error = _resume_one(task_id, run_id)
            steps.append({"step": "archive_recovery", "run_id": run_id,
                          "detail": str(error or result)[:300]})
            after = (load_run_manifest(ROOT, run_id) or {}).get("task_state")
            if after == "TASK_COMPLETED":
                continue  # re-read: step 1 picks the recovered run up
            return _terminal_result(False, "archive_failed", task_id, run_id, None,
                                   _attempts_used(task_id), max_attempts, steps,
                                   f"archive-only recovery did not complete run {run_id} "
                                   f"(state {after}): {str(error or result)[:300]}")
        # 3. Resume a non-terminal in-flight run.
        inflight = [m for m in runs if m.get("task_state") not in TERMINAL_STATES]
        if inflight:
            manifest = sorted(inflight, key=lambda m: m.get("created_at_utc", ""))[0]
            run_id = manifest.get("run_id") or ""
            before = manifest.get("task_state")
            result, error = _resume_one(task_id, run_id)
            steps.append({"step": "resume_inflight", "run_id": run_id,
                          "detail": str(error or result)[:300]})
            after = (load_run_manifest(ROOT, run_id) or {}).get("task_state")
            if after == "TASK_COMPLETED" or after in TERMINAL_STATES or after != before:
                continue  # progressed (completed / failed / archived): re-read
            if error is not None:
                # A resume that raised leaves the session state unknown:
                # never open a second GPU on top of it.
                return _terminal_result(False, "blocked_live_session", task_id, run_id, None,
                                       _attempts_used(task_id), max_attempts, steps,
                                       f"resume raised {type(error).__name__}: {str(error)[:300]}; "
                                       f"session state unknown, refusing a second GPU")
            reason = (result or {}).get("reason") or ""
            if _resume_refusal_blocks_new_attempt(reason):
                return _terminal_result(False, "blocked_live_session", task_id, run_id, None,
                                       _attempts_used(task_id), max_attempts, steps,
                                       f"in-flight run {run_id} may still hold a live session; "
                                       f"refusing a second GPU ({reason[:300]})")
            return _terminal_result(False, "resume_refused", task_id, run_id, None,
                                   _attempts_used(task_id), max_attempts, steps,
                                   f"in-flight run {run_id} refused resume without progressing "
                                   f"({reason[:300]})")
        # 4. Controlled new attempt behind the gates: the persistent
        # cap (GPU-obtained attempts) and the per-wave cap (attempts
        # started in this wave) are separate gates. A wave may start at
        # most max_attempts new attempts, and the task may obtain a GPU
        # at most max_attempts times in total. A wave that ends without
        # a GPU does not exhaust the task: the queue continues after
        # the inter-wave cooldown until the queue deadline (REQ-02).
        # The queue deadline — not the task (metric) deadline — bounds
        # waiting for a GPU (see the header: the 2700 s margin refusal
        # is abolished for queue tasks).
        if not queue_announced:
            queue_announced = True
            steps.append({"step": "queue_started",
                          "queue_deadline_utc": queue_deadline, "wave": wave,
                          "detail": "queueing for a GPU until "
                                    f"{queue_deadline or 'no time limit (budget-bound)'}; "
                                    f"wave cooldown {wave_cooldown}s ±15%"})
            _persist_queue("queueing")
            _record_queue_deadlines_in_ledger(task_id, queue_deadline_utc=queue_deadline)
            record({"event": "queue_started", "production_task_id": task_id,
                    "queue_deadline_utc": queue_deadline, "wave": wave})
        attempts_used = _attempts_used(task_id)
        if queue_deadline is not None:
            queue_dt = datetime.datetime.strptime(
                queue_deadline, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)
            if datetime.datetime.now(datetime.timezone.utc) >= queue_dt:
                _finish_wave("queue_timeout")
                _persist_queue("queue_timeout")
                return _terminal_result(False, "queue_timeout", task_id,
                                       runs[-1].get("run_id") if runs else None, None,
                                       attempts_used, max_attempts, steps,
                                       f"queue deadline {queue_deadline} reached without obtaining a GPU")
        if attempts_used >= max_attempts:
            return _terminal_result(False, "attempts_exhausted", task_id,
                                   runs[-1].get("run_id") if runs else None, None,
                                   attempts_used, max_attempts, steps,
                                   f"task already used {attempts_used}/{max_attempts} GPU attempts")
        if started_this_call >= max_attempts:
            if attempts_used > gpu_at_call_start:
                # This call already obtained a GPU (a real execution
                # attempt failed afterwards): the persistent cap
                # governs, and the call stops here — queueing only
                # waits for a GPU, it never re-spends GPU attempts.
                _finish_wave("gpu_attempt_failed")
                return _terminal_result(False, "attempts_exhausted", task_id,
                                       runs[-1].get("run_id") if runs else None, None,
                                       attempts_used, max_attempts, steps,
                                       f"this deliver call already started {started_this_call}/{max_attempts} "
                                       f"attempt(s) and obtained a GPU "
                                       f"(GPU attempts used: {attempts_used}/{max_attempts}); "
                                       f"refusing another attempt in this call")
            # Wave {wave} spent without a GPU: cool down, then start
            # the next wave in the same call (queue deadline already
            # checked above — still in the future).
            _finish_wave(last_wave_failure)
            cooldown = compute_wave_cooldown(
                wave_cooldown, jitter_fn=getattr(args, "jitter_fn", None))
            steps.append({"step": "queue_wave_cooldown", "wave": wave,
                          "detail": f"wave {wave} ended with no GPU "
                                    f"(0-CU failures; last: {last_wave_failure}); "
                                    f"cooling down {cooldown}s before wave {wave + 1}"})
            record({"event": "queue_wave_cooldown",
                    "production_task_id": task_id, "wave": wave,
                    "cooldown_sec": cooldown,
                    "queue_deadline_utc": queue_deadline})
            wave += 1
            started_this_call = 0
            wave_started_at = datetime.datetime.now(datetime.timezone.utc)
            wave_started_mono = time.monotonic()
            last_wave_failure = "unknown"
            _persist_queue("queueing")
            _queue_sleep(args, cooldown)
            continue
        latest = runs[-1] if runs else None
        if latest is not None and latest.get("task_state") != "FAILED":
            return _terminal_result(False, "blocked_unexpected_state", task_id,
                                   latest.get("run_id"), None, attempts_used, max_attempts, steps,
                                   f"latest run {latest.get('run_id')} is {latest.get('task_state')}, "
                                   f"not FAILED; refusing a new attempt")
        if latest is not None and latest.get("session_id"):
            state = _wait_for_session_stopped(latest["session_id"])
            if state != SessionState.STOPPED:
                return _terminal_result(False, "blocked_live_session", task_id,
                                       latest.get("run_id"), None, attempts_used, max_attempts, steps,
                                       f"previous run's session {latest['session_id']} is {state.name}; "
                                       f"refusing a second GPU")
            steps.append({"step": "previous_session_stopped", "run_id": latest.get("run_id")})
        try:
            live = _call_with_transient_retry(inspect, max_attempts=5, delays=(5, 10, 20, 30))
        except Exception as e:  # noqa: BLE001 - live data is the gate input
            return _terminal_result(False, "live_unreadable", task_id,
                                   latest.get("run_id") if latest else None, None,
                                   attempts_used, max_attempts, steps,
                                   f"live usage/sessions unreadable; cannot bound a new attempt: {e}")
        if live.get("cu_balance") is None:
            return _terminal_result(False, "live_unreadable", task_id,
                                   latest.get("run_id") if latest else None, None,
                                   attempts_used, max_attempts, steps,
                                   "live CU balance unreadable; cannot bound a new attempt")
        # TASK-008.1: an idle machine reports rate 0 (or None) with no
        # active sessions — that is the normal idle state, not unreadable
        # data (production preflight observes exactly this: 0 sessions,
        # rate 0). Estimate the wall time at the conservative rate
        # ceiling --max-rate-cu-h (default 14.0 CU/h, the same worst-case
        # rate the pre-registration deadline uses), so the gate stays
        # conservative while the true burn rate is unknown. A positive
        # live rate is used as-is.
        rate = live.get("rate")
        if rate is None or float(rate or 0) <= 0:
            rate = float(getattr(args, "max_rate_cu_h", 14.0))
        ledger = _read_task_ledger(task_id)
        if ledger is None:
            ledger = _provisional_ledger(
                live["cu_balance"],
                getattr(args, "project_budget_cu", None),
                getattr(args, "per_session_budget_cu", None))
        try:
            wall = allowed_runtime_seconds(rate, live["cu_balance"], ledger)
        except Exception as e:  # noqa: BLE001 - BLOCKED / insufficient CU
            return _terminal_result(False, "budget_insufficient", task_id,
                                   latest.get("run_id") if latest else None, None,
                                   attempts_used, max_attempts, steps, str(e)[:300])
        if wall < MIN_ATTEMPT_WALL_SEC:
            return _terminal_result(False, "budget_insufficient", task_id,
                                   latest.get("run_id") if latest else None, None,
                                   attempts_used, max_attempts, steps,
                                   f"remaining budget grants only {wall}s of wall time; "
                                   f"a minimal attempt needs {MIN_ATTEMPT_WALL_SEC}s")
        # v0.4.0 M040-1: no task-deadline gate here anymore. The old
        # check refused a new attempt when less than
        # MIN_ATTEMPT_WALL_SEC + DEADLINE_MARGIN_SEC remained before
        # the task (metric) deadline — that is exactly the refusal
        # REQ-02 abolishes for queue tasks: waiting for a GPU is
        # bounded by the queue deadline (checked in step 4) and the
        # 30 CU budget (checked above), never by the metric deadline.
        # The 14400 s in-flight session cap still bounds a run once
        # it holds a GPU (see _run_variant_inner / _try_claim_warm_session).
        # Spec for the new attempt (resolved here, not upfront: reuse /
        # archive / resume paths need no spec at all).
        try:
            spec = resolve_run_spec(args)
        except Exception as e:  # noqa: BLE001 - a bad spec is deterministic
            return _terminal_result(False, "deterministic_error", task_id,
                                   latest.get("run_id") if latest else None, None,
                                   attempts_used, max_attempts, steps,
                                   f"cannot resolve a TaskSpec for a new attempt: {e}")
        initial_run_id = getattr(args, "run_id", "") or ""
        if initial_run_id and not initial_run_id_used:
            # First new attempt of this deliver call: the caller's
            # --run-id is used. If it already exists before the first
            # attempt starts, refuse — the earlier reuse / archive /
            # resume steps own an existing manifest, and silently
            # reusing the id would collide with it.
            run_id = initial_run_id
            from h3_run_manifest import manifest_exists

            if manifest_exists(ROOT, run_id):
                return _terminal_result(False, "deterministic_error", task_id, run_id, None,
                                       attempts_used, max_attempts, steps,
                                       f"--run-id {run_id} already exists; refusing a duplicate run")
            initial_run_id_used = True
        else:
            # Second and later attempts always derive a fresh id.
            run_id = _fresh_run_id()
        steps.append({"step": "new_attempt", "run_id": run_id,
                      "detail": f"attempt {started_this_call + 1}/{max_attempts} in this call "
                                f"(prior GPU attempts used: {attempts_used}/{max_attempts}), "
                                f"wall {wall}s at {rate} CU/h"})
        started_this_call += 1
        invocations_total += 1
        try:
            result = _run_variant_inner(_deliver_attempt_args(
                args, run_id, queue_deadline_utc=queue_deadline,
                queue_timeout_hours=queue_timeout))
        except Exception as e:  # noqa: BLE001 - deterministic vs transient split
            if _is_deterministic_error(e):
                try:
                    _fresh_used = _attempts_used(task_id)
                except Exception:  # noqa: BLE001 - report the gate-time count
                    _fresh_used = attempts_used
                return _terminal_result(False, "deterministic_error", task_id, run_id, None,
                                       _fresh_used, max_attempts, steps,
                                       f"deterministic failure, refusing to retry: {e}")
            # v0.4.0 M040-1: classify the wave-ending failure for the
            # queue metrics (REQ-13) — the wave boundary records it.
            # v0.4.2 M042-4.3: unwrap the allocation-loop wrapper so a
            # capacity failure is not mis-recorded as UNKNOWN_FATAL.
            last_wave_failure = classify_wrapped_allocation_error(str(e))
            steps.append({"step": "attempt_failed_transient", "run_id": run_id,
                          "detail": f"{type(e).__name__}: {str(e)[:300]}"})
            continue
        steps.append({"step": "new_attempt_succeeded", "run_id": run_id})
        _persist_queue("delivered")
        return _terminal_result(True, "new_attempt_succeeded", task_id, run_id,
                               (result or {}).get("delivery"), attempts_used + 1,
                               max_attempts, steps)


def _try_claim_warm_session(
    args,
    spec: TaskSpec,
    ledger: dict,
    run_dir: Path,
    pre: dict,
    start: float,
) -> dict | None:
    """Look up and claim a healthy warm-pooled GPU session (v0.3.0 M4).

    Enforces all 5 gates:
    (a) comfy_ref and model_manifest_sha256 match
    (b) query_session_state(sid) == ACTIVE
    (c) elapsed_lifetime + WARM_MIN_ATTEMPT_WALL_SEC (1200 s, v0.4.0
        M040-2 — a warm session needs no cold-start restore) <=
        MAX_SESSION_SECONDS (14400s)
    (d) fee gate, by --warm-claim-policy (v0.4.0 M040-2, REQ-08):
        "strict" is the old v0.3.0 M4 arithmetic gate
        (session_budget_spent_cu + est_new_task_cu +
        CLEANUP_RESERVE_CU (0.75) <= PER_SESSION_BUDGET_CU (25.0));
        "attempt-anyway" (default) drops the prior task's spend
        from the new task's limit and gates on the CLAIMING task's
        own ledger remainder + the live account headroom instead, so
        a prior A100 run past ~14.9 CU never blocks the claim.
        Every candidate decision is written as a durable
        warm_claim_decision audit event (spent / estimated / reserve
        / decision / source).
    (e) remote h3_warm_health_probe.py prints MUSE_WARM_HEALTH_OK

    On a successful claim the managed-session record is atomically
    rebound to this task/run/deadline FIRST (rebind_session_task,
    REQ-06): without it the new watchdog refuses to start (task
    mismatch) and the handover dies exactly as in the DUAL run.

    Any failure returns None (never raises): the caller falls back to
    the cold allocation path, or fails closed when a session is still
    active and unclaimed.
    """
    from h3_gpu_lease_registry import current_owner_id
    from h3_session_watchdog import SessionState, query_session_state, rebind_session_task, update_session_deadline

    registry = _lease_registry()
    if not hasattr(registry, "find_warm_leases"):
        return None
    try:
        # Fast path: pure local check before invoking `colab whoami`.
        if not registry.find_warm_leases():
            return None
        owner = current_owner_id(_COLAB_AUTH)
        candidates = registry.find_warm_leases(owner_id=owner)
    except Exception:  # noqa: BLE001
        return None
    if not candidates:
        return None

    manifest_sha = _file_sha256(Path(args.cache_manifest)) if Path(args.cache_manifest).is_file() else None
    now = datetime.datetime.now(datetime.timezone.utc)
    try:
        claim_policy = resolve_warm_claim_policy(args)
    except ValueError:
        return None

    def _audit_decision(lease_sid, decision, source, spent_cu, est_cu,
                        detail=""):
        """Durable warm-claim decision event (REQ-08): spent CU,
        estimated CU, reserve CU, decision (allowed / denied) and its
        source. Best-effort — an audit failure never blocks a claim."""
        payload = {
            "session": lease_sid,
            "run_id": args.run_id,
            "production_task_id": args.production_task_id,
            "policy": claim_policy,
            "decision": decision,
            "decision_source": source,
            "session_spent_cu": round(float(spent_cu or 0.0), 4),
            "estimated_new_task_cu": round(float(est_cu or 0.0), 4),
            "cleanup_reserve_cu": CLEANUP_RESERVE_CU,
            # v0.4.0 M040-3: the claiming task's own authorised
            # per-session cap (ledger record, default 25.00 CU).
            "per_session_budget_cu": _claim_per_session_cap,
            "detail": detail,
        }
        try:
            from h3_run_manifest import record_audit_event

            record_audit_event(ROOT, args.run_id, "warm_claim_decision", payload)
        except Exception:  # noqa: BLE001 - audit is evidence, not a gate
            pass
        record({"event": "warm_claim_decision", **payload})

    # v0.4.0 M040-3: the strict fee gate binds the CLAIMING task's own
    # authorised per-session cap (its ledger record, default 25.00 CU),
    # not the module default — a task authorised at 20.00 CU/session
    # must not claim past 20.00.
    _claim_per_session_cap = float(
        (ledger or {}).get("per_session_budget_cu") or PER_SESSION_BUDGET_CU)
    for lease in candidates:
        sid = lease.get("session_id")
        if not sid:
            continue
        # Gate (a): comfy_ref & model_manifest_sha256 match
        if lease.get("comfy_ref") != args.comfy_ref:
            continue
        if manifest_sha and lease.get("model_manifest_sha256") != manifest_sha:
            continue
        # Gate (c): elapsed_lifetime + WARM_MIN_ATTEMPT_WALL_SEC <= MAX_SESSION_SECONDS
        created_raw = lease.get("created_at_utc") or lease.get("started_at_utc")
        elapsed_sec = 0.0
        if created_raw:
            try:
                created_dt = datetime.datetime.fromisoformat(str(created_raw).replace("Z", "+00:00"))
                if created_dt.tzinfo is None:
                    created_dt = created_dt.replace(tzinfo=datetime.timezone.utc)
                elapsed_sec = max(0.0, (now - created_dt).total_seconds())
            except ValueError:
                continue
        if elapsed_sec + WARM_MIN_ATTEMPT_WALL_SEC > MAX_SESSION_SECONDS:
            _audit_decision(sid, "denied", "session_lifetime",
                            float(lease.get("session_budget_spent_cu") or 0.0), 0.0,
                            f"elapsed {elapsed_sec:.0f}s + {WARM_MIN_ATTEMPT_WALL_SEC}s "
                            f"exceeds {MAX_SESSION_SECONDS}s session lifetime")
            continue
        # Gate (d): the fee gate, by policy (REQ-08).
        rate = float(lease.get("rate_cu_h") or pre.get("rate") or getattr(args, "max_rate_cu_h", 14.0))
        if rate <= 0:
            rate = float(getattr(args, "max_rate_cu_h", 14.0))
        spent_cu = float(lease.get("session_budget_spent_cu") or 0.0)
        est_new_task_cu = round(WARM_MIN_ATTEMPT_WALL_SEC / 3600.0 * rate, 4)
        if claim_policy == "strict":
            if spent_cu + est_new_task_cu + CLEANUP_RESERVE_CU > _claim_per_session_cap:
                _audit_decision(sid, "denied", "strict_session_budget",
                                spent_cu, est_new_task_cu,
                                f"{spent_cu} + {est_new_task_cu} + {CLEANUP_RESERVE_CU} "
                                f"> {_claim_per_session_cap} CU/session")
                continue
        else:
            # attempt-anyway: the prior task's spend never deducts
            # from THIS task's single-inference limit. Gate on this
            # task's own ledger remainder and the live account
            # headroom instead (both must cover est + reserve).
            try:
                own_remaining = remaining_project_cu(ledger)
                live_headroom = float(pre.get("cu_balance") or 0.0) - effective_hard_stop_cu(ledger)
            except Exception:  # noqa: BLE001 - uncomputable gate fails closed
                _audit_decision(sid, "denied", "b_own_ledger_uncomputable",
                                spent_cu, est_new_task_cu,
                                "claiming task ledger / live headroom unreadable")
                continue
            need_cu = est_new_task_cu + CLEANUP_RESERVE_CU
            if own_remaining < need_cu or live_headroom < need_cu:
                _audit_decision(sid, "denied", "b_own_ledger",
                                spent_cu, est_new_task_cu,
                                f"need {need_cu} CU; own ledger remainder "
                                f"{own_remaining:.2f} CU, live headroom "
                                f"{live_headroom:.2f} CU")
                continue
            if spent_cu + est_new_task_cu + CLEANUP_RESERVE_CU > _claim_per_session_cap:
                # The old gate would have refused this claim; the
                # attempt-anyway policy overrides it, on the record.
                _audit_decision(sid, "allowed", "attempt-anyway_override",
                                spent_cu, est_new_task_cu,
                                f"prior session spend {spent_cu} CU would "
                                f"trip the old {_claim_per_session_cap} CU/session gate; "
                                f"overridden per REQ-08 (own ledger "
                                f"remainder {own_remaining:.2f} CU, live "
                                f"headroom {live_headroom:.2f} CU)")
        # Gate (b): live session state == ACTIVE
        try:
            state = _call_with_transient_retry(
                lambda s=sid: query_session_state(s, colab_auth=_COLAB_AUTH),
                max_attempts=3,
                delays=(2, 5),
            )
        except Exception:  # noqa: BLE001
            continue
        if state != SessionState.ACTIVE:
            continue
        # Gate (e): remote :8188/object_info health probe
        try:
            probe = exec_script(sid, ROOT / "h3_warm_health_probe.py", timeout=60)
        except Exception:  # noqa: BLE001
            continue
        if "MUSE_WARM_HEALTH_OK" not in (probe or {}).get("stdout", ""):
            continue
        # Compute remaining allowed wall time for this session from
        # the CLAIMING task's own budget: its fresh 25 CU session
        # allowance (session_spent_cu=0 — the prior task's spend is
        # not deducted from B, REQ-08), bounded by B's ledger
        # remainder, the live headroom, and the session's remaining
        # physical lifetime.
        try:
            budget_sec = allowed_runtime_seconds(
                rate, pre["cu_balance"], ledger,
                session_spent_cu=0.0, unbilled_cu=0.0,
            )
        except Exception:  # noqa: BLE001
            continue
        remaining_lifetime = max(0, int(MAX_SESSION_SECONDS - elapsed_sec))
        budget_sec = min(budget_sec, remaining_lifetime, getattr(args, "max_wall_sec", MAX_SESSION_SECONDS))
        if budget_sec < 300:
            _audit_decision(sid, "denied", "budget_sec_floor",
                            spent_cu, est_new_task_cu,
                            f"allowed wall time {budget_sec}s < 300s floor")
            continue
        new_deadline = (now + datetime.timedelta(seconds=budget_sec)).strftime("%Y-%m-%dT%H:%M:%SZ")
        claimed = registry.claim_warm_lease(
            sid,
            args.run_id,
            args.production_task_id,
            new_deadline,
        )
        if claimed is None:
            continue
        # REQ-06: atomically rebind the managed-session record to
        # THIS task/run/deadline BEFORE the new watchdog starts —
        # otherwise watch() sees the old task id, refuses (exit 1),
        # and the handover dies as in the DUAL run. A missing record
        # is logged, not fatal here: the watchdog-readiness gate
        # below still fails closed (and the M040-1 WARM_HANDOVER_
        # FAILED marker keeps the run uncounted) if no watchdog can
        # ever bind to the session.
        try:
            rebound = rebind_session_task(sid, args.production_task_id,
                                          args.run_id, new_deadline)
        except Exception as e:  # noqa: BLE001 - gate below decides
            rebound = None
            record({"event": "warm_rebind_failed", "session": sid,
                    "run_id": args.run_id,
                    "production_task_id": args.production_task_id,
                    "error": str(e)[:300]})
        if rebound is None:
            record({"event": "warm_rebind_missing", "session": sid,
                    "run_id": args.run_id,
                    "production_task_id": args.production_task_id,
                    "detail": "no active managed record to rebind; "
                              "watchdog readiness gate will decide"})
        else:
            record({"event": "warm_session_rebound", "session": sid,
                    "run_id": args.run_id,
                    "production_task_id": args.production_task_id,
                    "deadline_utc": new_deadline,
                    # v0.4.1: which prior watchdog pid was converged
                    # (None when the record carried no pid).
                    "prior_watchdog_pid": rebound.get("prior_watchdog_pid"),
                    "prior_watchdog_converged":
                        rebound.get("prior_watchdog_converged")})
        try:
            update_session_deadline(sid, new_deadline)
        except Exception:  # noqa: BLE001
            pass
        _audit_decision(sid, "allowed",
                        "attempt-anyway" if claim_policy != "strict" else "strict",
                        spent_cu, est_new_task_cu,
                        f"claimed with budget_sec={budget_sec}")
        record({
            "event": "warm_session_claimed",
            "session": sid,
            "run_id": args.run_id,
            "production_task_id": args.production_task_id,
            "budget_sec": budget_sec,
            "rate_cu_h": rate,
            "session_budget_spent_cu": spent_cu,
        })
        return {
            "session": sid,
            "lease": claimed,
            "budget_sec": budget_sec,
            "rate_cu_h": rate,
            "deadline_utc": new_deadline,
            "session_spent_cu": spent_cu,
            "gpu_model": claimed.get("gpu_model") or lease.get("gpu_model") or "G4",
            "started_at_utc": created_raw or now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    return None


def _dispatch_warm_stage2(
    args,
    session: str,
    spec: TaskSpec,
    run_dir: Path,
    budget_sec: int,
    live_rate: float,
    start: float,
) -> dict:
    """Lightweight Stage-2 bundle dispatch for a reused warm session
    (v0.3.0 M4). No Stage-1 probe: the models are already in the NVMe
    store and the health probe (gate (e)) already proved the resident
    ComfyUI is alive. The bundle carries the task, the worker, the
    launcher, the refs and the submitted workflow — plus the Drive
    upload block (fail-soft) when it can be built."""
    import h3_drive_token

    run_id = args.run_id
    variant = spec.output_prefix
    boot_t0 = time.monotonic()
    ref1_path = getattr(args, "_ref_image_1_path", None)
    ref2_path = getattr(args, "_ref_image_2_path", None)
    if ref1_path is None or ref2_path is None:
        refs = _materialize_ref_images(spec, run_dir)
        ref1_path, ref2_path = refs["ref_image_1"], refs["ref_image_2"]
        args._ref_image_1_path, args._ref_image_2_path = ref1_path, ref2_path

    api = validate_comfy_workflow(args.workflow_api, spec)
    submitted_path = run_dir / f"workflow_{variant}_submitted.json"
    submitted_path.write_text(json.dumps(api, ensure_ascii=False, indent=2), encoding="utf-8")

    drive_upload = None
    tok_upload_path = None
    try:
        drive_upload = _build_drive_upload_block(run_id, variant)
        tok_upload_doc = h3_drive_token.mint_file_token()
        tok_upload_path = run_dir / "drive_upload_token.json"
        h3_drive_token.write_token_file(tok_upload_path, tok_upload_doc)
    except Exception as e:  # noqa: BLE001 - fail-soft
        drive_upload = None
        tok_upload_path = None
        record({"event": "drive_upload_block_failed", "session": session,
                "run_id": run_id, "error_type": type(e).__name__,
                "error": str(e)[:300]})

    elapsed = time.monotonic() - start
    keep_warm_ttl = _effective_task_keep_warm_ttl(args)
    task = {
        "variant": variant,
        "run_id": run_id,
        "drive_cache_dir": "/content/nvme_models/h3",
        "comfy_ref": args.comfy_ref,
        "production_task_id": getattr(args, "production_task_id", PRODUCTION_TASK_ID),
        "task_spec": spec.to_dict(),
        "inference_timeout_sec": _inference_timeout_sec(budget_sec, elapsed),
        "rate_cu_h": live_rate,
        "session_budget_cu": round(budget_sec * float(live_rate) / 3600.0, 3),
        "comfyui_cache": _comfyui_cache_task(),
        "drive_source": "download",
        "drive_download": None,
        "warm_session_reused": True,
        "keep_warm_ttl_sec": keep_warm_ttl,
    }
    _record_spec_timeout_budget(
        run_id=run_id, variant=variant, spec=spec,
        gpu_model=getattr(args, "_gpu_model", None),
        budget_sec=budget_sec, elapsed_sec=elapsed,
        timeout_sec=task["inference_timeout_sec"], rate_cu_h=live_rate,
        session_spent_cu=getattr(args, "_session_spent_cu", None))
    if drive_upload is not None:
        task["drive_upload"] = drive_upload
    task_path = RUNS / f"task_{session}.json"
    task_path.parent.mkdir(parents=True, exist_ok=True)
    task_path.write_text(json.dumps(task), encoding="utf-8")

    stage2_tar = run_dir / "bootstrap_stage2.tar.gz"
    try:
        entries: list[tuple[Path, str, int | None]] = [
            (ROOT / "h3_job_state.py", "h3_job_state.py", None),
            (ROOT / "h3_remote_worker.py", "h3_remote_worker.py", None),
            (ROOT / "h3_worker_launcher.py", "h3_worker_launcher.py", None),
            (task_path, "task.json", None),
            (Path(ref1_path), "poster.jpg", None),
            (Path(ref1_path), "ref_image_1.jpg", None),
            (Path(ref2_path), "ref_image_2.jpg", None),
            (submitted_path, "workflow_submitted.json", None),
        ]
        if drive_upload is not None and tok_upload_path is not None:
            entries.append((ROOT / "h3_drive_upload.py", "h3_drive_upload.py", None))
            entries.append((tok_upload_path, "drive_upload_token.json", 0o600))
        build_bootstrap_tar(stage2_tar, entries)
        run_cli(["upload", "-s", session, str(stage2_tar), REMOTE + "/bootstrap_stage2.tar.gz"], timeout=300)
    finally:
        if stage2_tar.exists():
            try:
                stage2_tar.unlink()
            except OSError:
                pass
        if tok_upload_path is not None and tok_upload_path.exists():
            try:
                tok_upload_path.unlink()
            except OSError:
                pass

    boot_wall = round(time.monotonic() - boot_t0, 3)
    _manifest_update(
        run_id,
        task_state="WORKER_STARTED",
        heartbeat=True,
        artifacts={"warm_session_reused": True},
        bootstrap={
            "mode": "warm_reuse",
            "bootstrap_wall_sec": boot_wall,
            "cli_round_trips": 2,
        },
    )
    record({
        "event": "warm_session_reused",
        "session": session,
        "run_id": run_id,
        "bootstrap_wall_sec": boot_wall,
    })
    return {
        "drive_download": None,
        "drive_upload": drive_upload,
        "task": task,
        "renewal_state": {"count": 0, "last_token_id": None},
        "bundled": True,
        "cli_round_trips": 2,
        "bootstrap_wall_sec": boot_wall,
    }


def _authorise_spec_run(args, spec: TaskSpec, run_id: str) -> dict:
    """Per-spec 0-CU authorisation for one batch member (v0.4.0 M040-2).

    Duplicate run_id refusal, the static workflow check, the spec's
    OWN 30.00 CU ledger (its own ledger file under its own task_id —
    never the batch id's, never another spec's), the durable run
    manifest (production_task_id = the SPEC's task_id, so attempt
    counting and the skip check are per sub-task), and reference
    materialisation (local SHA-256 verified here). Everything here
    runs BEFORE any GPU exists. Returns {"args": spec_args (a copy of
    the caller's args with run_id / production_task_id / _task_spec
    rebound to this spec), "ledger", "ledger_path",
    "ref_image_1", "ref_image_2"}.

    The shared gates (validate_local, Drive account/READY, the
    environment contract) run once in _run_variant_inner and are NOT
    repeated here. LEDGER_PATH is rebound to the spec's ledger only
    for the initialize_project_budget call and restored afterwards
    (the module binds it per task everywhere else, same pattern).
    """
    global LEDGER_PATH
    from h3_run_manifest import load_run_manifest, manifest_exists

    if manifest_exists(ROOT, run_id):
        try:
            _state = load_run_manifest(ROOT, run_id).get("task_state")
        except Exception:  # noqa: BLE001 - the refusal names the state when known
            _state = "unknown"
        raise RuntimeError(
            f"run_id {run_id} already exists (state {_state}); refusing to start a second run "
            f"with the same run id — a duplicate run would allocate a second paid GPU and re-run "
            f"inference. Use a new run id, or 'status'/'resume' to inspect or recover the existing run.")
    validate_comfy_workflow(args.workflow_api, spec)
    spec_ledger_path = ledger_path_for_task(ROOT, spec.task_id)
    prev_ledger_path = LEDGER_PATH
    try:
        LEDGER_PATH = spec_ledger_path
        ledger = initialize_project_budget(
            run_id,
            prior_unbilled_reserve_cu=getattr(
                args, "prior_unbilled_reserve_cu", PRIOR_TASK_UNBILLED_RESERVE_CU),
            authorize_new_task=getattr(args, "authorize_new_task", False),
            deadline_utc=parse_task_deadline(getattr(args, "task_deadline_utc", "")),
            project_budget_cu=getattr(args, "project_budget_cu", None),
            per_session_budget_cu=getattr(args, "per_session_budget_cu", None))
    finally:
        LEDGER_PATH = prev_ledger_path
    spec_args = argparse.Namespace(**vars(args))
    spec_args.production_task_id = spec.task_id
    spec_args.run_id = run_id
    spec_args._task_spec = spec
    _manifest_create(spec_args, ledger, spec)
    ref_dir = RUNS / run_id
    ref_dir.mkdir(parents=True, exist_ok=True)
    refs = _materialize_ref_images(spec, ref_dir)
    spec_args._ref_image_1_path = refs["ref_image_1"]
    spec_args._ref_image_2_path = refs["ref_image_2"]
    record({"event": "ref_images_materialised", "run_id": run_id,
            "ref_image_1": str(refs["ref_image_1"]),
            "ref_image_2": str(refs["ref_image_2"])})
    return {"args": spec_args, "ledger": ledger, "ledger_path": spec_ledger_path,
            "ref_image_1": refs["ref_image_1"], "ref_image_2": refs["ref_image_2"]}


def _run_variant_inner(args) -> dict:
    global _EXEC_LOG_DIR, LEDGER_PATH, PRODUCTION_TASK_ID
    # v0.4.0 M040-2: a batch is 1+ TaskSpecs under ONE GPU session.
    # _batch_specs (set by the deliver batch driver) or several
    # --task-spec paths select batch mode; otherwise this is the
    # historical single-spec run and the spec resolves exactly as
    # before. In batch mode --production-task-id names the BATCH
    # (queue/batch state, the session-level watchdog and lease);
    # each spec keeps its own task_id / ledger / RunManifest.
    batch_specs = getattr(args, "_batch_specs", None)
    if not batch_specs and getattr(args, "batch_spec", None):
        batch_specs = resolve_batch_specs(args)
    if not batch_specs and len(_task_spec_paths(args)) > 1:
        batch_specs = resolve_batch_specs(args)
    batch_mode = bool(batch_specs)
    if batch_mode:
        specs = list(batch_specs)
        spec = specs[0]
    else:
        specs = None
        spec = resolve_run_spec(args)
    variant = spec.output_prefix
    # Batch run ids, one per spec, fixed BEFORE any allocation: the
    # first spec takes the caller's --run-id when one was given (the
    # single-deliver initial_run_id rule); the rest are fresh.
    batch_run_ids: dict[str, str] = {}
    batch_state: dict | None = None
    if batch_mode:
        given_ids = dict(getattr(args, "_batch_run_ids", None) or {})
        for _i, _s in enumerate(specs):
            if _s.task_id in given_ids:
                batch_run_ids[_s.task_id] = given_ids[_s.task_id]
            elif _i == 0 and getattr(args, "run_id", ""):
                batch_run_ids[_s.task_id] = args.run_id
            else:
                batch_run_ids[_s.task_id] = _fresh_run_id()
        args._batch_run_ids = batch_run_ids
        args.run_id = batch_run_ids[spec.task_id]
        batch_state = _load_batch_state(args.production_task_id)
        if batch_state is None:
            # First attempt for this batch: lay the state down now so
            # every per-spec outcome below has somewhere durable to
            # land (a VM restart mid-batch resumes from this file).
            batch_state = _new_batch_state(args.production_task_id, specs)
            try:
                _save_batch_state(args.production_task_id, batch_state)
            except Exception:  # noqa: BLE001 - resume aid, never a gate
                pass
    # TASK-007: one run is one TaskSpec. --task-spec loads it; --variant
    # A|B maps through the fixture adapter. The naming token for every
    # output file is spec.output_prefix (the old "variant" label).
    # TASK-002 §5.2: the production task must be named explicitly. The
    # historical default h3-ab-20261111 is never reused silently: a new
    # RUN_ID without --production-task-id used to bind to the old task's
    # ledger. An explicit old id still continues that task (e.g. the B
    # re-run), but it must be typed out.
    if not getattr(args, "production_task_id", ""):
        raise RuntimeError("--production-task-id is required for run; the historical default is never reused silently")
    # Bind the module ledger to this run's task (main() does the same for
    # CLI runs; this keeps programmatic calls consistent too).
    PRODUCTION_TASK_ID = args.production_task_id
    LEDGER_PATH = ledger_path_for_task(ROOT, PRODUCTION_TASK_ID)
    if not all((args.execute, args.confirm_gpu, args.authorize_task_gpu, args.allow_g4, args.allow_a100_highmem)):
        raise RuntimeError("GPU blocked: require --execute --confirm-gpu --authorize-task-gpu --allow-g4 --allow-a100-highmem")
    # v0.4.0 M040-3: budgets are the explicitly authorised caps
    # (defaults 30.00/25.00 CU); they must match the task ledger's own
    # authorised record when one already exists.
    _validate_task_budgets(args, _read_task_ledger(args.production_task_id))
    if args.gpu_policy != "G4_THEN_A100_HIGHMEM":
        raise RuntimeError("gpu-policy must be G4_THEN_A100_HIGHMEM")
    if not args.comfy_ref or len(args.comfy_ref) < 7:
        raise RuntimeError("Pin ComfyUI commit hash or tag")
    # TASK-006 P0-B: the noninteractive download path is the default.
    # The mount path (interactive drivemount) remains only as an
    # explicit manual debug path; it keeps its old gates.
    drive_source = getattr(args, "drive_source", "download")
    if drive_source not in ("download", "mount"):
        raise ValueError("drive-source must be download or mount")
    if drive_source == "mount":
        if not args.drive_cache_dir.startswith("/content/drive/"):
            raise RuntimeError("Expected explicitly mounted Drive cache path under /content/drive")
        if not args.approve_interactive_drive_mount:
            raise RuntimeError("G4 blocked: --approve-interactive-drive-mount required")
    if not args.fresh_inference:
        raise RuntimeError("--fresh-inference required for a from-zero production run")
    # TASK-005 §8 (Issue #31): a run_id is the run's identity. A second
    # `run` with the same run_id would allocate a second paid GPU, re-run
    # inference, and collide with the first run's manifest stages (the
    # manifest is forward-only and terminal states refuse moves). Refuse
    # BEFORE any external call or ledger mutation; `status`/`resume` are
    # the paths to inspect or recover the existing run, and a retry uses
    # a fresh run_id. (A run that failed before allocation also needs a
    # fresh run_id — by design, since run_ids are cheap timestamps.)
    from h3_run_manifest import load_run_manifest, manifest_exists

    if not batch_mode:
        if manifest_exists(ROOT, args.run_id):
            try:
                _state = load_run_manifest(ROOT, args.run_id).get("task_state")
            except Exception:
                _state = "unknown"
            raise RuntimeError(
                f"run_id {args.run_id} already exists (state {_state}); refusing to start a second run "
                f"with the same run id — a duplicate run would allocate a second paid GPU and re-run "
                f"inference. Use a new run id, or 'status'/'resume' to inspect or recover the existing run.")
    validate_local(args.workflow_api, args.cache_manifest, spec)
    if not batch_mode:
        validate_comfy_workflow(args.workflow_api, spec)
    # Live Drive READY + same account, before any paid GPU.
    from drive_depot import drive_service, account_matches, verify_ready

    drive = drive_service()
    same_account = account_matches(drive, _COLAB_AUTH)
    if not same_account:
        raise RuntimeError("ACCOUNT_MISMATCH")
    verify_ready(drive, same_account, Path(args.cache_manifest))
    if batch_mode:
        # v0.4.0 M040-2: authorise EVERY spec before any GPU — its
        # own ledger, manifest and verified refs — so a deterministic
        # error in ANY spec refuses here, at 0 CU, never after the
        # session is already billing for the first spec.
        spec_ctx = {}
        for _s in specs:
            spec_ctx[_s.task_id] = _authorise_spec_run(
                args, _s, batch_run_ids[_s.task_id])
        ledger = spec_ctx[spec.task_id]["ledger"]
        args._ref_image_1_path = spec_ctx[spec.task_id]["ref_image_1"]
        args._ref_image_2_path = spec_ctx[spec.task_id]["ref_image_2"]
        # _run_bootstrap reads args._task_spec for the cold-started
        # spec (single-spec callers get it from resolve_run_spec);
        # the batch prologue is the only place that can set it.
        args._task_spec = spec
    else:
        ledger = initialize_project_budget(args.run_id,
                                           prior_unbilled_reserve_cu=getattr(args, "prior_unbilled_reserve_cu",
                                                                             PRIOR_TASK_UNBILLED_RESERVE_CU),
                                           authorize_new_task=getattr(args, "authorize_new_task", False),
                                           deadline_utc=parse_task_deadline(
                                               getattr(args, "task_deadline_utc", "")),
                                           project_budget_cu=getattr(args, "project_budget_cu", None),
                                           per_session_budget_cu=getattr(args, "per_session_budget_cu", None))
        # Durable run manifest (TASK-005 §4.1): the task is authorised here,
        # so the persistent record starts now and survives a controller restart.
        _manifest_create(args, ledger, spec)
        # TASK-007: materialise the spec's reference images BEFORE any GPU
        # exists — a missing file or a SHA-256 mismatch refuses here, at
        # 0 CU, never after allocation. The bootstrap uploads these files.
        _ref_dir = RUNS / args.run_id
        _ref_dir.mkdir(parents=True, exist_ok=True)
        _refs = _materialize_ref_images(spec, _ref_dir)
        args._ref_image_1_path = _refs["ref_image_1"]
        args._ref_image_2_path = _refs["ref_image_2"]
        record({"event": "ref_images_materialised", "run_id": args.run_id,
                "ref_image_1": str(_refs["ref_image_1"]),
                "ref_image_2": str(_refs["ref_image_2"])})
    # Environment contract (TASK-005 §6, Issue #29): the pinned CLI
    # (0.7.5 + both production patches), ffmpeg/ffprobe and the allowed
    # Python versions must match the checked-in manifest BEFORE any live
    # session interaction or allocation. Nothing is allocated yet, so a
    # mismatch here is a clean refusal, not an orphan.
    verify_environment()
    pre = inspect()
    if pre["cu_balance"] is None:
        raise RuntimeError("Cannot parse CU balance; abort")
    # v0.3.0 M4: warm-pool reuse is allowed ONLY when every active
    # session in pre["sessions"] is our own valid warm-idle lease. Any
    # foreign or non-warm-owned active session fails closed immediately.
    run_dir = RUNS / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    warm_claim = None
    pre_sessions = pre.get("sessions") or []
    if pre_sessions:
        owned_warm_ids: set[str] = set()
        if drive_source == "download":
            try:
                from h3_gpu_lease_registry import current_owner_id

                reg = _lease_registry()
                if hasattr(reg, "find_warm_leases") and reg.find_warm_leases():
                    owner = current_owner_id(_COLAB_AUTH)
                    owned_warm_ids = {
                        l["session_id"]
                        for l in reg.find_warm_leases(owner_id=owner)
                        if l.get("session_id")
                    }
            except Exception:  # noqa: BLE001 - fail closed on any registry/owner error
                owned_warm_ids = set()

        def _pre_sess_name(s) -> str:
            return s.get("name", "") if isinstance(s, dict) else str(s)

        if any(_pre_sess_name(s) not in owned_warm_ids for s in pre_sessions):
            ensure_no_foreign_sessions(pre)
        if drive_source == "download":
            warm_claim = _try_claim_warm_session(args, spec, ledger, run_dir, pre, start)
        if warm_claim is None:
            # Warm claim declined (budget >= 25 CU, manifest mismatch, or
            # unhealthy :8188): never allocate a 2nd GPU while an active
            # session is still running.
            ensure_no_foreign_sessions(pre)
    else:
        ensure_no_foreign_sessions(pre)

    if warm_claim is None:
        # Watchdog reconciliation: any managed session still active blocks a
        # new allocation. An unconfirmable leftover is a hard stop, never a
        # reason to run a second GPU in parallel — and never a reason to stop
        # a session that is not one of ours.
        from h3_session_watchdog import reconcile_on_startup

        rec = reconcile_on_startup(_COLAB_AUTH)
        if rec.get("managed_active_sessions"):
            detail = rec.get("managed_active_detail") or [
                {"session_id": s} for s in rec["managed_active_sessions"]]
            lines = []
            for d in detail:
                est = d.get("unbilled_estimate_cu")
                # TASK-006 P1-B: name an allocating record explicitly — its
                # controller died mid-allocation, so the operator stops it
                # or resumes its run; it is never silently adopted.
                allocating = " [ALLOCATING — controller died mid-allocation]" \
                    if d.get("allocating") else ""
                lines.append(
                    f"{d.get('session_id')} (run {d.get('run_id')}, task {d.get('production_task_id')}, "
                    f"deadline {d.get('deadline_utc')}, unbilled estimate "
                    f"{est if est is not None else 'unconfirmable'} CU){allocating}")
            raise RuntimeError(
                "CRITICAL_ORPHAN_GPU_SESSION: managed GPU session(s) still active; refusing to allocate "
                "another GPU in parallel. Stop them first (never stop non-project sessions): "
                + "; ".join(lines))
    if drive_source == "mount":
        probe = run_cli(['drivemount', '--help'], timeout=20, check=False)
        if probe["returncode"] != 0:
            raise RuntimeError("Official Colab drivemount unavailable")
        if not sys.stdin.isatty():
            raise RuntimeError("Official drivemount requires interactive terminal; no TTY, abort BEFORE GPU allocation")
    elif warm_claim is None:
        # Noninteractive path: prove the download chain (mint + metadata
        # read with the minted token) BEFORE any paid GPU exists.
        verify_drive_download_preflight(args)

    # From here on, every remote exec result is persisted to this run dir.
    _EXEC_LOG_DIR = run_dir
    out_dir = OUTPUT_ROOT / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    session = None
    created = False
    allocation_attempted = False
    stop_ok = False
    watchdog_proc = None
    # TASK-003 (Issue #18): the production result and the stop result are
    # separate names. The old code reused `result` for both, so the outer
    # finally overwrote the production dict (run_id, video) with the stop
    # dict and the delivery call below raised KeyError on the success path.
    production_result = None
    stop_result = None
    gpu_info = None
    chosen_key = None
    attempts = []
    # v0.4.0 M040-2: per-spec outcomes for a batch attempt (single-spec
    # runs leave this empty and use production_result as before).
    batch_results: list[dict] = []
    batch_deterministic_error: Exception | None = None
    # v0.4.2 M042-1: per-run exception context for the batch loop's
    # inner except — the outer finally must not rely only on
    # sys.exc_info(), which the handled inner exception clears.
    last_spec_exc: dict[str, BaseException] = {}
    # v0.4.3 M043-1: deadline base for spec 0 — the instant its
    # budget_sec was computed (wave start cold; claim completion warm).
    spec0_deadline_base = None
    warm_pooled = False
    warm_expires_at_utc = None
    session_started_at_utc = None
    session_budget_deadline_utc = None
    live_rate_observed = None
    # v0.4.2 M042-3: True while the session deadline still rests on
    # the conservative rate-ceiling fallback (billing table not yet
    # ticked) — the first real positive rate refreshes it.
    live_rate_lagging = False
    deadline_ctx: dict | None = None
    session_spent_prior_cu = 0.0
    session_spent_start = float(ledger.get("max_observed_spent_cu", 0.0))
    try:
        if warm_claim is not None:
            session = warm_claim["session"]
            chosen_key = warm_claim["gpu_model"]
            args._gpu_model = chosen_key
            args._session_spent_cu = float(warm_claim.get("session_spent_cu") or 0.0)
            created = True
            allocation_attempted = True
            session_started_at_utc = warm_claim["started_at_utc"]
            session_budget_deadline_utc = warm_claim["deadline_utc"]
            live_rate_observed = warm_claim["rate_cu_h"]
            # v0.4.2 M042-3: a warm claim without a real positive rate
            # is lagging the same way a fresh allocation is.
            live_rate_lagging = not (
                live_rate_observed is not None
                and float(live_rate_observed) > 0)
            session_spent_prior_cu = float(warm_claim.get("session_spent_cu") or 0.0)
            budget_sec = int(warm_claim["budget_sec"])
            gpu_info = {"gpu": chosen_key, "warm_reused": True}
            # TASK-HOTFIX-016 P0-B: a claimed warm session is a live GPU
            # the run now owns; its identity must land in the manifest
            # before the run proceeds (same strict contract as the cold
            # post-allocation write below).
            # The verified stage is recorded here too: last_verified_stage
            # is the allocation evidence _attempts_used reads, and it was
            # never set to GPU_ALLOCATED anywhere before (2026-12-05).
            _manifest_update_strict(args.run_id, task_state="GPU_ALLOCATED",
                                    session_id=session, session_state="ACTIVE",
                                    last_verified_stage="GPU_ALLOCATED")
            # v0.4.0 M040-1: the in-flight session cutoff is recorded
            # on the ledger as its own field, distinct from the queue
            # cutoff (queue_deadline_utc) and the task metric deadline
            # (deadline_utc). Set in memory too: later reconcile_budget
            # calls persist the in-memory ledger dict.
            ledger["session_deadline_utc"] = warm_claim["deadline_utc"]
            _record_queue_deadlines_in_ledger(
                args.production_task_id,
                session_deadline_utc=warm_claim["deadline_utc"])
        # Allocation loop (v0.3.0 M1): outer elastic backoff rounds
        # wrapping the inner GPU_ATTEMPT_PLAN = (G4, G4 retry,
        # A100_HIGH_MEM). Capacity failures exhaust the inner plan, then
        # back off (15s / 45s / 90s ±20%) before the next round; fatal,
        # quota and unknown errors fail fast with no retry. Transport
        # errors retry the same G4 once and never trigger A100 fallback.
        # v0.3.2 R6: a CAPACITY_TRANSIENT (503) on the FIRST G4 attempt
        # fast-forwards within the round straight to A100_HIGH_MEM —
        # the second G4 attempt is skipped, never spent on the same
        # empty pool. Round-level backoff and the total round count
        # are unchanged.
        # (Skipped entirely when a warm session was claimed: the loop
        # below runs zero rounds, and the guard after it is warm-aware.)
        # Empty POSTs carry data=b'{}' via the vendored CLI patch (see
        # cli_post_body_patch_present / V3_CLI_PROXY_PATCH.md); without it
        # the egress proxy strips Content-Length: 0 and Google returns 411.
        # TASK-006 P1-B: the pre-registration deadline uses the highest
        # max rate across GPU choices (most conservative = shortest wall
        # time). The session name is known locally before the CLI `new`
        # call, so the managed record and the lease are written BEFORE
        # the call — a controller death in the allocation window leaves
        # a record reconcile can resolve, not an invisible billing GPU.
        # The post-probe update replaces this deadline with the
        # budget-derived value at the actual live rate.
        allocation_rounds = 0 if warm_claim is not None else resolve_allocation_rounds(args)
        # v0.4.0 M040-1: the queue deadline for this run (deliver
        # passes its resolved absolute deadline through the attempt
        # args; a raw run resolves its own explicit timeout/deadline).
        # Unlimited rounds without any queue bound would spin forever
        # on a raw run — refuse that instead of looping.
        queue_deadline_str = resolve_queue_deadline(args)
        if (allocation_rounds is None and queue_deadline_str is None
                and resolve_queue_timeout_hours(args) != 0.0):
            raise RuntimeError(
                "--allocation-rounds unlimited requires a queue bound: "
                "pass --queue-timeout-hours (0 = unbounded queue) or "
                "--queue-deadline-utc, or run under deliver")
        # Sleep injection for offline tests: args may carry sleep_fn /
        # jitter_fn (the fault-injection harness passes them); production
        # uses the module-level sleep_fn (time.sleep) and random jitter.
        _sleep = getattr(args, "sleep_fn", None) or sleep_fn
        _jitter = getattr(args, "jitter_fn", None)
        alloc_started_utc = datetime.datetime.now(datetime.timezone.utc)
        pre_max_rate = max(c["max_rate_cu_h"] for c in GPU_CHOICES.values())
        pre_deadline = (alloc_started_utc
                        + datetime.timedelta(
                            seconds=initial_session_wall_seconds(
                                pre_max_rate,
                                getattr(args, "per_session_budget_cu", None))))
        explicit_deadline = parse_task_deadline(getattr(args, "task_deadline_utc", "") or "")
        ledger_deadline = ledger.get("deadline_utc") if isinstance(ledger, dict) else None
        effective_deadline = explicit_deadline
        if effective_deadline is None and ledger_deadline:
            try:
                ledger_dt = datetime.datetime.strptime(
                    str(ledger_deadline), "%Y-%m-%dT%H:%M:%SZ"
                ).replace(tzinfo=datetime.timezone.utc)
                if ledger_dt <= alloc_started_utc:
                    record({
                        "event": "stale_ledger_deadline_ignored",
                        "run_id": args.run_id,
                        "stale_deadline_utc": ledger_deadline,
                    })
                else:
                    effective_deadline = ledger_deadline
            except ValueError:
                effective_deadline = None
        # v0.4.0 M040-1: a while loop, because unlimited rounds have no
        # range() bound — the loop ends on allocation, a fatal error,
        # or the queue-deadline backoff abort below.
        round_idx = 0
        while allocation_rounds is None or round_idx < allocation_rounds:
            round_last_retryable_err = None
            # v0.3.2 R6: set when attempt 0 fails with CAPACITY_TRANSIENT
            # (503 = G4 pool empty this round). Attempt 1 is then skipped
            # outright — a second G4 `new` would hit the same empty pool
            # in the same second — and the loop cuts straight to
            # A100_HIGH_MEM (attempt 2). Reset every round; the
            # three-step GPU_ATTEMPT_PLAN (G4, G4, A100_HIGH_MEM) is
            # unchanged, so a TRANSPORT_TRANSIENT at attempt 0 still
            # retries G4 at attempt 1 (see below).
            fast_forward_to_a100 = False
            for attempt in range(len(GPU_ATTEMPT_PLAN)):
                if attempt == 1 and fast_forward_to_a100:
                    continue
                choice = choose_gpu_candidate(attempt)
                chosen_key = choice["key"]
                session = allocate_managed_session(choice, args.run_id)
                allocation_attempted = True
                record({"event": "allocation_attempt", "session": session, "gpu": chosen_key, "variant": variant, "run_id": args.run_id,
                        "round": round_idx + 1, "total_rounds": (allocation_rounds
                                                                 if allocation_rounds is not None else "unlimited")})
                # TASK-006 P1-B: pre-register the session as `allocating`
                # and the lease as non-final BEFORE the CLI `new` call.
                # A lease-registration failure here raises before any GPU
                # exists; the outer finally stops nothing (the session was
                # never created) and the run fails closed.
                from h3_session_watchdog import record_session

                record_session(session, chosen_key, args.run_id, pre_deadline.isoformat(),
                               production_task_id=args.production_task_id, status="allocating")
                _register_gpu_lease(session, chosen_key, args.run_id,
                                    args.production_task_id, pre_deadline.isoformat(),
                                    args.per_session_budget_cu,
                                    max_wall_sec=args.max_wall_sec)
                # TASK-HOTFIX-016 P0-B: persist the session identity
                # BEFORE `colab new` runs. If the controller dies during
                # the allocation call, the manifest still names the
                # session, so the recovered controller can find it in the
                # registries instead of refusing the run as untraceable.
                # A failed write refuses the GPU: no session may exist
                # without a recorded identity. This is a pre-registration
                # (ALLOCATING), not an allocation: task_state stays
                # TASK_AUTHORIZED and session_state stays UNKNOWN until
                # the server confirms the session.
                _manifest_update_strict(args.run_id, session_id=session)
                from h3_run_manifest import record_audit_event

                record_audit_event(ROOT, args.run_id, "SESSION_PRE_REGISTERED",
                                   {"session": session, "gpu": chosen_key,
                                    "round": round_idx + 1})
                try:
                    cmd = allocation_command(session, chosen_key, allow_g4=args.allow_g4, allow_a100_highmem=args.allow_a100_highmem)
                    # 420s: with the POST-body patch a G4 503 is retried inside
                    # the CLI (up to 3 retries, 30s each + 10/20/40s backoff).
                    alloc_attempt_started = time.monotonic()
                    run_cli(cmd, timeout=420)
                except Exception as e:
                    # v0.4.0 M040-3 (REQ-04): full structured evidence
                    # (HTTP status / exit code / endpoint / GPU / full
                    # desensitised stdout+stderr / elapsed) — never
                    # just a 500-char truncation.
                    failure = _allocation_failure_record(
                        e, gpu_model=chosen_key, endpoint="/tun/m/assign",
                        command=cmd, started_at=alloc_attempt_started)
                    attempts.append({"session": session, "gpu": chosen_key, "round": round_idx + 1,
                                     "status": "allocation_failed", "error": str(e)[:500],
                                     "http_status": failure["http_status"],
                                     "returncode": failure["returncode"]})
                    # Reconcile late allocation before deciding on fallback.
                    _sleep(5)
                    try:
                        live_sessions = inspect()["sessions"]
                        if any(s["name"] == session for s in live_sessions):
                            raise RuntimeError(f"Late allocation appeared for {session} after a failed `new`; stop it and abort")
                        # Confirmed no live session was created for this
                        # failed attempt: mark its pre-registered lease
                        # and allocating watchdog record stopped so it
                        # never lingers as phantom `not_yet_due` in the
                        # LeaseRegistry.
                        _confirm_gpu_lease_stopped(session)
                        try:
                            from h3_session_watchdog import mark_session_stopped

                            # TASK-HOTFIX-016 P0-B: the live-list check
                            # above IS the confirmed verdict (no session
                            # with this name exists), so the confirmed
                            # state argument is "STOPPED". The old call
                            # passed no state at all, which raised
                            # ValueError inside mark_session_stopped and
                            # was swallowed here — the allocating record
                            # was never marked stopped.
                            mark_session_stopped(session, "STOPPED")
                        except Exception:
                            pass
                    except RuntimeError:
                        raise
                    except Exception:
                        pass
                    err_class = classify_allocation_failure(failure)
                    if err_class == "AUTH_FATAL":
                        # v0.4.0 M040-3 (REQ-04): a single 401/403 is
                        # not proof of a dead credential. Refresh the
                        # token and probe the live credential once: a
                        # working credential means a proxy transient /
                        # edge token race (AUTH_TRANSIENT — back off
                        # and keep grabbing cards); only a confirmed
                        # dead credential kills the queued task.
                        probe = _probe_credentials_after_auth_error()
                        record({"event": "allocation_auth_probe",
                                "session": session, "gpu": chosen_key,
                                "run_id": args.run_id, "round": round_idx + 1,
                                "verdict": probe["verdict"],
                                "detail": probe["detail"]})
                        if probe["verdict"] == "valid":
                            err_class = "AUTH_TRANSIENT"
                        else:
                            _record_allocation_failure(
                                args.run_id, session, chosen_key,
                                round_idx + 1, failure, err_class)
                            raise RuntimeError(
                                f"GPU allocation failed ({chosen_key}, AUTH_FATAL, "
                                f"credential {probe['verdict']}: {probe['detail']}): "
                                f"{str(e)[:500]}; no fallback unless capacity failure"
                            )
                    # TASK-HOTFIX-016 §5.1: the error class and message
                    # are durable evidence, not just an in-memory
                    # `attempts` entry — the G4 failures in the E2E run
                    # left no error text anywhere. Never infer a cause
                    # from the class alone; the class is only the
                    # recorded classification of the observed error.
                    _record_allocation_failure(
                        args.run_id, session, chosen_key, round_idx + 1,
                        failure, err_class)
                    if err_class in ("AUTH_FATAL", "QUOTA_EXCEEDED", "UNKNOWN_FATAL"):
                        raise RuntimeError(
                            f"GPU allocation failed ({chosen_key}, {err_class}): {str(e)[:500]}; no fallback unless capacity failure"
                        )
                    if err_class in ("CAPACITY_TRANSIENT", "AUTH_TRANSIENT"):
                        round_last_retryable_err = (err_class, str(e))
                        if attempt == 0:
                            # v0.3.2 R6: first G4 attempt hit an empty
                            # pool (503), or a transient 401/403 whose
                            # live credential probe passed (AUTH_TRANSIENT).
                            # Do not spend attempt 1 on a second G4 `new`
                            # in the same round — cut straight to
                            # A100_HIGH_MEM (attempt 2). Round-level
                            # backoff (M1) is untouched: only the
                            # intra-round G4 retry is skipped.
                            fast_forward_to_a100 = True
                            ff_payload = {
                                "session": session, "gpu": chosen_key,
                                "skipped_gpu": "G4",
                                "next_gpu": "A100_HIGH_MEM",
                                "round": round_idx + 1,
                                "error_class": err_class,
                                "error": str(e)[:300],
                            }
                            record({"event": "GPU_ALLOCATION_CAPACITY_FAST_FORWARD",
                                    "run_id": args.run_id, **ff_payload})
                            try:
                                from h3_run_manifest import record_audit_event

                                record_audit_event(ROOT, args.run_id, "GPU_ALLOCATION_CAPACITY_FAST_FORWARD", ff_payload)
                            except Exception:
                                pass
                            continue
                        if attempt < len(GPU_ATTEMPT_PLAN) - 1:
                            continue
                        break  # inner round exhausted on a retryable class
                    # TRANSPORT_TRANSIENT: retry the SAME GPU once
                    # (attempt 0 -> 1, both G4). Never fall back to A100.
                    if err_class == "TRANSPORT_TRANSIENT" and chosen_key == "G4" and attempt == 0:
                        record({"event": "allocation_transport_retry", "session": session, "gpu": chosen_key, "error": str(e)[:300]})
                        continue
                    raise RuntimeError(f"GPU allocation failed ({chosen_key}): {str(e)[:500]}; no fallback unless capacity failure")
                created = True
                record({"event": "allocated", "session": session, "gpu": chosen_key,
                        "round": round_idx + 1})
                # TASK-HOTFIX-016 P0-B: the post-allocation manifest move
                # is strict — a `colab new` that succeeded but whose
                # identity never landed must fail the run, not proceed as
                # if the session were recorded (the pre-allocation write
                # above already recorded it; this move confirms it).
                # Record the verified stage as well: last_verified_stage
                # is the allocation evidence _attempts_used reads, and it
                # was never set to GPU_ALLOCATED anywhere before
                # (2026-12-05). Without it a run that allocated a GPU
                # and then failed before MODELS_READY left no stage
                # evidence and would not count as a GPU attempt.
                _manifest_update_strict(args.run_id, task_state="GPU_ALLOCATED",
                                        session_id=session, session_state="ACTIVE",
                                        last_verified_stage="GPU_ALLOCATED")
                break
            if created:
                break
            # v0.4.0 M040-1: unlimited rounds (allocation_rounds None)
            # keep going until the queue deadline ends the backoff
            # below; bounded rounds stop after the last round.
            if round_last_retryable_err is not None and (
                    allocation_rounds is None
                    or round_idx + 1 < allocation_rounds):
                err_class, err_msg = round_last_retryable_err
                delay = compute_backoff_delay(round_idx, jitter_fn=_jitter)
                if queue_deadline_str is not None:
                    # Queueing: the backoff aborts only when sleeping
                    # past the QUEUE deadline — the task (metric)
                    # deadline never aborts a queued allocation
                    # (REQ-02). No 2700 s margin: the queue deadline
                    # IS the cutoff.
                    queue_dt = datetime.datetime.strptime(
                        queue_deadline_str, "%Y-%m-%dT%H:%M:%SZ"
                    ).replace(tzinfo=datetime.timezone.utc)
                    now_dt = datetime.datetime.now(datetime.timezone.utc)
                    if (queue_dt - now_dt).total_seconds() - delay < 0:
                        raise RuntimeError(
                            f"GPU allocation backoff aborted before round {round_idx + 2}: "
                            f"queue deadline {queue_deadline_str} reached"
                        )
                elif effective_deadline:
                    deadline_dt = datetime.datetime.strptime(
                        effective_deadline, "%Y-%m-%dT%H:%M:%SZ"
                    ).replace(tzinfo=datetime.timezone.utc)
                    now_dt = datetime.datetime.now(datetime.timezone.utc)
                    if (deadline_dt - now_dt).total_seconds() - delay < MIN_ATTEMPT_WALL_SEC + DEADLINE_MARGIN_SEC:
                        raise RuntimeError(
                            f"GPU allocation backoff aborted before round {round_idx + 2}: "
                            f"task deadline {effective_deadline} too close"
                        )
                backoff_payload = {
                    "round": round_idx + 1,
                    "total_rounds": (allocation_rounds
                                     if allocation_rounds is not None else "unlimited"),
                    "sleep_sec": round(delay, 2),
                    "error_class": err_class,
                    "last_gpu": chosen_key,
                }
                record({"event": "GPU_ALLOCATION_BACKOFF", "run_id": args.run_id, **backoff_payload})
                try:
                    from h3_run_manifest import record_audit_event

                    record_audit_event(ROOT, args.run_id, "GPU_ALLOCATION_BACKOFF", backoff_payload)
                except Exception:
                    pass
                _sleep(delay)
                round_idx += 1
                continue
            if round_last_retryable_err is not None:
                raise RuntimeError(
                    f"GPU allocation failed ({chosen_key}): {round_last_retryable_err[1][:500]}; "
                    f"exhausted {allocation_rounds if allocation_rounds is not None else 'unlimited'} round(s)"
                )
            # Defensive: no capacity error and no GPU — the inner loop
            # raises on every other failure path, so reaching here
            # means the round ended without a verdict; never spin on
            # the same round.
            raise RuntimeError("GPU allocation did not complete")
        if warm_claim is None and (not created or session is None):
            raise RuntimeError("GPU allocation did not complete")
        # TASK-006 P1-B: confirm the pre-registered record. The CLI
        # returned, so the session is live and billable from here; the
        # record moves allocating -> active. A missing record means the
        # managed file lost the session — fail closed instead of
        # proceeding with an unregistered GPU.
        from h3_session_watchdog import confirm_session_active

        session_rec = confirm_session_active(session)
        if session_rec is None:
            raise RuntimeError(
                f"pre-registered session record for {session} vanished; "
                "refusing to proceed with an unregistered GPU")
        if warm_claim is None:
            # Cold path: the session's true start comes from the
            # pre-registered record. (Warm path: the claim already
            # carries the original start, which the arm tail needs
            # for the 14400 s lifetime cap.)
            session_started_at_utc = session_rec.get("started_at_utc")
        # Watchdog record + background watcher. The pre-registration
        # deadline (most conservative, from the highest max rate) stands
        # until the GPU probe below, when it is replaced with the
        # budget-derived value from allowed_runtime_seconds() using the
        # actual live rate. No fixed 3600 s cutoff anymore.
        # Fail-closed watchdog startup (TASK-002 §6.1): the watcher must
        # prove it is alive, holding this session's record, and bound to
        # this task before any inference. On any startup failure the
        # exception propagates to the outer finally, which stops and
        # verifies the just-created GPU session.
        ready_path = run_dir / f"watchdog_{variant}_ready.json"
        watchdog_proc = None
        try:
            # v0.4.0 M040-2 (REQ-06): _start_watchdog retries the
            # readiness probe once in place before giving up — the
            # DUAL run lost a healthy warm session on the first probe
            # failure with no retry.
            watchdog_proc = _start_watchdog(args, session, run_dir, variant)
        except Exception as e:  # noqa: BLE001
            record({"event": "watchdog_start_failed", "session": session, "error": str(e)[:300]})
            if warm_claim is not None:
                # v0.4.0 M040-1: a warm-pool claim whose handover failed
                # before the local watchdog became ready never executed
                # — the durable marker excludes the run from
                # _attempts_used (the session was already counted under
                # the run that first obtained it). A cold run failing
                # here keeps counting: its GPU was obtained and billed.
                try:
                    from h3_run_manifest import record_audit_event

                    record_audit_event(ROOT, args.run_id, "WARM_HANDOVER_FAILED",
                                       {"session": session, "error": str(e)[:300]})
                except Exception:  # noqa: BLE001 - marker is evidence, not a gate
                    pass
                record({"event": "warm_handover_failed", "session": session,
                        "run_id": args.run_id, "error": str(e)[:300]})
            if watchdog_proc is not None:
                try:
                    if watchdog_proc.poll() is None:
                        watchdog_proc.terminate()
                except Exception:  # noqa: BLE001 - already failing; do not mask it
                    pass
            if isinstance(e, RuntimeError) and str(e).startswith("WATCHDOG_NOT_RUNNING"):
                raise
            raise RuntimeError(f"WATCHDOG_NOT_RUNNING: watchdog failed to start: {e}") from e
        try:
            if warm_claim is None:
                # GPU hardware probe before any expensive work.
                gpu_info = probe_actual_gpu(session, chosen_key)
                args._gpu_model = chosen_key
                record({"event": "gpu_probed", "session": session, **gpu_info})
                live = _inspect_live(args.run_id)
                if live["rate"] is not None and float(live["rate"]) > args.max_rate_cu_h:
                    raise RuntimeError(
                        f"Excessive live CU/hr rate: {live['rate']} > "
                        f"{args.max_rate_cu_h} CU/h")
                if live["rate"] is None or float(live["rate"]) <= 0:
                    # v0.4.0 M040-3: a freshly allocated GPU's Google
                    # billing table has not ticked yet — rate 0/None is
                    # the normal just-allocated state, not a bad card.
                    # Budget at the GPU's conservative ceiling
                    # (choice max_rate_cu_h, 14.0 CU/h) and log it;
                    # later polls read the real positive rate and the
                    # watchdog enforces the real burn from then on
                    # (should_stop re-reads the live rate every poll),
                    # so the ceiling only bounds the initial wall.
                    # v0.4.2 M042-3: that ceiling also sets the initial
                    # watchdog deadline too early (~2h05m) — the first
                    # real positive rate refreshes it (see
                    # _maybe_refresh_session_deadline).
                    effective_rate = float(choice["max_rate_cu_h"])
                    live_rate_lagging = True
                    record({"event": "live_rate_lagging",
                            "session": session, "gpu": chosen_key,
                            "run_id": args.run_id,
                            "live_rate": live["rate"],
                            "fallback_rate_cu_h": effective_rate,
                            "detail": "billing table not yet ticked after allocation; "
                                      "budgeting at the GPU rate ceiling until a real rate is read"})
                else:
                    effective_rate = float(live["rate"])
                    live_rate_lagging = False
                live_rate_observed = effective_rate
                # Reconcile ledger with the live balance after allocation.
                # v0.4.2 M042-4.3: in batch mode `ledger` is spec 0's own
                # ledger — reconcile it against spec 0's ledger path,
                # never the batch id's global LEDGER_PATH (which used to
                # create a fake batch ledger file mis-writing
                # production_task_id as spec 0).
                _ledger_path = spec_ctx[spec.task_id]["ledger_path"] \
                    if batch_mode else LEDGER_PATH
                ledger = reconcile_budget(ledger, live["cu_balance"], _ledger_path)
                # Unbilled-session estimate: the posted balance lags the real
                # burn, so gate on the effective balance too (item 7). At this
                # point only ~1-2 min have elapsed, so the estimate is small;
                # the watchdog applies the same estimate on every poll.
                unbilled = estimate_unbilled_cu(session_rec.get("started_at_utc"), effective_rate)
                record({"event": "unbilled_estimate", "session": session, "unbilled_cu": unbilled,
                        "rate_cu_h": effective_rate, "posted_balance_cu": live["cu_balance"]})
                budget_sec = allowed_runtime_seconds(effective_rate, live["cu_balance"], ledger,
                                                     session_spent_cu=unbilled, unbilled_cu=unbilled)
                budget_sec = min(budget_sec, args.max_wall_sec)
                if budget_sec < 300:
                    raise RuntimeError("Budget cannot cover minimal task + cleanup reserve")
                # Replace the conservative initial watchdog deadline with the
                # budget-derived wall time at the actual live rate.
                from h3_session_watchdog import update_session_deadline

                new_deadline = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=budget_sec)
                session_budget_deadline_utc = new_deadline.isoformat()
                update_session_deadline(session, session_budget_deadline_utc)
                # TASK-006 P0-C: finalise the lease deadline for the backup
                # executor (fail-closed since TASK-007: a local write failure
                # raises into the outer finally, which stops the session;
                # only a Drive mirror failure degrades to a warning).
                _update_gpu_lease_deadline(session, session_budget_deadline_utc)
                # v0.4.0 M040-1: the in-flight session cutoff on the
                # ledger, distinct from the queue cutoff and the task
                # metric deadline (see the warm-claim write above).
                ledger["session_deadline_utc"] = session_budget_deadline_utc
                _record_queue_deadlines_in_ledger(
                    args.production_task_id,
                    session_deadline_utc=session_budget_deadline_utc)
                record({"event": "watchdog_deadline_updated", "session": session,
                        "budget_sec": budget_sec, "rate_cu_h": effective_rate,
                        "deadline_utc": session_budget_deadline_utc})
                # v0.4.2 M042-4.1: spec 0's remote task.json keeps the
                # resident ComfyUI + VRAM weights when more specs
                # follow on this session (max(user TTL, 300)); the last
                # spec strictly keeps the user value.
                if batch_mode:
                    args._batch_keep_warm_ttl_sec = _batch_keep_warm_ttl_for_spec(
                        args, 0, len(specs))
                # TASK-006 P1-B: the bootstrap sequence lives in
                # _run_bootstrap (durable per-step state, resumable).
                boot = _run_bootstrap(args, session, run_dir, budget_sec,
                                    effective_rate, start)
            else:
                # Warm reuse: no probe, no bootstrap — the health probe
                # already proved the resident ComfyUI, and the models are
                # in the NVMe store. Dispatch the light Stage-2 bundle.
                if batch_mode:
                    args._batch_keep_warm_ttl_sec = _batch_keep_warm_ttl_for_spec(
                        args, 0, len(specs))
                # v0.4.3 M043-1: budget_sec was computed at claim
                # time; the base is now, not the wave start, so claim
                # probing time is not deducted a second time.
                spec0_deadline_base = time.monotonic()
                boot = _dispatch_warm_stage2(args, session, spec, run_dir, budget_sec,
                                             live_rate_observed, spec0_deadline_base)
            # v0.4.2 M042-3: the deadline-refresh context, shared with
            # _execute_spec_on_session (single-spec tail) and the batch
            # _idx >= 1 recalc — the first real positive rate refreshes
            # the lagging initial deadline.
            deadline_ctx = {
                "session": session,
                "args": args,
                "ledger": ledger,
                "ledger_path": (spec_ctx[spec.task_id]["ledger_path"]
                                if batch_mode else LEDGER_PATH),
                "session_started_at_utc": session_started_at_utc,
                "current_deadline_utc": session_budget_deadline_utc,
                "lagging": bool(live_rate_lagging),
                "refreshed": False,
            }
            args._deadline_refresh_ctx = deadline_ctx
            if batch_mode:
                # v0.4.0 M040-2: same-session multi-spec execution.
                # Spec 0 already cold-started (or warm-claimed) this
                # session; every later spec is injected through the
                # warm stage-2 dispatch — same session, same ComfyUI,
                # same watchdog, no re-bootstrap. Each spec archives
                # inline (local -> Drive, no GPU work) before the
                # next one starts, so a later failure never loses an
                # earlier spec's delivery. A spec that fails
                # transiently stays pending (retryable on a later
                # attempt); a deterministic failure stops the loop
                # and is raised after it, so the driver stops the
                # batch instead of burning another GPU on it.
                _session_spent_cu = float(session_spent_prior_cu or 0.0)
                for _idx, _spec_i in enumerate(specs):
                    _run_id_i = batch_run_ids[_spec_i.task_id]
                    _ctx_i = spec_ctx[_spec_i.task_id]
                    _spec_args_i = _ctx_i["args"]
                    _ledger_i = _ctx_i["ledger"]
                    _ledger_path_i = _ctx_i["ledger_path"]
                    _run_dir_i = RUNS / _run_id_i
                    _run_dir_i.mkdir(parents=True, exist_ok=True)
                    # v0.4.2 M042-4.3: live balance before this spec, for
                    # the per-spec session-increment observation
                    # (spec_observed_delta_cu) on completion.
                    _balance_before_i = None
                    # The outer finally's terminal manifest update
                    # and the warm-pool arm tail read args.run_id /
                    # variant: advance them to the spec now executing.
                    args.run_id = _run_id_i
                    variant = _spec_i.output_prefix
                    # Every spec's manifest must name the shared
                    # session (v0.4.0 M040-2): the allocation loop
                    # above pre-registered only spec 0's run_id, and
                    # resume / _promote_batch_completed find a spec's
                    # session through its own manifest. Best-effort
                    # (the session is already live for the batch), so
                    # a failed write is recorded, never fatal.
                    _manifest_update(_run_id_i, session_id=session,
                                     session_state="ACTIVE")
                    if _idx == 0:
                        _boot_i = boot
                        _budget_i = budget_sec
                        _deadline_base = spec0_deadline_base or start
                        _rate_i = float(live_rate_observed or 0.0) or float(
                            getattr(args, "max_rate_cu_h", 14.0))
                        _balance_before_i = pre.get("cu_balance")
                    else:
                        # Remaining physical lifetime decides whether
                        # this spec fits on THIS session at all.
                        _now_dt = datetime.datetime.now(datetime.timezone.utc)
                        _st_dt = _now_dt
                        if session_started_at_utc:
                            try:
                                _st_dt = datetime.datetime.fromisoformat(
                                    str(session_started_at_utc).replace("Z", "+00:00"))
                                if _st_dt.tzinfo is None:
                                    _st_dt = _st_dt.replace(tzinfo=datetime.timezone.utc)
                            except ValueError:
                                _st_dt = _now_dt
                        _age = max(0.0, (_now_dt - _st_dt).total_seconds())
                        _remaining = MAX_SESSION_SECONDS - _age
                        # v0.4.3 M043-1: admission is per GPU class +
                        # frame count (required_spec_wall_seconds),
                        # not the flat 1200 s warm minimum. The
                        # verdict waits until this spec's own ledger /
                        # headroom are known: a spec that cannot fit
                        # THIS session but can afford a fresh one is
                        # session_exhausted (0 attempts consumed);
                        # only a spec that cannot afford any session
                        # is failed/budget_insufficient.
                        _req_wall_sec = required_spec_wall_seconds(
                            _spec_i, chosen_key)
                        # Per-spec budget gate on this session: the
                        # 25 CU session cap binds every spec on it,
                        # each spec's own ledger binds that spec.
                        _live_i = _inspect_live(_run_id_i)
                        _rate_i = float(_live_i.get("rate") or 0.0) or float(
                            live_rate_observed or 0.0) or float(
                            getattr(args, "max_rate_cu_h", 14.0))
                        _balance_before_i = _live_i.get("cu_balance")
                        # v0.4.2 M042-3: entering subtask _idx >= 1 with
                        # the first real positive rate refreshes the
                        # lagging initial session deadline (watchdog +
                        # lease + ledger, synchronously).
                        if deadline_ctx is not None \
                                and _live_i.get("rate") is not None \
                                and float(_live_i.get("rate") or 0.0) > 0:
                            _new_dl = _maybe_refresh_session_deadline(
                                deadline_ctx,
                                live_rate=float(_live_i["rate"]),
                                live_balance_cu=_live_i.get("cu_balance"),
                                session_spent_cu=_session_spent_cu)
                            if _new_dl:
                                session_budget_deadline_utc = _new_dl
                        _need_cu = (_req_wall_sec / 3600.0 * _rate_i
                                    + CLEANUP_RESERVE_CU)
                        _remain_project = remaining_project_cu(_ledger_i)
                        # v0.4.0 M040-3: the per-session cap is the
                        # spec's own ledger record (default 25.00 CU).
                        _per_session_cap_i = float(
                            (_ledger_i or {}).get("per_session_budget_cu")
                            or PER_SESSION_BUDGET_CU)
                        _remain_session = max(0.0, _per_session_cap_i - _session_spent_cu)
                        try:
                            _headroom = (effective_balance_cu(
                                float(_live_i.get("cu_balance") or 0.0), 0.0)
                                - effective_hard_stop_cu(_ledger_i))
                        except Exception:  # noqa: BLE001 - uncomputable gate fails closed
                            _headroom = 0.0
                        if _remain_project < _need_cu or _headroom < _need_cu:
                            # Even a fresh session cannot run this
                            # spec: the only budget_insufficient case.
                            _r = {"task_id": _spec_i.task_id,
                                  "output_prefix": _spec_i.output_prefix,
                                  "run_id": _run_id_i,
                                  "status": "failed",
                                  "reason": f"budget_insufficient: own ledger remainder "
                                            f"{_remain_project:.2f} CU, live headroom "
                                            f"{_headroom:.2f} CU, need {_need_cu:.2f} CU "
                                            f"for {_req_wall_sec}s required wall"}
                            batch_results.append(_r)
                            _update_batch_state(args.production_task_id, _spec_i.task_id,
                                                "failed", _run_id_i)
                            record({"event": "batch_spec_failed",
                                    "batch_id": args.production_task_id, **_r})
                            continue
                        if _remaining < _req_wall_sec or _remain_session < _need_cu:
                            # Does not fit THIS session (lifetime or
                            # per-session cap) but affords a fresh
                            # one: roll the rest to a new card with
                            # zero failed-attempt consumption. Never
                            # start inference with a remainder that
                            # cannot finish the spec.
                            for _rest in specs[_idx:]:
                                _r = {"task_id": _rest.task_id,
                                      "output_prefix": _rest.output_prefix,
                                      "run_id": batch_run_ids[_rest.task_id],
                                      "status": "session_exhausted",
                                      "reason": f"session cannot fit spec: remaining lifetime "
                                                f"{_remaining:.0f}s, session budget left "
                                                f"{_remain_session:.2f} CU of "
                                                f"{_per_session_cap_i:.2f} CU/session cap; "
                                                f"required {_req_wall_sec}s / {_need_cu:.2f} CU "
                                                f"on {chosen_key}"}
                                batch_results.append(_r)
                                _update_batch_state(args.production_task_id, _rest.task_id,
                                                    "session_exhausted",
                                                    batch_run_ids[_rest.task_id])
                            break
                        try:
                            _budget_i = min(
                                allowed_runtime_seconds(
                                    _rate_i, _live_i["cu_balance"], _ledger_i,
                                    session_spent_cu=_session_spent_cu, unbilled_cu=0.0),
                                int(_remaining),
                                getattr(args, "max_wall_sec", MAX_SESSION_SECONDS))
                        except Exception as _e:  # noqa: BLE001 - session cap vs own ledger
                            if _remain_session < _need_cu:
                                for _rest in specs[_idx:]:
                                    _r = {"task_id": _rest.task_id,
                                          "output_prefix": _rest.output_prefix,
                                          "run_id": batch_run_ids[_rest.task_id],
                                          "status": "session_exhausted",
                                          "reason": f"session budget exhausted: {str(_e)[:200]}"}
                                    batch_results.append(_r)
                                    _update_batch_state(args.production_task_id, _rest.task_id,
                                                        "session_exhausted",
                                                        batch_run_ids[_rest.task_id])
                                break
                            _r = {"task_id": _spec_i.task_id,
                                  "output_prefix": _spec_i.output_prefix,
                                  "run_id": _run_id_i,
                                  "status": "failed",
                                  "reason": f"budget_insufficient: {str(_e)[:200]}"}
                            batch_results.append(_r)
                            _update_batch_state(args.production_task_id, _spec_i.task_id,
                                                "failed", _run_id_i)
                            record({"event": "batch_spec_failed",
                                    "batch_id": args.production_task_id, **_r})
                            continue
                        if _budget_i < _req_wall_sec:
                            # Session/lifetime-capped budget cannot
                            # hold this spec, but its own ledger and
                            # the account headroom (checked above)
                            # afford a fresh session: roll, do not
                            # start a doomed inference.
                            for _rest in specs[_idx:]:
                                _r = {"task_id": _rest.task_id,
                                      "output_prefix": _rest.output_prefix,
                                      "run_id": batch_run_ids[_rest.task_id],
                                      "status": "session_exhausted",
                                      "reason": f"allowed wall time {_budget_i}s < "
                                                f"{_req_wall_sec}s required for "
                                                f"{_spec_i.animation_frames} frames "
                                                f"on {chosen_key}; rolling to a fresh session"}
                                batch_results.append(_r)
                                _update_batch_state(args.production_task_id, _rest.task_id,
                                                    "session_exhausted",
                                                    batch_run_ids[_rest.task_id])
                            break
                        # v0.4.2 M042-4.1: an intermediate spec keeps
                        # the resident ComfyUI + VRAM weights (its
                        # task.json carries max(user TTL, 300)); the
                        # last spec strictly keeps the user value.
                        _spec_args_i._batch_keep_warm_ttl_sec = _batch_keep_warm_ttl_for_spec(
                            args, _idx, len(specs))
                        _spec_args_i._gpu_model = chosen_key
                        _spec_args_i._session_spent_cu = _session_spent_cu
                        # v0.4.3 M043-1 (double-deduction fix):
                        # _budget_i is already the REMAINING wall
                        # time after prior specs. The deadline base
                        # is taken BEFORE dispatch and passed in —
                        # never the wave `start`, which deducted
                        # queueing + prior inference a second time
                        # (345-frame Full: 3778 s -> 140 s timeout).
                        _deadline_base = time.monotonic()
                        _boot_i = _dispatch_warm_stage2(_spec_args_i, session, _spec_i,
                                                        _run_dir_i, _budget_i, _rate_i,
                                                        _deadline_base)
                    # v0.4.2 M042-3: hand the deadline-refresh context
                    # to the spec's execution (its tail reads the first
                    # real positive rate); v0.4.2 M042-1: the except
                    # below records the failure in last_spec_exc so the
                    # outer finally can name the real error.
                    _spec_args_i._deadline_refresh_ctx = deadline_ctx
                    try:
                        _result_i = _execute_spec_on_session(
                            _spec_args_i, _spec_i, session, _run_dir_i, _boot_i, _budget_i,
                            _deadline_base, _ledger_i, _ledger_path_i, gpu_info, attempts)
                    except Exception as _e:  # noqa: BLE001 - per-spec failure, not batch death
                        last_spec_exc[_run_id_i] = _e
                        _r = {"task_id": _spec_i.task_id,
                              "output_prefix": _spec_i.output_prefix,
                              "run_id": _run_id_i,
                              "status": "failed",
                              "reason": f"{type(_e).__name__}: {_e}"[:500]}
                        batch_results.append(_r)
                        record({"event": "batch_spec_failed",
                                "batch_id": args.production_task_id, **_r})
                        if _is_deterministic_error(_e):
                            _update_batch_state(args.production_task_id, _spec_i.task_id,
                                                "failed", _run_id_i)
                            batch_deterministic_error = _e
                            break
                        # Transient: keep the spec pending (retryable
                        # on a later attempt) and try the next spec on
                        # this still-live session.
                        continue
                    # Inline archive (local -> Drive, no GPU work)
                    # before the next spec is injected.
                    try:
                        _delivery_i = deliver_variant_to_drive_idempotent(
                            _spec_i.output_prefix, _run_id_i, _result_i["video"], spec=_spec_i)
                    except Exception as _e:  # noqa: BLE001 - video is durable locally
                        _manifest_update(_run_id_i, task_state="COMPLETED_AWAITING_ARCHIVE",
                                         last_error=str(_e)[:500])
                        _r = {"task_id": _spec_i.task_id,
                              "output_prefix": _spec_i.output_prefix,
                              "run_id": _run_id_i,
                              "status": "awaiting_archive",
                              "reason": f"archive_failed: {str(_e)[:300]}"}
                        batch_results.append(_r)
                        _update_batch_state(args.production_task_id, _spec_i.task_id,
                                            "awaiting_archive", _run_id_i)
                        record({"event": "batch_spec_awaiting_archive",
                                "batch_id": args.production_task_id, **_r})
                        continue
                    _result_i["delivery"] = _delivery_i
                    _manifest_update(_run_id_i, task_state="DRIVE_VERIFIED",
                                     last_verified_stage="DRIVE_VERIFIED",
                                     artifacts={"drive_file_id": _delivery_i.get("drive_file_id"),
                                                "drive_output_folder_id": _delivery_i.get("drive_output_folder_id"),
                                                "delivery_state": "DELIVERED"})
                    _r = {"task_id": _spec_i.task_id,
                          "output_prefix": _spec_i.output_prefix,
                          "run_id": _run_id_i,
                          "status": "completed",
                          "delivery": _delivery_i}
                    # v0.4.2 M042-4.3: per-spec session-increment
                    # observation — the CU this spec spent on the shared
                    # session, from the live-balance delta across it.
                    # (The hard_stop_balance_cu safety semantics are
                    # untouched; this is an observation field only.)
                    _balance_after_i = _result_i.get("live_balance_cu")
                    if _balance_before_i is not None \
                            and _balance_after_i is not None:
                        try:
                            _delta_i = round(float(_balance_before_i)
                                             - float(_balance_after_i), 4)
                        except (TypeError, ValueError):
                            _delta_i = None
                        if _delta_i is not None:
                            _r["spec_observed_delta_cu"] = _delta_i
                            _r["spec_balance_before_cu"] = _balance_before_i
                            _r["spec_balance_after_cu"] = _balance_after_i
                            _annotate_spec_ledger_delta(
                                _ledger_path_i, _run_id_i, _delta_i)
                    # v0.4.2 M042-3: a refreshed deadline from the
                    # spec's tail becomes this attempt's in-memory
                    # session deadline.
                    if _result_i.get("session_deadline_utc"):
                        session_budget_deadline_utc = _result_i["session_deadline_utc"]
                    batch_results.append(_r)
                    _update_batch_state(args.production_task_id, _spec_i.task_id,
                                        "completed", _run_id_i)
                    production_result = _result_i
                    # v0.4.2 M042-2: this spec recovered from a lost
                    # poll via the Drive bypass — the colab exec
                    # channel is dead, so no further spec can be
                    # dispatched on this session. The inline archive
                    # above already landed this spec; the rest rolls
                    # to the next wave, and the outer finally stops
                    # this session.
                    if _result_i.get("recovered_during_degraded_poll"):
                        for _rest in specs[_idx + 1:]:
                            _r_rest = {
                                "task_id": _rest.task_id,
                                "output_prefix": _rest.output_prefix,
                                "run_id": batch_run_ids[_rest.task_id],
                                "status": "session_exhausted",
                                "reason": "degraded poll recovery: colab exec "
                                          "channel lost; session stops after "
                                          "this archive, remaining specs roll "
                                          "to the next wave"}
                            batch_results.append(_r_rest)
                            _update_batch_state(args.production_task_id,
                                                _rest.task_id,
                                                "session_exhausted",
                                                batch_run_ids[_rest.task_id])
                        record({"event": "batch_degraded_poll_session_exhausted",
                                "batch_id": args.production_task_id,
                                "recovered_task_id": _spec_i.task_id,
                                "remaining": [s.task_id for s in specs[_idx + 1:]]})
                        break
                    # Cumulative session spend estimate for the next
                    # spec's gate (unbilled estimate from the session
                    # start at the live rate).
                    try:
                        _session_spent_cu = max(
                            _session_spent_cu,
                            float(estimate_unbilled_cu(session_started_at_utc, _rate_i)))
                    except Exception:  # noqa: BLE001 - estimate is best-effort only
                        pass
                if batch_deterministic_error is not None:
                    raise batch_deterministic_error
            else:
                production_result = _execute_spec_on_session(
                    args, spec, session, run_dir, boot, budget_sec,
                    spec0_deadline_base or start,
                    ledger, LEDGER_PATH, gpu_info, attempts)
            # v0.4.2 M042-3: a refreshed deadline from the spec's tail
            # (first real positive rate) becomes this attempt's
            # in-memory session deadline for the warm-arm tail below.
            if production_result is not None \
                    and production_result.get("session_deadline_utc"):
                session_budget_deadline_utc = production_result["session_deadline_utc"]
        finally:
            # TASK-006 P0-A: the watchdog is deliberately NOT terminated
            # here. It is terminated only after a confirmed stop (outer
            # finally); on an unconfirmed stop it keeps running so it can
            # enforce the deadline/hard-stop. Terminating it first would
            # remove the only protection while the session is still live.
            _EXEC_LOG_DIR = None
    finally:
        # Capture the propagating exception FIRST: sys.exc_info() must be
        # read before any call below (stop_and_verify_session catches its
        # own errors internally).
        _exc = sys.exc_info()
        if allocation_attempted and session is not None:
            # v0.3.0 M4: on healthy completion with --keep-warm-ttl > 0, arm
            # a bounded warm lease instead of stopping immediately. Fail-closed:
            # ANY error falls back to stop_and_verify_session(session).
            # v0.4.0 M040-2 (REQ-07): the TTL is clamped to the
            # compliant maximum AND to the session's remaining
            # physical lifetime — never a startup/arm crash on an
            # over-large request. A clamp is logged with its three
            # lines (requested / cap / effective).
            _ttl_raw = getattr(args, "keep_warm_ttl", 0)
            _ttl_remaining = None
            if session_started_at_utc:
                try:
                    _st_dt = datetime.datetime.fromisoformat(
                        str(session_started_at_utc).replace("Z", "+00:00"))
                    if _st_dt.tzinfo is None:
                        _st_dt = _st_dt.replace(tzinfo=datetime.timezone.utc)
                    _ttl_remaining = max(
                        0, int(MAX_SESSION_SECONDS
                                - (datetime.datetime.now(datetime.timezone.utc)
                                   - _st_dt).total_seconds()))
                except ValueError:
                    _ttl_remaining = None
            _ttl_decision = clamp_keep_warm_ttl(_ttl_raw,
                                                session_remaining_sec=_ttl_remaining)
            if _ttl_decision["clamped"]:
                log_keep_warm_ttl_decision(_ttl_decision)
            keep_warm_ttl = _ttl_decision["effective"]
            # v0.4.0 M040-2: a batch arms the pool only when EVERY
            # spec fully completed — an awaiting_archive spec or a
            # session-exhausted remainder means the batch is not done,
            # and arming would idle-burn CU for a next attempt that
            # still has to allocate anyway.
            _batch_arm_ok = (not batch_mode or bool(batch_results)) and all(
                r.get("status") == "completed" for r in batch_results)
            if _exc[0] is None and production_result is not None and keep_warm_ttl > 0 and _batch_arm_ok:
                try:
                    from h3_session_watchdog import update_session_deadline

                    now_dt = datetime.datetime.now(datetime.timezone.utc)
                    candidates_dt = [now_dt + datetime.timedelta(seconds=keep_warm_ttl)]
                    if session_started_at_utc:
                        st_dt = datetime.datetime.fromisoformat(str(session_started_at_utc).replace("Z", "+00:00"))
                        if st_dt.tzinfo is None:
                            st_dt = st_dt.replace(tzinfo=datetime.timezone.utc)
                        candidates_dt.append(st_dt + datetime.timedelta(seconds=MAX_SESSION_SECONDS))
                    if session_budget_deadline_utc:
                        bd_dt = datetime.datetime.fromisoformat(str(session_budget_deadline_utc).replace("Z", "+00:00"))
                        if bd_dt.tzinfo is None:
                            bd_dt = bd_dt.replace(tzinfo=datetime.timezone.utc)
                        candidates_dt.append(bd_dt)
                    exp_dt = min(candidates_dt)
                    if exp_dt <= now_dt:
                        raise RuntimeError("Warm TTL deadline already exhausted by session lifetime/budget")
                    warm_expires_at_utc = exp_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                    update_session_deadline(session, warm_expires_at_utc)
                    elapsed_run_cu = estimate_unbilled_cu(session_started_at_utc, live_rate_observed, now=now_dt)
                    total_session_spent_cu = round(max(session_spent_prior_cu, elapsed_run_cu), 4)
                    manifest_sha = _file_sha256(Path(args.cache_manifest)) if Path(args.cache_manifest).is_file() else None
                    registry = _lease_registry()
                    marked = registry.mark_warm_idle(
                        session,
                        warm_ttl_sec=keep_warm_ttl,
                        warm_expires_at_utc=warm_expires_at_utc,
                        session_budget_spent_cu=total_session_spent_cu,
                        run_id=args.run_id,
                        comfy_ref=args.comfy_ref,
                        model_manifest_sha256=manifest_sha,
                        rate_cu_h=live_rate_observed,
                    )
                    if marked is None:
                        raise RuntimeError(f"LeaseRegistry.mark_warm_idle returned None for {session}")
                    warm_pooled = True
                    stop_ok = True
                    record({
                        "event": "warm_session_pooled",
                        "session": session,
                        "run_id": args.run_id,
                        "production_task_id": args.production_task_id,
                        "warm_ttl_sec": keep_warm_ttl,
                        "warm_expires_at_utc": warm_expires_at_utc,
                        "session_budget_spent_cu": total_session_spent_cu,
                    })
                    _manifest_update(
                        args.run_id,
                        session_state="WARM_POOLED",
                        artifacts={
                            "warm_lease_armed": True,
                            "warm_expires_at_utc": warm_expires_at_utc,
                        },
                    )
                except Exception as warm_exc:  # noqa: BLE001 - fail-closed to immediate stop
                    warm_pooled = False
                    record({
                        "event": "warm_pool_arm_failed_stopping",
                        "session": session,
                        "run_id": args.run_id,
                        "error": str(warm_exc)[:300],
                    })

            if not warm_pooled:
                stop_result = stop_and_verify_session(session)
                stop_ok = stop_result["stopped_confirmed"]
                if watchdog_proc is not None:
                    if stop_ok:
                        try:
                            watchdog_proc.terminate()
                        except Exception:
                            pass
                    else:
                        # Leave the watchdog alive: it still enforces the
                        # deadline/hard-stop for a session whose stop could
                        # not be confirmed. The managed record stays `active`
                        # (stop_and_verify_session marks it only on a
                        # confirmed STOPPED), so reconcile/resume keep seeing
                        # this session as a live, billable GPU.
                        record({"event": "watchdog_left_running",
                                "session": session, "run_id": args.run_id,
                                "production_task_id": args.production_task_id,
                                "stop_state": stop_result.get("state"),
                                "reason": "stop not confirmed; watchdog keeps deadline protection"})
                record({"event": "finished", "session": session, "variant": variant, "stop_verified": stop_ok,
                        "run_id": args.run_id, "production_task_id": args.production_task_id,
                        "stop_state": stop_result.get("state"),
                        "record_marked": stop_result.get("record_marked", False),
                        "allocation_attempted": allocation_attempted, "elapsed_sec": round(time.monotonic() - start, 1)})
                # Durable manifest terminal update for the GPU phase (TASK-005
                # §4.1): on the success path this records GPU_STOP_CONFIRMED;
                # on any failure path it records FAILED with the real error.
                # The Drive tail below runs only after this finally.
                # v0.4.0 M040-2: a batch spec that already reached a
                # terminal state (e.g. COMPLETED_AWAITING_ARCHIVE
                # after an inline archive failure) must NOT be moved
                # back to FAILED / GPU_STOP_CONFIRMED — the manifest
                # refuses it as an ANOMALY, so skip the write.
                try:
                    from h3_run_manifest import TERMINAL_STATES as _TERMINAL_STATES

                    _cur_manifest = load_run_manifest(ROOT, args.run_id) or {}
                    _cur_state = _cur_manifest.get("task_state")
                    _cur_stage = _cur_manifest.get("last_verified_stage")
                    _is_terminal = _cur_state in _TERMINAL_STATES
                except Exception:  # noqa: BLE001 - the write below decides
                    _is_terminal = False
                    _cur_state = None
                    _cur_stage = None
                    _cur_manifest = {}
                # v0.4.2 M042-1: the propagating exception is NOT only
                # sys.exc_info() — a per-spec failure caught by the
                # batch loop's inner except clears the active exception
                # (the loop `continue`s), so the outer finally used to
                # see a clean _exc and silently record a normal stop.
                # last_spec_exc carries that run's real error here.
                _last_exc = _exc[1] if _exc[0] is not None \
                    else last_spec_exc.get(args.run_id)
                # v0.4.3 M043-3: pre-worker infra early death. A cold
                # run that obtained a GPU (last_verified_stage exactly
                # GPU_ALLOCATED) but died before the worker launched
                # (probe / early channel failure, not a deterministic
                # config/hardware rejection) with the session
                # confirmed STOPPED must not consume a business
                # attempt. The durable marker is what _attempts_used
                # exempts (max MAX_PRE_WORKER_INFRA_EXEMPTIONS).
                if (_last_exc is not None and stop_ok
                        and warm_claim is None
                        and _cur_stage == "GPU_ALLOCATED"
                        and not _worker_launched(_cur_manifest or {})
                        and not _is_deterministic_error(_last_exc)
                        and not _is_deterministic_gpu_probe_error(_last_exc)):
                    try:
                        from h3_run_manifest import record_audit_event

                        record_audit_event(
                            ROOT, args.run_id, "PRE_WORKER_INFRA_FAILED",
                            {"session": session, "gpu_model": chosen_key,
                             "error": f"{type(_last_exc).__name__}: "
                                      f"{_last_exc}"[:500]})
                    except Exception:  # noqa: BLE001 - marker is evidence
                        pass
                    record({"event": "pre_worker_infra_failed",
                            "session": session, "run_id": args.run_id,
                            "gpu_model": chosen_key,
                            "error": str(_last_exc)[:300]})
                if not _is_terminal:
                    if _last_exc is not None:
                        from h3_run_manifest import TASK_STAGES as _TASK_STAGES

                        _stage_idx = _TASK_STAGES.index(_cur_stage) \
                            if _cur_stage in _TASK_STAGES else -1
                        _err_text = (f"{type(_last_exc).__name__}: "
                                     f"{_last_exc}")[:500]
                        # v0.4.2 M042-1 (narrowed): only a poll timeout /
                        # comm break after inference keeps the run
                        # non-terminal GPU_STOP_CONFIRMED for the next
                        # Drive self-heal. A content failure after
                        # inference (interrupted download, undecodable
                        # MP4) is FAILED at once — there is no healthy
                        # output for a resume to recover.
                        _poll_lost = isinstance(_last_exc, TimeoutError)
                        if (stop_ok and _poll_lost and _stage_idx
                                >= _TASK_STAGES.index("INFERENCE_COMPLETED")):
                            # Inference finished; the poll / comm channel
                            # broke after it. Keep the non-terminal
                            # GPU_STOP_CONFIRMED so the next _resume_one
                            # can Drive self-heal — but NEVER leave the
                            # error blank as if the stop were normal:
                            # the caught exception lands in
                            # transient_error plus an audit event.
                            _manifest_update(
                                args.run_id, task_state="GPU_STOP_CONFIRMED",
                                session_state="STOPPED",
                                transient_error=_err_text)
                            try:
                                from h3_run_manifest import record_audit_event

                                record_audit_event(
                                    ROOT, args.run_id,
                                    "BATCH_SPEC_FAILED_AFTER_INFERENCE",
                                    {"error": _err_text,
                                     "last_verified_stage": _cur_stage})
                            except Exception:  # noqa: BLE001 - audit is evidence
                                pass
                        else:
                            _manifest_update(
                                args.run_id, task_state="FAILED",
                                session_state="STOPPED" if stop_ok else "UNKNOWN",
                                last_error=_err_text)
                    elif stop_ok and _cur_state == "DRIVE_VERIFIED":
                        # v0.4.0 M040-2: a batch spec already archived
                        # inline is at DRIVE_VERIFIED; writing
                        # GPU_STOP_CONFIRMED would be a backward move
                        # the manifest refuses as an ANOMALY. Record
                        # only the confirmed stop — the batch tail
                        # promotes DRIVE_VERIFIED to TASK_COMPLETED.
                        _manifest_update(args.run_id, session_state="STOPPED")
                    elif stop_ok:
                        _manifest_update(args.run_id, task_state="GPU_STOP_CONFIRMED",
                                         session_state="STOPPED")
                    else:
                        _manifest_update(args.run_id, task_state="FAILED",
                                         session_state="UNKNOWN",
                                         last_error="Stop not verified; run FAILED regardless of generated files")
    if allocation_attempted and not created:
        raise RuntimeError("GPU allocation did not complete; repeated session checks found no allocation, but delayed assignment remains possible. Recheck sessions later.")
    if not stop_ok:
        raise RuntimeError("Stop not verified; run FAILED regardless of generated files")
    if batch_mode:
        # v0.4.0 M040-2: promote every archived spec to TASK_COMPLETED
        # now that the stop is verified (the gate needs session_state
        # STOPPED — passed explicitly per spec, since the finally only
        # recorded it on the last spec's manifest). A warm-pooled
        # session promotes through the WARM_POOLED + warm_lease_armed
        # gate instead (same gate the single-spec tail uses).
        for _r in batch_results:
            if _r.get("status") != "completed":
                continue
            if warm_pooled:
                _manifest_update(_r["run_id"], task_state="TASK_COMPLETED",
                                 session_state="WARM_POOLED",
                                 artifacts={"warm_lease_armed": True,
                                            "warm_expires_at_utc": warm_expires_at_utc})
            else:
                _manifest_update(_r["run_id"], task_state="TASK_COMPLETED",
                                 session_state="STOPPED")
        return {
            "batch_id": args.production_task_id,
            "results": batch_results,
            "session": session,
            "stop_ok": stop_ok,
            "warm_pooled": warm_pooled,
            "production_result": production_result,
        }
    if production_result is None:
        raise RuntimeError("run_variant reached unreachable state")
    # Archive only when the stop is confirmed AND the local MP4 was
    # validated: production_result is built only after
    # download_and_validate_variant and the LOCAL_MP4_VALIDATED state.
    if production_result.get("delivery", {}).get("state") != "LOCAL_MP4_VALIDATED":
        raise RuntimeError("Local MP4 not validated; refusing Drive archive")
    # The GPU is stopped and verified at this point, so the Drive upload
    # burns no CU. Bounded retries inside the idempotent deliver; on
    # failure the local MP4 is preserved and the error directs an
    # archive-only retry — never a re-run of the inference.
    try:
        delivery = deliver_variant_to_drive_idempotent(variant, production_result["run_id"], production_result["video"], spec=spec)
    except Exception as e:
        # The video is durable locally; the terminal state is
        # COMPLETED_AWAITING_ARCHIVE (archive-only retry), not FAILED.
        _manifest_update(args.run_id, task_state="COMPLETED_AWAITING_ARCHIVE",
                         last_error=str(e)[:500])
        raise
    production_result["delivery"] = delivery
    _manifest_update(args.run_id, task_state="DRIVE_VERIFIED",
                     last_verified_stage="DRIVE_VERIFIED",
                     artifacts={"drive_file_id": delivery.get("drive_file_id"),
                                "drive_output_folder_id": delivery.get("drive_output_folder_id"),
                                "delivery_state": "DELIVERED"})
    _manifest_update(args.run_id, task_state="TASK_COMPLETED")
    return production_result


def _execute_spec_on_session(args, spec, session, run_dir, boot, budget_sec,
                             start, ledger, ledger_path, gpu_info, attempts) -> dict:
    """Run ONE spec's inference + validation + local download on a live
    session (v0.4.0 M040-2 refactor: this is the tail _run_variant_inner
    used to inline for its single spec, extracted verbatim so a batch
    can run it once per spec on the SAME session).

    The caller owns the session lifecycle: it allocated the GPU,
    started the watchdog and dispatched the bootstrap (cold) or the
    warm stage-2 bundle for this spec, and it stops the session (or
    arms the warm pool) afterwards. This helper only launches the
    worker, waits for VIDEO_READY, verifies the remote MP4, downloads
    and validates the local MP4, and returns the production_result —
    exactly as the old inline tail did. It does NOT archive to Drive:
    single-spec callers archive after the stop is verified (the
    historical order); batch callers archive each spec inline, right
    after this returns, while the session stays live (the upload is
    local -> Drive and performs no GPU work — the session is billed
    by wall clock either way).
    """
    variant = spec.output_prefix
    renewal_state = boot["renewal_state"]
    # Recoverable control plane (TASK-005 §4.2): short-start the
    # detached worker, then poll its durable state file. The old
    # single long blocking exec is gone: a controller restart no
    # longer loses the worker's progress, and `resume` can pick
    # the run back up from the manifest + state file.
    launch = launch_worker(session, bundled=bool(boot.get("bundled")))
    record({"event": "worker_launched", "variant": variant, "session": session, "launch": launch})
    # TASK-006 P1-B: record the launch durably. Resume uses it
    # to tell "worker launched but unobservable" (refuse, never
    # double-launch) from "worker never launched" (resume the
    # bootstrap).
    _manifest_update(args.run_id, bootstrap={
        "steps": {"launch_worker": {"state": "done", "at_utc": _utc_now_iso()}}})
    try:
        worker_state = wait_for_worker(
            session, args.run_id, variant,
            deadline_monotonic=start + budget_sec,
            poll_interval_sec=getattr(args, "poll_interval_sec", 60),
            on_state=_make_worker_state_handler(
                args.run_id, session, run_dir, renewal_state),
            spec=spec)
        done_info = check_job_done_info(worker_state.get("output"), variant, spec)
    except DegradedPollRecovered as rec:
        # v0.4.2 M042-2: the poll channel died, but the finished MP4
        # was already pulled back 0-CU from the worker's Drive
        # direct-upload and fully validated. Finish from the local
        # file: no h3_output_check.py, no colab download, no second
        # GPU. The caller archives from the local MP4 (batch: inline;
        # single-spec: after the verified stop) and, in batch mode,
        # marks the remaining specs session_exhausted.
        info = rec.video
        if rec.drive_file_id:
            _record_remote_upload(args.run_id, {"remote_upload": {
                "drive_file_id": rec.drive_file_id,
                "drive_output_folder_id": rec.drive_output_folder_id,
                "sha256": info.get("sha256"),
                "size": info.get("size")}})
        _mark_local_video_validated(args.run_id, info)
        try:
            live = _inspect_live(args.run_id)
            ledger = reconcile_budget(ledger, live["cu_balance"], ledger_path)
            live_balance_cu = live.get("cu_balance")
            live_rate_cu_h = live.get("rate")
        except Exception:  # noqa: BLE001 - the live plane may be gone too
            live_balance_cu = None
            live_rate_cu_h = None
        new_deadline = None
        ctx = getattr(args, "_deadline_refresh_ctx", None)
        if isinstance(ctx, dict) and live_rate_cu_h is not None \
                and float(live_rate_cu_h or 0.0) > 0:
            try:
                new_deadline = _maybe_refresh_session_deadline(
                    ctx, live_rate=float(live_rate_cu_h),
                    live_balance_cu=live_balance_cu, session_spent_cu=0.0)
            except Exception:  # noqa: BLE001 - refresh never fails the recovery
                new_deadline = None
        return {
            "variant": variant, "run_id": args.run_id, "session": session,
            "gpu": gpu_info, "attempts": attempts, "video": info,
            "ledger": {k: v for k, v in ledger.items() if not k.startswith("_")},
            "live_balance_cu": live_balance_cu,
            "live_rate_cu_h": live_rate_cu_h,
            "delivery": {"state": "LOCAL_MP4_VALIDATED", "variant": variant,
                         "run_id": args.run_id, "local_video_validated": True},
            "recovered_during_degraded_poll": True,
            "session_deadline_utc": new_deadline,
        }
    except Exception:
        # Pull the server log before the session stops: it holds
        # the /prompt rejection detail the worker output may lack.
        download_remote_comfyui_log(session, run_dir)
        raise
    record({"event": "worker_done", "variant": variant, "session": session, "done": done_info})
    # v0.4.0 M040-3 (REQ-09): the worker may already have recorded
    # REMOTE_UPLOAD_VERIFIED (via _record_remote_upload during the
    # poll loop) — a local TEMPORARY write-back then would be a stale
    # double-writer move, so this helper drops it when the manifest
    # is already past the remote upload.
    _manifest_update_delivery_state(args.run_id, task_state="INFERENCE_COMPLETED",
                     last_verified_stage="INFERENCE_COMPLETED",
                     artifacts={"delivery_state": "TEMPORARY"})
    # TASK-006 P1-A: record AFTER the TEMPORARY update, so a
    # worker upload is not clobbered back to TEMPORARY by it.
    # The tail re-verifies the recorded Drive id server-side
    # against the local MP4 before marking DRIVE_VERIFIED, so
    # a worker upload never skips the controller's independent
    # verification. Absent evidence means the controller-side
    # fallback delivers instead.
    _record_remote_upload(args.run_id, worker_state)
    record({"event": "delivery_state", "variant": variant, "run_id": args.run_id, "state": "INFERENCE_COMPLETED"})
    # Independent remote verification of the real MP4 BEFORE any
    # download: the file must exist and ffprobe must read the
    # spec's total frames at the spec fps and output size. Only
    # then is the download allowed; the local ffprobe validation
    # after download is a second, independent check before any
    # success report.
    output_check = exec_script(session, ROOT / "h3_output_check.py", timeout=180,
                               env={"H3_VARIANT": variant,
                                    "H3_EXPECTED_FRAMES": str(spec.total_frames),
                                    "H3_EXPECTED_FPS": str(spec.fps),
                                    "H3_OUTPUT_WIDTH": str(spec.output_width),
                                    "H3_OUTPUT_HEIGHT": str(spec.output_height)})
    checked = check_remote_output(output_check, variant, spec)
    record({"event": "remote_output_checked", "variant": variant, "session": session, "checked": checked})
    record({"event": "delivery_state", "variant": variant, "run_id": args.run_id, "state": "REMOTE_MP4_VALIDATED"})
    # Download the submitted workflow the worker validated, for audit.
    try:
        run_cli(["download", "-s", session, REMOTE + "/workflow_submitted.json", str(run_dir / f"workflow_{variant}_submitted_remote.json")], timeout=120)
    except Exception:
        pass
    info = download_and_validate_variant(session, variant, args.run_id, spec)
    _manifest_update_delivery_state(args.run_id, task_state="VIDEO_VALIDATED",
                     last_verified_stage="VIDEO_VALIDATED",
                     artifacts={"local_sha256": info["sha256"],
                                "local_frames": info["frame_count"],
                                "delivery_state": "COMPLETE_LOCAL"})
    # The local MP4 is now on Muse-controlled persistent storage:
    # the artifact is durable before the GPU stop (TASK-005 §5).
    _manifest_update(args.run_id, task_state="ARTIFACT_DURABLE")
    record({"event": "version_downloaded", "variant": variant, "session": session, "sha256": info["sha256"], "frames": info["frame_count"]})
    record({"event": "delivery_state", "variant": variant, "run_id": args.run_id,
            "state": "LOCAL_MP4_DOWNLOADED"})
    record({"event": "delivery_state", "variant": variant, "run_id": args.run_id,
            "state": "LOCAL_MP4_VALIDATED"})
    live = _inspect_live(args.run_id)
    ledger = reconcile_budget(ledger, live["cu_balance"], ledger_path)
    # v0.4.2 M042-3: after the first subtask completes, the first real
    # positive rate refreshes the lagging initial session deadline
    # (watchdog + lease + ledger, synchronously).
    new_deadline = None
    ctx = getattr(args, "_deadline_refresh_ctx", None)
    if isinstance(ctx, dict) and live.get("rate") is not None \
            and float(live.get("rate") or 0.0) > 0:
        try:
            new_deadline = _maybe_refresh_session_deadline(
                ctx, live_rate=float(live["rate"]),
                live_balance_cu=live.get("cu_balance"), session_spent_cu=0.0)
        except Exception:  # noqa: BLE001 - refresh never fails the run
            new_deadline = None
    # No return here in the single-spec caller: the GPU must be
    # stopped (outer finally) BEFORE any Drive upload. The result
    # is stored and delivered after the stop is verified; see the
    # tail of _run_variant_inner. (Batch callers archive inline
    # instead — see the helper docstring.)
    return {
        "variant": variant, "run_id": args.run_id, "session": session, "gpu": gpu_info,
        "attempts": attempts, "video": info, "ledger": {k: v for k, v in ledger.items() if not k.startswith("_")},
        "live_balance_cu": live["cu_balance"], "live_rate_cu_h": live["rate"],
        "delivery": {"state": "LOCAL_MP4_VALIDATED", "variant": variant, "run_id": args.run_id,
                     "local_video_validated": True},
        "session_deadline_utc": new_deadline,
    }




def test_or_run(args):
    if args.action == "check":
        print(json.dumps(inspect(), ensure_ascii=False, indent=2))
        return
    if args.action == "plan":
        spec = resolve_optional_spec(args)
        if spec is None:
            print(json.dumps({"goal": "A/B R2V", "gpu": "G4_THEN_A100_HIGHMEM", "poster_sha256": POSTER_SHA256,
                              "video_frames_per_variant": 274, "output": "1080x1920, 24fps",
                              "historic_remaining_cu": HIST_REMAIN, "historic_stop_balance": HARD_STOP,
                              "project_budget_cu": float(getattr(args, "project_budget_cu", PROJECT_BUDGET_CU)),
                              "per_session_budget_cu": float(getattr(args, "per_session_budget_cu", PER_SESSION_BUDGET_CU)),
                              "no_gpu_created": True, "workflows": "Require API-format official R2V workflow and four-file server-verified manifest"}, ensure_ascii=False, indent=2))
            return
        print(json.dumps({"goal": "MiniMax-H3 generic task", "gpu": "G4_THEN_A100_HIGHMEM",
                          "task_id": spec.task_id, "output_prefix": spec.output_prefix,
                          "origin": spec.origin,
                          "ref_image_1_sha256": spec.ref_image_1.sha256,
                          "ref_image_2_sha256": spec.effective_ref_image_2.sha256,
                          "prompt_chars": len(spec.prompt),
                          "width": spec.width, "height": spec.height, "fps": spec.fps,
                          "animation_frames": spec.animation_frames,
                          "tail_card_frames": spec.tail_card_frames,
                          "total_frames": spec.total_frames,
                          "duration_sec": round(spec.duration_sec, 4),
                          "steps": spec.steps, "seed": spec.seed,
                          "output": f"{spec.output_width}x{spec.output_height}, {spec.fps}fps",
                          "project_budget_cu": float(getattr(args, "project_budget_cu", PROJECT_BUDGET_CU)),
                          "per_session_budget_cu": float(getattr(args, "per_session_budget_cu", PER_SESSION_BUDGET_CU)),
                          "no_gpu_created": True, "workflows": "Require API-format official R2V workflow and four-file server-verified manifest"}, ensure_ascii=False, indent=2))
        return
    if args.action == "preflight":
        result = preflight(args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if args.action == "archive":
        # TASK-003 §1: archive-only retry. No GPU, no session, no ledger:
        # re-validate the local MP4 (raises unless it is the validated
        # final video) and run the deliver helper, which re-proves the
        # file and uploads with bounded retries. Use after a run whose
        # local MP4 survived but whose Drive upload failed. The MP4 is
        # validated against the run's TaskSpec (from --task-spec, or the
        # A/B fixture adapter).
        spec = resolve_run_spec(args)
        if not args.run_id:
            raise ValueError("--run-id is required for archive")
        delivery = _archive_local_mp4(spec.output_prefix, args.run_id, spec)
        print(json.dumps(delivery, ensure_ascii=False, indent=2))
        return delivery
    if args.action == "status":
        # TASK-005 §4.1: read-only recovery view for a run. Never writes
        # (does not bump recovery_generation); resume is a separate
        # operation (PR-4).
        from h3_run_manifest import recovery_view

        if not args.run_id:
            raise ValueError("--run-id is required for status")
        print(json.dumps(recovery_view(ROOT, args.run_id), ensure_ascii=False, indent=2))
        return
    if args.action == "resume":
        # TASK-005 §4.3: reconcile the manifest, code version, ledger,
        # real session state, worker state, local outputs and Drive
        # evidence, then resume the run if it is safe. Refusals never
        # allocate a GPU, never stop a session blindly, never re-generate
        # a completed video, and never create a 30 CU ledger.
        if not args.run_id:
            raise ValueError("--run-id is required for resume")
        result = _resume_run(args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return result
    if args.action == "stop":
        # TASK-005 §4.3: stop a run's managed session via the structured
        # stop contract. Refuses non-managed sessions outright.
        result = _stop_run(args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return result
    if args.action == "reconcile":
        # TASK-005 §4.3: correct each manifest's session_state from a
        # definitive tristate query. Read-only for sessions: never stops
        # or allocates anything.
        result = _reconcile_task(args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return result
    if args.action == "deliver":
        # TASK-008: task-level supervised delivery — reuse a delivered
        # run, recover an archive-only run, resume an in-flight run,
        # and only behind the gates start a controlled new attempt.
        # TASK-008.1: a failed delivery must not exit 0 — the caller
        # (script / operator) must see the failure. SystemExit is not
        # caught by main()'s `except Exception`, so no manifest is
        # rewritten on this path.
        result = deliver_task(args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if not result.get("delivered"):
            sys.exit(1)
        return result
    if args.action != "run":
        raise ValueError("Unknown action")
    if getattr(args, "auto_recover", False):
        # TASK-008: `run --auto-recover` is the deliver loop with the
        # same args (the --run-id, when given and fresh, is attempt 1).
        # TASK-008.1: same non-zero exit on a failed delivery as the
        # deliver action above.
        result = deliver_task(args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if not result.get("delivered"):
            sys.exit(1)
        return result
    result = run_variant(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    global _COLAB_AUTH, PRODUCTION_TASK_ID, LEDGER_PATH, PRIOR_TASK_UNBILLED_RESERVE_CU
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["plan", "check", "run", "preflight", "archive", "status",
                                            "resume", "stop", "reconcile", "deliver"])
    parser.add_argument("--colab-auth", choices=("oauth2", "adc"), default="adc")
    parser.add_argument("--workflow-api", default=str(ROOT / "workflow_api.json"))
    parser.add_argument("--cache-manifest", default=str(ROOT / "model_cache" / "verified_manifest.json"))
    parser.add_argument("--drive-cache-dir", default="/content/drive/MyDrive/Muse-H3-Model-Depot")
    parser.add_argument("--comfy-ref", default=COMFY_REF_DEFAULT)
    parser.add_argument("--budget-cu", type=float, default=0.0)
    parser.add_argument("--project-budget-cu", type=float, default=PROJECT_BUDGET_CU)
    parser.add_argument("--per-session-budget-cu", type=float, default=PER_SESSION_BUDGET_CU)
    parser.add_argument("--production-task-id", default="",
                        help="Required for run. The historical task h3-ab-20261111 is never "
                             "used implicitly; type it out to continue that task, or pass a "
                             "new id together with --authorize-new-task.")
    parser.add_argument("--authorize-new-task", action="store_true",
                        help="Explicit user authorization to create a NEW 30 CU task ledger. "
                             "Required when no ledger exists yet for --production-task-id.")
    parser.add_argument("--task-deadline-utc", default="",
                        help="TASK-006 P1-C: the task deadline (UTC, YYYY-MM-DDTHH:MM:SSZ) "
                             "for the deadline-bound end-to-end metric. Recorded on the "
                             "task ledger at authorisation; a task without one is not in "
                             "that metric's denominator. A recorded deadline never moves.")
    parser.add_argument("--prior-unbilled-reserve-cu", type=float, default=PRIOR_TASK_UNBILLED_RESERVE_CU)
    parser.add_argument("--gpu-policy", default="G4_THEN_A100_HIGHMEM")
    parser.add_argument("--variant", choices=("A", "B"), default=None,
                        help="Legacy A/B fixture only: builds the equivalent "
                             "TaskSpec from the frozen poster contract. New "
                             "tasks must use --task-spec instead.")
    parser.add_argument("--task-spec", default=None, action="append",
                        help="Path to a generic task-spec JSON file "
                             "(see h3_task_spec.py). Repeatable: "
                             "--task-spec A.json --task-spec B.json runs "
                             "a multi-spec batch (v0.4.0 M040-2) in one "
                             "GPU session. When given, --variant "
                             "must not be passed; a single --task-spec "
                             "run is fully driven by the spec and "
                             "--production-task-id must match the "
                             "spec's task_id (in batch mode "
                             "--production-task-id names the batch and "
                             "each spec keeps its own task_id).")
    parser.add_argument("--batch-spec", default=None,
                        help="Path to a batch JSON file (v0.4.0 M040-2): "
                             "a list of task-spec paths (relative to the "
                             "batch file) or inline task-spec objects. "
                             "Equivalent to repeating --task-spec.")
    parser.add_argument("--warm-claim-policy",
                        choices=WARM_CLAIM_POLICIES,
                        default=WARM_CLAIM_POLICY_DEFAULT,
                        help="v0.4.0 M040-2 (REQ-08): warm-pool claim fee "
                             "gate. 'attempt-anyway' (default) gates the "
                             "claim on the claiming task's own ledger + "
                             "live balance + remaining session lifetime; "
                             "'strict' keeps the old v0.3.0 M4 gate "
                             "(prior session spend + estimate + 0.75 CU "
                             "<= 25.00 CU/session).")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--auto-recover", action="store_true",
                        help="TASK-008: run as the deliver supervisor instead of a "
                             "single attempt (same loop as the deliver action).")
    parser.add_argument("--restore-local", action="store_true",
                        help="TASK-RELEASE-V032 R2, deliver only: when a "
                             "TASK_COMPLETED run's local MP4 is missing, pull it "
                             "back from its Drive archive (0 GPU / 0 CU, "
                             "hash-checked and fully validated before it lands). "
                             "v0.4.0 M040-3: execute mode already restores by "
                             "default; this flag forces it on for a probe run.")
    parser.add_argument("--no-restore-local", action="store_true",
                        help="v0.4.0 M040-3, deliver only: disable the execute-mode "
                             "default that restores a missing local MP4 from its "
                             "Drive archive; deliver stays a read-only probe and "
                             "never claims a missing local copy verified.")
    parser.add_argument("--max-task-attempts", type=int, default=DEFAULT_MAX_TASK_ATTEMPTS,
                        help="TASK-008: deliver / run --auto-recover: maximum GPU "
                             "attempts for the whole task (1..10, default 2).")
    parser.add_argument("--allocation-rounds", default=None,
                        help="v0.3.0 M1: elastic backoff rounds on transient GPU capacity "
                             "failure (1..N, or 0 / 'unlimited' for continuous queueing; "
                             "unlimited needs a queue bound). Default 3 for deliver / "
                             "--auto-recover, 1 for a raw run.")
    parser.add_argument("--queue-timeout-hours", type=float, default=None,
                        help="v0.4.0 M040-1: how long deliver / --auto-recover queues "
                             "for a GPU, in hours (any positive number; 0 = queue "
                             "without a time limit, bounded only by the 30 CU budget "
                             "and an explicit cancellation). Default 24.0 for deliver.")
    parser.add_argument("--queue-deadline-utc", default="",
                        help="v0.4.0 M040-1: absolute queue cutoff (UTC, "
                             "YYYY-MM-DDTHH:MM:SSZ). Combines with "
                             "--queue-timeout-hours: the earlier deadline wins; "
                             "a deadline already in the past is refused.")
    parser.add_argument("--wave-cooldown-sec", type=int, default=None,
                        help="v0.4.0 M040-1: steady cooldown between queue waves, "
                             "in seconds (60..3600, default 600), with ±15% "
                             "random jitter against /tun/m/assign rate control.")
    parser.add_argument("--bootstrap-mode", choices=("bundled", "legacy"), default="bundled",
                        help="v0.3.0 M2: bundled uploads the Stage-1/Stage-2 tars; "
                             "legacy uploads one file at a time. Bundled applies "
                             "to the download source only; the mount source "
                             "always uses legacy.")
    parser.add_argument("--keep-warm-ttl", type=int, default=0,
                        help="v0.3.0 M4: keep GPU session warm after healthy completion for N seconds "
                             "(0 disables; valid 0 or >= 60 — values above 3600 clamp to 3600, "
                             "v0.4.0 M040-2 REQ-07).")
    parser.add_argument("--max-rate-cu-h", type=float, default=14.0)
    parser.add_argument("--max-wall-sec", type=int, default=MAX_SESSION_SECONDS)
    parser.add_argument("--poll-interval-sec", type=int, default=60,
                        help="Seconds between worker-state polls (TASK-005 §4.2).")
    parser.add_argument("--approve-interactive-drive-mount", action="store_true")
    parser.add_argument("--drive-source", choices=("download", "mount"), default="download",
                        help="TASK-006 P0-B: how the worker gets the models. "
                             "'download' (default) uses a short-lived read-only "
                             "Drive token + Range download, no drivemount. "
                             "'mount' is the legacy interactive drivemount path "
                             "(manual debug only; requires --approve-interactive-drive-mount and a TTY).")
    parser.add_argument("--fresh-inference", action="store_true")
    for flag in ("execute", "confirm-gpu", "authorize-task-gpu", "allow-g4", "allow-a100-highmem"):
        parser.add_argument("--" + flag, action="store_true")
    a = parser.parse_args()
    _COLAB_AUTH = a.colab_auth
    try:
        # v0.4.0 M040-2 (REQ-07): an over-large TTL is clamped, never
        # a startup error; the clamp is logged with its three lines
        # (requested / cap / effective).
        _ttl_decision = clamp_keep_warm_ttl(a.keep_warm_ttl)
    except ValueError as e:
        parser.error(str(e))
    a.keep_warm_ttl = _ttl_decision["effective"]
    if _ttl_decision["clamped"]:
        log_keep_warm_ttl_decision(_ttl_decision)
    try:
        a.warm_claim_policy = resolve_warm_claim_policy(a)
    except ValueError as e:
        parser.error(str(e))
    try:
        a.allocation_rounds = resolve_allocation_rounds(a)
    except ValueError as e:
        parser.error(str(e))
    try:
        a.queue_timeout_hours = resolve_queue_timeout_hours(a)
    except ValueError as e:
        parser.error(str(e))
    try:
        # Validate only here (no default): deliver resolves its 24 h
        # default; a raw run has no queue deadline unless asked.
        resolve_queue_deadline(a)
    except ValueError as e:
        parser.error(str(e))
    try:
        a.wave_cooldown_sec = resolve_wave_cooldown_sec(a)
    except ValueError as e:
        parser.error(str(e))
    try:
        a.bootstrap_mode = resolve_bootstrap_mode(a)
    except ValueError as e:
        parser.error(str(e))
    if a.action == "run" and not a.production_task_id:
        parser.error("--production-task-id is required for run; the historical default is never reused silently")
    # TASK-007: preflight/plan with --task-spec and no --production-task-id
    # take the task id from the spec file itself (the user authored it
    # there). run/archive still require --production-task-id on the CLI.
    if a.task_spec and not a.production_task_id and a.action in ("preflight", "plan"):
        a.production_task_id = load_task_spec(a.task_spec).task_id
    if a.production_task_id:
        PRODUCTION_TASK_ID = a.production_task_id
        LEDGER_PATH = ledger_path_for_task(ROOT, PRODUCTION_TASK_ID)
    PRIOR_TASK_UNBILLED_RESERVE_CU = float(a.prior_unbilled_reserve_cu)
    if a.action in ("run", "archive") and not a.variant and not a.task_spec:
        parser.error("--task-spec <spec.json> or --variant A|B is required for run/archive")
    if a.action in ("run", "archive") and not a.run_id:
        parser.error("--run-id is required for run/archive")
    if a.action in ("resume", "stop") and not a.run_id:
        parser.error("--run-id is required for resume/stop")
    if a.action == "reconcile" and not a.production_task_id:
        parser.error("--production-task-id is required for reconcile")
    if a.action == "preflight" and not a.run_id:
        a.run_id = create_run_id()
    try:
        test_or_run(a)
    except Exception as e:
        # Record the failure in the run dir so the stage and the error
        # survive the process exit (the GPU is stopped by run_variant's
        # finally block, not here).
        if getattr(a, "run_id", ""):
            try:
                import traceback

                (RUNS / a.run_id).mkdir(parents=True, exist_ok=True)
                (RUNS / a.run_id / "failure.json").write_text(
                    json.dumps({"action": a.action, "run_id": a.run_id,
                                "production_task_id": getattr(a, "production_task_id", PRODUCTION_TASK_ID),
                                "error_type": type(e).__name__, "error": str(e)[:2000],
                                "traceback": traceback.format_exc()[-4000:]},
                               ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass
            # Durable manifest: a run that failed before run_variant's own
            # finally (e.g. preflight/authorization) still gets its FAILED
            # terminal state, so a later `status` does not show it as
            # healthy-but-incomplete. Best-effort; never masks the error.
            # TASK-008: a run that already reached a durable terminal
            # state (COMPLETED_AWAITING_ARCHIVE / TASK_COMPLETED) is
            # never rewritten to FAILED by a late exception in the
            # archive tail — that rewrite produced a spurious ANOMALY
            # audit alert for a run whose video was already durable.
            # The same guard applies to `deliver`, whose run_id is the
            # base id of the attempt that just ran.
            if a.action in ("run", "deliver"):
                try:
                    from h3_run_manifest import load_run_manifest, update_run

                    current = (load_run_manifest(ROOT, a.run_id) or {}).get("task_state")
                    if current not in ("COMPLETED_AWAITING_ARCHIVE", "TASK_COMPLETED"):
                        update_run(ROOT, a.run_id, task_state="FAILED",
                                   last_error=f"{type(e).__name__}: {e}"[:500])
                except Exception:
                    pass
        print("ERROR:", str(e), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

"""Dual-bucket dry-run orchestrator (v0.5.0-dev, Issue #34).

Plans and *simulates* the single-acquisition dual-engine order:

  Bucket 1: h3_ref2va units (P0 -> P1 -> P2)
  Clean Boundary: VRAM/NVMe purge checkpoint (dry-run record only)
  Bucket 2: wan22_* units (P0 -> P1 -> P2); a wan22_f2v unit falls
            back to wan22_i2v -- labelled in the plan -- when no
            interpolation LoRA is available
  Bonus Pool: P3 units, only when the main queue is done AND the
            remaining CU headroom is > 20 AND the remaining wall
            clock is > 30 minutes

Safety valves, checked before every simulated unit: batch CU cap,
balance floor, absolute hard deadline, and the session wall clock.
The wall clock defaults to 4.0 h and may be specified per task up to
12.0 h (user decision 2026-12-23); above 4.0 h a WARNING is printed:
14400 s (h3_budget.MAX_SESSION_SECONDS) remains the H3 controller-side
safety ceiling mirrored in config/job/adapter and is NOT changed by
this parameter, a longer live session is NOT_VERIFIED, and it must be
backstopped jointly by --batch-cu-cap, --min-balance-floor-cu,
--hard-deadline-iso and per-unit Drive checkpoints. Values <= 0 or
> 12.0 h are refused.

This runner is dry-run only. Non-dry-run invocation fails closed.
Simulated outputs are ``*.dryrun.json`` markers, never fake MP4s.
Progress is appended to RUN_LEDGER.jsonl (append + fsync); re-running
skips units already recorded DONE (idempotent resume).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

from dual_engine_manifest import load_manifest, validate_manifest
from h3_budget import MAX_SESSION_SECONDS

DEFAULT_WALLCLOCK_HOURS = MAX_SESSION_SECONDS / 3600.0  # 4.0
# Per-task wall clock may be raised to 12 h (with a WARNING); this does
# NOT raise h3_budget.MAX_SESSION_SECONDS or its config/job/adapter
# mirrors on the H3 controller side.
MAX_WALLCLOCK_HOURS = 12.0
BONUS_MIN_REMAINING_CU = 20.0
BONUS_MIN_REMAINING_WALL_SECONDS = 1800.0
_PRIORITY_ORDER = {"P0": 0, "P1": 1, "P2": 2, "P3": 3}


def _parse_iso(value):
    if value is None:
        return None
    if isinstance(value, datetime.datetime):
        dt = value
    else:
        text = str(value).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt


def check_wallclock_hours(hours) -> float:
    if hours is None:
        return DEFAULT_WALLCLOCK_HOURS
    hours = float(hours)
    if hours <= 0 or hours > MAX_WALLCLOCK_HOURS:
        raise ValueError(
            f"session wallclock must be > 0 h and <= "
            f"{MAX_WALLCLOCK_HOURS} h, got {hours}")
    return hours


def wallclock_warning(hours) -> str | None:
    """WARNING line for >4 h wall clocks, else None."""
    if hours <= DEFAULT_WALLCLOCK_HOURS:
        return None
    return (
        f"WARNING: session wallclock {hours} h exceeds the original "
        f"{MAX_SESSION_SECONDS} s / {DEFAULT_WALLCLOCK_HOURS} h safety "
        "ceiling (h3_budget.MAX_SESSION_SECONDS, mirrored in "
        "config/job/adapter; unchanged by this parameter). A longer "
        "live session is NOT_VERIFIED and must be backstopped jointly "
        "by --batch-cu-cap, the balance floor "
        "(--min-balance-floor-cu), --hard-deadline-iso, and per-unit "
        "Drive checkpoints.")


def plan_buckets(manifest, done_ids=(), has_interpolation_lora=False):
    """Return (main_steps, bonus_steps, skipped_done_ids).

    Each step: {bucket, unit, effective_engine, fallback, fallback_reason}
    """
    done = set(done_ids)
    pending = [u for u in manifest["units"] if u["id"] not in done]
    skipped = [u["id"] for u in manifest["units"] if u["id"] in done]

    def sort_key(unit):
        return (_PRIORITY_ORDER[unit["priority"]],
                manifest["units"].index(unit))

    def make_step(bucket, unit):
        effective = unit["engine"]
        fallback = False
        reason = None
        if effective == "wan22_f2v" and not has_interpolation_lora:
            effective = "wan22_i2v"
            fallback = True
            reason = ("no interpolation LoRA in depot probe; "
                      "wan22_f2v falls back to first-frame wan22_i2v "
                      "(end_image ignored in fallback)")
        return {"bucket": bucket, "unit": unit,
                "effective_engine": effective, "fallback": fallback,
                "fallback_reason": reason}

    main_pending = [u for u in pending if u["priority"] != "P3"]
    bucket1 = sorted((u for u in main_pending
                      if u["engine"] == "h3_ref2va"), key=sort_key)
    bucket2 = sorted((u for u in main_pending
                      if u["engine"] != "h3_ref2va"), key=sort_key)
    bonus = sorted((u for u in pending if u["priority"] == "P3"),
                   key=sort_key)
    main_steps = ([make_step("bucket1_h3", u) for u in bucket1]
                  + [make_step("bucket2_wan", u) for u in bucket2])
    bonus_steps = [make_step("bonus_p3", u) for u in bonus]
    return main_steps, bonus_steps, skipped


def _read_ledger(ledger_path: Path):
    entries = []
    if ledger_path.is_file():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def _append_ledger(ledger_path: Path, entry: dict) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def run_dry_run(manifest, output_dir, batch_cu_cap=None,
                min_balance_floor_cu=None, starting_balance_cu=None,
                hard_deadline_iso=None, session_wallclock_hours=None,
                has_interpolation_lora=False, now=None,
                log=print) -> dict:
    errors = validate_manifest(manifest)
    if errors:
        raise ValueError("invalid manifest: " + "; ".join(
            f"{e['unit_id'] or '-'}:{e['field']}: {e['message']}"
            for e in errors))
    wall_hours = check_wallclock_hours(session_wallclock_hours)
    warning = wallclock_warning(wall_hours)
    if warning:
        log(warning)
    wall_seconds = wall_hours * 3600.0
    deadline = _parse_iso(hard_deadline_iso)
    start = _parse_iso(now) or datetime.datetime.now(
        datetime.timezone.utc)
    if min_balance_floor_cu is not None and starting_balance_cu is None:
        raise ValueError("--min-balance-floor-cu requires "
                         "--starting-balance-cu")

    out = Path(output_dir)
    ledger_path = out / "RUN_LEDGER.jsonl"
    entries = _read_ledger(ledger_path)
    done_ids = {e["unit_id"] for e in entries
                if e.get("status") == "DONE" and e.get("unit_id")}
    boundary_recorded = any(e.get("event") == "clean_boundary"
                            for e in entries)

    main_steps, bonus_steps, skipped = plan_buckets(
        manifest, done_ids=done_ids,
        has_interpolation_lora=has_interpolation_lora)
    for unit_id in skipped:
        log(f"SKIP_DONE {unit_id} (already DONE in RUN_LEDGER.jsonl)")

    spent_cu = sum(float(e.get("estimated_cu", 0.0)) for e in entries
                   if e.get("status") == "DONE")
    elapsed = sum(float(e.get("estimated_seconds", 0.0)) for e in entries
                  if e.get("status") == "DONE")
    result = {"simulated_done": [], "skipped_done": skipped,
              "bonus_skipped": [], "stopped_reason": None,
              "spent_cu_estimated": spent_cu,
              "elapsed_seconds_estimated": elapsed,
              "clean_boundary": False, "fallbacks": []}

    def gate(step):
        """Return a stop reason if the next unit must not start."""
        unit = step["unit"]
        est_cu = float(unit.get("estimated_cu", 0.0))
        est_sec = float(unit.get("estimated_seconds", 0.0))
        if batch_cu_cap is not None \
                and result["spent_cu_estimated"] + est_cu > batch_cu_cap:
            return (f"batch CU cap: spent "
                    f"{result['spent_cu_estimated']:.2f} + next "
                    f"{est_cu:.2f} > cap {batch_cu_cap:.2f} CU")
        if min_balance_floor_cu is not None:
            projected = (starting_balance_cu
                         - result["spent_cu_estimated"] - est_cu)
            if projected < min_balance_floor_cu:
                return (f"balance floor: projected balance "
                        f"{projected:.2f} < floor "
                        f"{min_balance_floor_cu:.2f} CU")
        if deadline is not None:
            finish = start + datetime.timedelta(
                seconds=result["elapsed_seconds_estimated"] + est_sec)
            if finish > deadline:
                return (f"hard deadline: unit would finish "
                        f"{finish.isoformat()} after deadline "
                        f"{deadline.isoformat()}")
        if result["elapsed_seconds_estimated"] + est_sec > wall_seconds:
            return (f"session wallclock: elapsed "
                    f"{result['elapsed_seconds_estimated']:.0f}s + next "
                    f"{est_sec:.0f}s > {wall_seconds:.0f}s "
                    f"({wall_hours} h ceiling)")
        return None

    def simulate(step):
        unit = step["unit"]
        label = {"bucket1_h3": "BUCKET1_H3",
                 "bucket2_wan": "BUCKET2_WAN",
                 "bonus_p3": "BONUS_P3"}[step["bucket"]]
        if step["fallback"]:
            log(f"FALLBACK {unit['id']}: {step['fallback_reason']}")
            result["fallbacks"].append(unit["id"])
        log(f"{label} {unit['id']} engine={step['effective_engine']} "
            f"priority={unit['priority']} frames={unit['frames']} "
            f"est_cu={float(unit.get('estimated_cu', 0.0)):.2f} "
            f"est_seconds={float(unit.get('estimated_seconds', 0.0)):.0f}")
        marker_dir = out / f"raw_{step['effective_engine']}"
        marker_dir.mkdir(parents=True, exist_ok=True)
        marker = marker_dir / f"{unit['id']}.dryrun.json"
        marker.write_text(json.dumps({
            "simulated": True, "unit_id": unit["id"],
            "engine": unit["engine"],
            "effective_engine": step["effective_engine"],
            "fallback": step["fallback"],
            "note": "dry-run marker, NOT a generated video",
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        entry = {"unit_id": unit["id"], "status": "DONE",
                 "simulated": True, "bucket": step["bucket"],
                 "engine": unit["engine"],
                 "effective_engine": step["effective_engine"],
                 "fallback": step["fallback"],
                 "estimated_cu": float(unit.get("estimated_cu", 0.0)),
                 "estimated_seconds": float(
                     unit.get("estimated_seconds", 0.0)),
                 "output_marker": str(marker.relative_to(out))}
        _append_ledger(ledger_path, entry)
        result["simulated_done"].append(unit["id"])
        result["spent_cu_estimated"] += entry["estimated_cu"]
        result["elapsed_seconds_estimated"] += entry["estimated_seconds"]
        log(f"DONE {unit['id']} (simulated, ledger appended)")

    boundary_pending = any(s["bucket"] == "bucket2_wan"
                           for s in main_steps)
    for step in main_steps:
        if step["bucket"] == "bucket2_wan" and boundary_pending:
            boundary_pending = False
            log("CLEAN_BOUNDARY vram_purge=simulated "
                "nvme_purge=simulated checkpoint=ledger_verified")
            result["clean_boundary"] = True
            if not boundary_recorded:
                _append_ledger(ledger_path, {
                    "event": "clean_boundary", "simulated": True,
                    "status": "RECORDED"})
                boundary_recorded = True
        reason = gate(step)
        if reason:
            result["stopped_reason"] = reason
            log(f"STOP before {step['unit']['id']}: {reason}")
            return result
        simulate(step)

    if bonus_steps:
        headrooms = []
        if batch_cu_cap is not None:
            headrooms.append(batch_cu_cap - result["spent_cu_estimated"])
        if min_balance_floor_cu is not None:
            headrooms.append(starting_balance_cu
                             - result["spent_cu_estimated"]
                             - min_balance_floor_cu)
        remaining_cu = min(headrooms) if headrooms else 0.0
        remaining_wall = wall_seconds - result["elapsed_seconds_estimated"]
        if remaining_cu > BONUS_MIN_REMAINING_CU \
                and remaining_wall > BONUS_MIN_REMAINING_WALL_SECONDS:
            log(f"BONUS_POOL open: remaining_cu={remaining_cu:.2f} "
                f"remaining_wall={remaining_wall:.0f}s")
            for step in bonus_steps:
                reason = gate(step)
                if reason:
                    result["stopped_reason"] = reason
                    log(f"STOP before {step['unit']['id']}: {reason}")
                    return result
                simulate(step)
        else:
            result["bonus_skipped"] = [s["unit"]["id"]
                                       for s in bonus_steps]
            log(f"BONUS_POOL closed: remaining_cu={remaining_cu:.2f} "
                f"(needs > {BONUS_MIN_REMAINING_CU}) "
                f"remaining_wall={remaining_wall:.0f}s (needs > "
                f"{BONUS_MIN_REMAINING_WALL_SECONDS:.0f}s); "
                f"skipping {result['bonus_skipped']}")
    log(f"SUMMARY simulated_done={result['simulated_done']} "
        f"spent_cu_estimated={result['spent_cu_estimated']:.2f} "
        f"elapsed_seconds_estimated="
        f"{result['elapsed_seconds_estimated']:.0f} "
        f"stopped_reason={result['stopped_reason']}")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Dual-bucket orchestrator (dry-run only in "
                    "v0.5.0-dev; live dual-engine execution is "
                    "NOT_VERIFIED).")
    parser.add_argument("--dry-run", action="store_true",
                        help="required; non-dry-run fails closed")
    parser.add_argument("--manifest", "--sample-manifest",
                        dest="manifest", required=True,
                        help="pipeline_manifest_v2 JSON path")
    parser.add_argument("--output-dir",
                        default="output/dual_bucket_dryrun")
    parser.add_argument("--batch-cu-cap", type=float, default=None)
    parser.add_argument("--min-balance-floor-cu", type=float,
                        default=None)
    parser.add_argument("--starting-balance-cu", type=float,
                        default=None)
    parser.add_argument("--hard-deadline-iso", default=None)
    parser.add_argument("--session-wallclock-hours", type=float,
                        default=None,
                        help="session wall clock in hours: default "
                             "4.0, per-task up to 12.0; >4.0 prints "
                             "a WARNING (original 14400 s ceiling, "
                             "long live session NOT_VERIFIED)")
    parser.add_argument("--has-interpolation-lora",
                        action="store_true",
                        help="depot probe found an interpolation LoRA")
    parser.add_argument("--now-iso", default=None,
                        help="override start time (testing)")
    args = parser.parse_args(argv)
    if not args.dry_run:
        print("REFUSED: dual_bucket_runner is dry-run only in "
              "v0.5.0-dev; live dual-engine execution is NOT_VERIFIED "
              "(Issue #34) and no GPU session was created.",
              file=sys.stderr)
        return 2
    manifest = load_manifest(args.manifest)
    defaults = manifest.get("dry_run_defaults") or {}

    def pick(cli_value, key):
        return cli_value if cli_value is not None else defaults.get(key)

    try:
        run_dry_run(
            manifest, args.output_dir,
            batch_cu_cap=pick(args.batch_cu_cap, "batch_cu_cap"),
            min_balance_floor_cu=pick(args.min_balance_floor_cu,
                                      "min_balance_floor_cu"),
            starting_balance_cu=pick(args.starting_balance_cu,
                                     "starting_balance_cu"),
            hard_deadline_iso=pick(args.hard_deadline_iso,
                                   "hard_deadline_iso"),
            session_wallclock_hours=pick(
                args.session_wallclock_hours, "session_wallclock_hours"),
            has_interpolation_lora=args.has_interpolation_lora,
            now=args.now_iso)
    except ValueError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

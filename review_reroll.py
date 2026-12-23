"""Review contact-sheet planning + REVIEW_QUEUE re-roll export.

Offline tooling for the dual-engine pipeline (v0.5.0-dev, Issue #34):
- ``contact_sheet_plan``: pure function mapping frames/fps to the
  first / 25% / 50% / 75% / last frame timestamps.
- ``extract_contact_sheet``: real ffmpeg extraction when given a real
  MP4; failures are reported, never papered over.
- ``export_reroll_manifest``: parse REVIEW_QUEUE.json entries
  (reroll / accept / reject, optional seed/prompt overrides) and emit
  a sub-manifest containing only the re-roll units, re-validated
  against the pipeline_manifest_v2 contract.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from dual_engine_manifest import load_manifest, validate_manifest

ACTIONS = ("reroll", "accept", "reject")
_FRACTIONS = (("first", 0.0), ("p25", 0.25), ("p50", 0.5),
              ("p75", 0.75), ("last", 1.0))


def contact_sheet_plan(frames, fps) -> list:
    if not isinstance(frames, int) or isinstance(frames, bool) \
            or frames < 1:
        raise ValueError(f"frames must be a positive integer, "
                         f"got {frames!r}")
    if not isinstance(fps, (int, float)) or isinstance(fps, bool) \
            or fps <= 0:
        raise ValueError(f"fps must be positive, got {fps!r}")
    plan = []
    for label, fraction in _FRACTIONS:
        frame = round(fraction * (frames - 1))
        plan.append({"label": label, "fraction": fraction,
                     "frame": frame,
                     "timestamp_s": frame / float(fps)})
    return plan


def extract_contact_sheet(mp4_path, output_jpg, frames, fps) -> Path:
    """Extract the 5 planned frames with ffmpeg and tile them.

    Raises FileNotFoundError for a missing input/ffmpeg and
    RuntimeError (with ffmpeg's stderr tail) on extraction failure.
    """
    source = Path(mp4_path)
    if not source.is_file():
        raise FileNotFoundError(f"input video not found: {source}")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg not found on PATH")
    plan = contact_sheet_plan(frames, fps)
    output = Path(output_jpg)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tiles = []
        for item in plan:
            tile = Path(tmp) / f"{item['label']}.jpg"
            cmd = [ffmpeg, "-y", "-v", "error",
                   "-ss", f"{item['timestamp_s']:.3f}",
                   "-i", str(source), "-frames:v", "1", str(tile)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0 or not tile.is_file():
                raise RuntimeError(
                    f"ffmpeg frame extraction failed at "
                    f"{item['label']} ({item['timestamp_s']:.3f}s): "
                    f"{proc.stderr.strip()[-500:]}")
            tiles.append(tile)
        inputs = []
        for tile in tiles:
            inputs += ["-i", str(tile)]
        cmd = [ffmpeg, "-y", "-v", "error", *inputs,
               "-filter_complex",
               f"hstack=inputs={len(tiles)}", str(output)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not output.is_file():
            raise RuntimeError(
                "ffmpeg contact-sheet tiling failed: "
                f"{proc.stderr.strip()[-500:]}")
    return output


def parse_review_queue(data) -> list:
    """Validate REVIEW_QUEUE data (list, or dict with a 'queue' list)."""
    if isinstance(data, dict):
        data = data.get("queue")
    if not isinstance(data, list):
        raise ValueError("review queue must be a list or an object "
                         "with a 'queue' list")
    seen = set()
    for entry in data:
        if not isinstance(entry, dict):
            raise ValueError(f"review entry must be an object: {entry!r}")
        unit_id = entry.get("unit_id")
        if not isinstance(unit_id, str) or not unit_id:
            raise ValueError(f"review entry missing unit_id: {entry!r}")
        if unit_id in seen:
            raise ValueError(f"duplicate review entry for {unit_id}")
        seen.add(unit_id)
        if entry.get("action") not in ACTIONS:
            raise ValueError(
                f"review action for {unit_id} must be one of "
                f"{ACTIONS}, got {entry.get('action')!r}")
        unknown = sorted(set(entry)
                         - {"unit_id", "action", "seed", "prompt",
                            "note"})
        if unknown:
            raise ValueError(
                f"review entry for {unit_id} has unknown field(s): "
                f"{', '.join(unknown)}")
    return data


def export_reroll_manifest(manifest, review_queue) -> dict:
    """Build a re-roll sub-manifest; the result must re-validate."""
    errors = validate_manifest(manifest)
    if errors:
        raise ValueError("source manifest invalid: " + "; ".join(
            e["message"] for e in errors))
    queue = parse_review_queue(review_queue)
    by_id = {u["id"]: u for u in manifest["units"]}
    units = []
    for entry in queue:
        unit_id = entry["unit_id"]
        if unit_id not in by_id:
            raise ValueError(
                f"review queue references unknown unit: {unit_id}")
        if entry["action"] != "reroll":
            continue
        unit = copy.deepcopy(by_id[unit_id])
        if "seed" in entry:
            unit["seed"] = entry["seed"]
        if "prompt" in entry:
            unit["prompt"] = entry["prompt"]
        units.append(unit)
    reroll = {"manifest_version": manifest["manifest_version"],
              "run_id": (manifest.get("run_id") or "reroll") + "-reroll",
              "units": units,
              "notes": "exported by review_reroll from REVIEW_QUEUE"}
    if units:
        errors = validate_manifest(reroll)
        if errors:
            raise ValueError("re-roll manifest invalid after "
                             "overrides: " + "; ".join(
                                 f"{e['unit_id']}:{e['field']}: "
                                 f"{e['message']}" for e in errors))
    return reroll


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Contact-sheet plan / REVIEW_QUEUE re-roll export "
                    "(offline).")
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="print contact-sheet frame plan")
    plan.add_argument("--frames", type=int, required=True)
    plan.add_argument("--fps", type=float, required=True)
    reroll = sub.add_parser("reroll", help="export re-roll manifest")
    reroll.add_argument("--manifest", required=True)
    reroll.add_argument("--review-queue", required=True)
    reroll.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "plan":
        print(json.dumps(contact_sheet_plan(args.frames, args.fps),
                         indent=2))
        return 0
    manifest = load_manifest(args.manifest)
    queue = json.loads(Path(args.review_queue).read_text(
        encoding="utf-8"))
    exported = export_reroll_manifest(manifest, queue)
    Path(args.output).write_text(
        json.dumps(exported, indent=2) + "\n", encoding="utf-8")
    print(f"reroll units: {[u['id'] for u in exported['units']]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

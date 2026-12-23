"""pipeline_manifest_v2 contract validator (v0.5.0-dev, Issue #34).

Offline only: validates a mixed MiniMax-H3-Ref2VA / Wan2.2 unit manifest
before any GPU is requested. This module never creates a session, never
touches Drive, and never spends CU.

Frame rules (fail-closed, same as the production engines):
- ``h3_ref2va``: ``frames % 17 == 5``, 1..2 reference images, and any
  ``<Picture N>`` prompt reference must exist in ``reference_images``.
- ``wan22_i2v``: ``frames % 4 == 1``, exactly 1 first-frame reference
  image, no ``end_image`` (use ``wan22_f2v`` for first/last-frame).
- ``wan22_f2v``: ``frames % 4 == 1``, exactly 1 first-frame reference
  image plus a required ``end_image``. Whether interpolation is actually
  available depends on the depot (see wan22_adapter.probe_depot); the
  dry-run runner falls back to ``wan22_i2v`` and labels it when no
  interpolation LoRA is present.

Numeric bounds reuse h3_task_spec constants so the two contracts cannot
drift apart silently.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from h3_task_spec import (
    ANIMATION_FRAMES_MAX,
    FPS_MAX,
    FPS_MIN,
    HEIGHT_MAX,
    HEIGHT_MIN,
    MAX_PROMPT_CHARS,
    SEED_MAX,
    SEED_MIN,
    WIDTH_MAX,
    WIDTH_MIN,
)

ENGINES = ("h3_ref2va", "wan22_i2v", "wan22_f2v")
WAN_ENGINES = ("wan22_i2v", "wan22_f2v")
PRIORITIES = ("P0", "P1", "P2", "P3")
MANIFEST_VERSION = 2

_UNIT_KEYS = {
    "id", "engine", "frames", "priority", "prompt",
    "reference_images", "end_image", "seed", "width", "height", "fps",
    "estimated_cu", "estimated_seconds",
}
_TOP_LEVEL_KEYS = {
    "manifest_version", "run_id", "units", "notes", "dry_run_defaults",
}
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_PICTURE_RE = re.compile(r"<Picture\s+(\d+)>")

WAN_FRAMES_MIN = 5
ESTIMATED_CU_MAX = 1000.0
ESTIMATED_SECONDS_MAX = 86400.0


def _err(errors, unit_id, field, message):
    errors.append({"unit_id": unit_id, "field": field, "message": message})


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return (isinstance(value, (int, float))
            and not isinstance(value, bool))


def validate_unit(unit) -> list:
    """Return a list of structured errors for one unit ([] == valid)."""
    errors = []
    if not isinstance(unit, dict):
        return [{"unit_id": None, "field": "unit",
                 "message": "unit must be an object"}]
    unit_id = unit.get("id") if isinstance(unit.get("id"), str) else None

    unknown = sorted(set(unit) - _UNIT_KEYS)
    if unknown:
        _err(errors, unit_id, ",".join(unknown),
             f"unknown unit field(s): {', '.join(unknown)}")

    if not unit_id or not _ID_RE.match(unit_id):
        _err(errors, unit_id, "id",
             "id must match [A-Za-z0-9][A-Za-z0-9_-]{0,63}")

    engine = unit.get("engine")
    if engine not in ENGINES:
        _err(errors, unit_id, "engine",
             f"engine must be one of {ENGINES}, got {engine!r}")
        engine = None

    if unit.get("priority") not in PRIORITIES:
        _err(errors, unit_id, "priority",
             f"priority must be one of {PRIORITIES}, "
             f"got {unit.get('priority')!r}")

    prompt = unit.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        _err(errors, unit_id, "prompt", "prompt must be a non-empty string")
        prompt = ""
    elif len(prompt) > MAX_PROMPT_CHARS:
        _err(errors, unit_id, "prompt",
             f"prompt exceeds {MAX_PROMPT_CHARS} characters")

    frames = unit.get("frames")
    if not _is_int(frames):
        _err(errors, unit_id, "frames", "frames must be an integer")
        frames = None
    elif engine == "h3_ref2va":
        if frames % 17 != 5:
            _err(errors, unit_id, "frames",
                 f"h3_ref2va frames={frames} violates frames % 17 == 5")
        if not 17 <= frames <= ANIMATION_FRAMES_MAX:
            _err(errors, unit_id, "frames",
                 f"h3_ref2va frames={frames} outside "
                 f"17..{ANIMATION_FRAMES_MAX}")
    elif engine in WAN_ENGINES:
        if frames % 4 != 1:
            _err(errors, unit_id, "frames",
                 f"{engine} frames={frames} violates frames % 4 == 1")
        if not WAN_FRAMES_MIN <= frames <= ANIMATION_FRAMES_MAX:
            _err(errors, unit_id, "frames",
                 f"{engine} frames={frames} outside "
                 f"{WAN_FRAMES_MIN}..{ANIMATION_FRAMES_MAX}")

    refs = unit.get("reference_images", [])
    if not isinstance(refs, list) or not all(
            isinstance(r, str) and r.strip() for r in refs):
        _err(errors, unit_id, "reference_images",
             "reference_images must be a list of non-empty strings")
        refs = []
    end_image = unit.get("end_image")
    if end_image is not None and not (
            isinstance(end_image, str) and end_image.strip()):
        _err(errors, unit_id, "end_image",
             "end_image must be a non-empty string when present")
        end_image = None

    if engine == "h3_ref2va":
        if not 1 <= len(refs) <= 2:
            _err(errors, unit_id, "reference_images",
                 f"h3_ref2va requires 1..2 reference images, "
                 f"got {len(refs)}")
        if end_image is not None:
            _err(errors, unit_id, "end_image",
                 "h3_ref2va does not accept end_image")
        for match in _PICTURE_RE.finditer(prompt):
            n = int(match.group(1))
            if not 1 <= n <= len(refs):
                _err(errors, unit_id, "prompt",
                     f"<Picture {n}> has no matching reference image "
                     f"({len(refs)} provided)")
    elif engine == "wan22_i2v":
        if len(refs) != 1:
            _err(errors, unit_id, "reference_images",
                 f"wan22_i2v requires exactly 1 first-frame reference "
                 f"image, got {len(refs)}")
        if end_image is not None:
            _err(errors, unit_id, "end_image",
                 "wan22_i2v does not accept end_image; "
                 "use wan22_f2v for first/last-frame units")
    elif engine == "wan22_f2v":
        if len(refs) != 1:
            _err(errors, unit_id, "reference_images",
                 f"wan22_f2v requires exactly 1 first-frame reference "
                 f"image, got {len(refs)}")
        if end_image is None:
            _err(errors, unit_id, "end_image",
                 "wan22_f2v requires end_image")

    for field, lo, hi in (("width", WIDTH_MIN, WIDTH_MAX),
                          ("height", HEIGHT_MIN, HEIGHT_MAX),
                          ("fps", FPS_MIN, FPS_MAX),
                          ("seed", SEED_MIN, SEED_MAX)):
        if field in unit:
            value = unit[field]
            if not _is_int(value) or not lo <= value <= hi:
                _err(errors, unit_id, field,
                     f"{field} must be an integer in {lo}..{hi}, "
                     f"got {value!r}")
    if "estimated_cu" in unit:
        value = unit["estimated_cu"]
        if not _is_number(value) or not 0 <= value <= ESTIMATED_CU_MAX:
            _err(errors, unit_id, "estimated_cu",
                 f"estimated_cu must be a number in "
                 f"0..{ESTIMATED_CU_MAX}, got {value!r}")
    if "estimated_seconds" in unit:
        value = unit["estimated_seconds"]
        if not _is_number(value) or not 0 < value <= ESTIMATED_SECONDS_MAX:
            _err(errors, unit_id, "estimated_seconds",
                 f"estimated_seconds must be a number in "
                 f"(0, {ESTIMATED_SECONDS_MAX}], got {value!r}")
    return errors


def validate_manifest(manifest) -> list:
    """Return structured errors for a whole manifest ([] == valid)."""
    errors = []
    if not isinstance(manifest, dict):
        return [{"unit_id": None, "field": "manifest",
                 "message": "manifest must be an object"}]
    unknown = sorted(set(manifest) - _TOP_LEVEL_KEYS)
    if unknown:
        _err(errors, None, ",".join(unknown),
             f"unknown top-level field(s): {', '.join(unknown)}")
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        _err(errors, None, "manifest_version",
             f"manifest_version must be {MANIFEST_VERSION}, "
             f"got {manifest.get('manifest_version')!r}")
    run_id = manifest.get("run_id")
    if run_id is not None and not (
            isinstance(run_id, str) and _ID_RE.match(run_id)):
        _err(errors, None, "run_id",
             "run_id must match [A-Za-z0-9][A-Za-z0-9_-]{0,63}")
    units = manifest.get("units")
    if not isinstance(units, list) or not units:
        _err(errors, None, "units", "units must be a non-empty list")
        return errors
    seen = set()
    for unit in units:
        errors.extend(validate_unit(unit))
        if isinstance(unit, dict) and isinstance(unit.get("id"), str):
            if unit["id"] in seen:
                _err(errors, unit["id"], "id",
                     f"duplicate unit id: {unit['id']}")
            seen.add(unit["id"])
    return errors


def load_manifest(path) -> dict:
    """Load and validate a manifest file; raise ValueError if invalid."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    errors = validate_manifest(data)
    if errors:
        raise ValueError(
            "pipeline_manifest_v2 invalid: "
            + "; ".join(f"{e['unit_id'] or '-'}:{e['field']}: {e['message']}"
                        for e in errors))
    return data


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a pipeline_manifest_v2 JSON file (offline).")
    parser.add_argument("manifest", help="path to the manifest JSON")
    args = parser.parse_args(argv)
    data = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    errors = validate_manifest(data)
    if errors:
        print(json.dumps({"valid": False, "errors": errors}, indent=2))
        return 1
    print(json.dumps({"valid": True, "units": len(data["units"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

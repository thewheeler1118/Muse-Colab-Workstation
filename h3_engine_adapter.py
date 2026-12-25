"""MiniMax-H3-Ref2VA side of the dual-engine contract (v0.5.0-dev).

This is a thin offline wrapper only. Real H3 generation stays exactly
where v0.4.3 put it -- the production controller (``h3_controller.py``)
with its budget ledger, lease registry, and watchdog. No new inference
entry point is created here, and ``generate_unit`` refuses rather than
bypassing the controller's CU gates.
"""
from __future__ import annotations

from pathlib import Path

from dual_engine_manifest import validate_unit
from wan22_adapter import NotVerifiedError

GENERATION_ENTRYPOINT = (
    "h3_controller.py (v0.4.3 production controller; "
    "no new inference entry point in v0.5.0-dev)")


def validate_h3_unit(unit) -> list:
    """Validate one h3_ref2va unit (frames % 17 == 5, 1..2 refs,
    <Picture N> references consistent with reference_images)."""
    errors = validate_unit(unit)
    if isinstance(unit, dict) and unit.get("engine") != "h3_ref2va":
        errors.append({"unit_id": unit.get("id"), "field": "engine",
                       "message": "h3 adapter only accepts "
                                  f"'h3_ref2va', got "
                                  f"{unit.get('engine')!r}"})
    return errors


def probe_local_depot(path) -> dict:
    """Local-filesystem depot check only (no Drive, no READY claim).

    The authoritative H3 depot verification remains the controller's
    Drive-API READY-manifest check at live-run time; a local directory
    listing can never upgrade itself into that claim.
    """
    root = Path(path)
    if not root.is_dir():
        return {"ready": False, "present_files": [], "weight_files": [],
                "generation_entrypoint": GENERATION_ENTRYPOINT,
                "reasons": [f"local depot path does not exist: {root}"]}
    present = sorted(p.relative_to(root).as_posix()
                     for p in root.rglob("*") if p.is_file())
    weights = [f for f in present if f.endswith(".safetensors")]
    return {"ready": False, "present_files": present,
            "weight_files": weights,
            "generation_entrypoint": GENERATION_ENTRYPOINT,
            "reasons": ["local listing only; H3 depot READY status is "
                        "verified by h3_controller against Drive at "
                        "live-run time, never from a local probe"]}


def generate_unit(unit, output_mp4=None):
    """Refuse: H3 generation must go through the v0.4.3 controller."""
    errors = validate_h3_unit(unit)
    if errors:
        raise ValueError("invalid H3 unit: " + "; ".join(
            f"{e['field']}: {e['message']}" for e in errors))
    raise NotVerifiedError(
        "h3_engine_adapter does not generate; submit the unit through "
        + GENERATION_ENTRYPOINT)

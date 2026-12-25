"""Wan2.2 depot probe + offline adapter guards (v0.5.0-dev, Issue #34).

Honest status: the 2026-12-23 zero-CU probe found the user's Wan2.2
Drive folder (``Wan2.2-I2V-A14B-Diffusers``; real folder ID is resolved
from gitignored local config at live-run time, placeholder
``EXAMPLE_WAN22_FOLDER_ID`` in committed files) holding only a
``model_cache_manifest.json`` (``CACHE_INITIALIZED``) and zero weights.
That changed on 2026-12-25: the pinned Diffusers weights
(``Wan-AI/Wan2.2-I2V-A14B-Diffusers@596658fd``) plus the Morphic
interpolation LoRA finished syncing to Drive -- 51/51 files dual
verified (SHA-256 vs Hugging Face, MD5 vs Drive server), manifest
status ``READY``, 126.62 GB total, probe ``ready=True``,
``dual_expert=True``, LoRA DETECTED, mode ``wan22_f2v``. Live loading,
generation, and LoRA compatibility in a Diffusers pipeline remain
``NOT_VERIFIED`` until a GPU smoke test.

Therefore this module implements only what can be verified offline:
depot probing against real filesystem evidence, unit validation, VRAM
strategy selection, and path-safe local staging/purge. Model loading
and generation FAIL CLOSED: ``DepotNotReadyError`` when weights are
missing, ``NotVerifiedError`` even when a depot looks complete, because
no Wan2.2 workflow has been live-verified in this workstation yet.
Nothing here creates a GPU session or spends CU.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from dual_engine_manifest import WAN_ENGINES, validate_unit

PINNED_MODEL_ID = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
PINNED_REVISION = "596658fd9ca6b7b71d5057529bbf319ecbc61d74"
EXAMPLE_FOLDER_ID = "EXAMPLE_WAN22_FOLDER_ID"
MANIFEST_NAME = "model_cache_manifest.json"
COMPONENTS = ("scheduler", "text_encoder", "tokenizer",
              "transformer", "transformer_2", "vae")


class DepotNotReadyError(RuntimeError):
    """Raised when the Wan2.2 depot lacks the weights it claims."""


class NotVerifiedError(RuntimeError):
    """Raised for live paths that have no verified workflow yet."""


def _is_interpolation_lora(rel_path: str) -> bool:
    name = rel_path.lower()
    return name.endswith(".safetensors") and "lora" in name and (
        "interpol" in name or "morphic" in name or "frames-to-video" in name)


def _probe_result(**overrides):
    result = {
        "ready": False,
        "format": "unknown",
        "model_id": None,
        "revision": None,
        "status": None,
        "present_files": [],
        "missing_files": [],
        "weight_files": [],
        "dual_expert": False,
        "has_interpolation_lora": False,
        "reasons": [],
    }
    result.update(overrides)
    return result


def _probe_from_manifest(manifest: dict, present: list) -> dict:
    """Probe given a parsed manifest and the files actually present."""
    expected = [f for f in manifest.get("files", []) if isinstance(f, str)]
    present_set = set(present)
    missing = [f for f in expected if f not in present_set]
    weights = [f for f in present if f.endswith(".safetensors")]
    dual = (any(f.startswith("transformer/") and f.endswith(".safetensors")
                for f in present)
            and any(f.startswith("transformer_2/")
                    and f.endswith(".safetensors") for f in present))
    reasons = []
    status = manifest.get("status")
    if status != "READY":
        reasons.append(
            f"manifest status is {status!r}, not 'READY' "
            "(a manifest alone is not proof of a depot)")
    if missing:
        reasons.append(
            f"{len(missing)} of {len(expected)} listed files are missing "
            f"on disk (weights present: {len(weights)})")
    if not expected:
        reasons.append("manifest lists no files; cannot verify depot")
    ready = bool(expected) and not missing and status == "READY"
    return _probe_result(
        ready=ready,
        format="diffusers_i2v_a14b" if dual else "manifest_only",
        model_id=manifest.get("model_id"),
        revision=manifest.get("revision"),
        status=status,
        present_files=sorted(present),
        missing_files=missing,
        weight_files=sorted(weights),
        dual_expert=dual,
        has_interpolation_lora=any(_is_interpolation_lora(f)
                                   for f in present),
        reasons=reasons,
    )


def probe_depot(source) -> dict:
    """Probe a Wan2.2 depot from filesystem evidence only.

    ``source`` may be a local directory path, a path to a
    ``model_cache_manifest.json``, or an already-parsed manifest dict.
    A bare dict carries no filesystem evidence, so it can never report
    ``ready=True`` (fail-closed). Drive IDs found in a manifest are
    deliberately never echoed back.
    """
    if isinstance(source, dict):
        return _probe_from_manifest(source, present=[])
    path = Path(source)
    if path.is_file():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        # A manifest file alone proves nothing about its neighbours
        # unless it sits inside the depot directory; check siblings.
        present = [p.relative_to(path.parent).as_posix()
                   for p in path.parent.rglob("*") if p.is_file()]
        return _probe_from_manifest(manifest, present=present)
    if not path.is_dir():
        return _probe_result(
            reasons=[f"depot path does not exist: {path}"])
    present = [p.relative_to(path).as_posix()
               for p in path.rglob("*") if p.is_file()]
    manifest_path = path / MANIFEST_NAME
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return _probe_from_manifest(manifest, present=present)
    # No manifest: judge the directory structure itself.
    weights = [f for f in present if f.endswith(".safetensors")]
    dual = (any(f.startswith("transformer/") and f.endswith(".safetensors")
                for f in present)
            and any(f.startswith("transformer_2/")
                    and f.endswith(".safetensors") for f in present))
    components_present = {f.split("/")[0] for f in present}
    root_weights = [f for f in weights if "/" not in f]
    if dual and {"text_encoder", "vae"} <= components_present:
        return _probe_result(
            ready=True, format="diffusers_i2v_a14b",
            present_files=sorted(present), weight_files=sorted(weights),
            dual_expert=True,
            has_interpolation_lora=any(_is_interpolation_lora(f)
                                       for f in present),
            reasons=["no manifest; structure looks like a complete "
                     "Diffusers I2V-A14B depot (dual expert + "
                     "text_encoder + vae), but no pinned-revision "
                     "manifest verified it"])
    if root_weights and not dual:
        return _probe_result(
            ready=True, format="single_file_safetensors",
            present_files=sorted(present), weight_files=sorted(weights),
            has_interpolation_lora=any(_is_interpolation_lora(f)
                                       for f in present),
            reasons=["single-file safetensors depot; which Wan2.2 "
                     "variant it is cannot be verified offline"])
    return _probe_result(
        format="incomplete",
        present_files=sorted(present), weight_files=sorted(weights),
        dual_expert=dual,
        has_interpolation_lora=any(_is_interpolation_lora(f)
                                   for f in present),
        reasons=["no manifest and no complete Diffusers structure "
                 f"(components present: {sorted(components_present)}; "
                 f"weight files: {len(weights)})"])


def validate_wan_unit(unit) -> list:
    """Validate one Wan unit (reuses the manifest contract rules)."""
    errors = validate_unit(unit)
    if isinstance(unit, dict) and unit.get("engine") not in WAN_ENGINES:
        errors.append({"unit_id": unit.get("id"), "field": "engine",
                       "message": f"wan22 adapter only accepts "
                                  f"{WAN_ENGINES}, got "
                                  f"{unit.get('engine')!r}"})
    return errors


def vram_strategy(total_memory_gb) -> dict:
    """Pure VRAM-tier strategy suggestion (no GPU is touched)."""
    if not isinstance(total_memory_gb, (int, float)) \
            or isinstance(total_memory_gb, bool) or total_memory_gb <= 0:
        raise ValueError(
            f"total_memory_gb must be a positive number, "
            f"got {total_memory_gb!r}")
    if total_memory_gb <= 24:
        tier, flags = "le_24gb", ["t5_cpu", "model_cpu_offload",
                                  "vae_tiling"]
    elif total_memory_gb <= 40:
        tier, flags = "le_40gb", ["t5_cpu", "model_cpu_offload",
                                  "vae_tiling"]
    elif total_memory_gb <= 96:
        # Dual 14B MoE experts + T5-XXL fully resident is ~80-90+ GB,
        # so A100 80 GB and G4 96 GB still need offload + tiling.
        tier, flags = "le_96gb", ["model_cpu_offload", "vae_tiling"]
    else:
        tier, flags = "gt_96gb", []
    return {"tier": tier, "total_memory_gb": total_memory_gb,
            "flags": flags, "full_speed": not flags}


def _require_ready(source) -> dict:
    probe = probe_depot(source)
    if not probe["ready"]:
        missing = probe["missing_files"]
        detail = "; ".join(probe["reasons"]) or "depot not ready"
        if missing:
            detail += (f"; first missing files: "
                       f"{', '.join(missing[:5])}"
                       f"{' ...' if len(missing) > 5 else ''}")
        raise DepotNotReadyError(
            f"Wan2.2 depot is not ready (fail-closed): {detail}")
    return probe


def load_model(source, device_info=None):
    """Fail-closed: no verified Wan2.2 load path exists yet."""
    _require_ready(source)
    raise NotVerifiedError(
        "Wan2.2 depot looks complete, but no load/generate workflow "
        "has been live-verified in this workstation (NOT_VERIFIED, "
        "Issue #34); refusing to pretend otherwise")


def generate_unit(unit, source, output_mp4=None):
    """Fail-closed: never fabricates a generated video."""
    errors = validate_wan_unit(unit)
    if errors:
        raise ValueError("invalid Wan unit: " + "; ".join(
            f"{e['field']}: {e['message']}" for e in errors))
    _require_ready(source)
    raise NotVerifiedError(
        "Wan2.2 generation is NOT_VERIFIED (Issue #34): weights, "
        "workflow, and a live acceptance run are still missing")


def _resolve_inside(path: Path, allowed_root: Path, what: str) -> Path:
    resolved = path.resolve()
    root = allowed_root.resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError(
            f"{what} {resolved} is outside the allowed root {root}")
    return resolved


def stage_weights_to_nvme(source_dir, dest_dir, allowed_root) -> list:
    """Copy depot files into a staging dir under ``allowed_root``.

    Local-filesystem only (the Colab NVMe path is the same code with a
    different allowed root, but that live use is NOT_VERIFIED).
    Refuses symlinks, refuses staging inside the source tree, and
    refuses any destination outside ``allowed_root``.
    """
    source = Path(source_dir).resolve()
    if not source.is_dir():
        raise DepotNotReadyError(f"source depot not found: {source}")
    dest = _resolve_inside(Path(dest_dir), Path(allowed_root),
                            "staging destination")
    if dest == source or source in dest.parents:
        raise ValueError("staging destination must not be inside "
                         "the source depot")
    staged = []
    for item in sorted(source.rglob("*")):
        if item.is_symlink():
            raise ValueError(f"refusing to stage symlink: {item}")
        if not item.is_file():
            continue
        rel = item.relative_to(source)
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, target)
        staged.append(rel.as_posix())
    return staged


def purge_staged(dest_dir, allowed_root) -> None:
    """Remove a staging dir, only if strictly inside ``allowed_root``."""
    dest = _resolve_inside(Path(dest_dir), Path(allowed_root),
                            "purge target")
    if dest == Path(allowed_root).resolve():
        raise ValueError("refusing to purge the allowed root itself")
    if dest.exists():
        shutil.rmtree(dest)

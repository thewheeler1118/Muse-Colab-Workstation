"""v0.5.0-dev Wan2.2 adapter probe/guard tests (Issue #34).

Fixtures mirror the 2026-12-23 zero-CU probe: a manifest listing 50
files with status CACHE_INITIALIZED and zero weight files on disk.
No real Drive IDs appear in fixtures.
"""
import json
import tempfile
import unittest
from pathlib import Path

import wan22_adapter
from wan22_adapter import (
    DepotNotReadyError,
    NotVerifiedError,
    generate_unit,
    load_model,
    probe_depot,
    purge_staged,
    stage_weights_to_nvme,
    vram_strategy,
)

EXPECTED_FILES = (
    ["model_index.json", "scheduler/scheduler_config.json",
     "text_encoder/config.json",
     "text_encoder/model-00001-of-00003.safetensors",
     "tokenizer/tokenizer.json",
     "vae/config.json", "vae/diffusion_pytorch_model.safetensors"]
    + [f"transformer/diffusion_pytorch_model-{i:05d}-of-00012.safetensors"
       for i in range(1, 13)]
    + [f"transformer_2/diffusion_pytorch_model-{i:05d}-of-00012.safetensors"
       for i in range(1, 13)])


def manifest_dict(status="CACHE_INITIALIZED"):
    return {"status": status,
            "model_id": "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
            "revision": wan22_adapter.PINNED_REVISION,
            "drive_folder_id": "EXAMPLE_WAN22_FOLDER_ID",
            "files": list(EXPECTED_FILES),
            "total_files": len(EXPECTED_FILES)}


class Wan22ProbeTest(unittest.TestCase):
    def test_manifest_only_dict_is_not_ready(self):
        probe = probe_depot(manifest_dict())
        self.assertFalse(probe["ready"])
        self.assertEqual(probe["format"], "manifest_only")
        self.assertEqual(probe["missing_files"], EXPECTED_FILES)
        self.assertEqual(probe["weight_files"], [])
        self.assertFalse(probe["has_interpolation_lora"])
        self.assertNotIn("EXAMPLE_WAN22_FOLDER_ID",
                         json.dumps(probe))

    def test_manifest_only_directory_is_not_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model_cache_manifest.json").write_text(
                json.dumps(manifest_dict()))
            probe = probe_depot(root)
            self.assertFalse(probe["ready"])
            self.assertEqual(len(probe["missing_files"]),
                             len(EXPECTED_FILES))
            self.assertTrue(any("CACHE_INITIALIZED" in r
                                for r in probe["reasons"]))

    def test_complete_diffusers_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel in EXPECTED_FILES:
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"x")
            (root / "model_cache_manifest.json").write_text(
                json.dumps(manifest_dict(status="READY")))
            probe = probe_depot(root)
            self.assertTrue(probe["ready"], probe["reasons"])
            self.assertTrue(probe["dual_expert"])
            self.assertEqual(probe["format"], "diffusers_i2v_a14b")
            self.assertEqual(probe["missing_files"], [])

    def test_interpolation_lora_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "transformer").mkdir()
            (root / "transformer" / "w.safetensors").write_bytes(b"x")
            (root / "transformer_2").mkdir()
            (root / "transformer_2" / "w.safetensors").write_bytes(b"x")
            (root / "text_encoder").mkdir()
            (root / "text_encoder" / "w.safetensors").write_bytes(b"x")
            (root / "vae").mkdir()
            (root / "vae" / "w.safetensors").write_bytes(b"x")
            (root / "lora_interpolation_high_noise_final.safetensors"
             ).write_bytes(b"x")
            probe = probe_depot(root)
            self.assertTrue(probe["has_interpolation_lora"])
            self.assertTrue(probe["ready"])

    def test_single_file_and_missing_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "wan22.safetensors").write_bytes(b"x")
            probe = probe_depot(root)
            self.assertEqual(probe["format"], "single_file_safetensors")
            self.assertTrue(probe["ready"])
        probe = probe_depot("/nonexistent/wan22-depot")
        self.assertFalse(probe["ready"])

    def test_generate_and_load_fail_closed(self):
        unit = {"id": "wan-a", "engine": "wan22_i2v", "frames": 81,
                "priority": "P1", "prompt": "action",
                "reference_images": ["EXAMPLE_FIRST_FRAME"]}
        with self.assertRaises(DepotNotReadyError):
            generate_unit(unit, manifest_dict())
        with self.assertRaises(DepotNotReadyError):
            load_model(manifest_dict())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "wan22.safetensors").write_bytes(b"x")
            # Depot complete but workflow unverified: still refuse.
            with self.assertRaises(NotVerifiedError):
                generate_unit(unit, root)
            with self.assertRaises(NotVerifiedError):
                load_model(root)

    def test_vram_strategy_tiers(self):
        self.assertIn("t5_cpu", vram_strategy(24)["flags"])
        self.assertIn("model_cpu_offload", vram_strategy(40)["flags"])
        self.assertIn("vae_tiling", vram_strategy(40)["flags"])
        self.assertFalse(vram_strategy(80)["full_speed"])
        self.assertEqual(vram_strategy(80)["flags"],
                         ["model_cpu_offload", "vae_tiling"])
        self.assertFalse(vram_strategy(96)["full_speed"])
        self.assertEqual(vram_strategy(96)["flags"],
                         ["model_cpu_offload", "vae_tiling"])
        self.assertTrue(vram_strategy(97)["full_speed"])
        self.assertEqual(vram_strategy(128)["flags"], [])
        with self.assertRaises(ValueError):
            vram_strategy(0)

    def test_stage_and_purge_path_safety(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = base / "depot"
            (source / "vae").mkdir(parents=True)
            (source / "vae" / "w.safetensors").write_bytes(b"weights")
            allowed = base / "nvme"
            allowed.mkdir()
            staged = stage_weights_to_nvme(
                source, allowed / "wan22", allowed)
            self.assertEqual(staged, ["vae/w.safetensors"])
            self.assertTrue(
                (allowed / "wan22" / "vae" / "w.safetensors").is_file())
            with self.assertRaises(ValueError):
                stage_weights_to_nvme(source, base / "escape", allowed)
            with self.assertRaises(ValueError):
                purge_staged(base / "escape", allowed)
            with self.assertRaises(ValueError):
                purge_staged(allowed, allowed)
            purge_staged(allowed / "wan22", allowed)
            self.assertFalse((allowed / "wan22").exists())


if __name__ == "__main__":
    unittest.main()

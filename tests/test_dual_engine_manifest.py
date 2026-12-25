"""v0.5.0-dev dual-engine manifest contract tests (Issue #34)."""
import copy
import json
import unittest
from pathlib import Path

from dual_engine_manifest import (
    load_manifest,
    validate_manifest,
    validate_unit,
)
from h3_engine_adapter import validate_h3_unit

ROOT = Path(__file__).resolve().parents[1]


def h3_unit(**overrides):
    unit = {"id": "h3-a", "engine": "h3_ref2va", "frames": 294,
            "priority": "P0", "prompt": "Use <Picture 1> as reference.",
            "reference_images": ["EXAMPLE_REF_1"]}
    unit.update(overrides)
    return unit


def wan_unit(**overrides):
    unit = {"id": "wan-a", "engine": "wan22_i2v", "frames": 81,
            "priority": "P1", "prompt": "Fast break, no dialogue.",
            "reference_images": ["EXAMPLE_FIRST_FRAME"]}
    unit.update(overrides)
    return unit


def manifest(units):
    return {"manifest_version": 2, "run_id": "test-run", "units": units}


class DualEngineManifestTest(unittest.TestCase):
    def test_valid_mixed_manifest(self):
        data = manifest([h3_unit(), wan_unit()])
        self.assertEqual(validate_manifest(data), [])

    def test_sample_manifest_valid_and_loadable(self):
        path = ROOT / "schemas" / "sample_v05_dual_manifest.json"
        data = load_manifest(path)
        engines = {u["engine"] for u in data["units"]}
        self.assertEqual(engines,
                         {"h3_ref2va", "wan22_i2v", "wan22_f2v"})
        self.assertEqual({u["priority"] for u in data["units"]},
                         {"P0", "P1", "P2", "P3"})

    def test_schema_file_is_valid_json(self):
        schema = json.loads(
            (ROOT / "schemas"
             / "pipeline_manifest_v2.schema.json").read_text())
        self.assertEqual(schema["properties"]["manifest_version"],
                         {"const": 2})

    def test_h3_frame_rule(self):
        self.assertEqual(validate_unit(h3_unit(frames=294)), [])
        self.assertEqual(validate_unit(h3_unit(frames=345)), [])
        errors = validate_unit(h3_unit(frames=289))
        self.assertTrue(any("% 17" in e["message"] for e in errors))

    def test_wan_frame_rule(self):
        for frames in (49, 65, 81, 97, 121):
            self.assertEqual(validate_unit(wan_unit(frames=frames)), [])
        errors = validate_unit(wan_unit(frames=80))
        self.assertTrue(any("% 4" in e["message"] for e in errors))

    def test_h3_reference_slots(self):
        self.assertTrue(validate_unit(h3_unit(reference_images=[])))
        self.assertTrue(validate_unit(h3_unit(
            reference_images=["A", "B", "C"],
            prompt="Use <Picture 1>.")))
        two = h3_unit(reference_images=["A", "B"],
                      prompt="<Picture 1> and <Picture 2>.")
        self.assertEqual(validate_unit(two), [])

    def test_h3_picture_reference_must_exist(self):
        errors = validate_unit(h3_unit(
            prompt="Use <Picture 2> as reference."))
        self.assertTrue(any("<Picture 2>" in e["message"]
                            for e in errors))
        self.assertTrue(validate_h3_unit(wan_unit()))

    def test_wan_i2v_exactly_one_reference_no_end_image(self):
        self.assertTrue(validate_unit(wan_unit(reference_images=[])))
        self.assertTrue(validate_unit(
            wan_unit(reference_images=["A", "B"])))
        self.assertTrue(validate_unit(
            wan_unit(end_image="EXAMPLE_END")))

    def test_wan_f2v_requires_end_image(self):
        f2v = wan_unit(engine="wan22_f2v")
        self.assertTrue(validate_unit(f2v))
        f2v["end_image"] = "EXAMPLE_END"
        self.assertEqual(validate_unit(f2v), [])

    def test_duplicate_ids_and_bad_priority(self):
        data = manifest([h3_unit(), h3_unit()])
        errors = validate_manifest(data)
        self.assertTrue(any("duplicate" in e["message"] for e in errors))
        self.assertTrue(validate_unit(h3_unit(priority="P9")))

    def test_numeric_bounds_and_unknown_fields(self):
        self.assertTrue(validate_unit(h3_unit(width=10)))
        self.assertTrue(validate_unit(h3_unit(fps=0)))
        self.assertTrue(validate_unit(h3_unit(seed=-1)))
        self.assertTrue(validate_unit(h3_unit(estimated_cu=-1)))
        self.assertTrue(validate_unit(h3_unit(frames=True)))
        bad = h3_unit()
        bad["surprise"] = 1
        self.assertTrue(validate_unit(bad))

    def test_wrong_manifest_version(self):
        data = manifest([h3_unit()])
        data["manifest_version"] = 1
        self.assertTrue(validate_manifest(data))
        data = copy.deepcopy(data)
        data["manifest_version"] = 2
        data["units"] = []
        self.assertTrue(validate_manifest(data))


if __name__ == "__main__":
    unittest.main()

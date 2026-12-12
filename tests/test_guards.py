import copy
import json
from pathlib import Path

import pytest

from cadseq.data import validate_manifest
from cadseq.geometry import execute


def test_group_split_and_duplicate_design_guards():
    manifest = {
        "samples": [
            {"group": "a", "split": "train", "sha256": "one"},
            {"group": "b", "split": "test", "sha256": "two"},
        ]
    }
    validate_manifest(manifest)
    leaked = copy.deepcopy(manifest)
    leaked["samples"][1]["group"] = "a"
    with pytest.raises(ValueError, match="multiple splits"):
        validate_manifest(leaked)
    duplicate = copy.deepcopy(manifest)
    duplicate["samples"][1]["sha256"] = "one"
    with pytest.raises(ValueError, match="fingerprint"):
        validate_manifest(duplicate)


def test_disconnected_join_and_ineffective_cut_are_rejected():
    base = [
        {"type": "SKETCH_RECT", "params": {"width": 20, "height": 20, "z": 0}},
        {"type": "EXTRUDE_NEW", "params": {"distance": 5}},
    ]
    sketch = {
        "type": "SKETCH_CIRCLE",
        "params": {"x": 10, "y": 10, "z": 10, "radius": 2},
    }
    with pytest.raises(ValueError, match="connected"):
        execute(base + [sketch, {"type": "EXTRUDE_JOIN", "params": {"distance": 2}}])
    with pytest.raises(ValueError, match="effect"):
        execute(base + [sketch, {"type": "EXTRUDE_CUT", "params": {"distance": 2}}])


def test_published_artifact_hashes():
    import hashlib

    root = Path(__file__).resolve().parents[1]
    manifest = root / "artifacts/manifest.json"
    if not manifest.exists():
        pytest.skip("Inference artifacts have not been packaged")
    for row in json.loads(manifest.read_text()):
        assert (
            hashlib.sha256((root / "artifacts" / row["file"]).read_bytes()).hexdigest()
            == row["sha256"]
        )

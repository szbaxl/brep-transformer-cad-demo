import numpy as np
import pytest

from cadseq.gallery import parse_history, match_final_faces
from cadseq.geometry import execute, graph_from_shape
from cadseq.data import program
from cadseq.evaluate import edit_distance


def test_schema_converts_units_and_checks_entity_dependencies():
    data = {
        "timeline": [{"index": 0, "entity": "s"}, {"index": 1, "entity": "e"}],
        "entities": {
            "s": {"type": "Sketch", "profiles": {"p": {}}, "curves": {}},
            "e": {
                "type": "ExtrudeFeature",
                "profiles": [{"sketch": "s", "profile": "p"}],
                "operation": "CutFeatureOperation",
                "extent_type": "OneSideFeatureExtentType",
                "extent_one": {
                    "distance": {"value": -1.2},
                    "taper_angle": {"value": 0.1},
                },
            },
        },
    }
    h = parse_history(data)
    assert h[1]["distance_one_mm"] == -12.0
    assert h[1]["taper_one_rad"] == 0.1
    data["entities"]["e"]["profiles"][0]["sketch"] = "missing"
    with pytest.raises(ValueError, match="dependency"):
        parse_history(data)


def test_point_mapping_rejects_ambiguous_anchors():
    shape = execute(program(np.random.default_rng(3), "base"))
    g, faces = graph_from_shape(shape)
    # Repeated anchors cannot define a bijection, even when face counts agree.
    entries = {
        str(i): {
            "point_on_face": dict(x=0, y=0, z=0),
            "surface_type": "PlaneSurfaceType",
        }
        for i in range(len(faces))
    }
    data = {
        "timeline": [{"index": 0, "entity": "e"}],
        "entities": {"e": {"type": "ExtrudeFeature", "faces": entries}},
    }
    with pytest.raises(ValueError, match="ambiguous"):
        match_final_faces(data, faces, g["scale"])


def test_edit_distance():
    assert edit_distance([3, 5, 2], [3, 5, 4, 7, 2]) == 2
    assert edit_distance([], []) == 0

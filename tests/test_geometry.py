import numpy as np
import pytest

from cadseq.data import program, encode, decode
from cadseq.geometry import (
    execute,
    graph_from_shape,
    write_step,
    read_step,
    match_faces,
    entities,
    TopAbs_FACE,
    solid_iou,
    FACE_FIELDS,
    mass,
)
from cadseq.instances import candidate_instances


@pytest.mark.parametrize(
    "family",
    [
        "base",
        "boss",
        "pocket",
        "through",
        "double_boss",
        "double_pocket",
        "boss_through",
    ],
)
def test_provenance_and_roundtrip(family, tmp_path):
    ops = program(np.random.default_rng(123), family)
    solid, tags = execute(ops, True)
    g, faces = graph_from_shape(solid)
    assert len(tags) == len(faces)
    assert np.all(np.isfinite(g["x"]))
    assert g["x"].shape[1] == len(FACE_FIELDS)
    assert np.array_equal(g["adj"], g["adj"].T)
    assert np.all(np.diag(g["adj"]) == 1)
    path = tmp_path / "test.step"
    write_step(solid, path)
    loaded = read_step(path)
    permutation = match_faces(faces, entities(loaded, TopAbs_FACE))
    assert len(set(permutation)) == len(faces)
    assert solid_iou(solid, loaded) == pytest.approx(1, abs=1e-6)
    tokens, params, mask = encode(ops, g["scale"], g["origin"])
    replayed = execute(decode(tokens, params, g["scale"], g["origin"]))
    assert solid_iou(solid, replayed) == pytest.approx(1, abs=1e-6)


def test_analytic_box_and_hole_volume():
    ops = [
        {"type": "SKETCH_RECT", "params": {"width": 30, "height": 20}},
        {"type": "EXTRUDE_NEW", "params": {"distance": 10}},
        {"type": "SKETCH_CIRCLE", "params": {"x": 15, "y": 10, "z": 10, "radius": 3}},
        {"type": "EXTRUDE_CUT", "params": {"distance": -10}},
    ]
    shape, tags = execute(ops, True)
    assert mass(shape)[0] == pytest.approx(6000 - np.pi * 90, rel=1e-8)
    assert sum(t[0] == 2 for t in tags) == 1
    assert sum(t[0] == 3 for t in tags) == 0


def test_near_coincident_boss_solids_have_near_unit_iou():
    ops = program(np.random.default_rng(123), "boss")
    a = execute(ops)
    perturbed = [
        {**op, "params": {k: float(np.float32(v)) for k, v in op["params"].items()}}
        for op in ops
    ]
    # Preserve the support plane while perturbing all dimensions at float32 resolution.
    perturbed[2]["params"]["z"] = perturbed[1]["params"]["distance"]
    b = execute(perturbed)
    assert solid_iou(a, b) == pytest.approx(1, abs=1e-6)


def test_face_mapping_is_not_order_dependent():
    solid = execute(program(np.random.default_rng(2), "boss"))
    faces = entities(solid, TopAbs_FACE)
    p = np.random.default_rng(5).permutation(len(faces))
    assert np.array_equal(match_faces(faces, [faces[i] for i in p]), p)
    with pytest.raises(ValueError, match="unique"):
        match_faces([faces[0], faces[0]], [faces[0], faces[0]])


def test_same_label_cylinders_remain_distinct_instances():
    solid, tags = execute(program(np.random.default_rng(2), "double_boss"), True)
    g, _ = graph_from_shape(solid)
    groups, relations = candidate_instances(
        g["x"], g["adj"], np.eye(4)[[t[0] for t in tags]]
    )
    cylinders = np.flatnonzero(g["x"][:, 1] > 0.5)
    assert len(cylinders) == 2
    assert not any(set(cylinders).issubset(set(group)) for group in groups)
    assert sorted(j for group in groups for j in group) == list(range(len(tags)))


@pytest.mark.parametrize(
    "ops",
    [
        [],
        [{"type": "EXTRUDE_NEW", "params": {"distance": 2}}],
        [{"type": "FILLET", "params": {}}],
        [
            {"type": "SKETCH_RECT", "params": {"width": 0, "height": 10}},
            {"type": "EXTRUDE_NEW", "params": {"distance": 2}},
        ],
    ],
)
def test_invalid_programs_raise(ops):
    with pytest.raises(ValueError):
        execute(ops)

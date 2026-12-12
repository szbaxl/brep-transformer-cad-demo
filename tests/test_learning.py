import numpy as np
import pytest
import torch

from cadseq.data import program, encode, batch
from cadseq.geometry import execute, graph_from_shape
from cadseq.models import Recognizer, Planner
from cadseq.train import teacher_inputs, seed_all


def sample(family="pocket"):
    ops = program(np.random.default_rng(5), family)
    shape, tags = execute(ops, True)
    g, _ = graph_from_shape(shape)
    tokens, params, mask = encode(ops, g["scale"], g["origin"])
    return {
        **g,
        "labels": np.array([t[0] for t in tags]),
        "tokens": tokens,
        "params": params,
        "pmask": mask,
    }


@pytest.mark.parametrize("kind", ["mlp", "gat"])
def test_recognizer_face_permutation_equivariance(kind):
    seed_all(4)
    s = sample()
    b = batch([s])
    model = Recognizer(kind).eval()
    p = np.random.default_rng(4).permutation(len(s["x"]))
    sp = {
        **s,
        "x": s["x"][p],
        "labels": s["labels"][p],
        "adj": s["adj"][p][:, p],
        "edge": s["edge"][p][:, p],
    }
    with torch.no_grad():
        assert torch.allclose(model(batch([sp]))[0], model(b)[0, p], atol=1e-5)


@pytest.mark.parametrize("condition", ["geometry", "predicted", "oracle"])
def test_causal_mask_blocks_future_tokens_and_parameters(condition):
    seed_all(7)
    b = batch([sample()])
    model = Planner(condition=condition).eval()
    prob = Recognizer().eval()(b).softmax(-1).detach()
    t, p = teacher_inputs(b)
    with torch.no_grad():
        a, _ = model(b, t, p, prob)
        t[:, 3:] = 4
        p[:, 3:] = 0.97
        c, _ = model(b, t, p, prob)
    assert torch.allclose(a[:, :3], c[:, :3], atol=1e-6)


def test_predicted_condition_has_no_ground_truth_access():
    seed_all(8)
    b = batch([sample()])
    model = Planner().eval()
    rec = Recognizer().eval()
    prob = rec(b).softmax(-1).detach()
    t, p = teacher_inputs(b)
    with torch.no_grad():
        a, pa = model(b, t, p, prob)
        b["labels"].fill_(-100)
        c, pc = model(b, t, p, prob)
    assert torch.equal(a, c) and torch.equal(pa, pc)
    with pytest.raises(ValueError, match="probabilities"):
        model(b, t, p)


def test_planner_memory_depends_on_input_geometry():
    seed_all(8)
    a = batch([sample("base")])
    b = batch([sample("boss")])
    model = Planner(condition="geometry", graph=False).eval()
    t = torch.ones(1, 1, dtype=torch.long)
    p = torch.zeros(1, 1, 7)
    with torch.no_grad():
        x, _ = model(a, t, p)
        y, _ = model(b, t, p)
    assert not torch.allclose(x, y)


def test_padding_does_not_change_predictions():
    seed_all(4)
    a = sample("base")
    b = sample("double_pocket")
    rec = Recognizer().eval()
    planner = Planner().eval()
    small = batch([a])
    large = batch([a, b])
    with torch.no_grad():
        pa = rec(small).softmax(-1)
        pb = rec(large).softmax(-1)
        ta, va = planner.generate(small, pa)
        tb, vb = planner.generate(large, pb)
    count = ta.shape[1]
    assert torch.equal(ta[0], tb[0, :count])
    assert torch.allclose(va[0], vb[0, :count], atol=2e-5)


def test_free_running_ignores_target_sequence():
    seed_all(10)
    b = batch([sample()])
    model = Planner().eval()
    p = Recognizer().eval()(b).softmax(-1).detach()
    a, pa = model.generate(b, p)
    b["tokens"].fill_(7)
    b["params"].fill_(123)
    c, pc = model.generate(b, p)
    assert torch.equal(a, c) and torch.equal(pa, pc)

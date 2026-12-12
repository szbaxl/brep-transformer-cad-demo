"""STEP to graph, predicted face probabilities, candidate instances and CAD program."""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import numpy as np
import torch

from .data import batch, decode, dump_json
from .evaluate import load_planner
from .geometry import (
    read_step,
    graph_from_shape,
    execute,
    solid_iou,
    write_step,
    LABELS,
    entities,
    TopAbs_FACE,
    TopAbs_SOLID,
)
from .instances import candidate_instances
from .train import load_recognizer, seed_all


def infer(
    path, recognizer_path="artifacts/gat.pt", planner_path="artifacts/predicted.pt"
):
    seed_all(23)
    started = time.perf_counter()
    shape = read_step(path)
    n = len(entities(shape, TopAbs_FACE))
    if n > 512:
        raise ValueError(
            "This small attention model is limited to 512 faces per upload"
        )
    if len(entities(shape, TopAbs_SOLID)) != 1:
        raise ValueError("The inference grammar requires one connected input solid")
    graph, faces = graph_from_shape(shape)
    sample = {
        **graph,
        "labels": np.full(n, -100, np.int64),
        "tokens": np.array([2]),
        "params": np.zeros((1, 7), np.float32),
        "pmask": np.zeros((1, 7), np.float32),
    }
    b = batch([sample])
    recognizer, _ = load_recognizer(recognizer_path)
    planner, ck = load_planner(planner_path)
    if planner.condition == "oracle":
        raise ValueError("Oracle checkpoints cannot be used on an unlabeled upload")
    with torch.no_grad():
        prob = recognizer(b).softmax(-1)
        tokens, params = planner.generate(b, prob)
    probs = prob[0].numpy()
    groups, relations = candidate_instances(graph["x"], graph["adj"], probs)
    result = {
        "input": Path(path).name,
        "units": "mm",
        "training_coverage": "procedural XY rectangular plate with vertical circular bosses/pockets/holes; arbitrary CAD histories are outside coverage",
        "faces": [
            dict(
                i=i,
                **graph["faces"][i],
                predicted_class=LABELS[int(probs[i].argmax())],
                confidence=float(probs[i].max()),
                probabilities=probs[i].tolist(),
            )
            for i in range(n)
        ],
        "instances": [
            {
                "id": i,
                "face_indices": group,
                "class_probabilities": probs[group].mean(0).tolist(),
            }
            for i, group in enumerate(groups)
        ],
        "instance_relations": relations.tolist(),
        "tokens": tokens[0].tolist(),
        "execution_success": False,
        "eos_emitted": 2 in tokens[0].tolist(),
    }
    reconstructed = None
    try:
        operations = decode(
            tokens[0].tolist(), params[0].numpy(), graph["scale"], graph["origin"]
        )
        result["operations"] = operations
        reconstructed = execute(operations)
        result["execution_success"] = True
        result["reconstruction_solid_iou"] = float(
            np.clip(solid_iou(shape, reconstructed), 0, 1)
        )
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
    result["elapsed_ms"] = (time.perf_counter() - started) * 1000
    return result, shape, reconstructed, graph


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step")
    p.add_argument("--recognizer", default="artifacts/gat.pt")
    p.add_argument("--planner", default="artifacts/predicted.pt")
    p.add_argument("--output", default="outputs/inference")
    a = p.parse_args()
    result, _, reconstruction, _ = infer(a.step, a.recognizer, a.planner)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    dump_json(out / "prediction.json", result)
    if reconstruction is not None:
        write_step(reconstruction, out / "reconstructed.step")
    print("saved", out, "execution_success", result["execution_success"])


if __name__ == "__main__":
    main()

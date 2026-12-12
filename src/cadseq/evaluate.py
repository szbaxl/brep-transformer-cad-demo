"""Held-out recognition, free-running planning and executable geometry metrics."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)
import torch

from .data import batch, load_dataset, dump_json, decode, TOKENS
from .geometry import LABELS, execute, solid_iou, mesh, mass
from .models import Planner
from .train import load_recognizer, teacher_inputs, seed_all


def classification_metrics(y, p):
    precision, recall, f1, support = precision_recall_fscore_support(
        y, p, labels=range(4), zero_division=0
    )
    cm = confusion_matrix(y, p, labels=range(4))
    den = cm.sum(0) + cm.sum(1) - cm.diagonal()
    iou = np.divide(cm.diagonal(), den, out=np.zeros(4, dtype=float), where=den > 0)
    present = support > 0
    return {
        "faces": len(y),
        "accuracy": float(accuracy_score(y, p)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "miou": float(iou.mean()),
        "macro_f1_present_classes": float(f1[present].mean()),
        "miou_present_classes": float(iou[present].mean()),
        "macro_convention": "primary macro averages all four vocabulary classes, including absent classes as zero; present-class averages reported separately",
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "iou": float(iou[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(LABELS)
        },
        "confusion": cm.tolist(),
    }


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j - 1] + int(x != y)))
        row = nxt
    return row[-1]


def surface_samples(shape, seed=0, count=2048):
    v, f, _ = mesh(shape)
    tri = v[f]
    areas = np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    if areas.sum() == 0:
        raise ValueError("Empty mesh")
    rng = np.random.default_rng(seed)
    chosen = tri[rng.choice(len(tri), count, p=areas / areas.sum())]
    uv = rng.random((count, 2))
    u = np.sqrt(uv[:, 0])
    return (
        (1 - u[:, None]) * chosen[:, 0]
        + (u * (1 - uv[:, 1]))[:, None] * chosen[:, 1]
        + (u * uv[:, 1])[:, None] * chosen[:, 2]
    )


def chamfer(a, b, scale):
    pa, pb = surface_samples(a, 3), surface_samples(b, 5)
    return float(
        (cKDTree(pa).query(pb)[0].mean() + cKDTree(pb).query(pa)[0].mean())
        / (2 * scale)
    )


def load_planner(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    c = ck["config"]
    model = Planner(c["condition"], c["decoder"], c["graph"]).to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck


def eos_trim(seq):
    seq = list(map(int, seq))
    return seq[: seq.index(2) + 1] if 2 in seq else seq


@torch.no_grad()
def evaluate_recognition(samples, model):
    y = []
    pred = []
    for s in samples:
        b = batch([s])
        p = model(b).argmax(-1)[0].numpy()
        y.extend(s["labels"].tolist())
        pred.extend(p.tolist())
    return classification_metrics(y, pred)


@torch.no_grad()
def evaluate_planning(samples, model, recognizer):
    cases = []
    token_correct = token_count = teacher_correct = teacher_count = 0
    tp = fp = fn = 0
    mae = []
    relative = []
    for s in samples:
        b = batch([s])
        prob = recognizer(b).softmax(-1)
        before = time.perf_counter()
        out, values = model.generate(b, prob)
        inference_ms = (time.perf_counter() - before) * 1000
        logits, _ = model(b, *teacher_inputs(b), prob)
        teacher_correct += int((logits.argmax(-1) == b["tokens"]).sum())
        teacher_count += len(s["tokens"])
        generated = eos_trim(out[0].tolist())
        truth = s["tokens"].tolist()
        params = values[0].numpy()
        token_count += max(len(generated), len(truth))
        token_correct += sum(a == b for a, b in zip(generated, truth))
        a, c = Counter(t for t in generated if t > 2), Counter(
            t for t in truth if t > 2
        )
        tp += sum((a & c).values())
        fp += sum((a - c).values())
        fn += sum((c - a).values())
        case = {
            "id": s["id"],
            "family": s["family"],
            "split": s["split"],
            "exact_match": generated == truth,
            "normalized_edit_distance": edit_distance(generated, truth)
            / max(len(generated), len(truth)),
            "predicted_tokens": [TOKENS[t] for t in generated],
            "target_tokens": [TOKENS[t] for t in truth],
            "inference_ms": inference_ms,
            "eos_emitted": 2 in generated,
            "execution_success": False,
            "solid_iou": 0.0,
            "normalized_chamfer": None,
        }
        for i, (a, c) in enumerate(zip(generated, truth)):
            if a == c and c > 2:
                mask = s["pmask"][i].astype(bool)
                err = np.abs(params[i] - s["params"][i])[mask]
                mae.extend((err * float(s["scale"])).tolist())
                gt = np.abs(s["params"][i][mask])
                relative.extend((err[gt > 1e-3] / gt[gt > 1e-3]).tolist())
        before = time.perf_counter()
        try:
            operations = decode(generated, params, float(s["scale"]), s["origin"])
            case["predicted_operations"] = operations
            shape = execute(operations)
            target = execute(s["operations"])
            case["execution_success"] = True
            case["solid_iou"] = float(np.clip(solid_iou(shape, target), 0, 1))
            case["normalized_chamfer"] = chamfer(shape, target, float(s["scale"]))
            case["predicted_volume_mm3"] = mass(shape)[0]
        except Exception as e:
            case["execution_error"] = f"{type(e).__name__}: {e}"
        case["geometry_evaluation_ms"] = (time.perf_counter() - before) * 1000
        cases.append(case)
    valid = [c for c in cases if c["execution_success"]]
    metrics = {
        "designs": len(cases),
        "autoregressive_token_accuracy_with_length_penalty": token_correct
        / max(token_count, 1),
        "teacher_forced_token_accuracy": teacher_correct / max(teacher_count, 1),
        "exact_match": float(np.mean([c["exact_match"] for c in cases])),
        "normalized_edit_distance": float(
            np.mean([c["normalized_edit_distance"] for c in cases])
        ),
        "operation_multiset_f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "parameter_mae_mm_on_position_and_type_matches": (
            float(np.mean(mae)) if mae else None
        ),
        "relative_parameter_error_excluding_near_zero": (
            float(np.mean(relative)) if relative else None
        ),
        "matched_parameter_count": len(mae),
        "eos_rate": float(np.mean([c["eos_emitted"] for c in cases])),
        "execution_success": len(valid) / max(len(cases), 1),
        "mean_solid_iou_all_cases_failures_zero": float(
            np.mean([c["solid_iou"] for c in cases])
        ),
        "mean_normalized_chamfer_successes_only": (
            float(np.mean([c["normalized_chamfer"] for c in valid])) if valid else None
        ),
        "median_inference_ms": float(np.median([c["inference_ms"] for c in cases])),
        "mean_generated_length": float(
            np.mean([len(c["predicted_tokens"]) - int(c["eos_emitted"]) for c in cases])
        ),
        "dependencies": "sketch/base references supplied by grammar rules; no learned dependency F1 reported",
        "decoding": "free running with typed sketch/extrude grammar; no target tokens or target parameters fed during generation",
    }
    return {"metrics": metrics, "cases": cases}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed")
    p.add_argument("--output", default="reports/results.json")
    p.add_argument("--models", default="mlp,gat,geometry,predicted,oracle,gru")
    p.add_argument("--split", default="test,novel_combination")
    a = p.parse_args()
    seed_all(23)
    samples, manifest = load_dataset(a.data)
    rec, _ = load_recognizer("outputs/gat/best.pt")
    results = {
        "dataset_seed": manifest["seed"],
        "training_source": manifest["source"],
        "numerics": {
            "parameter_denormalization": "Python float before scaling (float64)",
            "intersection_fuzzy_tolerance_mm": "max(1e-7, 1e-7 * maximum extent of either solid)",
        },
        "splits": {
            s: sum(x["split"] == s for x in samples)
            for s in {x["split"] for x in samples}
        },
        "experiments": {},
    }
    for name in a.models.split(","):
        path = Path("outputs") / name / "best.pt"
        if not path.exists():
            continue
        stage1 = name in ("mlp", "gat")
        model, ck = load_recognizer(path) if stage1 else load_planner(path)
        record = {
            "checkpoint_epoch": ck["epoch"],
            "parameter_count": ck["parameter_count"],
            "config": ck["config"],
            "evaluation": {},
        }
        for split in a.split.split(","):
            selected = [s for s in samples if s["split"] == split]
            record["evaluation"][split] = (
                evaluate_recognition(selected, model)
                if stage1
                else evaluate_planning(selected, model, rec)
            )
            print(
                name,
                split,
                json.dumps(
                    record["evaluation"][split].get(
                        "metrics", record["evaluation"][split]
                    )
                ),
                flush=True,
            )
        results["experiments"][name] = record
        dump_json(a.output, results)


if __name__ == "__main__":
    main()

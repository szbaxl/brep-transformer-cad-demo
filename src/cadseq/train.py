"""Separate face-recognition and planner training, validation selection and resume."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
import torch.nn.functional as F

from .data import batch, load_dataset, dump_json
from .models import Recognizer, Planner


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)


def teacher_inputs(b):
    tokens = torch.cat([torch.ones_like(b["tokens"][:, :1]), b["tokens"][:, :-1]], 1)
    params = torch.cat([torch.zeros_like(b["params"][:, :1]), b["params"][:, :-1]], 1)
    return tokens, params


def planner_loss(model, b, recognizer):
    with torch.no_grad():
        prob = recognizer(b).softmax(-1)
    logits, heads = model(b, *teacher_inputs(b), prob)
    op_loss = F.cross_entropy(
        logits.flatten(0, 1), b["tokens"].flatten(), ignore_index=0
    )
    selected = heads.gather(
        2, b["tokens"][..., None, None].expand(-1, -1, 1, 7)
    ).squeeze(2)
    param_loss = ((selected - b["params"]).square() * b["pmask"]).sum() / b[
        "pmask"
    ].sum().clamp_min(1)
    return op_loss + 12 * param_loss, op_loss.detach(), param_loss.detach()


def load_recognizer(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = Recognizer(ck["config"]["model"]).to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck


def run(config):
    seed_all(config["seed"])
    device = config["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    samples, manifest = load_dataset(config["data"])
    fingerprint = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()
    ).hexdigest()
    train = [s for s in samples if s["split"] == "train"]
    val = [s for s in samples if s["split"] == "validation"]
    if config["overfit"]:
        train = train[: config["overfit"]]
        val = train
    groups = {s["group"] for s in train}
    if not config["overfit"] and groups & {s["group"] for s in val}:
        raise ValueError("Source group leakage")
    if config["stage"] == "recognition":
        model = Recognizer(config["model"]).to(device)
        recognizer = None
        counts = np.bincount(np.concatenate([s["labels"] for s in train]), minlength=4)
        weights = torch.tensor(
            1 / np.sqrt(np.maximum(counts, 1)), dtype=torch.float32, device=device
        )
        weights /= weights.mean()
        loss_fn = lambda b: (
            F.cross_entropy(
                model(b).flatten(0, 1),
                b["labels"].flatten(),
                weight=weights,
                ignore_index=-100,
            ),
            None,
            None,
        )
    else:
        recognizer, _ = load_recognizer(config["recognizer"], device)
        model = Planner(
            condition=config["condition"],
            decoder=config["decoder"],
            graph=config["graph"],
        ).to(device)
        loss_fn = lambda b: planner_loss(model, b, recognizer)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=1e-4
    )
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    start = 0
    best = float("inf")
    history = []
    if config["resume"]:
        ck = torch.load(output / "last.pt", map_location=device, weights_only=False)
        if ck.get("dataset_fingerprint") != fingerprint:
            raise ValueError("Resume dataset fingerprint differs or is missing")
        if any(
            ck["config"][k] != config[k]
            for k in ["stage", "model", "condition", "decoder", "graph", "seed", "data"]
        ):
            raise ValueError("Resume configuration mismatch")
        model.load_state_dict(ck["state"])
        optimizer.load_state_dict(ck["optimizer"])
        start = ck["epoch"] + 1
        best = ck["best"]
        history = ck["history"]
        random.setstate(ck["rng"])
        torch.set_rng_state(ck["torch_rng"].cpu())
        if ck.get("numpy_rng") is not None:
            np.random.set_state(ck["numpy_rng"])
        if torch.cuda.is_available() and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in ck["cuda_rng"]])
    elapsed_offset = history[-1]["elapsed_s"] if history else 0.0
    started = time.perf_counter()
    for epoch in range(start, config["epochs"]):
        model.train()
        indices = list(range(len(train)))
        random.shuffle(indices)
        train_loss = []
        for offset in range(0, len(train), config["batch_size"]):
            b = batch(
                [train[i] for i in indices[offset : offset + config["batch_size"]]],
                device,
            )
            optimizer.zero_grad(set_to_none=True)
            loss, _, _ = loss_fn(b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss.append(float(loss.detach()))
        model.eval()
        vl = []
        op = []
        pm = []
        with torch.no_grad():
            for offset in range(0, len(val), config["batch_size"]):
                loss, opl, pl = loss_fn(
                    batch(val[offset : offset + config["batch_size"]], device)
                )
                vl.append(float(loss))
                if opl is not None:
                    op.append(float(opl))
                    pm.append(float(pl))
        v = float(np.mean(vl))
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_loss)),
            "validation_loss": v,
            "elapsed_s": elapsed_offset + time.perf_counter() - started,
        }
        if op:
            row.update(
                validation_op_ce=float(np.mean(op)),
                validation_parameter_mse=float(np.mean(pm)),
            )
        history.append(row)
        improved = v < best
        if improved:
            best = v
        ck = {
            "state": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config,
            "epoch": epoch,
            "best": best,
            "history": history,
            "rng": random.getstate(),
            "torch_rng": torch.get_rng_state(),
            "numpy_rng": np.random.get_state(),
            "cuda_rng": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "dataset_seed": manifest["seed"],
            "dataset_fingerprint": fingerprint,
            "train_groups": sorted(groups),
        }
        torch.save(ck, output / "last.pt")
        if improved:
            torch.save(ck, output / "best.pt")
        if (epoch + 1) % 20 == 0 or epoch == start:
            print(json.dumps(row), flush=True)
    dump_json(output / "history.json", history)
    dump_json(output / "config.json", config)
    with (output / "history.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    return output / "best.pt"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["recognition", "planning"], required=True)
    p.add_argument("--model", choices=["mlp", "gat"], default="gat")
    p.add_argument(
        "--condition", choices=["geometry", "predicted", "oracle"], default="predicted"
    )
    p.add_argument("--decoder", choices=["transformer", "gru"], default="transformer")
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--data", default="data/processed")
    p.add_argument("--recognizer", default="outputs/gat/best.pt")
    p.add_argument("--output", required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--overfit", type=int, default=0)
    a = vars(p.parse_args())
    a["graph"] = not a.pop("no_graph")
    run(a)


if __name__ == "__main__":
    main()

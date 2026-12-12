"""Provenance-labelled CAD fixtures, group splits and typed sequence tensors."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from .geometry import (
    execute,
    graph_from_shape,
    write_step,
    read_step,
    entities,
    match_faces,
    TopAbs_FACE,
)

TOKENS = [
    "PAD",
    "BOS",
    "EOS",
    "SKETCH_RECT",
    "SKETCH_CIRCLE",
    "EXTRUDE_NEW",
    "EXTRUDE_JOIN",
    "EXTRUDE_CUT",
]
PARAMS = ["x", "y", "z", "width", "height", "radius", "distance"]
FIELDS = {3: [0, 1, 2, 3, 4], 4: [0, 1, 2, 5], 5: [6], 6: [6], 7: [6]}


def dump_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def program(rng, family):
    w, h, t = rng.uniform(24, 48), rng.uniform(20, 42), rng.uniform(5, 13)
    ops = [
        {
            "type": "SKETCH_RECT",
            "params": {
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "width": float(w),
                "height": float(h),
            },
        },
        {"type": "EXTRUDE_NEW", "params": {"distance": float(t)}},
    ]
    if family == "base":
        return ops

    def cylinder(kind, x, y, r, z, d):
        ops.extend(
            [
                {
                    "type": "SKETCH_CIRCLE",
                    "params": {
                        "x": float(x),
                        "y": float(y),
                        "z": float(z),
                        "radius": float(r),
                    },
                },
                {"type": kind, "params": {"distance": float(d)}},
            ]
        )

    if family == "boss":
        cylinder(
            "EXTRUDE_JOIN",
            w * rng.uniform(0.35, 0.65),
            h * rng.uniform(0.35, 0.65),
            min(w, h) * rng.uniform(0.12, 0.23),
            t,
            rng.uniform(3, 10),
        )
    elif family in ("pocket", "through"):
        d = -t if family == "through" else -t * rng.uniform(0.3, 0.8)
        cylinder(
            "EXTRUDE_CUT",
            w * rng.uniform(0.3, 0.7),
            h * rng.uniform(0.3, 0.7),
            min(w, h) * rng.uniform(0.10, 0.22),
            t,
            d,
        )
    elif family == "boss_through":
        cylinder(
            "EXTRUDE_JOIN",
            w * 0.28,
            h * 0.5,
            min(w, h) * rng.uniform(0.1, 0.17),
            t,
            rng.uniform(3, 10),
        )
        cylinder(
            "EXTRUDE_CUT", w * 0.73, h * 0.5, min(w, h) * rng.uniform(0.09, 0.16), t, -t
        )
    elif family in ("double_boss", "double_pocket"):
        for x in [w * 0.28, w * 0.73]:
            join = family == "double_boss"
            cylinder(
                "EXTRUDE_JOIN" if join else "EXTRUDE_CUT",
                x,
                h * 0.5,
                min(w, h) * rng.uniform(0.09, 0.16),
                t,
                rng.uniform(3, 10) if join else -t * rng.uniform(0.3, 0.8),
            )
    else:
        raise ValueError(family)
    return ops


def encode(ops, scale, origin):
    tokens, params, masks = [], [], []
    for op in ops:
        token = TOKENS.index(op["type"])
        values = np.zeros(7, np.float32)
        mask = np.zeros(7, np.float32)
        for k in FIELDS[token]:
            value = op["params"].get(PARAMS[k], 0.0)
            values[k] = (value - origin[k] if k < 3 else value) / scale
            mask[k] = 1
        tokens.append(token)
        params.append(values)
        masks.append(mask)
    tokens.append(2)
    params.append(np.zeros(7, np.float32))
    masks.append(np.zeros(7, np.float32))
    return np.array(tokens), np.array(params), np.array(masks)


def decode(tokens, params, scale, origin):
    ops = []
    for token, values in zip(tokens, params):
        if token == 2:
            break
        if token not in FIELDS:
            raise ValueError(f"Unexpected token {token}")
        p = {
            PARAMS[k]: float(values[k]) * float(scale)
            + (float(origin[k]) if k < 3 else 0.0)
            for k in FIELDS[token]
        }
        deps = []
        if token == 4:
            if len(ops) < 2 or ops[1]["type"] != "EXTRUDE_NEW":
                raise ValueError("Circular sketch has no base support plane")
            p["z"] = ops[0]["params"].get("z", 0.0) + ops[1]["params"]["distance"]
            deps = [1]
        if token in (5, 6, 7):
            if not ops or not ops[-1]["type"].startswith("SKETCH_"):
                raise ValueError("Extrude has no sketch")
            deps = [len(ops) - 1]
            if token in (6, 7):
                deps.append(1)
        ops.append({"type": TOKENS[token], "params": p, "depends_on": deps})
    return ops


def batch(samples, device="cpu"):
    b = len(samples)
    n = max(len(s["x"]) for s in samples)
    length = max(len(s["tokens"]) for s in samples)
    x = torch.zeros(b, n, 30)
    adj = torch.eye(n).repeat(b, 1, 1)
    edge = torch.zeros(b, n, n, 7)
    valid = torch.zeros(b, n, dtype=torch.bool)
    labels = torch.full((b, n), -100, dtype=torch.long)
    tokens = torch.zeros(b, length, dtype=torch.long)
    params = torch.zeros(b, length, 7)
    pmask = torch.zeros_like(params)
    for i, s in enumerate(samples):
        nf, nt = len(s["x"]), len(s["tokens"])
        x[i, :nf] = torch.from_numpy(s["x"])
        adj[i, :nf, :nf] = torch.from_numpy(s["adj"])
        edge[i, :nf, :nf] = torch.from_numpy(s["edge"])
        valid[i, :nf] = True
        labels[i, :nf] = torch.from_numpy(s["labels"])
        tokens[i, :nt] = torch.from_numpy(s["tokens"])
        params[i, :nt] = torch.from_numpy(s["params"])
        pmask[i, :nt] = torch.from_numpy(s["pmask"])
    return {
        k: v.to(device)
        for k, v in locals().copy().items()
        if k in ["x", "adj", "edge", "valid", "labels", "tokens", "params", "pmask"]
    }


def validate_manifest(manifest):
    groups = {}
    hashes = set()
    for sample in manifest["samples"]:
        group, split = sample["group"], sample["split"]
        if group in groups and groups[group] != split:
            raise ValueError("Source group appears in multiple splits")
        if sample["sha256"] in hashes:
            raise ValueError("Duplicate design fingerprint")
        groups[group] = split
        hashes.add(sample["sha256"])


def load_dataset(root="data/processed"):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    validate_manifest(manifest)
    result = []
    for row in manifest["samples"]:
        with np.load(root / row["cache"], allow_pickle=False) as arrays:
            result.append({**row, **{k: arrays[k] for k in arrays.files}})
    return result, manifest


def generate(root, n=420, ood=60, seed=17):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    splits = {
        int(k): (
            "train"
            if i < int(0.7 * n)
            else "validation" if i < int(0.85 * n) else "test"
        )
        for i, k in enumerate(order)
    }
    samples = []
    fingerprints = set()
    mapping_checks = []
    for i in range(n + ood):
        family = (
            ["base", "boss", "pocket", "through", "double_boss", "double_pocket"][i % 6]
            if i < n
            else "boss_through"
        )
        ops = program(np.random.default_rng(seed * 10000 + i), family)
        fingerprint = hashlib.sha256(
            json.dumps(ops, sort_keys=True).encode()
        ).hexdigest()
        if fingerprint in fingerprints:
            raise RuntimeError("Duplicate source design")
        fingerprints.add(fingerprint)
        solid, tags = execute(ops, True)
        graph, faces = graph_from_shape(solid)
        tokens, params, mask = encode(ops, graph["scale"], graph["origin"])
        name = f"design_{i:04d}"
        cache = name + ".npz"
        np.savez_compressed(
            root / cache,
            x=graph["x"],
            adj=graph["adj"],
            edge=graph["edge"],
            labels=np.array([t[0] for t in tags]),
            instances=np.array([t[1] for t in tags]),
            tokens=tokens,
            params=params,
            pmask=mask,
            scale=graph["scale"],
            origin=graph["origin"],
        )
        if i < 8 or i >= n and i < n + 2:
            path = root / (name + ".step")
            write_step(solid, path)
            mapping = match_faces(faces, entities(read_step(path), TopAbs_FACE))
            mapping_checks.append(
                {"id": name, "unique_bijection": True, "permutation": mapping.tolist()}
            )
        samples.append(
            {
                "id": name,
                "group": name,
                "split": splits[i] if i < n else "novel_combination",
                "family": family,
                "cache": cache,
                "sha256": fingerprint,
                "operations": ops,
                "source": "procedural_occt",
            }
        )
        if (i + 1) % 50 == 0:
            print("generated", i + 1, flush=True)
    manifest = {
        "schema": 1,
        "seed": seed,
        "units": "mm",
        "source": "Procedural Open Cascade sketch/extrude designs; not Fusion 360 Gallery training data",
        "samples": samples,
        "roundtrip_checks": mapping_checks,
    }
    dump_json(root / "manifest.json", manifest)
    return manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="data/processed")
    p.add_argument("--count", type=int, default=420)
    p.add_argument("--ood", type=int, default=60)
    p.add_argument("--seed", type=int, default=17)
    a = p.parse_args()
    m = generate(a.output, a.count, a.ood, a.seed)
    print("samples", len(m["samples"]))


if __name__ == "__main__":
    main()

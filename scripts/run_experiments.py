"""Generate the controlled corpus, train baselines, and evaluate each split."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import os

ROOT = Path(__file__).resolve().parents[1]


def call(*args):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    subprocess.run([sys.executable, "-m", *args], cwd=ROOT, env=env, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skip-data", action="store_true")
    p.add_argument("--config", type=Path, default=ROOT / "configs/cpu.json")
    p.add_argument("--epochs", type=int)
    p.add_argument("--seed", type=int)
    a = p.parse_args()
    config = json.loads(a.config.read_text(encoding="utf-8"))
    corpus = config["corpus"]
    training = config["training"]
    a.seed = training["seed"] if a.seed is None else a.seed
    a.epochs = training["planning_epochs"] if a.epochs is None else a.epochs
    if not a.skip_data:
        call(
            "cadseq.data",
            "--count",
            str(corpus["id_designs"]),
            "--ood",
            str(corpus["novel_combination_designs"]),
            "--seed",
            str(corpus["seed"]),
        )
    for model in ["mlp", "gat"]:
        call(
            "cadseq.train",
            "--stage",
            "recognition",
            "--model",
            model,
            "--output",
            "outputs/" + model,
            "--epochs",
            str(training["recognition_epochs"]),
            "--seed",
            str(a.seed),
            "--lr",
            str(training["recognition_lr"]),
            "--batch-size",
            str(training["batch_size"]),
            "--device",
            training["device"],
        )
    for name, extra in [
        ("geometry", ["--condition", "geometry", "--no-graph"]),
        ("geometry_graph", ["--condition", "geometry"]),
        ("predicted", ["--condition", "predicted"]),
        ("oracle", ["--condition", "oracle"]),
        ("gru", ["--condition", "predicted", "--decoder", "gru"]),
    ]:
        call(
            "cadseq.train",
            "--stage",
            "planning",
            "--output",
            "outputs/" + name,
            "--epochs",
            str(a.epochs),
            "--seed",
            str(a.seed),
            "--lr",
            str(training["planner_lr"]),
            "--batch-size",
            str(training["batch_size"]),
            "--device",
            training["device"],
            *extra
        )
    call(
        "cadseq.evaluate",
        "--models",
        "mlp,gat,geometry,geometry_graph,predicted,oracle,gru",
    )


if __name__ == "__main__":
    main()

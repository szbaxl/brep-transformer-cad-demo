"""Repeat the two key planner ablations with fixed data and recognizer weights."""

import argparse
from pathlib import Path
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cadseq.data import load_dataset, dump_json
from cadseq.evaluate import load_planner, evaluate_planning
from cadseq.train import load_recognizer, seed_all


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[41, 67])
    p.add_argument("--skip-training", action="store_true")
    a = p.parse_args()
    samples, _ = load_dataset()
    rec, _ = load_recognizer("outputs/gat/best.pt")
    record = {
        "protocol": "fixed corpus split and fixed seed-23 recognizer; vary planner initialization only; validation selects checkpoints; same 180 epochs and lr .001",
        "runs": [],
    }
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    for seed in a.seeds:
        for name, condition in [
            ("geometry_graph", "geometry"),
            ("predicted", "predicted"),
        ]:
            output = ROOT / f"outputs/repeats/{name}_{seed}"
            output.mkdir(parents=True, exist_ok=True)
            if not a.skip_training:
                with (output / "console.log").open("w") as f:
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "cadseq.train",
                            "--stage",
                            "planning",
                            "--condition",
                            condition,
                            "--epochs",
                            "180",
                            "--lr",
                            ".001",
                            "--seed",
                            str(seed),
                            "--output",
                            str(output.relative_to(ROOT)),
                        ],
                        cwd=ROOT,
                        env=env,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
            seed_all(seed)
            model, ck = load_planner(output / "best.pt")
            row = {
                "name": name,
                "seed": seed,
                "checkpoint_epoch": ck["epoch"],
                "evaluation": {},
            }
            for split in ["test", "novel_combination"]:
                row["evaluation"][split] = evaluate_planning(
                    [s for s in samples if s["split"] == split], model, rec
                )
            record["runs"].append(row)
            dump_json(ROOT / "reports/repeats.json", record)
            logs = ROOT / f"reports/training/repeats/{name}_{seed}"
            logs.mkdir(parents=True, exist_ok=True)
            for filename in ["history.csv", "history.json", "config.json"]:
                shutil.copy2(output / filename, logs / filename)
            print("completed repeat", name, seed, flush=True)


if __name__ == "__main__":
    main()

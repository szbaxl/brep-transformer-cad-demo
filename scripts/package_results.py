"""Export inference weights, immutable split metadata and measured training logs."""

from pathlib import Path
import hashlib
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
from cadseq.data import dump_json
from cadseq.geometry import execute, write_step


def main():
    root = ROOT
    out = root / "artifacts"
    out.mkdir(exist_ok=True)
    manifest = []
    for name in [
        "mlp",
        "gat",
        "geometry",
        "geometry_graph",
        "predicted",
        "oracle",
        "gru",
    ]:
        folder = root / "outputs" / name
        ck = torch.load(folder / "best.pt", map_location="cpu", weights_only=False)
        state = {k: ck[k] for k in ["state", "config", "epoch", "parameter_count"]}
        target = out / (name + ".pt")
        torch.save(state, target)
        manifest.append(
            {
                "file": target.name,
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                "bytes": target.stat().st_size,
                "epoch": ck["epoch"],
                "parameters": ck["parameter_count"],
                "source": "procedural OCCT only",
                "license": "MIT",
            }
        )
        log = root / "reports" / "training" / name
        log.mkdir(parents=True, exist_ok=True)
        for filename in ["history.csv", "history.json", "config.json"]:
            shutil.copy2(folder / filename, log / filename)
    dump_json(out / "manifest.json", manifest)
    dataset = json.loads(
        (root / "data/processed/manifest.json").read_text(encoding="utf-8")
    )
    dump_json(root / "reports/dataset_manifest.json", dataset)
    out = root / "examples"
    out.mkdir(exist_ok=True)
    for family in [
        "base",
        "boss",
        "pocket",
        "through",
        "double_boss",
        "double_pocket",
        "boss_through",
    ]:
        sample = next(
            s
            for s in dataset["samples"]
            if s["split"] in ["test", "novel_combination"] and s["family"] == family
        )
        write_step(execute(sample["operations"]), out / (family + ".step"))
        dump_json(out / (family + ".json"), sample)


if __name__ == "__main__":
    main()

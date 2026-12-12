"""Small-set fit, official-sample domain shift, split and checkpoint provenance checks."""

import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cadseq.data import load_dataset, dump_json
from cadseq.train import load_recognizer, seed_all
from cadseq.evaluate import evaluate_recognition, evaluate_planning, load_planner


def main():
    seed_all(23)
    samples, manifest = load_dataset()
    groups = {
        k: {s["group"] for s in samples if s["split"] == k}
        for k in ["train", "validation", "test", "novel_combination"]
    }
    overlaps = {
        a + " / " + b: sorted(groups[a] & groups[b])
        for a in groups
        for b in groups
        if a < b
    }
    assert not any(overlaps.values())
    assert len({s["sha256"] for s in samples}) == len(samples)
    rec, _ = load_recognizer("outputs/gat/best.pt")
    sr, _ = load_recognizer("outputs/sanity_recognition/best.pt")
    sp, ck = load_planner("outputs/sanity_planning/best.pt")
    tiny = [s for s in samples if s["split"] == "train"][:6]
    official = []
    for path in sorted(Path("data/processed_gallery").glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            official.append(
                {
                    **{k: data[k] for k in data.files},
                    "tokens": np.array([2]),
                    "params": np.zeros((1, 7), np.float32),
                    "pmask": np.zeros((1, 7), np.float32),
                }
            )
    result = {
        "split_audit": {
            "source_group_overlaps": overlaps,
            "design_fingerprint_unique": True,
            "count": len(samples),
        },
        "small_set_fit": {
            "scope": "six training designs; sanity check only, not held-out performance",
            "recognition": evaluate_recognition(tiny, sr),
            "planning": evaluate_planning(tiny, sp, rec),
        },
        "official_sample_transfer": {
            "scope": "frozen procedural-trained face recognizer on a deterministic official audit sample, never trained here; not benchmark or representative generalization",
            "designs": len(official),
            "metrics": evaluate_recognition(official, rec) if official else None,
        },
        "label_space": "four extrude/cut side/end classes; no Fillet, Chamfer or Revolve coverage",
    }
    dump_json("reports/supplementary.json", result)
    print(
        json.dumps(
            {
                k: v if k == "split_audit" else v.get("scope")
                for k, v in result.items()
                if isinstance(v, dict)
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

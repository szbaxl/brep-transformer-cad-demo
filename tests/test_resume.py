import json

import pytest
import torch

from cadseq.data import generate
from cadseq.train import run


def test_cpu_resume_reproduces_uninterrupted_training_and_rejects_data_change(tmp_path):
    data = tmp_path / "data"
    generate(data, n=12, ood=0)
    config = {
        "seed": 3,
        "device": "cpu",
        "data": str(data),
        "overfit": 0,
        "stage": "recognition",
        "model": "mlp",
        "lr": 0.002,
        "output": str(tmp_path / "resumed"),
        "resume": False,
        "epochs": 1,
        "batch_size": 4,
        "condition": "predicted",
        "decoder": "transformer",
        "graph": True,
    }
    run(config)
    run({**config, "resume": True, "epochs": 2})
    run({**config, "output": str(tmp_path / "full"), "epochs": 2})
    resumed = torch.load(tmp_path / "resumed/last.pt", weights_only=False)
    full = torch.load(tmp_path / "full/last.pt", weights_only=False)
    assert all(
        torch.equal(resumed["state"][key], full["state"][key]) for key in full["state"]
    )
    assert resumed["history"][1]["elapsed_s"] > resumed["history"][0]["elapsed_s"]
    path = data / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["seed"] = 99
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="fingerprint"):
        run({**config, "resume": True, "epochs": 3})

from pathlib import Path

from cadseq.pipeline import infer


def test_packaged_two_stage_inference_executes_held_out_step():
    root = Path(__file__).resolve().parents[1]
    result, _, rebuilt, _ = infer(
        root / "examples/pocket.step",
        root / "artifacts/gat.pt",
        root / "artifacts/predicted.pt",
    )
    assert result["execution_success"] and result["eos_emitted"]
    assert rebuilt is not None
    assert 0.90 < result["reconstruction_solid_iou"] <= 1.0
    assert sorted(
        i for group in result["instances"] for i in group["face_indices"]
    ) == list(range(len(result["faces"])))

"""Generate experiment tables and figures from recorded results, not constants."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from cadseq.data import dump_json
from cadseq.geometry import (
    execute,
    mesh,
    LABELS,
    entities,
    TopAbs_EDGE,
    BRepAdaptor_Curve,
)
from cadseq.pipeline import infer

COLORS = ["#2f7fca", "#62bca3", "#e69a42", "#ce657a"]


def draw_shape(ax, shape, labels=None, title=""):
    v, f, ids = mesh(shape)
    colors = (
        [COLORS[int(labels[i]) % 4] for i in ids] if labels is not None else "#639ab5"
    )
    ax.add_collection3d(
        Poly3DCollection(
            v[f],
            facecolors=colors,
            edgecolors=colors,
            linewidths=0,
            alpha=1.0,
            shade=True,
        )
    )
    for edge in entities(shape, TopAbs_EDGE):
        curve = BRepAdaptor_Curve(edge)
        points = np.array(
            [
                curve.Value(float(t)).Coord()
                for t in np.linspace(curve.FirstParameter(), curve.LastParameter(), 48)
            ]
        )
        ax.plot(*points.T, color="#344c5d", linewidth=0.5)
    lo = v.min(0)
    hi = v.max(0)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(np.maximum(hi - lo, 1))
    ax.set_title(title, fontsize=10)
    ax.set_axis_off()
    ax.view_init(elev=25, azim=-55)


def main():
    report = json.loads((ROOT / "reports/results.json").read_text(encoding="utf-8"))
    exp = report["experiments"]
    figdir = ROOT / "reports/figures"
    figdir.mkdir(exist_ok=True)
    lines = [
        "# Experiment record",
        "",
        "Run date: 2026-12-12. CPU, one fixed corpus split; primary training seed 23. Checkpoints selected by validation loss.",
        "",
        "Training and all tables below use **procedural Open Cascade designs**, not the Fusion 360 Gallery benchmark. The official sample audit is reported separately.",
        "",
        "The corpus contains 420 source designs (294 train / 63 validation / 63 test) and 60 held-out boss + through-hole combinations. Double-boss and double-pocket designs appear during training, so the combination split does not introduce a new sequence length.",
        "",
        "## Face recognition",
        "",
        "| Model | Test accuracy | Macro F1 | mIoU | Novel F1 (present classes) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ["mlp", "gat"]:
        a = exp[name]["evaluation"]["test"]
        b = exp[name]["evaluation"]["novel_combination"]
        lines.append(
            f"| {name} | {a['accuracy']:.3f} | {a['macro_f1']:.3f} | {a['miou']:.3f} | {b['macro_f1_present_classes']:.3f} |"
        )
    lines += [
        "",
        "The four classes distinguish additive/cut side/end faces. Novel combinations contain no CutEnd faces, so the novel column averages present classes; the all-four-class macro (0.75) is retained in JSON. These analytic, axis-aligned shapes make this task relatively easy. High recognition scores do not establish general CAD understanding.",
        "",
        "## Free-running planning",
        "",
        "| Model | Split | Sequence exact | Param MAE / mm | Execution | Solid IoU | Norm. Chamfer ↓ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    planners = [n for n in exp if n not in ["mlp", "gat"]]
    for name in planners:
        for split in ["test", "novel_combination"]:
            m = exp[name]["evaluation"][split]["metrics"]
            ch = m["mean_normalized_chamfer_successes_only"]
            lines.append(
                f"| {name} | {split} | {m['exact_match']:.3f} | {m['parameter_mae_mm_on_position_and_type_matches']:.3f} | {m['execution_success']:.3f} | {m['mean_solid_iou_all_cases_failures_zero']:.3f} | {ch:.4f} |"
            )
    lines += [
        "",
        "`geometry`: face attributes → Transformer. `geometry_graph`: face GAT → Transformer. `predicted`: frozen recognizer probabilities + inferred feature-instance graph → Transformer. `oracle`: true face classes + the same instance heuristic → Transformer. `gru`: predicted feature graph → GRU. Oracle does not receive operation instances or the target sequence.",
        "",
        "Parameter errors include only matching operation positions/types; the matched count and relative error are in results.json. Chamfer is symmetric mean nearest-neighbor distance from 2048 area-weighted surface samples, divided by the input maximum extent; it has sampling noise even for identical solids. Solid IoU uses OCCT Boolean intersection volumes with a fuzzy tolerance of max(1e-7 mm, 1e-7 × maximum extent) for nearly coincident predicted surfaces. Failed executions count as IoU zero and are excluded from Chamfer only.",
        "",
        "The grammar constrains token types and provides sketch/base references. Circular sketch Z is tied to the generated base top plane. Execution success is therefore read alongside IoU. No learned dependency head or dependency F1 is claimed. Geometry is an alternative-validity check; exact match of the source sequence is not the sole criterion.",
        "",
        "## Data audit",
        "",
        "Twelve official reconstruction designs were downloaded through bounded HTTP ranges. All 12 STEP files parsed; 10 passed unique point-to-trimmed-face correspondence checks. Two ambiguous mappings were rejected. Eight designs also had complete operation-origin labels under the strict parser. The audit sample includes repeated source project IDs. It is a format/mapping check, not a representative test set.",
        "",
        "See [data_audit.json](data_audit.json), [results.json](results.json), and per-epoch logs under [training](training).",
        "",
    ]
    repeats_path = ROOT / "reports/repeats.json"
    if repeats_path.exists():
        repeats = json.loads(repeats_path.read_text(encoding="utf-8"))
        lines += [
            "## Initialization sensitivity",
            "",
            "Fixed corpus split and fixed seed-23 face recognizer; planner seeds 23, 41 and 67. Values are mean ± sample standard deviation across three initializations, not confidence intervals or independent dataset splits.",
            "",
            "| Model | Split | Solid IoU | Sequence exact |",
            "|---|---|---:|---:|",
        ]
        for name in ["geometry_graph", "predicted"]:
            for split in ["test", "novel_combination"]:
                metrics = [exp[name]["evaluation"][split]["metrics"]] + [
                    r["evaluation"][split]["metrics"]
                    for r in repeats["runs"]
                    if r["name"] == name
                ]
                iou = np.array(
                    [m["mean_solid_iou_all_cases_failures_zero"] for m in metrics]
                )
                exact = np.array([m["exact_match"] for m in metrics])
                lines.append(
                    f"| {name} | {split} | {iou.mean():.3f} ± {iou.std(ddof=1):.3f} | {exact.mean():.3f} ± {exact.std(ddof=1):.3f} |"
                )
        lines += [
            "",
            "The explicit recognition branch does not consistently improve this controlled task. Unseen-combination sequence accuracy varies substantially across initializations. Three seeds do not support a broad superiority claim. The incorrect Cut→Join example also shows that volume IoU can look reasonable when the base plate dominates the volume.",
            "",
        ]
    supplementary = ROOT / "reports/supplementary.json"
    if supplementary.exists():
        diagnostic = json.loads(supplementary.read_text(encoding="utf-8"))[
            "official_sample_transfer"
        ]
        m = diagnostic["metrics"]
        if m:
            lines += [
                "## Official-sample domain shift",
                "",
                f"The frozen procedural-trained recognizer reaches {m['accuracy']:.3f} face accuracy and {m['macro_f1']:.3f} macro F1 on {diagnostic['designs']} completely labelled audit designs ({m['faces']} faces). This small convenience sample is not a benchmark. The drop from procedural performance exposes the limited orientation/profile coverage; the released weights should not be read as a general CAD recognizer.",
                "",
            ]
    (ROOT / "reports/RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, split in zip(axs, ["test", "novel_combination"]):
        x = np.arange(len(planners))
        a = [exp[n]["evaluation"][split]["metrics"]["exact_match"] for n in planners]
        b = [
            exp[n]["evaluation"][split]["metrics"][
                "mean_solid_iou_all_cases_failures_zero"
            ]
            for n in planners
        ]
        ax.bar(x - 0.18, a, 0.36, label="Sequence exact", color="#75aadb")
        ax.bar(x + 0.18, b, 0.36, label="Solid IoU", color="#329980")
        ax.set_xticks(x, planners, rotation=22, ha="right")
        ax.set_ylim(0, 1.08)
        ax.set_title(split.replace("_", " "))
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].legend(loc="lower left")
    fig.suptitle("Procedural CAD: held-out geometry and sequence quality")
    fig.savefig(figdir / "comparison.png", dpi=160)
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for name in planners:
        h = json.loads((ROOT / "reports/training" / name / "history.json").read_text())
        axs[0].plot([v["epoch"] for v in h], [v["train_loss"] for v in h], label=name)
        axs[1].plot(
            [v["epoch"] for v in h], [v["validation_loss"] for v in h], label=name
        )
    for ax, title in zip(axs, ["Training objective", "Validation objective"]):
        ax.set_yscale("log")
        ax.set_xlabel("Epoch")
        ax.set_title(title)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axs[1].legend()
    fig.savefig(figdir / "learning_curves.png", dpi=160)
    plt.close(fig)
    # A successful case and a failure are selected from saved predictions by geometry score.
    cases = (
        exp["predicted"]["evaluation"]["test"]["cases"]
        + exp["predicted"]["evaluation"]["novel_combination"]["cases"]
    )
    best = max(cases, key=lambda c: c["solid_iou"])
    worst = min(cases, key=lambda c: c["solid_iou"])
    manifest = json.loads(
        (ROOT / "reports/dataset_manifest.json").read_text(encoding="utf-8")
    )
    lookup = {s["id"]: s for s in manifest["samples"]}
    fig = plt.figure(figsize=(11, 7), layout="constrained")
    chosen = []
    for row, case in enumerate([best, worst]):
        target = execute(lookup[case["id"]]["operations"])
        pred = (
            execute(case["predicted_operations"]) if case["execution_success"] else None
        )
        ax = fig.add_subplot(2, 2, row * 2 + 1, projection="3d")
        draw_shape(ax, target, title=f"{case['id']} / {case['family']} / input")
        ax = fig.add_subplot(2, 2, row * 2 + 2, projection="3d")
        if pred is not None:
            draw_shape(
                ax, pred, title=f"Generated program / solid IoU {case['solid_iou']:.3f}"
            )
        else:
            ax.text2D(
                0.1,
                0.5,
                case.get("execution_error", "Execution failed"),
                transform=ax.transAxes,
            )
            ax.set_axis_off()
        chosen.append(case)
    fig.savefig(figdir / "success_failure.png", dpi=160)
    plt.close(fig)
    dump_json(ROOT / "reports/case_studies.json", chosen)
    result, shape, _, _ = infer(ROOT / "examples/pocket.step")
    labels = np.array([LABELS.index(f["predicted_class"]) for f in result["faces"]])
    fig = plt.figure(figsize=(7, 4), layout="constrained")
    draw_shape(
        fig.add_subplot(111, projection="3d"),
        shape,
        labels,
        title="Predicted operation-origin classes",
    )
    fig.savefig(figdir / "face_recognition.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()

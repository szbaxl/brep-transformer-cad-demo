# Experiment record

Run date: 2026-12-12. CPU, one fixed corpus split; primary training seed 23. Checkpoints selected by validation loss.

Training and all tables below use **procedural Open Cascade designs**, not the Fusion 360 Gallery benchmark. The official sample audit is reported separately.

The corpus contains 420 source designs (294 train / 63 validation / 63 test) and 60 held-out boss + through-hole combinations. Double-boss and double-pocket designs appear during training, so the combination split does not introduce a new sequence length.

## Face recognition

| Model | Test accuracy | Macro F1 | mIoU | Novel F1 (present classes) |
|---|---:|---:|---:|---:|
| mlp | 1.000 | 1.000 | 1.000 | 1.000 |
| gat | 1.000 | 1.000 | 1.000 | 1.000 |

The four classes distinguish additive/cut side/end faces. Novel combinations contain no CutEnd faces, so the novel column averages present classes; the all-four-class macro (0.75) is retained in JSON. These analytic, axis-aligned shapes make this task relatively easy. High recognition scores do not establish general CAD understanding.

## Free-running planning

| Model | Split | Sequence exact | Param MAE / mm | Execution | Solid IoU | Norm. Chamfer ↓ |
|---|---|---:|---:|---:|---:|---:|
| geometry | test | 1.000 | 0.350 | 1.000 | 0.936 | 0.0194 |
| geometry | novel_combination | 0.017 | 0.431 | 1.000 | 0.875 | 0.0232 |
| geometry_graph | test | 1.000 | 0.209 | 1.000 | 0.949 | 0.0186 |
| geometry_graph | novel_combination | 0.983 | 0.283 | 1.000 | 0.931 | 0.0195 |
| predicted | test | 1.000 | 0.200 | 1.000 | 0.937 | 0.0191 |
| predicted | novel_combination | 0.000 | 0.383 | 1.000 | 0.853 | 0.0259 |
| oracle | test | 1.000 | 0.193 | 1.000 | 0.944 | 0.0189 |
| oracle | novel_combination | 0.000 | 0.510 | 1.000 | 0.837 | 0.0264 |
| gru | test | 1.000 | 0.353 | 1.000 | 0.907 | 0.0205 |
| gru | novel_combination | 0.200 | 1.302 | 0.633 | 0.446 | 0.0381 |

`geometry`: face attributes → Transformer. `geometry_graph`: face GAT → Transformer. `predicted`: frozen recognizer probabilities + inferred feature-instance graph → Transformer. `oracle`: true face classes + the same instance heuristic → Transformer. `gru`: predicted feature graph → GRU. Oracle does not receive operation instances or the target sequence.

Parameter errors include only matching operation positions/types; the matched count and relative error are in results.json. Chamfer is symmetric mean nearest-neighbor distance from 2048 area-weighted surface samples, divided by the input maximum extent; it has sampling noise even for identical solids. Solid IoU uses OCCT Boolean intersection volumes with a fuzzy tolerance of max(1e-7 mm, 1e-7 × maximum extent) for nearly coincident predicted surfaces. Failed executions count as IoU zero and are excluded from Chamfer only.

The grammar constrains token types and provides sketch/base references. Circular sketch Z is tied to the generated base top plane. Execution success is therefore read alongside IoU. No learned dependency head or dependency F1 is claimed. Geometry is an alternative-validity check; exact match of the source sequence is not the sole criterion.

## Data audit

Twelve official reconstruction designs were downloaded through bounded HTTP ranges. All 12 STEP files parsed; 10 passed unique point-to-trimmed-face correspondence checks. Two ambiguous mappings were rejected. Eight designs also had complete operation-origin labels under the strict parser. The audit sample includes repeated source project IDs. It is a format/mapping check, not a representative test set.

See [data_audit.json](data_audit.json), [results.json](results.json), and per-epoch logs under [training](training).

## Initialization sensitivity

Fixed corpus split and fixed seed-23 face recognizer; planner seeds 23, 41 and 67. Values are mean ± sample standard deviation across three initializations, not confidence intervals or independent dataset splits.

| Model | Split | Solid IoU | Sequence exact |
|---|---|---:|---:|
| geometry_graph | test | 0.955 ± 0.005 | 1.000 ± 0.000 |
| geometry_graph | novel_combination | 0.897 ± 0.029 | 0.350 ± 0.549 |
| predicted | test | 0.931 ± 0.018 | 1.000 ± 0.000 |
| predicted | novel_combination | 0.865 ± 0.060 | 0.544 ± 0.506 |

The explicit recognition branch does not consistently improve this controlled task. Unseen-combination sequence accuracy varies substantially across initializations. Three seeds do not support a broad superiority claim. The incorrect Cut→Join example also shows that volume IoU can look reasonable when the base plate dominates the volume.

## Official-sample domain shift

The frozen procedural-trained recognizer reaches 0.392 face accuracy and 0.278 macro F1 on 8 completely labelled audit designs (74 faces). This small convenience sample is not a benchmark. The drop from procedural performance exposes the limited orientation/profile coverage; the released weights should not be read as a general CAD recognizer.

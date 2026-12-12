# B-Rep recognition and Transformer CAD planning demo

[![tests](https://github.com/szbaxl/brep-transformer-cad-demo/actions/workflows/tests.yml/badge.svg)](https://github.com/szbaxl/brep-transformer-cad-demo/actions/workflows/tests.yml)

A small, trainable CAD reverse-engineering project: read a STEP solid, classify its faces, group candidate features, then generate and execute a sketch/extrude program. The experiment asks whether explicit operation-origin recognition helps a geometry-conditioned sequence planner.

The current implementation covers **XY rectangular plates with vertical circular bosses, blind pockets and through-holes**. It includes real Open Cascade geometry, learned models, held-out experiments, an official-data audit and a local Streamlit inspector. It does not reconstruct arbitrary industrial CAD histories.

![Held-out comparisons](reports/figures/comparison.png)

## What runs

```mermaid
flowchart LR
  STEP[STEP solid] --> FAG[Face attributes and adjacency]
  FAG --> GAT[Face MLP / edge-aware GAT]
  GAT --> P[Predicted class probabilities]
  P --> F[Geometry-aware candidate instances]
  FAG --> F
  F --> D[Feature graph + Transformer / GRU]
  D --> O[Typed operations and parameters]
  O --> CAD[OCCT execution]
  CAD --> E[Solid IoU and surface distance]
```

- Stage 1: four operation-origin classes — additive/cut side/end. An MLP baseline is compared with a two-layer, edge-aware face GAT. This is an independent lightweight baseline, **not BRepNet**.
- Candidate grouping: cylinder walls anchor individual features, planar caps are matched with topology/bounds, and the remaining faces are grouped by connected components. Two same-class cylinders are not merged into one feature.
- Stage 2: face and candidate-instance tokens form a graph; a Transformer or GRU decodes operation tokens, type-specific continuous parameters and EOS. Generation uses actual frozen recognizer outputs. The oracle branch is a separate evaluation upper bound using true face classes.
- Execution: a typed grammar supplies sketch/base references, and circular sketches reference the predicted base top plane. Dimensions, positions, radii, signed distances and operation choices come from the network. Failed, disconnected and ineffective Boolean operations are recorded as failures.

## Install and inspect

Python 3.11–3.12, Windows or Linux. CPU is sufficient for the bundled experiments. A clean virtual environment is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,ui]"
python -m pytest -q
python -m cadseq.pipeline examples/pocket.step --output outputs/inspection
streamlit run app.py
```

On Linux, activate with `source .venv/bin/activate`; install `libgl1 libglu1-mesa libxrender1` if required by the geometry wheel. For GPU experiments install the appropriate PyTorch build and pass `--device cuda` to training.

Inference weights for all baselines are in [artifacts](artifacts/manifest.json), with hashes and training provenance. Bundled STEP examples are held-out procedural designs. No Autodesk raw data or weights trained on Autodesk data are redistributed.

## Reproduce the experiments

```powershell
python scripts/run_experiments.py
python scripts/package_results.py
python scripts/build_report.py
```

The corpus seed is 17. There are 420 independent designs split 70/15/15 by source design and 60 additional boss + through-hole combinations. Single features, double bosses and double pockets are in the training distribution; mixed boss + through-hole designs are withheld. Geometry duplicates and source-group overlaps are checked. The exact design programs, fingerprints and split membership are saved in [dataset_manifest.json](reports/dataset_manifest.json).

The primary model seed is 23. Training uses AdamW, class-weighted face CE, operation CE and masked, typed parameter MSE. Only validation loss selects checkpoints. Configuration and measured per-epoch loss/time are retained in [configs/cpu.json](configs/cpu.json) and [reports/training](reports/training).

The stages can also run independently:

```powershell
python -m cadseq.data --count 420 --ood 60 --seed 17
python -m cadseq.train --stage recognition --model gat --output outputs/gat --epochs 100
python -m cadseq.train --stage planning --condition predicted --output outputs/predicted --epochs 180 --lr .001
python -m cadseq.train --stage planning --condition predicted --output outputs/predicted --epochs 220 --lr .001 --resume
python -m cadseq.evaluate --models mlp,gat,geometry,geometry_graph,predicted,oracle,gru
```

`--overfit 6` is a training-only sanity check, `--seed` controls initialization, and `--device` chooses CPU/CUDA. Resume restores optimizer and random-generator state. The forward pass receives shifted target tokens only during teacher forcing; evaluation generates freely from BOS and the input geometry.

The two key planner ablations were also repeated with seeds 41 and 67 while keeping the data and seed-23 recognizer fixed:

```powershell
python scripts/repeat_study.py --seeds 41 67
python scripts/build_report.py
```

Three-initialization means and standard deviations are in the report; these are not independent dataset splits. For the optional six-design fitting diagnostic, train the two stages with `--overfit 6 --output outputs/sanity_recognition` (recognition, 120 epochs) and `--overfit 6 --output outputs/sanity_planning` (planning, 220 epochs, lr .002), then run `python scripts/supplementary_checks.py` after the official audit.

## Results and failure cases

The [experiment record](reports/RESULTS.md) includes face accuracy/F1/IoU, token accuracy, sequence exact match, edit distance, operation F1, matched-parameter MAE, execution rate, exact solid IoU, sampled surface distance and inference time. Raw, per-design predictions and failures are in [results.json](reports/results.json).

![Reconstruction cases](reports/figures/success_failure.png)

The graph/recognition comparison is an ablation, not a claim that a larger architecture always wins. The analytic shapes make face classification easy; unseen operation combinations are a more demanding check. A single successful program can also differ from the source history, so geometry is evaluated separately from token matching.

## Official-data audit

The [Fusion 360 Gallery](https://github.com/AutodeskAILab/Fusion360GalleryDataset) documentation, reconstruction schema, segmentation labels, units, license and BRepNet preprocessing were inspected before training. A range reader fetched **12 final designs and their JSON/STEP/OBJ files**, transferring about 16.1 MB rather than the 2.1 GB reconstruction archive.

```powershell
python -m cadseq.download --dataset reconstruction --limit 12
python -m cadseq.gallery
```

All 12 STEP files parsed. Ten passed a unique, surface-type-gated point-to-trimmed-face mapping; two ambiguous designs were rejected. Eight also had complete operation-origin labels under the strict parser. The parser preserves real sketch/profile references, join/cut semantics, signed extents and radians, and converts centimetres to millimetres. It does not treat STEP enumeration as a stable face ID.

The reconstruction and segmentation subsets have **not** been established as a paired training corpus. Original BRepNet requires an older `pythonocc-core`/`occwl` stack that was not executed in this environment. These limitations, repeated source project IDs and per-file rejection reasons are recorded in [data_audit.json](reports/data_audit.json). Frozen-model inference on the eight fully labelled audit designs is a small domain-shift diagnostic in [supplementary.json](reports/supplementary.json), not an official benchmark result.

Read [THIRD_PARTY.md](THIRD_PARTY.md) before downloading official data. Its non-commercial research license is separate from this repository's MIT code license.

## Scope and next steps

[SCOPE.md](SCOPE.md) distinguishes the implemented features from the larger intended study. Missing parts include broad sketch curves/orientations, original BRepNet/coedge baselines, reliable full-dataset supervision, learned dependency prediction, richer Boolean operations and validation on a representative real-design split. The decoder's support-plane rule is specific to the current plate grammar.

## 中文说明

这是 B-Rep 图学习与 CAD 序列生成的技术实践：包含实际可训练的面识别网络、实例分组、Transformer/GRU 规划、参数预测和几何回放。当前训练结果来自有可追溯操作历史的程序化零件，官方数据只做了小样本审计和迁移诊断；没有把合成实验写成公开数据集成绩。界面在本地运行，可查看面分类、置信度、候选特征关系、生成参数与重建误差。

# Implementation boundary

| Original requirement | Current evidence | Boundary |
|---|---|---|
| STEP/B-Rep parsing | Open Cascade reader, topology validation, analytic feature extraction, tessellation | Single positive-volume solid; UI capped at 512 faces |
| Face adjacency features | Surface type, area, centroid, normal, bounds, radius/cone angle, loops/edges/neighbors/orientation; shared length, normal angle, curve type and convexity proxy | Convexity is a local solid-classifier probe, not a full differential-geometry calculation |
| Official data first | License/schema audit, 12 actual designs, point/surface bijections and explicit rejections | No verified reconstruction/segmentation cross-subset pairing; no full-corpus training |
| BRepNet evaluation | Dependency and preprocessing audit | Original BRepNet was not installed/trained; face GAT is labelled as an alternative |
| Operation-origin recognition | Learned face MLP and edge-aware GAT, four-class metrics and confusion matrices | Only additive/cut side/end; not all eight Gallery segmentation classes |
| Feature instances | Predicted labels + cylinder geometry + topology; instance relations; two-cylinder test | Heuristic candidates, not supervised instance segmentation |
| Trainable planner | Typed Transformer and GRU decoders with causal/padding masks, EOS and continuous parameter heads | XY rectangles/circles, Z extrusion; New/Join/Cut |
| Two-stage integration | Frozen predicted probabilities and candidate graph supplied to planner | No sample ID or target sequence at inference; oracle separated |
| Baseline/ablation study | Geometry Transformer, geometry GAT Transformer, predicted/oracle feature Transformer, predicted feature GRU | Primary fixed split/seed; repeatability runs reported separately if present |
| Group leakage control | Design hashes, source groups, immutable split membership | Procedural family coverage is narrow; real-corpus deduplication is not solved |
| Unseen feature combinations | Mixed boss + through-hole withheld; same-length double features in training | Tests one controlled composition shift, not arbitrary generalization |
| Dependencies | Validated actual sketch UUID/profile references in official parser; executable reference rules in generated grammar | No learned dependency predictor or learned dependency F1 |
| Geometric evaluation | OCCT replay, one connected solid, ineffective Boolean rejection, exact volume IoU, area-weighted surface Chamfer | Sampled Chamfer has a nonzero noise floor; kernel failures count as failures |
| Reproducibility | CPU/GPU flags, seeds, validation selection, optimizer/RNG resume, configs, curves, checkpoints, hashes, tests, CI | Numerical equality across kernels/hardware is not guaranteed |
| Visual inspection | Local Streamlit: STEP upload, mesh, face predictions/confidence, feature graph, operations, JSON export | GT face/sequence comparisons are in recorded experiments, not arbitrary user uploads |

The original brief is the longer-term target. This release is a bounded experiment and runnable engineering implementation, not a completed benchmark study or industrial reverse-CAD system.

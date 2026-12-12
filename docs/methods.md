# Model and evaluation notes

## Geometry representation

The geometry kernel reads STEP into millimetres. Each model is normalized with its axis-aligned bounding-box minimum as origin and maximum box extent as length scale. This is translation/scale normalization in a fixed frame, not rotation invariance.

There are 30 face attributes (`geometry.FACE_FIELDS`): eight surface indicators; normalized area and centroid; an outward normal; bounding-box dimensions; cylinder/cone radius; cone angle; loop/edge/neighbor counts; orientation; and minimum/maximum bounds. Unknown surfaces are explicitly represented. Normals on curved faces are sampled at the parametric midpoint; neighbor-edge angles use normals projected at the edge midpoint.

Shared topological edges define adjacency, with self-loops. Seven edge attributes encode normalized shared length, normal angle divided by pi, local convex/concave indicators, and line/circle/other curve indicators. Convexity uses a small inward-bisector solid-classification probe. This approximation can fail around singular, smooth, or complex curved edges; it is not a replacement for full coedge differential features.

## Face learning and candidate instances

The MLP sees each face independently. The GAT uses four attention heads in two 64-channel layers. Shared-edge attributes bias attention logits; nonexistent adjacencies and padded keys are masked. Both use class-weighted cross entropy with inverse-square-root training counts.

Candidates are built from the **predicted probabilities**, topology and geometry. Cylinder-wall anchors are kept separate, nearby planar caps require matching operation family and contained bounds, and remaining faces form connected components. The candidate graph links groups sharing a face adjacency. This is a deterministic inference heuristic, not a trained instance-segmentation model.

The predicted-feature planner receives the 30 face attributes plus four frozen class probabilities. Pooled candidate tokens and their graph connections are appended to face tokens. Two graph-attention layers encode the combined memory. The oracle branch replaces only those probabilities with true face-class one-hot vectors, then runs the same grouping rule. Neither branch receives source-design IDs, feature UUIDs or target programs as memory.

## Sequence learning

The vocabulary is PAD, BOS, EOS, SKETCH_RECT, SKETCH_CIRCLE, EXTRUDE_NEW, EXTRUDE_JOIN and EXTRUDE_CUT. Sketches lie in XY and extrusion follows signed Z. Continuous fields are x, y, z, width, height, radius and signed distance; token-specific masks exclude irrelevant fields from loss.

A two-layer Transformer decoder uses causal self-attention and padding masks. Previous tokens and parameters are shifted by one position during teacher forcing. The GRU baseline uses the same memory with pooled graph context. The objective is token CE plus 12 times typed parameter MSE. Positive-position/dimension heads use sigmoid; signed-distance heads use tanh in normalized coordinates.

At inference, generation starts with BOS and predicted geometry alone. A grammar permits an initial rectangular sketch and New extrusion, followed by circle/Boolean pairs and EOS. Circular sketches reference the **generated base top plane**. Their Z coordinate is constrained accordingly; no target height is used. Sketch/base dependency indices come from these grammar rules. There is no learned dependency head.

## Provenance and splits

Procedural operations are executed in OCCT. Unchanged faces and `Modified`/`Generated` Boolean histories propagate operation-origin tags into the final solid. Ambiguous face provenance raises an error. Round-trip checks match face area, centroid and bounds bijectively rather than assuming STEP face order is stable. Analytic volume checks and independent replay tests cover the primitive grammar.

Each randomly parameterized source design appears in one split only. No alternate format, intermediate state, or augmentation is counted as a separate source. The held-out mixed boss + through-hole family has the same sequence length as trained double-boss and double-pocket families. Source groups and complete program hashes are checked for overlap/duplicates. This does not establish a general-purpose deduplication method for real CAD collections.

The official-data audit parses actual timeline entity/profile references and converts cm to mm. It requires a unique, surface-type-compatible, point-to-trimmed-face geometric bijection. An anchor that touches multiple faces causes rejection. This is sample-local correspondence evidence; SMT/STEP entity identity and cross-subset pairing are not assumed. Official face origins with missing provenance remain unlabeled and are not filled by a guess.

## How to interpret the measurements

- Face macro metrics over all four labels are retained alongside averages over present classes.
- Free-running token accuracy penalizes length mismatches; teacher-forced accuracy is reported separately.
- Parameter MAE is conditional on matched positions/types; the matching count is included. It cannot compensate for a wrong operation sequence.
- A valid program must produce one connected, positive-volume solid, and each Boolean must have a measurable effect. Token grammar success alone does not establish geometric validity.
- Solid IoU comes from OCCT Boolean intersection volumes. A scale-aware fuzzy tolerance of `max(1e-7 mm, 1e-7 × maximum extent)` handles nearly coincident faces after float32 parameter prediction. Denormalization explicitly promotes values to Python float before scaling, avoiding NumPy-version-dependent scalar promotion. Failed programs receive zero IoU.
- Symmetric surface Chamfer uses 2048 independently sampled, area-weighted mesh points on each shape and is divided by input length scale. Independent samples create a nonzero distance floor. Tessellation and sampling settings are fixed.
- Softmax values are uncalibrated. The low official-sample transfer score is retained to show the substantial gap between the procedural families and real designs.

The ablation changes both conditioning signals and instance-token construction. `geometry_graph` isolates a useful geometry-only graph baseline, but the comparison does not by itself identify why recognition tokens may help or hurt. Source histories are not uniquely determined by a final boundary representation, so sequence exact match and geometric fidelity answer different questions.

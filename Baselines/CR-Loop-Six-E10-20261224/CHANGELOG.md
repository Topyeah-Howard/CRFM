# 2026-12-24 · CRFM Baseline: CR-Loop Six E10

Active neural substructure checkpoint: [six/weights/E10.pt](six/weights/E10.pt) (Epochs 1--10 archived in [six/weights/](six/weights/)). All downstream CRFM evaluations default to Epoch 10 with a 120-frame (2.0 s @ 60 FPS) observation window and `k=8` internal state interactions. Always pass `k=8` explicitly when calling `predict(net, uv, visible, k=8)` (the function signature default remains `4`).

## Lineage Within CRFM

Prior repository commit `6f10a50` archived the historical [Feedback-E10](../../Experiment/) prototype, which decoded 3D coordinates via explicit rigid-motion estimation and historical projection constraints. This release archives both the intermediate standard-trained [CR-Loop](CR-Loop/) substructure—which predicts 3D coordinates purely via iterative gated message passing across continuous structure, motion, and coordinate latent states without analytical geometric inversion—and the six-direction rotationally balanced baseline **CR-Loop Six E10**. Historical `Experiment/`, `Audit/`, and `Tools/` packages remain intact. Note that `Feedback-E10` outputs full-sequence rollouts whereas `CR-Loop`'s `predict` maps one observation window to the next frame's `[N, 3]` coordinates; their checkpoints are not interchangeable.

Comparisons below evaluate standard `CR-Loop E10` ([six/baseline.pt](six/baseline.pt)) against six-direction `CR-Loop Six E10` ([six/weights/E10.pt](six/weights/E10.pt)) under identical network architecture and scoring protocols. To roll back to standard `CR-Loop E10`, simply load `six/baseline.pt` without overwriting any files.

## Changes Relative to Standard CR-Loop E10

| Dimension | Standard CR-Loop E10 | CR-Loop Six E10 (Current Baseline) |
|---|---|---|
| Training Dataset | 84 rigid bodies (8 families), 168 base clips | Retains base clips + multi-view windows balanced across all 6 signed axes |
| Dominant Rotation Axes | `X±`, `Z±` (zero `Y±`-dominant clips) | `X±`, `Y±`, `Z±` (all 6 signed axes balanced) |
| Windows / Model / Motion / Epoch | 32 windows | 92 windows (32 base + 10 per signed direction) |
| Windows & Optimizer Steps / Epoch | 5,376 / 336 | 15,456 / 966 |
| Initialization & Schedule | Seed 317, 10 epochs from scratch | Seed 317, 10 epochs from scratch (no warm-start from old weights) |

Added [six/augment.py](six/augment.py), [six/audit.py](six/audit.py), [six/paired.py](six/paired.py), and [six/roll.py](six/roll.py), contributing `100,800` supervised augmentation windows via forward/reverse time traversal, randomized 3D initial poses, and `90°` in-plane rotations covering `0–30°`, `30–60°`, and `60–90°` viewing-angle bins ([six/coverage.csv](six/coverage.csv)).

[six/network.py](six/network.py) and [six/observe.py](six/observe.py) remain byte-identical (`32,402` learnable parameters, identical loss weights, optimizer, and inference signature, with zero category-switched heuristics or post-hoc geometric solvers).

## Paired Benchmark Summary (6,048 Trajectories · 1,740,426 Scored Vertex Events)

| Motion Regime | Z Position MAE | Z Direction Accuracy (Coord-Diff) | Z Step Amplitude MAE |
|---|---|---|---|
| Object Self-Rotation | `0.184068` -> **`0.053193`** | `84.14%` -> **`93.77%`** | `0.007546` -> **`0.003460`** |
| Camera Motion | `0.258802` -> **`0.048329`** | `82.88%` -> **`92.96%`** | `0.009715` -> **`0.004335`** |

Across all 36 `(motion, dominant_turn, axis)` cells, position MAE decreases in `36 / 36` cells, direction accuracy improves in `30 / 36` cells, and step-amplitude MAE decreases in `33 / 36` cells (full breakdown in [six/Six-Axes.csv](six/Six-Axes.csv), [six/Six-Axes.png](six/Six-Axes.png), [six/angles.csv](six/angles.csv), and [six/roll.csv](six/roll.csv)).

## Verification & Reproduction

Run `sha256sum -c SHA256SUMS` inside this directory to verify checksums. To reproduce training from scratch, copy this folder to an isolated working directory and run `bash reproduce.sh`.

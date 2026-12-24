# CRFM · Six-Direction Rotational Training (`CR-Loop` Substructure)

Extract into an isolated directory before running training scripts. Within the **CRFM (Conditional Response Function Model)** repository, `CR-Loop` is the core 32,402-parameter joint conditional-response neural network substructure. Checkpoints `six/weights/E01.pt` through `E10.pt` store Epochs 1--10 of six-direction training; `six/baseline.pt` is the prior standard-trained Epoch-10 `CR-Loop` checkpoint. Both versions share byte-identical `network.py` and `observe.py` with zero extra inference heuristics. For standalone inference inside `six/`:

```python
import torch
from network import Loop, predict

net = Loop().eval()
net.load_state_dict(torch.load('weights/E10.pt', weights_only=True))
xyz = predict(net, uv, visible, k=8)
```

Inputs are continuous centered orthographic camera-normalized 2D vertex tracks `uv` of shape `[T, N, 2]` with persistent vertex IDs and boolean visibility `[T, N]` at `60 FPS`. The output `xyz` has shape `[N, 3]` giving camera-relative 3D coordinates at the next frame (`NaN` for vertices occluded on the last observed frame). Ground-truth 3D coordinates supervise training and benchmark scoring only; inference consumes strictly 2D coordinates and binary visibility.

## Dataset Augmentation & Training

Built from the 84 rigid bodies across 8 structural families paired under object self-rotation and camera motion. Each epoch samples 32 base windows per sequence plus 10 augmented windows for each of the six signed dominant rotation directions (`X+, X-, Y+, Y-, Z+, Z-`), totaling `92` windows per sequence (`15,456` windows and `966` parameter updates per epoch; `154,560` windows over 10 epochs, vs. `5,376` windows and `336` updates per epoch in standard training). Both runs start from independent random initialization under seed `317` using AdamW, cosine learning-rate decay, up to 40 supervised vertices per window, identical multi-task loss weights, and `K in {1, 2, 4, 8}` unroll steps. Because training volume and update count increase alongside directional coverage, improvements reflect the combined training regime.

Dominant rotation direction is defined by the largest-magnitude axis component and sign of the camera-frame relative rotation vector while preserving natural multi-axis coupling. Augmentation samples diverse temporal slices and initial 3D orientations, traverses sequences forward and backward in time, and applies `90°` in-plane image rotations to populate `Y±`-dominant trajectories across three viewing-angle bins (`0–30°`, `30–60°`, `60–90°` acute angle between body local Z and line of sight). `audit.py` verifies complete cell coverage across every model, motion, direction, and viewing-angle bin (`coverage.csv`, `augmentation.csv.gz`).

## Paired Evaluation Protocol

Evaluated on 6,048 paired 2-second (`120`-frame) clips at `k=8` internal interactions using held-out initial orientations and trajectory start times across the 84 geometries. Within each `(model, motion, angle, trajectory_group)` tuple, all six directions share the exact same final observed pose and are scored on the common intersection of vertices visible across the final three frames (while all visible vertices participate in global set encoding). Metrics average equally across vertices per clip, then equally across models, trajectory groups, and `15° / 45° / 75°` viewing angles (`angles.csv`).

`Six-Axes.csv` reports all 36 `(motion, dominant_turn, axis)` combinations: `pos` is per-axis position MAE; `coord` evaluates frame-to-frame differences of consecutive 3D coordinate predictions; `aux` evaluates the standalone motion auxiliary head readout (`u / 32`); `dir` is sign-match percentage on non-zero true increments; `amp` is step-amplitude MAE; `hit` is the proportion of steps within `±10%` relative amplitude error; positive `gain` indicates improvement. `all_scores.csv.gz` stores per-clip breakdowns at `k = 1, 4, 8`, and `roll.csv` evaluates in-plane image rotation invariance (`0°, 90°, 180°, 270°`) across frames `720, 780, 840, 900`.

## Reproducibility

Requires Linux or macOS CPU, Python 3.12+, PyTorch, NumPy, pandas, SciPy, `g++` with OpenMP, and ~6 GB free disk space. Copy this directory to an isolated workspace and run `bash reproduce.sh` to regenerate synthetic caches, retrain Epochs 1--10, and recompute all CSV benchmarks while keeping `baseline.pt` intact. Running `python3 chart.py` inside `six/` regenerates `Six-Axes.png` using `matplotlib`.

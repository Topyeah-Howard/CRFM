# CRFM · Conditional Response Function Model

**[Foundational Paper: *AI Engineering Practice Methodology*](https://github.com/Topyeah-Howard/multidimensional-vectorized-ai-exploration/blob/main/docs/AI%20Engineering%20Practice%20Methodology.md)** · **[CR-Loop Technical Monograph (PDF)](Baselines/CR-Loop-Six-E10-20261224/CR-Loop-Paper.pdf)** · **[60s Satellite Benchmark & Interactive Demo](Satellite_E10_60s_Test/README_Test_Data_and_3D_Reconstruction_Report.md)**

## Preface & Theoretical Foundation

This project is built upon the author's foundational paper, **[AI Engineering Practice Methodology](https://github.com/Topyeah-Howard/multidimensional-vectorized-ai-exploration/blob/main/docs/AI%20Engineering%20Practice%20Methodology.md)**. It is designed to test whether a computer can acquire the governing regularities of natural phenomena purely through observation—just as humans do—and apply those regularities directly without relying on explicit mathematical derivations or analytical physics calculations.

Using an LLM-inspired discrete vectorized computation paradigm, the project enables a computer to accumulate empirical regularities from observations while continually testing and calibrating its internal experience against observational comparisons to form structured **cognition**. Once this cognition is established, the model can extrapolate to broader observation scenarios of the same class without requiring extensive additional observational retraining. From the computer's perspective, the sole input is 2D observation data (or video streams), from which it extracts an object's spatial motion characteristics and 3D structural properties.

The underlying principle of this approach is fundamental: **a 2D image is a lossy compression of the 3D world**. No algorithm can directly invert a single 2D image back into a unique 3D reality. Inferring 3D spatial structure and spatial motion from 2D projections relies on two complementary pillars:
1. **Empirical physical regularities** accumulated through prior observation, and
2. **Multi-view temporal observations** of the object across continuous motion.

By combining learned observational priors with multi-view temporal evidence, spatial 3D structure and kinematics can be reconstructed with high fidelity.

---

## Core Technical Solution, Architecture & Operational Logic

Full mathematical formulations, controlled ablations, and system boundary analyses are documented in the companion technical monograph: **[CR-Loop Technical Monograph (PDF)](Baselines/CR-Loop-Six-E10-20261224/CR-Loop-Paper.pdf)**.

### 1. What Technologies Are Used?

Within the **CRFM (`Conditional Response Function Model`)** framework, the system separates **2D visual observation**, **neural conditional-response 3D prediction (`CR-Loop`)**, and **offline cross-view 3D surface reconstruction** into clean, auditable modules:

- **Permutation-Invariant Multi-Window Vector Encoding (`six/observe.py`)**:
  Instead of assigning fixed semantic joint IDs or building $O(N^2)$ pairwise vertex attention matrices, CRFM encodes any set of tracked 2D surface vertices (`uv` $\in \mathbb{R}^{T \times N \times 2}$ and binary `visible` $\in \{0,1\}^{T \times N}$) into:
  - A **161-dimensional global collective-motion vector** pooling visibility ratios, 1st moments, and upper-triangular 2nd raw moments across three disjoint per-frame vertex sets (*3-frame continuously visible kinematics*, *newly visible points*, and *newly occluded points*) over instantaneous, 12-frame, 60-frame, and full-window horizons.
  - A **21-dimensional per-vertex local trajectory vector** combining current scaled 2D position, 1st-order velocity difference, and 2nd-order acceleration difference with prefix-summed visible moments over 15-frame, 60-frame, and full-window scales.
- **`CR-Loop` Joint Conditional-Response Neural Substructure (`six/network.py`, 32,402 Parameters)**:
  The core neural network (**`CR-Loop Six E10`**) represents **Structure ($s_i^k \in \mathbb{R}^{12}$)**, **Relative Motion ($m_i^k \in \mathbb{R}^{12}$)**, and **Spatial Coordinates ($p_i^k \in \mathbb{R}^{12}$)** as three continuous, mutually conditioning latent vector slices ($h_i^k \in [-1, 1]^{36}$). Within a fixed observation window, a single weight-shared gated recurrent unit (`75 -> 64 -> 72` with $\mathrm{SiLU}$ and convex $\sigma/\tanh$ gating) iteratively exchanges feedback among the 36D initial state $h_i^0$, current joint state $h_i^k$, and intermediate 3D coordinate readout $r_i^k \in \mathbb{R}^3$ for $K = 8$ internal steps—invoking **zero** camera projection matrices, **zero** ground-truth 3D seeds, and **zero** analytical depth solvers at inference time.
- **Six-Direction Rotational Coverage & Four-Term Multi-Task Supervision (`six/augment.py`, `six/train.py`)**:
  Training supervises two adjacent observation prefixes ($t-1$ and $t$) jointly on 3D vertex positions ($L_{\mathrm{pos}}$), frame-to-frame predicted increments ($L_{\mathrm{diff}}$), an auxiliary motion vector head ($L_{\mathrm{mot}}$), and four overlapping structural attributes ($L_{\mathrm{str}}$: through-hole, prismatic body, near-straight segments, curved segments). Six-direction rotational augmentation ($\mathrm{X+, X-, Y+, Y-, Z+, Z-}$) balances in-plane and out-of-plane motion cues so predictions remain stable across arbitrary image roll orientations.
- **2D Video Observation & Synchronized Adapter Tools (`Tools/Video-Geometry-Sync-20261224`)**:
  Extracts moving foreground masks (`Silueta` ONNX + Farnebäck affine background motion separation), outer contours (`3x3` morphological erosion), and internal construction lines (`Stage03` 3-scale Canny $\cup$ `DexiNed` deep edges), linking tracked interior points via multi-source Dijkstra pixel paths and bidirectional pyramidal Lucas–Kanade tracking (`e10_adapter.py`).
- **Offline Cross-View 3D Curve & Surface Modeler (`Tools/Geometry-Modeler-20261224` & `Geometry-Lines.pyz`)**:
  Fits trace-regularized 3D quadratic edge curves validated by held-out pixel BIC tests (`core.js`), estimates historical rigid poses via 20-step orthographic SVD/bundle alternation without ever mutating input vertex coordinates (`motion.py`), and fuses multi-view Delaunay surface triangles under cumulative silhouette symmetric-difference loss (`refine.cpp`, `fuse.cpp`, `clean.cpp`).

### 2. How Is It Implemented & What Is the Operational Logic?

```text
[2D Observation Stream: T Frames of Aligned 2D Tracks (uv) + Visibility Masks (visible)]
                                       │
                                       ▼
 ┌───────────────────────────────────────────────────────────────────────────────┐
 │ Stage 1 · Multi-Scale Temporal Vectorization (observe.py)                     │
 │  • Global Set Moments (40D × 4 horizons + log(T/60)) ──► 161D Global Vector g │
 │  • Instantaneous 6D Kinematics + 3×5D Window Moments ──►  21D Local Vector l_i│
 └───────────────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼
 ┌───────────────────────────────────────────────────────────────────────────────┐
 │ Stage 2 · CR-Loop Joint Conditional-Response Inference (network.py, E10.pt)   │
 │  • Initialize 36D state h_i^0 = [Structure(12D) | Motion(12D) | Coord(12D)]   │
 │  • Iterate K = 8 weight-shared gated feedback loops: [h_i^0; h_i^k; r_i^k]    │
 │  • Decode next-frame camera-relative 3D coordinates (no 3D seed / solver):    │
 │      P_hat_{i, t+1} = (x_{i,t} + r_x / 32,  y_{i,t} + r_y / 32,  r_z)         │
 └───────────────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼  (After frame index alignment t+1 ◄──► t+1)
 ┌───────────────────────────────────────────────────────────────────────────────┐
 │ Stage 3 · Offline Cross-View 3D Surface Reconstruction (Geometry.pyz)         │
 │  • Read-only source vertex audit (SHA-256 verified) + quadratic curve test    │
 │  • 48-block historical view selection + C++ silhouette symmetric-diff fusion  │
 │  • Export Wavefront .obj meshes, construction polylines & interactive 3D HTML │
 └───────────────────────────────────────────────────────────────────────────────┘
```

1. **Sliding-Window 2D Intake**: At timestamp $t$, the system reads a trailing window of aligned 2D vertex observations ($T = 120$ frames = $2.0\text{ s}$ at $60\text{ FPS}$ in the standard benchmark). Occluded points carry `visible = False` without zero-filling corruption.
2. **Purely Empirical Next-Step 3D Prediction**: `CR-Loop` conditions structure, motion, and coordinates on one another over $K=8$ recurrent passes and outputs camera-relative 3D coordinates $\hat{P}_{t+1}$ for frame $t+1$. Across **6,048 paired test clips** over **84 rigid geometries**, `CR-Loop Six E10` lowers Z-depth position MAE by **71.1%–81.3%** over standard training to **`0.05319`** (object rotation) and **`0.04833`** (camera motion), reaching **`93.77%`** and **`92.96%`** Z-direction accuracy (`95.84%` and `96.92%` via the dedicated auxiliary motion head) while shrinking $0^\circ\text{–}270^\circ$ in-plane roll sensitivity from `>35 pp` down to `2.52–4.05 pp`.
3. **Frame-Aligned Multi-View Surface Fusion**: When reconstructing full 3D triangle meshes across an extended trajectory (such as the 60-second satellite benchmark), predicted 3D vertex streams are temporally aligned with same-frame 2D silhouettes and fed into `Geometry-Modeler` (`Geometry.pyz`), which fuses persistent surfaces across viewpoints (raising $\pm 90^\circ$ side-view IoU from `63.76% -> 94.85%`) while keeping every input 3D vertex coordinate strictly immutable.

---

> [!IMPORTANT]
> ### **CRITICAL NOTICE ON SIMULATED BENCHMARK DATA & VIDEO EXTRACTION TOOLS**
>
> **All model training, quantitative evaluations, and 60-second end-to-end tests in this repository are conducted entirely via synthetic data simulation—NOT by extracting training/testing tracks from real-world video files.**
>
> Specifically, although this repository includes the companion **Contour-Line, Construction-Line & Construction-Point Video Extraction Suite (`Tools/Video-Geometry-Sync-20261224`: `observe.py`, `subjects.py`, `stage03.py` + `DexiNed`, `e10_adapter.py`, `model_observations.py`, and `Geometry-Lines.pyz`)** alongside the **Offline 3D Surface Modeler (`Tools/Geometry-Modeler-20261224`: `Geometry.pyz`)**, **real video streams were deliberately NOT used to generate `CR-Loop`'s training or benchmark datasets**:
> - **Why simulation injection is used**: Both the **Contour Extraction Tool (`observe.py` / `subjects.py`)** and the **Construction-Line & Construction-Point Extraction Tool (`stage03.py` / `e10_adapter.py` / `Geometry-Lines.pyz`)** are inevitably subject to video compression artifacts, pixel quantization, apparent contour sliding on curved surfaces, and optical-flow tracking drift. Training `CR-Loop` directly on noisy video-extracted points would contaminate supervision and degrade `CR-Loop`'s learned physical fidelity.
> - **How testing is supplied**: All experiments in this codebase directly inject **forward-simulated 2D projected vertex coordinates (`uv`), exact geometric visibility masks (`visible`), and simulated 2D silhouettes/construction lines** as clean, controlled inputs to `CR-Loop` and `Geometry-Modeler`.
> - **Real-world deployment caveat**: **In practical deployment on raw real-world videos, end-to-end 3D prediction and reconstruction accuracy will depend directly on upstream video quality and feature-point extraction precision, and may exhibit accuracy degradation relative to simulated benchmarks.**

---

## Repository File Index

| Path | Role & Contents |
| :--- | :--- |
| [`BASELINE.json`](BASELINE.json) | Machine-readable manifest locking the active `CR-Loop-Six-E10-20261224` baseline, checkpoint SHA-256, and parameter count (`32,402`). |
| [`FREEZE.md`](FREEZE.md) / [`SHA256SUMS`](SHA256SUMS) | Historical freeze specification for `Feedback-E10-20261224` and root 82-file SHA-256 integrity manifest. |
| [`Baselines/CR-Loop-Six-E10-20261224/`](Baselines/CR-Loop-Six-E10-20261224/) | **Active Core Baseline**: [`CR-Loop-Paper.pdf`](Baselines/CR-Loop-Six-E10-20261224/CR-Loop-Paper.pdf) (23-page unabridged English monograph), [`README.md`](Baselines/CR-Loop-Six-E10-20261224/README.md), [`CHANGELOG.md`](Baselines/CR-Loop-Six-E10-20261224/CHANGELOG.md), [`reproduce.sh`](Baselines/CR-Loop-Six-E10-20261224/reproduce.sh), and [`SHA256SUMS`](Baselines/CR-Loop-Six-E10-20261224/SHA256SUMS). |
| [`Baselines/.../six/observe.py`](Baselines/CR-Loop-Six-E10-20261224/six/observe.py) | 161D global permutation-invariant set encoder and 21D per-vertex multi-window feature encoder. |
| [`Baselines/.../six/network.py`](Baselines/CR-Loop-Six-E10-20261224/six/network.py) | `Loop` (`CR-Loop`) 32,402-parameter joint conditional-response architecture and canonical `predict(net, uv, visible, k=8)` API. |
| [`Baselines/.../six/weights/E10.pt`](Baselines/CR-Loop-Six-E10-20261224/six/weights/E10.pt) | Active six-direction trained Epoch-10 checkpoint (`SHA-256: 3432b1fa...93de7a1c`); standard control at [`six/baseline.pt`](Baselines/CR-Loop-Six-E10-20261224/six/baseline.pt). |
| [`Baselines/.../six/synth.py`](Baselines/CR-Loop-Six-E10-20261224/six/synth.py) & [`augment.py`](Baselines/CR-Loop-Six-E10-20261224/six/augment.py) | Procedural generator for the 84 rigid meshes (8 shape families, 576 vertices each), forward visibility ray-caster, and 6-direction rotational augmentation. |
| [`Baselines/.../six/train.py`](Baselines/CR-Loop-Six-E10-20261224/six/train.py) & [`score.py`](Baselines/CR-Loop-Six-E10-20261224/six/score.py) | Joint 4-loss training loop (seed `317`) and paired 6,048-clip evaluation generating [`Six-Axes.csv`](Baselines/CR-Loop-Six-E10-20261224/six/Six-Axes.csv) and [`Six-Axes.png`](Baselines/CR-Loop-Six-E10-20261224/six/Six-Axes.png). |
| [`Tools/Video-Geometry-Sync-20261224/`](Tools/Video-Geometry-Sync-20261224/) | **2D Video Frontend & Synchronized Adapter**: [`source/observe/`](Tools/Video-Geometry-Sync-20261224/source/observe/) (contour & `Stage03`+`DexiNed` construction-line extractor), [`source/e10_adapter.py`](Tools/Video-Geometry-Sync-20261224/source/e10_adapter.py), [`source/model_observations.py`](Tools/Video-Geometry-Sync-20261224/source/model_observations.py), [`source/Geometry-Lines.pyz`](Tools/Video-Geometry-Sync-20261224/source/Geometry-Lines.pyz), and split offline archive (`restore.py`). |
| [`Tools/Geometry-Modeler-20261224/`](Tools/Geometry-Modeler-20261224/) | **Offline Cross-View 3D Surface Modeler**: [`Geometry.pyz`](Tools/Geometry-Modeler-20261224/Geometry.pyz) standalone executable, [`src/engine/`](Tools/Geometry-Modeler-20261224/src/engine/) (`core.js`, `mesh.js`, `motion.py`, `refine.cpp`, `fuse.cpp`, `clean.cpp`), and [`checks/verify.log`](Tools/Geometry-Modeler-20261224/checks/verify.log). |
| [`Experiment/`](Experiment/) & [`Audit/`](Audit/) | Historical `Feedback-E10-20261224` residual-feedback prototype ([`Experiment/README.md`](Experiment/README.md)) and independent data-lineage / orientation-roll audits ([`Audit/AUDIT.md`](Audit/AUDIT.md)). |

---

## Demonstration & 60-Second Satellite Benchmark Index (`Satellite_E10_60s_Test/`)

All end-to-end visual demonstrations, 60-second (`3,600`-frame @ `60 FPS`) synthetic satellite test inputs, `CR-Loop Six E10` 3D predictions, and reconstructed Wavefront `.obj` meshes reside in **[`Satellite_E10_60s_Test/`](Satellite_E10_60s_Test/)** (full evaluation report in **[`README_Test_Data_and_3D_Reconstruction_Report.md`](Satellite_E10_60s_Test/README_Test_Data_and_3D_Reconstruction_Report.md)**):

| Demo / Benchmark File | Description |
| :--- | :--- |
| **[`13_CRFM_Test_Page_EN.html`](Satellite_E10_60s_Test/13_CRFM_Test_Page_EN.html)** | **Primary Interactive Frame-Synchronized Visual Test Bench**: Self-contained browser dashboard driving the main `Source` monitor and 4 sub-windows (`Contour line`, `Construction line`, `3D point cloud`, `Render rebuilt`) in exact `60 FPS` lockstep across `0.1×`, `0.2×`, `0.5×`, `1.0×`, and `2.0×` playback speeds, plus an interactive `3D MODEL` orbit/zoom/wireframe inspector. |
| **[`10_viewer_interactive_3d_lite.html`](Satellite_E10_60s_Test/10_viewer_interactive_3d_lite.html)** | Standalone offline WebGL/Canvas 3D mesh inspector generated by `Geometry-Modeler` for scrubbing across reconstructed satellite frames. |
| [`11_satellite_3d_reconstruction_showcase.png`](Satellite_E10_60s_Test/11_satellite_3d_reconstruction_showcase.png) | High-resolution visual summary comparing ground-truth 3D assembly, `CR-Loop Six E10` predicted 3D point clouds, and fused 3D surface meshes. |
| [`12_satellite_4way_3d_comparison.mp4`](Satellite_E10_60s_Test/12_satellite_4way_3d_comparison.mp4) | 60-second (`3,600`-frame) side-by-side rendered video comparing 2D observations, predicted 3D point clouds, and rebuilt 3D surfaces. |
| [`01_satellite_60s_video.mp4`](Satellite_E10_60s_Test/01_satellite_60s_video.mp4) & [`02_satellite_60s_2d_features_video.mp4`](Satellite_E10_60s_Test/02_satellite_60s_2d_features_video.mp4) | 60-second rendered source motion video and overlaid 2D contour/construction-line feature visualization video (`60 FPS`). |
| [`03_e10_input_2d_tracks_60s.npz`](Satellite_E10_60s_Test/03_e10_input_2d_tracks_60s.npz) & [`04_observations_2d_contours_lines_3600f.npz`](Satellite_E10_60s_Test/04_observations_2d_contours_lines_3600f.npz) | Simulated 2D vertex trajectories (`uv`, `visible`) injected into `CR-Loop Six E10` and synchronized `same_observation` v2 2D contour/construction-line masks (`3,600` frames). |
| [`05_predicted_xyz_raw_3600f.npy`](Satellite_E10_60s_Test/05_predicted_xyz_raw_3600f.npy), [`06_predicted_xyz_aligned_3600f.npy`](Satellite_E10_60s_Test/06_predicted_xyz_aligned_3600f.npy), [`07_ground_truth_xyz_3600f.npy`](Satellite_E10_60s_Test/07_ground_truth_xyz_3600f.npy) | Raw `CR-Loop Six E10` next-frame 3D predictions, frame-aligned 3D vertex coordinates, and ground-truth 3D reference coordinates (`3600 × 576 × 3`). |
| [`08_Satellite_Reconstructed_Fused.obj`](Satellite_E10_60s_Test/08_Satellite_Reconstructed_Fused.obj) & [`09_Reconstructed_720_OBJ_Models_and_Audit.zip`](Satellite_E10_60s_Test/09_Reconstructed_720_OBJ_Models_and_Audit.zip) | Canonical cross-view fused Wavefront `.obj` satellite mesh and complete archive of 720 reconstructed `.obj` frame models with coordinate-immutability audit CSV logs. |

---

## Usage Guide

### 1. Run Interactive Visual Demos (Zero Installation Required)
Clone the repository and open [`Satellite_E10_60s_Test/13_CRFM_Test_Page_EN.html`](Satellite_E10_60s_Test/13_CRFM_Test_Page_EN.html) directly in any modern desktop browser (Chrome, Edge, Safari, or Firefox) inside the `Satellite_E10_60s_Test/` directory so its relative `.mp4` media links load automatically:
```bash
git clone https://github.com/Topyeah-Howard/CRFM.git
cd CRFM/Satellite_E10_60s_Test
open 13_CRFM_Test_Page_EN.html   # macOS (or start a local server: python3 -m http.server 8000)
```
- Click **Play** on the top `Source` viewport to drive the main monitor and all four lower analysis sub-windows (`Contour line`, `Construction line`, `3D point cloud`, `Render rebuilt`) in frame-accurate `60 FPS` sync across **`0.1×`, `0.2×`, `0.5×`, `1.0×`, and `2.0×`** speeds.
- Switch to **`3D MODEL`** on the top bar to orbit, pan, zoom, and inspect the reconstructed satellite mesh interactively.

### 2. Run `CR-Loop Six E10` 3D Motion Prediction in Python
Requires Python 3.10+ with `numpy` and `torch`:
```python
import sys, torch, numpy as np
sys.path.insert(0, "Baselines/CR-Loop-Six-E10-20261224/six")
from network import Loop, predict

# Load frozen 32,402-parameter CR-Loop Six E10 checkpoint
net = Loop()
net.load_state_dict(torch.load(
    "Baselines/CR-Loop-Six-E10-20261224/six/weights/E10.pt",
    map_location="cpu",
    weights_only=True,
))
net.eval()

# Load 2D trajectory window: uv [T, N, 2] (float32), visible [T, N] (bool)
data = np.load("Satellite_E10_60s_Test/03_e10_input_2d_tracks_60s.npz")
uv_window = data["uv"][:120]          # 2.0-second observation window at 60 FPS
vis_window = data["visible"][:120]

# Predict camera-relative 3D coordinates at frame t+1 (explicitly pass k=8!)
pred_xyz_next = predict(net, uv_window, vis_window, k=8)  # shape: (N, 3), NaN for occluded slots
```

### 3. Unpack & Run Companion Video Observation and Offline 3D Modeling Tools
Requires Python 3 (`numpy`, `scipy`), Node.js, and a C++17 compiler (`g++` or `clang++`):
```bash
# Unpack and run offline 3D Surface Modeler
cd Tools/Geometry-Modeler-20261224
python3 restore.py --unpack
python3 Geometry.pyz --help

# Unpack Synchronized 2D Video Observation & Line-Curve Modeler
cd ../Video-Geometry-Sync-20261224
python3 restore.py --unpack
python3 source/Geometry-Lines.pyz --help
```

---

## Verification & Reproducibility Guide

1. **Verify Cryptographic File Integrity (`SHA-256`)**:
   ```bash
   sha256sum -c SHA256SUMS
   (cd Baselines/CR-Loop-Six-E10-20261224 && sha256sum -c SHA256SUMS)
   (cd Tools/Geometry-Modeler-20261224 && sha256sum -c SHA256SUMS)
   ```
2. **Verify `CR-Loop Six E10` Checkpoint & Paired Six-Axis Benchmark**:
   ```bash
   cd Baselines/CR-Loop-Six-E10-20261224
   python3 six/verify.py
   ```
3. **Verify Offline 3D Surface Modeler & Immutable-Coordinate Invariant**:
   ```bash
   cd Tools/Geometry-Modeler-20261224
   python3 Geometry.pyz --check
   ```
4. **Verify 2D Video-to-Modeler Frame Synchronization & Tamper Rejection**:
   ```bash
   cd Tools/Video-Geometry-Sync-20261224
   python3 restore.py --unpack
   (cd unpacked/source && python3 audit.py && python3 audit_links.py)
   ```
5. **Full From-Scratch Reproduction (Run in an Isolated Copy)**:
   To regenerate all synthetic rigid-body banks, retrain `CR-Loop Six E10` from random initialization (`seed = 317`), and recompute all tables without overwriting frozen baseline weights:
   ```bash
   cp -R Baselines/CR-Loop-Six-E10-20261224 /tmp/crfm-repro
   cd /tmp/crfm-repro && bash reproduce.sh
   ```

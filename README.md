<div align="center">

# CRFM · Conditional Response Function Model
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)

**Ultra-Lightweight Physical AI for Observation-Driven 3D Structure & Motion**

*3D structure and motion inferred directly from 2D tracks — no physics solver, no camera intrinsics, zero quadratic attention.*

[Foundational Paper](https://github.com/Topyeah-Howard/multidimensional-vectorized-ai-exploration/blob/main/docs/AI%20Engineering%20Practice%20Methodology.md) · [Technical Monograph (PDF)](Baselines/CR-Loop-Six-E10-20261224/CR-Loop-Paper.pdf) · [60s Satellite Demo](Satellite_E10_60s_Test/README_Test_Data_and_3D_Reconstruction_Report.md) · [Quick Start](#quick-start) · [Verification](#verification--reproducibility)

</div>

---

## Key Highlights at a Glance

| 60 FPS Compute | Model Footprint | Per-Frame Latency | Z-Direction Accuracy |
| :---: | :---: | :---: | :---: |
| **`0.0054 TOPS`** | **`32,402` params** | **`< 0.5 ms`** | **`93.8%–96.9%`** |
| `407×–6,907×` lower than attention-based baselines | `31.6 KB` INT8 · `63.3 KB` FP16 · `126.6 KB` FP32 | Single CPU core (`>2,000 FPS`, `90.0 MFLOPs/f`) | `6,048` paired clips · zero drift over `60 s` |

<p align="center">
  <img src="assets/CRFM_Poster_EN.png" alt="CRFM Conditional Response Function Model Overview Poster" width="680">
</p>

---

## Benchmarks & Visual Comparisons

### 1. Compute Demand & Complexity Scaling (60 FPS, 576 Tracked Points)

By replacing quadratic $O(T^2 N^2)$ spatio-temporal attention with a **161D global second-moment summary** and a weight-shared $K=8$ gated feedback loop, `CR-Loop Six E10` compresses per-frame compute to strictly **linear $O(K \cdot N)$** complexity.

<p align="center">
  <img src="assets/chart_compute_speed_en.png" alt="60 FPS Compute Demand and Complexity Scaling Comparison" width="820">
</p>

| Model Architecture | Complexity | Params / Size | 60 FPS Compute | Decoding Latency & Ratio |
| :--- | :--- | :---: | :---: | :---: |
| **CRFM (`CR-Loop Six E10`)** | 2nd-moment pooling + gated loop **`O(K·N)`** | **32.4K** (`31.6–126.6 KB`) | **`0.0054 TOPS`** | **`0.2–0.5 ms/f`** (1 CPU core, **`1×` base**) |
| Light ST-Transformer (`30f · 4L · 128d`) | Factorized attention `O(TN²)` | ~850K (~3.4 MB) | `2.2 TOPS` | `8–15 ms/f` (`~407×`) |
| End-to-End 3D Point Tracker | Feature pyramids + iterative corr. | Tens of M (~100+ MB) | `10–24 TOPS` | `30–90 ms/f` (`~1,850–4,440×`) |
| Standard ST-Transformer (`120f · 6L · 256d`) | Full spatio-temporal attention | ~4.8M (~19 MB) | `37.3 TOPS` | `25–60 ms/f` (`~6,907×`) |
| Classical Multi-View SfM | Feature matching + nonlinear LS | N/A (solver) | Offline batch | Seconds to minutes per clip |

### 2. Six-Direction Depth Accuracy & Temporal Observation Ablation

Across **6,048 paired clips** and **84 rigid geometries** ($T = 120$ frames = `2.0 s` at `60 FPS`, $K = 8$ loop passes), six-direction augmentation eliminates the Y-axis rotation blind spot (`+26` to `+30 pp`), and continuous 2 s observation slashes Z-depth error by over `84%` compared to static frames.

<p align="center">
  <img src="assets/chart_accuracy_orient_en.png" alt="Six-Direction Depth Accuracy and Temporal Observation Ablation" width="820">
</p>

- **Z-Depth Position MAE**: reduced by **`−71.1%`** on object rotation (`0.18407 -> 0.05319`) and **`−81.3%`** on camera motion (`0.25880 -> 0.04833`) versus standard training.
- **Z-Direction Accuracy**: **`93.77%`** (object) and **`92.96%`** (camera) from predicted coordinates; **`95.84%`** and **`96.92%`** from the dedicated auxiliary motion head.
- **Image-Roll Stability (`0°–270°`)**: orientation accuracy range compressed from `37.03 pp -> 4.05 pp` (object) and `35.30 pp -> 2.52 pp` (camera).
- **Temporal Ablation (Z Pos MAE)**: `Z=0` guess `0.368–0.370` · static frame repeat `0.334` · **2 s continuous window `0.048–0.053`** (**`−84.1%` to `−85.5%`**).

### 3. 60-Second Satellite 3D Reconstruction Showcase

In a continuous `3,600`-frame (`60 s @ 60 FPS`) stress test on an unseen satellite assembly, `CR-Loop Six E10` tracks multi-axis motion with zero cumulative drift and feeds offline cross-view fusion (`Geometry-Modeler`), lifting side-view `±90°` silhouette IoU from **`63.76% -> 94.85%`**.

<p align="center">
  <img src="Satellite_E10_60s_Test/11_satellite_3d_reconstruction_showcase.png" alt="60-Second Satellite 3D Reconstruction Showcase" width="820">
</p>

---

## Preface & Theoretical Foundation

This project is built upon the author's foundational paper, **[AI Engineering Practice Methodology](https://github.com/Topyeah-Howard/multidimensional-vectorized-ai-exploration/blob/main/docs/AI%20Engineering%20Practice%20Methodology.md)**. It tests whether a computer can acquire the governing regularities of natural phenomena purely through observation—just as humans do—and apply those regularities directly without explicit mathematical derivations or analytical physics calculations.

Using an LLM-inspired discrete vectorized computation paradigm, the model accumulates empirical regularities from observations while continually calibrating its internal experience against observational comparisons to form structured **cognition**. Once established, this cognition extrapolates to broader observation scenarios of the same class with minimal additional retraining. The sole input is 2D observation data (or video streams), from which the system extracts spatial motion characteristics and 3D structural properties.

The underlying principle is fundamental: **a 2D image is a lossy compression of the 3D world**. No algorithm can directly invert a single 2D image into a unique 3D reality. Inferring 3D structure and motion from 2D projections relies on two complementary pillars:
1. **Empirical physical regularities** accumulated through prior observation, and
2. **Multi-view temporal observations** of the object across continuous motion.

---

## How It Works: Architecture & Operational Logic

Full derivations, controlled ablations, and boundary analyses are available in the companion **[CR-Loop Technical Monograph (PDF)](Baselines/CR-Loop-Six-E10-20261224/CR-Loop-Paper.pdf)**.

```text
[2D Observation Stream: T Frames of Aligned 2D Tracks (uv) + Visibility Masks (visible)]
                                       │
                                       ▼
 ┌───────────────────────────────────────────────────────────────────────────────┐
 │ Stage 1 · Multi-Scale Temporal Vectorization (six/observe.py)                 │
 │  • Global Set Moments (40D × 4 horizons + log(T/60)) ──► 161D Global Vector g │
 │  • Instantaneous 6D Kinematics + 3×5D Window Moments ──►  21D Local Vector l_i│
 └───────────────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼
 ┌───────────────────────────────────────────────────────────────────────────────┐
 │ Stage 2 · CR-Loop Joint Conditional-Response Inference (six/network.py, E10)  │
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

- **Permutation-Invariant Multi-Window Vector Encoding (`six/observe.py`)**: Pools visibility ratios, 1st moments, and upper-triangular 2nd raw moments across three disjoint vertex sets (*3-frame continuously visible*, *newly visible*, and *newly occluded*) over instantaneous, 12-frame, 60-frame, and full-window horizons—avoiding fixed semantic joint IDs or $O(N^2)$ attention matrices.
- **`CR-Loop` Joint Conditional-Response Substructure (`six/network.py`, `32,402` Parameters)**: Represents **Structure ($s_i^k \in \mathbb{R}^{12}$)**, **Relative Motion ($m_i^k \in \mathbb{R}^{12}$)**, and **Spatial Coordinates ($p_i^k \in \mathbb{R}^{12}$)** as continuous mutually conditioning slices ($h_i^k \in [-1, 1]^{36}$), iterating $K=8$ passes through a weight-shared gated unit (`75 -> 64 -> 72`, $\mathrm{SiLU}$ + convex $\sigma/\tanh$ gating).
- **Six-Direction Coverage & Four-Term Supervision (`six/augment.py`, `six/train.py`)**: Supervises adjacent prefixes ($t-1$, $t$) on 3D positions ($L_{\mathrm{pos}}$), frame increments ($L_{\mathrm{diff}}$), auxiliary motion vector ($L_{\mathrm{mot}}$), and structural attributes ($L_{\mathrm{str}}$) across all six principal rotation axes ($\mathrm{X\pm, Y\pm, Z\pm}$).
- **Hardware Deployment Tiers** (no large attention matrices, zero external DDR bandwidth bottleneck):

| Deployment Tier | Typical Hardware | Min Compute / RAM | Typical Power | Target Use |
| :--- | :--- | :---: | :---: | :--- |
| **1. Ultra-Low-Power Chip** | MCU / Vision DSP / ASIC core | `0.01–0.1 TOPS`, `≥128 KB` SRAM | `10–100 mW` | On-chip weights, 30–60 FPS monitoring |
| **2. Edge Vision Terminal** | Smart camera SoC / drone board | `≥0.5 TOPS`, `≥16 MB` RAM | `1–5 W` | `<1%` NPU load; frees tracker budget |
| **3. Automotive / Robotics** | ADAS domain controller CPU slice | `1` ARM/x86 core (`0.05 TOPS`) | `<0.5 W` | Parallel multi-target LLM offload |
| **4. Research & Training** | Standard CPU laptop (no GPU) | Desktop CPU, `≥2 GB` RAM | `15–45 W` | Full 10-epoch retraining in minutes |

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

## Quick Start

### 1. Open the Interactive 60-Second Demo (Zero Install)
```bash
git clone https://github.com/Topyeah-Howard/CRFM.git
cd CRFM/Satellite_E10_60s_Test
open 13_CRFM_Test_Page_EN.html   # macOS (or: python3 -m http.server 8000)
```
Click **Play** on the top `Source` viewport to drive all four synchronized sub-windows (`Contour line`, `Construction line`, `3D point cloud`, `Render rebuilt`) at `0.1×`–`2.0×` speed, or switch to **`3D MODEL`** to orbit and inspect the reconstructed satellite mesh interactively.

### 2. Run `CR-Loop Six E10` Inference in Python (`numpy`, `torch`)
```python
import sys, torch, numpy as np
sys.path.insert(0, "Baselines/CR-Loop-Six-E10-20261224/six")
from network import Loop, predict

net = Loop()
net.load_state_dict(torch.load(
    "Baselines/CR-Loop-Six-E10-20261224/six/weights/E10.pt",
    map_location="cpu",
    weights_only=True,
))
net.eval()

data = np.load("Satellite_E10_60s_Test/03_e10_input_2d_tracks_60s.npz")
pred_xyz_next = predict(net, data["uv"][:120], data["visible"][:120], k=8)  # shape: (N, 3)
```

### 3. Unpack Companion Video & 3D Modeling Tools
Requires Python 3 (`numpy`, `scipy`), Node.js, and a C++17 compiler (`g++` or `clang++`):
```bash
cd Tools/Geometry-Modeler-20261224 && python3 restore.py --unpack && python3 Geometry.pyz --help
cd ../Video-Geometry-Sync-20261224 && python3 restore.py --unpack && python3 source/Geometry-Lines.pyz --help
```

---

## Repository & Demo Index

### Core Codebase & Visual Assets

| Path | Role & Contents |
| :--- | :--- |
| [`assets/`](assets/) | High-res English overview poster ([`CRFM_Poster_EN.png`](assets/CRFM_Poster_EN.png)) and benchmark charts ([`chart_compute_speed_en.png`](assets/chart_compute_speed_en.png), [`chart_accuracy_orient_en.png`](assets/chart_accuracy_orient_en.png)). |
| [`BASELINE.json`](BASELINE.json) / [`FREEZE.md`](FREEZE.md) / [`SHA256SUMS`](SHA256SUMS) | Frozen baseline manifest (`CR-Loop-Six-E10-20261224`, `32,402` params), historical freeze spec, and 82-file SHA-256 manifest. |
| [`Baselines/CR-Loop-Six-E10-20261224/`](Baselines/CR-Loop-Six-E10-20261224/) | **Active Baseline**: [`CR-Loop-Paper.pdf`](Baselines/CR-Loop-Six-E10-20261224/CR-Loop-Paper.pdf) (23-page monograph), [`README.md`](Baselines/CR-Loop-Six-E10-20261224/README.md), [`CHANGELOG.md`](Baselines/CR-Loop-Six-E10-20261224/CHANGELOG.md), [`reproduce.sh`](Baselines/CR-Loop-Six-E10-20261224/reproduce.sh), and [`SHA256SUMS`](Baselines/CR-Loop-Six-E10-20261224/SHA256SUMS). |
| [`six/observe.py`](Baselines/CR-Loop-Six-E10-20261224/six/observe.py) & [`six/network.py`](Baselines/CR-Loop-Six-E10-20261224/six/network.py) | 161D global + 21D local encoder and 32,402-parameter `Loop` (`CR-Loop`) network (`predict(net, uv, visible, k=8)`). |
| [`six/weights/E10.pt`](Baselines/CR-Loop-Six-E10-20261224/six/weights/E10.pt) & [`six/baseline.pt`](Baselines/CR-Loop-Six-E10-20261224/six/baseline.pt) | Active six-direction Epoch-10 weights (`SHA-256: 3432b1fa...93de7a1c`) and standard-training control checkpoint. |
| [`six/synth.py`](Baselines/CR-Loop-Six-E10-20261224/six/synth.py), [`augment.py`](Baselines/CR-Loop-Six-E10-20261224/six/augment.py), [`train.py`](Baselines/CR-Loop-Six-E10-20261224/six/train.py), [`score.py`](Baselines/CR-Loop-Six-E10-20261224/six/score.py) | Procedural 84-mesh generator, 6-direction augmentation, 4-loss training (`seed = 317`), and paired evaluation ([`Six-Axes.csv`](Baselines/CR-Loop-Six-E10-20261224/six/Six-Axes.csv), [`Six-Axes.png`](Baselines/CR-Loop-Six-E10-20261224/six/Six-Axes.png)). |
| [`Tools/Video-Geometry-Sync-20261224/`](Tools/Video-Geometry-Sync-20261224/) | 2D video frontend (`observe.py`, `subjects.py`, `stage03.py`+`DexiNed`, `e10_adapter.py`, `model_observations.py`, `Geometry-Lines.pyz`, `restore.py`). |
| [`Tools/Geometry-Modeler-20261224/`](Tools/Geometry-Modeler-20261224/) | Offline cross-view 3D surface modeler (`Geometry.pyz`, `core.js`, `mesh.js`, `motion.py`, `refine.cpp`, `fuse.cpp`, `clean.cpp`, `verify.log`). |
| [`Experiment/`](Experiment/) & [`Audit/`](Audit/) | Historical residual-feedback prototype ([`Experiment/README.md`](Experiment/README.md)) and independent lineage/roll audits ([`Audit/AUDIT.md`](Audit/AUDIT.md)). |

### 60-Second Satellite Benchmark (`Satellite_E10_60s_Test/`)

Full report: **[`README_Test_Data_and_3D_Reconstruction_Report.md`](Satellite_E10_60s_Test/README_Test_Data_and_3D_Reconstruction_Report.md)**

| Demo / Data File | Description |
| :--- | :--- |
| **[`13_CRFM_Test_Page_EN.html`](Satellite_E10_60s_Test/13_CRFM_Test_Page_EN.html)** | **Primary interactive dashboard** with `60 FPS` frame-locked 5-view playback (`0.1×`–`2.0×`) and `3D MODEL` inspector. |
| **[`10_viewer_interactive_3d_lite.html`](Satellite_E10_60s_Test/10_viewer_interactive_3d_lite.html)** | Standalone offline 3D mesh inspector generated by `Geometry-Modeler`. |
| [`11_satellite_3d_reconstruction_showcase.png`](Satellite_E10_60s_Test/11_satellite_3d_reconstruction_showcase.png) | Visual comparison of ground-truth assembly, predicted 3D point clouds, and fused surface meshes. |
| [`12_satellite_4way_3d_comparison.mp4`](Satellite_E10_60s_Test/12_satellite_4way_3d_comparison.mp4) | 60-second side-by-side comparison video (`3,600` frames). |
| [`01_satellite_60s_video.mp4`](Satellite_E10_60s_Test/01_satellite_60s_video.mp4) & [`02_satellite_60s_2d_features_video.mp4`](Satellite_E10_60s_Test/02_satellite_60s_2d_features_video.mp4) | Source 60 s motion video and overlaid 2D contour/construction-line feature video. |
| [`03_e10_input_2d_tracks_60s.npz`](Satellite_E10_60s_Test/03_e10_input_2d_tracks_60s.npz) & [`04_observations_2d_contours_lines_3600f.npz`](Satellite_E10_60s_Test/04_observations_2d_contours_lines_3600f.npz) | Simulated 2D input tracks (`uv`, `visible`) and synchronized `same_observation` v2 2D masks. |
| [`05_predicted_xyz_raw_3600f.npy`](Satellite_E10_60s_Test/05_predicted_xyz_raw_3600f.npy), [`06_predicted_xyz_aligned_3600f.npy`](Satellite_E10_60s_Test/06_predicted_xyz_aligned_3600f.npy), [`07_ground_truth_xyz_3600f.npy`](Satellite_E10_60s_Test/07_ground_truth_xyz_3600f.npy) | Raw predictions, frame-aligned coordinates, and ground-truth 3D reference (`3600 × 576 × 3`). |
| [`08_Satellite_Reconstructed_Fused.obj`](Satellite_E10_60s_Test/08_Satellite_Reconstructed_Fused.obj) & [`09_Reconstructed_720_OBJ_Models_and_Audit.zip`](Satellite_E10_60s_Test/09_Reconstructed_720_OBJ_Models_and_Audit.zip) | Canonical cross-view fused `.obj` mesh and archive of 720 reconstructed `.obj` frame models with audit CSVs. |

---

## Verification & Reproducibility

```bash
# 1. Verify SHA-256 cryptographic manifests
sha256sum -c SHA256SUMS
(cd Baselines/CR-Loop-Six-E10-20261224 && sha256sum -c SHA256SUMS)
(cd Tools/Geometry-Modeler-20261224 && sha256sum -c SHA256SUMS)

# 2. Verify CR-Loop Six E10 checkpoint & paired six-axis benchmark
(cd Baselines/CR-Loop-Six-E10-20261224 && python3 six/verify.py)

# 3. Verify offline 3D Surface Modeler & immutable-coordinate invariant
(cd Tools/Geometry-Modeler-20261224 && python3 Geometry.pyz --check)

# 4. Verify 2D video-to-modeler frame synchronization & tamper rejection
(cd Tools/Video-Geometry-Sync-20261224 && python3 restore.py --unpack && cd unpacked/source && python3 audit.py && python3 audit_links.py)

# 5. Full from-scratch reproduction in an isolated copy (seed = 317)
cp -R Baselines/CR-Loop-Six-E10-20261224 /tmp/crfm-repro && (cd /tmp/crfm-repro && bash reproduce.sh)
```
## License & Commercial Use

This project is dual-licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** and a **Commercial License**:

- **Open-Source / Academic / Personal Use (AGPL-3.0):**
  You are free to use, modify, and redistribute the code and pre-trained weights under the terms of the [GNU AGPL v3.0](LICENSE). Under AGPL-3.0, any derivative work—including software deployed over a network or offered as a cloud/API service—must also be released under AGPL-3.0 with full source code disclosure.

- **Commercial / Closed-Source Use (Commercial License Required):**
  If you wish to integrate CRFM (code, architecture weights, or tooling) into a **closed-source commercial product, proprietary hardware/embedded device, or commercial cloud service** without complying with AGPL-3.0's copyleft source-disclosure requirements, you must obtain a separate **Commercial License** from the author prior to commercial deployment.

For commercial licensing inquiries, please contact the author via GitHub: [Topyeah-Howard](https://github.com/Topyeah-Howard).

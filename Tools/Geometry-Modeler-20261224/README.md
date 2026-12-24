# CRFM · Cross-Frame 3D Surface Modeler (`Geometry-Modeler`)

`Geometry.pyz` is the self-contained offline 3D surface modeling application of the **CRFM (Conditional Response Function Model)** pipeline. Historical auxiliary 3D points, relative rigid rotations, representative viewpoints, construction lines, persistent historical faces, and multi-view silhouette fusion are all computed locally without external services. `Geometry.pyz` is a standard Python zipapp and can be inspected with any ZIP utility.

## Quick Start

In a desktop GUI environment, run `python3 Geometry.pyz` (or `Start.cmd` on Windows / `./Start.sh` on Linux), select the predicted `XYZ (.npy)`, matching 2D observations `(.npz)`, and an output folder, then click **Start Offline Modeling**. Each run executes inside an isolated temporary workspace and publishes a timestamped `Geometry-YYYYMMDD-HHMMSS` result folder containing Wavefront `.obj` meshes and a self-contained `viewer.html` interactive 3D inspector.

From the command line:

```bash
python3 Geometry.pyz --check
python3 Geometry.pyz --xyz examples/xyz0.npy --obs examples/obs0.npz --out Results
```

Replace `0` with `1` in both filenames to run the camera-motion example.

## Offline Requirements

Operates 100% offline with zero network calls or external weight downloads. Requires Python 3.10+, NumPy, SciPy, Node.js 22+, and `g++` with shared-library support (`node` and `g++` on `PATH`; Tkinter required only for the optional desktop launcher). `viewer.html` runs directly in modern Chromium, Chrome, Edge, or Safari supporting `DecompressionStream`.

## Input Contract & Modeling Scope

- **Predicted 3D Coordinates (`XYZ.npy`)**: Little-endian C-contiguous float array of shape `[T, N, 3]` with consistent vertex slot IDs across frames (`NaN` triples for occluded vertices; `>= 5` frames and `>= 3` non-collinear visible points per frame).
- **2D Observations (`obs.npz`)**: Contains `masks` (`[T, S, S]` C-contiguous boolean or `0/1` `uint8`, max 512 MiB) and `radius` (positive float scalar giving the centered orthographic half-scale).
- **80% History / 20% Fusion Split**: The first 80% of frames fit persistent historical auxiliary points and candidate triangles appearing in at least two frames, evaluated across up to 48 representative viewing blocks. The final 20% merge per-frame refined faces with the fixed historical surface while keeping all input source vertex coordinates strictly read-only (`source_coordinates_unchanged = true`). Reconstructed meshes are intended for visual/geometric inspection and are not guaranteed watertight.

## Published Outputs

- `frames/frame-XXXXXX.obj`: Per-frame cross-view fused Wavefront `.obj` models (1-based frame numbering, `# source_id` comments preserving 0-based input slot indices).
- `viewer.html`: Zero-server interactive 3D browser inspector supporting 4 surface layer modes and `.obj` export.
- `audit.json`, `vertices.csv`, `refine.csv`, `filter.csv`, `views.txt`, `history.npz`, `motion.npz`: Reproducibility and coordinate-immutability audit records.

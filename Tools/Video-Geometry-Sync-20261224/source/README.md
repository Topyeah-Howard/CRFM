# CRFM · Same-Frame 2D Coordinates & Construction Lines (`Video -> CR-Loop / Geometry`)

Extracts time-synchronized 2D vertex tracks and pixel-accurate internal construction-line polylines from raw video frames using a shared slot namespace across the same moving subject, continuous segment, frame index, and timestamp. Neither observation tool emits extrapolated predictions or placeholder `Z` values.

## Single Observation Pass, Dual Downstream Interfaces

Requires Linux/macOS with Python 3.12+, FFmpeg (`ffmpeg` & `ffprobe`), `g++`, and the packages in `requirements.txt` (local Silueta and DexiNed ONNX weights are bundled in the full multi-part archive).

```bash
sha256sum -c SHA256SUMS
bash run.sh input.mp4 result
python3 preview.py input.mp4 result observation.html
```

- `result/e10/`: Emits 60 FPS `uv [T, N, 2]` and `visible [T, N]` arrays ready for `CR-Loop` (`result/native/` stores non-60-FPS clips at native timestamps without resampling).
- `result/model/`: Emits one synchronized `.npz` per qualified segment combining `uv`, `visible`, `kind` (`1` = contour, `2` = interior construction line), `frame`, `seconds`, `masks`, `outline`, `structure`, and `guides` (UTF-8 JSON listing ordered 8-connected pixel paths `[slot_a, slot_b, pixel_chain]`).
- `result/lines/`, `result/meta/`, `result/index.json`: Full-frame binary line maps, normalization metadata, and timeline gap logs (default 576 slots per segment, up to 192 simultaneous active points).

## Downstream Inspection & 3D Surface Modeling

Validate 2D observations standalone (requires NumPy only):

```bash
python3 Geometry-Lines.pyz --obs examples/60fps/owner-0001-part-0001.npz --out inspected
```

Iterate over pixel-space observations in Python:

```python
from e10_input import iter_model_observations

for row in iter_model_observations('examples/60fps/owner-0001-part-0001.npz'):
    t, timestamp = row['frame'], row['seconds']
    xy, visible = row['xy_px'], row['visible']
    for a, b, pixels in row['links']:
        # a and b index rows of xy and uv in the same frame; pixels lists ordered construction-line pixels
        assert visible[a] and visible[b]
```

When synchronous same-frame 3D coordinates `[T, N, 3]` are available (requires Node.js 22+ and SciPy):

```bash
python3 Geometry-Lines.pyz --xyz measured.npy --obs result/model/owner-0001-part-0001.npz --out models
```

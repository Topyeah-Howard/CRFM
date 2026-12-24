# CRFM · Video Geometry Sync (2026-12-24 Baseline Release)

The synchronized video observation frontend of **CRFM (Conditional Response Function Model)** supplies time-aligned 2D vertex tracks and visibility masks to `CR-Loop` while simultaneously delivering same-subject, same-frame, same-timestamp 2D coordinates and ordered construction-line pixel paths to `Geometry-Lines.pyz` under a shared slot ID namespace. The observation frontend emits zero extrapolated predictions or depth placeholders.

## Reassemble & Verify Full Package

From this directory, run the offline Python standard-library recovery script:

```bash
sha256sum -c SHA256SUMS
python3 restore.py --unpack --out ./restored
cd restored/Video-Geometry-Sync
```

The complete delivery archive is stored across 25 split volumes in [archive/](archive/) (bundling local Silueta & DexiNed ONNX weights, `Stage03`, dual observation/modeling adapters, and 20 FPS / 60 FPS test clips). `restore.py` verifies both the outer archive SHA-256 and every extracted file's checksum.

- [Runtime Guide & Data Schema](source/README.md)
- [2D Video Entrypoint](source/video_to_e10.py) · [Coordinate & Line Reader](source/e10_input.py) · [Construction-Line Graph Builder](source/model_observations.py)
- [Modeling Adapter (`Geometry-Lines.pyz`)](source/Geometry-Lines.pyz) · [Extracted Adapter Source](model-source/) · [Same-Frame Validator](model-source/sync2d.py)
- [Synchronization Audit Log](source/test/sync.log) · [Split Archive Volumes](archive/)

`Video-Geometry-Sync.zip` size: `73,201,408` bytes, SHA-256:

```text
10874588d1c5826143b35299c3b7e8618dca890b1bd597d627e6da79ad7de551
```

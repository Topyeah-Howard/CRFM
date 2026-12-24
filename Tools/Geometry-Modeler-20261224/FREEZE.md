# CRFM · Geometry Modeler (2026-12-24 Baseline Release)

This directory archives the standalone offline cross-frame 3D surface modeling engine of **CRFM (Conditional Response Function Model)**, including historical auxiliary point reconstruction, cross-view refinement, and silhouette-guided surface fusion. Input vertex coordinates remain strictly read-only (`source_coordinates_unchanged = true`).

- [Lightweight Core Package (`Geometry-Modeler-Core.zip`)](Geometry-Modeler-Core.zip): Bundles `Geometry.pyz`, launcher scripts, documentation, and verification summaries.
- **Full Satellite Example Archive**: Stored across 7 split volumes in [archive/](archive/). Run `python3 restore.py` inside this directory to reassemble `Geometry-Modeler.zip` (19,634,072 bytes, SHA-256: `10ea5b2cccfc5b9bddd158f82017585af6370f39cf1588e04f0ee528df9deaae`) using only the Python standard library.
- [Executable Zipapp (`Geometry.pyz`)](Geometry.pyz) and [Extracted Source (`src/`)](src/) match byte-for-byte; see [README.md](README.md) for runtime dependencies and input contracts.
- [Verification Records (`checks/`)](checks/) archive two independent 720-frame reconstruction audits. Run `sha256sum -c SHA256SUMS` in this folder to verify all files.

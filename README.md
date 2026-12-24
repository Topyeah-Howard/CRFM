# CRFM · Conditional Response Function Model

**CRFM (Conditional Response Function Model)** models 3D spatial geometry and relative rigid motion from lossy 2D projection sequences (`outline` contours, internal `structure` creases, and tracked `uv` vertex trajectories) combined with cross-view 3D surface fusion.

**Current Core Neural Substructure Baseline: [CR-Loop Six E10](Baselines/CR-Loop-Six-E10-20261224/README.md)** (frozen on 2026-12-24). All subsequent neural comparisons build upon Epoch 10 of the six-direction rotationally augmented **CR-Loop** joint conditional-response network.

- [Changelog & Rollback Guide](Baselines/CR-Loop-Six-E10-20261224/CHANGELOG.md) · [Baseline Manifest](BASELINE.json) · [Technical Paper (PDF)](Baselines/CR-Loop-Six-E10-20261224/CR-Loop-Paper.pdf)
- [CR-Loop Inference Code](Baselines/CR-Loop-Six-E10-20261224/six/network.py) · [Active Checkpoint (`E10.pt`)](Baselines/CR-Loop-Six-E10-20261224/six/weights/E10.pt) · [Six-Axis Benchmark Results](Baselines/CR-Loop-Six-E10-20261224/six/Six-Axes.csv)
- [Offline Cross-Frame 3D Modeler](Tools/Geometry-Modeler-20261224/) · [Synchronized Video Observation Frontend](Tools/Video-Geometry-Sync-20261224/)
- [60-Second Full-Pipeline Satellite Benchmark & Interactive Showcase](Satellite_E10_60s_Test/README_Test_Data_and_3D_Reconstruction_Report.md)

The video observation and 3D modeling tools preserve their original interfaces. The `CR-Loop` substructure reads a continuous 2D observation window and predicts camera-relative 3D vertex coordinates at the next timestamp without any 3D input or geometric inversion at inference time. When feeding downstream 3D surface modeling tools, align frame indices accordingly. Earlier experimental prototypes remain independently reproducible.

## Historical Milestone · Feedback-E10-20261224

This section archives the Epoch-10 prediction-residual feedback network frozen on 2026-12-24. That prototype modulates structural and kinematic feature channels using 2D vertex tracks and reprojection prediction residuals to decode next-frame relative 3D coordinates.

- [Historical Freeze Specification](FREEZE.md)
- [Experiment & Reproduction Guide](Experiment/README.md) · [Prediction Entrypoint](Experiment/predict.py) · [Epoch-10 Weights (`live10.pt`)](Experiment/live10.pt)
- [Evaluation Table](Experiment/Feedback-Scores.csv) · [Audit Documentation](Audit/AUDIT.md) · [Independent Recheck](Audit/audit_scores.csv)

Across synthetic trajectories of 84 learned rigid bodies (4-second warmup followed by 12-second rolling prediction), Z-axis direction accuracies reach `91.37%` under object rotation and `91.81%` under camera motion using centered orthographic projection, aligned vertex indices, and forward-simulated visibility.

Run `sha256sum -c SHA256SUMS` at the repository root to verify integrity. Execute training or reproduction scripts inside an isolated working copy so baseline artifacts are not overwritten.

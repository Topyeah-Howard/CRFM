# CRFM · Historical Feedback-E10-20261224 Frozen Baseline

Frozen on 2026-12-24 at Epoch 10 of the prediction-residual feedback variant within the **CRFM (Conditional Response Function Model)** project. The canonical entrypoint is `predict` in `Experiment/predict.py`, loading `live10.pt` and its original dependencies. `Experiment/` and `Audit/` contain the extracted contents of the delivered experiment and independent audit packages, preserving all training epochs, control groups, benchmark tables, and audit logs. Generated caches can be rebuilt via the original scripts.

Frozen baseline weights and benchmark records must not be continued, overwritten, or mutated in place. Copy the directory to an isolated workspace before running training or reproduction experiments. Verify archive integrity from the repository root with `sha256sum -c SHA256SUMS`.

Training permits structure-conditioned augmentation. Whenever a vertex budget cap is configured for formal evaluation tasks, it must be applied uniformly across all objects; per-shape manual budget allocation or shape-switched inference rules are prohibited.

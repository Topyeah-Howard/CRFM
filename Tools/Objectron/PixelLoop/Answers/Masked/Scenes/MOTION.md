# Residual motion checks

Run from Scenes with Objectron files and generated protobuf schema in PixelLoop as described in its README. Dependencies are those in FIELD.md plus scikit-learn. Keep the per-clip caches local.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=../../..
python tracks.py
python distinguish.py
python calibrate.py
```

tracks.py starts from backward DIS Medium and three MLE updates. It proposes a native-resolution pyramidal LK refinement at sparse evaluation sites. A failed track, round-trip error of 1.2 px or more, or correction of 5 px or more falls back to MLE3. Features summarize 49 grayscale samples before and after the proposal, texture spread, round-trip consistency and correction length. Target vectors are separate columns used for scoring or explicit calibration only.

distinguish.py trains on answer vectors from 120-second synthetic sweeps at 5 sample pairs per second. The four modes are translation alone, added global lighting change, moving shadow, and both. Each pair has 12 correctly initialized sites and 12 deliberately perturbed sites. The positive classification means an initial flow error was injected. Global brightness change is not itself a positive label. False shift is the classifier false-positive rate. Continuous gain is a separate regression output. Each curriculum stage replays the previous stages and requires validation balanced accuracy above 80% and endpoint error below 0.55 px. Training, validation and test use different textures and random draws with the same motion schedule. No temporal memory or independent identification of material is claimed.

Real rows in distinguish.log give count, mean endpoint error and P95 in native pixels for DIS, MLE3, checked LK and synthetic learned gain. calibrate.py instead estimates expected endpoint error reduction at three step sizes against AR projections from the other five clips. Its columns give count, changed sites, then mean and P95 for MLE3 and calibrated output. Each evaluated clip is excluded from its own fit. Pooled rows weight sites equally. All six clips were used in prior development. The reference is sparse and noisy, with background points and correlated samples. No change to the default frontend or CR-Loop.

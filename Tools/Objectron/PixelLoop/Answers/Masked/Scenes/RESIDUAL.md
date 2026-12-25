# Residual screening pilot

Run in Scenes with OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1 and PYTHONPATH=../../.. using the collect.py and DELAYED.md caches. No default frontend or CR-Loop changes.

## Controlled synthetic omissions

Run residual_synth.py, residual_cross.py and residual_linear.py (last output in residual_fit.log). Train on seed 610. Check seeds 611 and 612 and report the previously used 120 s seed 502. These are development experiments with repeated use of the same data. Rows are single omissions, three simultaneous omissions and complete conditions. Error is mean absolute YUV difference times 255.

First screen each group separately with a shallow tree predicting signed YUV error. Next fit channel-shared trees with the simulated incident signal and contextual cues. Retain the best group only if both validation errors improve by more than 0.02. The columns of validation gains are shadow, reflection, halo, gloss and two random controls. The cross model selects the four correct individual groups, yet the shadow correction degrades on 502. Different model classes and features changed together.

The final diagnostic converts exact labels to linear light using the known transfer function. It fits least squares on 91 candidate terms (13 features and 78 distinct pair products), excluding saturated and near-zero training channels, then uses coefficients with magnitude above 0.001. Output gives coefficients and before/after MAE on 611, 612, 502 respectively. Shadow 1/2 are visibility, 3/4 are per-light contributions before occlusion. Reflection 1 is bounced light and 2 is exposure times pigment. Halo 1 is supplied additive spread. Gloss 1 is gloss strength and 2 is weighted specular response. These engineered quantities already span the simulator formula. Recovery to four decimals is a noiseless correctness check, not discovery of unknown physics. A preliminary regularized fit showed convergence warnings and missed weak halo terms. The current implementation uses unregularized least squares. No claim of robustness to noise or incorrect geometry.

## Real pending outcomes

Run residual_real.py. Use the same 305 pending queries as PENDING.md. Keep the immediate winning candidate fixed. Predict whether that winner will be correct. This is a confidence diagnostic only. IDs and AR positions define galleries and labels. No actual promotion, missing-gallery evaluation or optical-flow calibration is performed.

Hold out each video completely. Within the remaining five, collect pending outcomes by holding one video out from the other four in turn, including nested training of the reliability estimator. Screen 11 predefined cues by comparing residual corrections across those five groups. Inner models share overlapping training clips. A cue must improve mean squared error by more than 0.001 on average and improve at least three groups. Refit on the five groups before outer evaluation. Some candidate cues require ten later frames. Selected cues here were log gap length, log candidate count and log one plus nearest candidate spacing. They indicate association, not causes.

Columns report squared error against binary correctness (Brier score) for original, mean-offset recalibrated and selected cues. The original estimator was trained with simulated missing galleries, whereas this check has the true candidate present. Mean recalibration absorbs this population shift. Top-k counts sort all pooled out-of-fold scores retrospectively and may include conflicting identities. Do not compare them directly to confirmed counts from a one-to-one assignment. Small clips, repeated sites and prior exploration limit inference.

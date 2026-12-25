# Material, normal and unordered cast-shadow experiments

Use the Answers environment and run from this directory.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python surface.py
python test_pair.py
python learn_pair.py
python noisy.py
python robust.py
```

## Surface response

24,000 independent synthetic matte point samples (internal early stopping), 5,000 held-out sites. The teacher supplies linear RGB observations for prescribed lighting configurations and targets of unit normal and RGB albedo. A single white light, simultaneous RGB lights from different directions, three separate white lights, and three cyclic RGB assignments are compared. The last two have three times the observations. Recolor changes albedo with fixed normal. Tilt changes normal with fixed albedo. Errors measure normal angle in degrees and channel MAE on 0–1. No image patches, spatial texture boundaries, specularities, camera noise or unknown lighting. The results cannot establish single-image shape recovery.

```
front-facing constant normal MAE 24.34725081121697
white angle, albedo MAE, normal drift after recolor, albedo drift after tilt [20.22774  0.06428  9.78966  0.06098]
mixed angle, albedo MAE, normal drift after recolor, albedo drift after tilt [19.49519  0.08043 14.94775  0.0923 ]
three-white angle, albedo MAE, normal drift after recolor, albedo drift after tilt [0.54615 0.00429 0.59359 0.00413]
cyclic angle, albedo MAE, normal drift after recolor, albedo drift after tilt [0.48679 0.00321 0.62025 0.00405]
```

## Same-color shadow pairs

The trained model sees exact plane sample coordinates relative to the sphere foot and unordered blocked-light counts. It uses hand-designed summaries of union and double-shadow geometry. It learns the pair midpoint residual and a double-angle half-difference vector from known projected centers. No fitting results or individual light identities enter training. Decode pair.b64 as base64 to pair.npz or retrain. Pass dict(np.load('pair.npz')) as w to predict(q,n,w).

4,800 training scenes with quarter-turn augmentation. 600 validation scenes. Stages use sampled overlap IoU (zero, below 0.5, at least 0.5). Prior examples replay. Validation checks the last six mean encoded errors for a range under 5% of their mean after 20 epochs. Scores below report seed, group (-1 pooled), eligible count and mean degrees for merged centroid, learned pair, geometric fit respectively. Lamp order is interchangeable. Exclude reference offsets at or below 0.05. Seeds 54000 repeat the earlier cases, 80000 are new. The last two diagnostics use different held-out splits and corrupt eight of 400 counts per scene. Isolated outliers can dominate directional maxima. The local filter trades clean accuracy for robustness and assumes this sampling density. No real-video validation.

```
stage scenes validation epochs encoded_error 0 535 57 20 0.11572303642269616
stage scenes validation epochs encoded_error 1 3422 442 20 0.08454551600496764
stage scenes validation epochs encoded_error 2 843 101 20 0.07555376944719912
54000 -1 398 [43.709  4.371  2.339] learned p95 11.375
54000 0 43 [66.806  2.918  1.754] learned p95 6.698
54000 1 270 [48.604  4.442  2.212] learned p95 11.109
54000 2 85 [16.478  4.879  3.039] learned p95 12.737
80000 -1 395 [43.812  4.709  2.301] learned p95 10.669
80000 0 36 [66.306  3.326  1.555] learned p95 6.091
80000 1 291 [47.309  4.581  2.306] learned p95 10.319
80000 2 68 [16.941  5.989  2.675] learned p95 13.797
198 clean learned fit, noisy learned fit [ 4.66411286  2.17646029 55.06666169  2.95045406]
397 clean raw/filtered and noisy raw/filtered [ 4.53988063  6.96189699 53.99722094  7.45555435]

```

# Same-instant pixel reconstruction

Standalone synthetic frontend study. Run in this directory with NumPy and scikit-learn 1.8.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python train.py
python check.py
```

Training writes model.npz for C. The check reads its archived base64 copy model.b64 and verifies held-out error. The first 20 columns are independent unit-interval controls. Columns 0–4 and 5–9 each describe light x/y direction controls, intensity and red/blue mix relative to green. Columns 10–11 set surface slopes, 12–15 set RGB reflectance and gloss, 16–17 give per-light visibility, 18–19 set horizontal viewing direction and exposure. The teacher uses two directional lights, local shading, constant ambient, clipping and a signed YUV transform without gamma. There are no images, history features, predicted correspondences or rendered RGB inputs.

C predicts all YUV from controls alone. C2 changes network seed. A predicts Y given UV and controls, B predicts UV given Y and controls. D–G predict respectively light, surface, material and visibility from YUV and remaining controls. Each H variant predicts all YUV after dropping one extra control group. Independent networks use the same splits. Errors for pixels are multiplied by 255, inverse controls stay on the unit interval. P95 pools absolute channel errors. Constant uses training medians.

Each stage varies 1, 5 or all 20 controls around a neutral 0.5 setting, with 6000 new examples and 1000 replay examples per previous stage. After at least 25 epochs, advancement requires six validation MAEs with range at most 0.001 plus 6% of their mean in raw units. This checks a plateau only. Test uses 5000 independent fully varied points. A separate 120 s synthetic sweep samples the current state at 30 Hz, without temporal learning.

Paired tests reflect selected controls about 0.5 while holding others fixed. Once these controls are omitted both inputs coincide. By the triangle inequality half the absolute target difference bounds the average MAE from below on equally weighted twins. This bound applies to that paired distribution only. check.log reports single-control effects and predicted changes. In the white-light block, color interventions themselves break color equality. Visibility interventions preserve it.

These tests supply visibility directly for C. They do not establish shadow detection from footage. No cast-shadow geometry, bloom, indirect transport, full texture maps, real camera noise or real video validation here. No change to CR-Loop.

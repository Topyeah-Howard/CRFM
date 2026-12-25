# Answer-only curriculum

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python curriculum.py` with the parent experiment dependencies. Decode stages.b64 as base64 into stages.npz for the final weights. Apply two tanh hidden layers and a linear output with w0..w2 and b0..b2. Use features(data) for input and add output times scale to v + acc.

A fresh 27→48→32→3 model carries its parameters and optimizer across stages. It receives four exact projected xy and Y answers and differences, with known surface correspondence. No images, flow, lamp data or future answers enter the predictor. Each level has 80 training, 24 validation and 40 test scenes. Seeds are paired across levels and disjoint across splits. From level two, one third of each training mix replays earlier samples.

1. Single untextured translating sphere and stationary lamp
2. Texture, rotation, acceleration and depth motion
3. Four spheres with occlusions and camera translation
4. Moving lamp
5. Broad diffuse hemispheric fill
6. Two additional moving colored lamps mixed before clipping
7. Sparse Gaussian highlight spread with 6 px sigma, dependent on sampling density

Promotion requires at least 20 epochs and five-epoch ranges for both validation metrics within 5% of their means plus 0.002 px and 0.04 Y respectively. Stop after 100 epochs if unstable. Stability alone does not guarantee improvement. Results include points hidden at the next step. Each metric pair is displacement EPE in pixels and Y MAE on a 0–255 scale. The final model improves motion at stages 2–7 and brightness only at stage 7 relative to constant acceleration. This pilot uses synthetic spheres, no cast shadows, and one seed. No real video claim.

```
1 20 5704 validation [0.0004412  0.04569365]
2 20 5383 validation [0.01521954 0.25607055]
3 20 19059 validation [0.00391081 0.19086232]
4 35 19059 validation [0.00555611 0.48251206]
5 20 19059 validation [0.00636248 0.53200596]
6 20 19059 validation [0.00770647 0.75535526]
7 24 19059 validation [0.00836519 1.02385509]
test 1 2941 constant acceleration [9.22184322e-15 3.24450428e-02] final model [0.00331052 0.18931564]
test 2 2793 constant acceleration [0.01314116 0.16141273] final model [0.00614587 0.3194    ]
test 3 9472 constant acceleration [0.01886065 0.26588801] final model [0.0075208 0.5217841]
test 4 9472 constant acceleration [0.01886065 0.45314354] final model [0.00810669 0.67501769]
test 5 9472 constant acceleration [0.01886065 0.47683832] final model [0.00764613 0.61991795]
test 6 9472 constant acceleration [0.01886065 0.73951541] final model [0.00785441 0.7972224 ]
test 7 9472 constant acceleration [0.01886065 1.33033127] final model [0.00841306 1.24478198]
```

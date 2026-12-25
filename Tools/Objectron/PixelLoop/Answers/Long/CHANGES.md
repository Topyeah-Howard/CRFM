# Forecasting through changes

Experimental frontend only. From this directory, decode mlp.b64 as instructed in README.md. Use Python 3.12 with NumPy, SciPy and scikit-learn. The scripts generate local arrays and overwrite their named outputs, so use a clean working copy.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python changes.py
python blend.py
python check_changes.py
python recovery.py
```

Each independent base track draws all 26 controls of study.py. Each is observed in 32 paired variants. Splits have 32 / 16 / 48 independent seeds, and 13,184 / 6,432 / 18,056 usable training, validation and test origins. These are repeated synthetic observations, not independent videos. Each track spans about four minutes at 30 Hz. Predict 15 frames ahead from 15 scheduled points between one second before and 110 seconds after the switch at frame 3899. Missing anchors are excluded. Targets use nominal future observations even when missing. The five binary interventions are

- Smooth irregular screen displacement throughout the sequence
- Reflection of xy displacement about the switch position from the switch onward
- A global gain step of 0.52 or 1.65 with Y clipping, approximating a lighting change
- Independent 12% sample loss
- Readout delay up to 0.86 frame via causal interpolation. The nominal clock stays fixed.

No raw imaging or new physical renderer. The blender sees predictions only. Its input order is 1 s frozen MLP, 120 s causal regression, then 6, 15 and 30 frame slope extrapolations. Three output rows in blend.csv are xy and Y. Multiply the 3 by 5 array returned for one anchor by the matching weights elementwise and sum over columns. The prior uses short MLP for xy and long regression for Y. The new weights are static and use no switch flag. Each cumulative training level refits a constrained convex objective to convergence, with validation choosing the penalty for each task. Level 5 includes all combinations. The base MLP and CR-Loop are unchanged.

comparison.csv lists EPE in pixels and Y MAE on a 0 to 255 scale plus 95th percentiles. Count groups pool all settings with that many switches. Event groups include reversal or lighting switches. recovery.csv instead pairs each switched observation to the identical seed, time and other switches with that intervention off. A negative time can already show error if the 0.5 s forecast crosses the switch. Recovery estimates are descriptive, not guarantees. The control after a lighting step has a different brightness scale. Rows are correlated. Bootstrap differences below weight seeds equally and resample seeds, so they differ slightly from pooled differences. No real-video inference is established.

```
1 2584 0.4934867532406277 6.973066349373567
2 6760 0.6693505385474713 7.9020387571602315
3 10824 0.8083243536497058 8.634346452483147
4 12800 0.8843451880627288 9.04487848492053
5 13184 0.9041406154093128 9.154981926110665
xy, Y weights [[1.20602599e-01 1.49527664e-01 7.29869737e-01 0.00000000e+00
  2.13569045e-17]
 [3.23359224e-01 6.28598772e-01 4.80420044e-02 2.28712569e-16
  4.03643122e-18]]
prior [1.40337306 7.93073922] [ 4.06665145 33.40969986]
long [1.4436025  7.93073922] [ 4.28205984 33.40969986]
velocity [1.3687536  8.40162822] [ 4.69950796 42.64379897]
level1 [1.02222832 7.54778762] [ 2.9436437  30.58024121]
level2 [0.99120689 7.54467744] [ 2.96727442 30.45200279]
level3 [0.98620303 7.5374227 ] [ 3.02905685 30.37121568]
level4 [0.98581355 7.53494136] [ 3.04373    30.18576079]
level5 [0.98590915 7.53460903] [ 3.05123029 30.07392225]
all delta [-0.41595397 -0.42947411] 95% [[-0.49377534 -0.7359749 ]
 [-0.3234007  -0.12641964]]
control delta [-0.07536269 -0.30216435] 95% [[-0.15455757 -0.63560822]
 [ 0.02436233  0.01012366]]
count5 delta [-0.6405208  -0.66756979] 95% [[-0.74513432 -1.18706941]
 [-0.53242477 -0.13688029]]

```

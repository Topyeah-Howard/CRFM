# Dual light experiment

Use the parent dependencies and shadow.b64 in this directory. Run from Answers.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python dual.py
python stress.py
```

Alternatively decode dual.b64 as base64 into dual.npz and run stress.py to evaluate the supplied weights. stress.predict takes inputs from dual.inputs and the loaded NPZ. dual.decode returns per-source masks and centroid offsets (zero for insufficient support). dual.infer is the guarded sklearn interface. It requires an externally known color contrast factor in [0.25,1], returns None outside this range and marks individual offsets unknown with fewer than three sites or zero length. Benchmarks deliberately use unguarded decoding to diagnose failure.

The teacher labels each site by two ray occlusion bits. Inputs include four YUV answers, differences, chroma relative to the scene median, neighborhood summaries and normalized distance to a known sphere footprint. The two lamp colors move toward their mean by reducing the contrast coefficient. Only their colors vary across curriculum levels, with the same 240 training and 60 validation seeds. All earlier levels replay. At zero contrast the light identities are interchangeable. A threshold on this synthetic parameter cannot be applied directly to real video.

Each seed gives 400 plane sites. Seeds 40000–40199 repeat the spatial pilot, 52000–52399 are additional scenes. Compare the mean of two projected center offsets to either the old merged centroid or the mean of two estimated centroids. Separate angular scores use individual lamps, excluding target lengths up to 0.05. Counts are covered and eligible. Overlap bins use true mask IoU. Stress sweeps use seeds 53000–53199 and report class F1 in clear, warm blocked, cool blocked, both blocked order and individual angle MAE in degrees with coverage. These are development comparisons on reused synthetic cases. Uniform pigment hue and no sensor noise simplify classification.

## Fixed color training before curriculum

```
epochs validation macro F1 15 0.9998731794906102
start 40000
F1 clear warm-only cool-only both [0.99994768 1.         0.99970117 0.99884058]
mean offset direction, old and new
26.115 197 197
6.586 197 197
all 200
0 5.877 198 198
1 5.99 199 199
separate 20
0 3.024 20 20
1 2.896 20 20
some overlap 138
0 6.146 137 137
1 5.764 138 138
high overlap 42
0 6.37 41 41
1 8.26 41 41
paired mean (np.float64(26.115089934373316), np.int64(197))
paired mean (np.float64(6.585567533669893), np.int64(197))
start 52000
F1 clear warm-only cool-only both [0.99999252 1.         0.99913243 0.99852998]
mean offset direction, old and new
27.266 392 392
6.676 392 392
all 400
0 6.262 399 399
1 7.139 397 397
separate 45
0 3.503 45 45
1 3.93 45 45
some overlap 287
0 6.502 286 286
1 7.713 284 284
high overlap 68
0 7.079 68 68
1 6.867 68 68
paired mean (np.float64(27.266441806574406), np.int64(392))
paired mean (np.float64(6.676219635321397), np.int64(392))
1 [0.99993935 1.         0.99926484 0.99766013] (np.float64(5.622936969787403), np.int64(399), np.int64(399))
0.75 [0.99930302 0.99457469 0.99109627 0.99101189] (np.float64(5.732682086804161), np.int64(399), np.int64(399))
0.5 [0.97497986 0.71432111 0.66609421 0.80612846] (np.float64(19.289125448725873), np.int64(399), np.int64(399))
0.25 [0.93778482 0.01225819 0.06304541 0.80404373] (np.float64(44.70671287211929), np.int64(390), np.int64(399))
0 [9.26631542e-01 1.15517905e-03 7.35294118e-04 9.74629418e-01] (np.float64(41.345575128236206), np.int64(339), np.int64(399))

```

## Final curriculum

```
epochs validation macro F1 15 0.9998731794906102
contrast 0.75 10 0.9999166198158557
contrast 0.5 10 0.997832241838599
contrast 0.25 10 0.9921079842643225
start 40000
F1 clear warm-only cool-only both [0.99694116 0.96202532 0.9945496  0.99811239]
mean offset direction, old and new
26.115 197 197
8.821 197 197
all 200
0 7.586 198 198
1 6.058 199 199
separate 20
0 4.409 20 20
1 2.905 20 20
some overlap 138
0 8.405 137 137
1 5.882 138 138
high overlap 42
0 6.4 41 41
1 8.188 41 41
paired mean (np.float64(26.115089934373316), np.int64(197))
paired mean (np.float64(8.820859324682313), np.int64(197))
start 52000
F1 clear warm-only cool-only both [0.99757092 0.97796841 0.98735325 0.99572616]
mean offset direction, old and new
27.266 392 392
7.563 392 392
all 400
0 6.942 399 399
1 7.528 397 397
separate 45
0 4.472 45 45
1 4.522 45 45
some overlap 287
0 7.307 286 286
1 8.067 284 284
high overlap 68
0 7.038 68 68
1 7.263 68 68
paired mean (np.float64(27.266441806574406), np.int64(392))
paired mean (np.float64(7.56269573022978), np.int64(392))
1 [0.99509386 0.95878765 0.97770185 0.9926384 ] (np.float64(6.907596662031629), np.int64(399), np.int64(399))
0.75 [0.99842826 0.98434684 0.99405687 0.99662806] (np.float64(6.184907185768598), np.int64(399), np.int64(399))
0.5 [0.99941592 0.9946319  0.99402299 0.99358788] (np.float64(5.790385996079681), np.int64(399), np.int64(399))
0.25 [0.99822848 0.98987736 0.98292185 0.99213057] (np.float64(5.816894958730777), np.int64(399), np.int64(399))
0 [0.92542006 0.00613732 0.         0.99574343] (np.float64(40.91469681233341), np.int64(333), np.int64(399))

```

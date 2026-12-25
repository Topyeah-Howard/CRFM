# Spatial cues from cast shadows

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python spatial.py` alongside shadow.b64 using the parent dependencies. The frozen classifier consumes only four YUV answers and their differences per site. A separate regressor uses the known sphere footprint (vertical projection of center) and radius, measured shadow centroid offset, its magnitude, two principal spreads, area relative to object cross section and fraction near the plane sample boundary. No lamp or height answers enter that model.

Use fit_gap on sample rows for the appropriate level and infer on 400 uniformly sampled sites on [-2,2]² with the same coordinate scale. Fewer than three shadow detections give no operational gap or direction. A zero centroid offset gives no direction. Benchmark gap MAE includes fallback predictions with zero features even on these rows, so abstention cannot improve reported error. No production integration or CR-Loop changes.

For each level the regressor fits 800 scenes and tests 200 different seeds. Seeds are paired across levels. Gap means sphere center height minus radius in simulation units. The ideal control uses the union of exact ray-blocked regions. Direction is a centroid estimate scored against the ray through the sphere center projected onto the floor, averaging both offsets before computing the target direction for two lamps. It does not separate two shadows. Target offsets at most 0.05 are excluded from angular scoring. Coverage counts valid estimates among eligible cases. Direction error is in degrees.

Levels cover a moving sphere, added dark texture, moving light plus exposure changes, and two lamps. Only synthetic scenes with a known planar receiver and known object size are covered. A single shadow cannot determine absolute height without additional assumptions.

```
level 1 median baseline MAE 0.19813383018661823
foot+radius gap MAE 0.18295
predicted gap MAE 0.15056
angle MAE, covered, eligible (np.float64(16.15555583557774), np.int64(196), np.int64(198))
ideal gap MAE 0.12895
angle MAE, covered, eligible (np.float64(5.895458806177327), np.int64(198), np.int64(198))
level 2 median baseline MAE 0.19813383018661823
foot+radius gap MAE 0.18295
predicted gap MAE 0.14676
angle MAE, covered, eligible (np.float64(9.871920581304872), np.int64(198), np.int64(198))
ideal gap MAE 0.12895
angle MAE, covered, eligible (np.float64(5.895458806177327), np.int64(198), np.int64(198))
level 3 median baseline MAE 0.19813383018661823
foot+radius gap MAE 0.18295
predicted gap MAE 0.14836
angle MAE, covered, eligible (np.float64(11.278660209182075), np.int64(197), np.int64(198))
ideal gap MAE 0.12895
angle MAE, covered, eligible (np.float64(5.895458806177327), np.int64(198), np.int64(198))
level 4 median baseline MAE 0.19813383018661823
foot+radius gap MAE 0.18295
predicted gap MAE 0.14754
angle MAE, covered, eligible (np.float64(26.115089934373316), np.int64(197), np.int64(197))
ideal gap MAE 0.12381
angle MAE, covered, eligible (np.float64(9.827913331386762), np.int64(197), np.int64(197))
```

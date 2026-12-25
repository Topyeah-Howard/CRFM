# Two-object visibility and lighting study

This frontend-only experiment reads the frozen five-level model.b64. It does not run CR-Loop. Run beside scenes.py with NumPy, SciPy and scikit-learn.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python multi.py
base64 multi.npz > multi.b64
python compare.py
python multi_sweep.py
```

Skip the first two Python/encoding steps to evaluate the archived weights. Use compare.solve(x) for the original direct-light predictor, solve(x,bounce) for reflected light and solve(x,bounce,halo) for combined illumination. The caller declares the scene mode. Zero arrays are deliberate ablations and differ from omitted arguments.

Each scene draws two different categories, downsamples their voxels and places them on a common support at separate depths. Projection selects the nearest surface. Overlap counts visible foreground samples covering a rear object, never invisible target pixels. The cross-shadow subset requires another object to obstruct a light ray with positive incident cosine that would otherwise reach the surface. Background includes wall and support. Counts are sampled points with replacement.

Level 6 trains on direct lighting with inter-object shadows. Level 7 adds an approximate diffuse floor bounce then Gaussian highlight spread. Both earlier conditions are replayed. The residual MLP takes the original 25 features plus three reflected irradiance and three neighboring halo components. The halo kernel excludes the center. The simulator supplies both cues, so this evaluates conditional synthesis given privileged information. It does not infer them from video. Floor irradiance is spatially uniform before distance and orientation weighting. No full global illumination, transparent objects or measured lens response.

36 training scenes, 12 validation scenes, 24 test scenes. Per scene sample 512 object and 256 environment points. Each stage trains for at least 20 epochs. Over six epochs, every validation subset MAE must stay below 8 with range below 0.65, pooled across scenes by object, background and object cross-shadow. MAE is averaged over YUV on a 255 scale. The full test p95 pools absolute channel errors.

multi.log compares the raw residual and baseline on direct labels, then evaluates full labels with cues removed one at a time while holding other inputs fixed. Removing cross shadows restores light visibility through other objects only. compare.log evaluates the routed predictor and frozen baseline against matching targets. Routing was selected after seeing the direct-light regression, so this comparison is exploratory. No automatic scene-mode inference is claimed.

multi_sweep.py uses seed 502 selected for projected overlap. It evaluates a fixed scene for 120 seconds at 1 Hz with two changing light directions. It asserts unchanged surface features and reports instantaneous errors, not future prediction.

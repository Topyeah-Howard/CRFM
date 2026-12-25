# Identical lamps, unordered directions

Run `OPENBLAS_NUM_THREADS=1 python unordered.py` with stress.py and the existing dependencies. No training. Seeds 54000–54399, 400 random sites per plane. Exclude pairs with either reference offset at most 0.05. The baseline repeats the union centroid direction twice. Both methods use the same known object footprint. Score the lower mean angular error of both possible pairings in degrees. Columns are group, scenes, pooled baseline, fitted pair. Bins use sampled intersection over union (zero, below 0.5, at least 0.5).

The input is the **exact** fraction of direct illumination lost, before reflectance and ambient light. With two positive point lights, zero, partial and total loss identify 0, 1 and 2 blocked sources. No assignment, color, height or lamp position enters the two-circle approximation. This assumes a flat receiver, a single sphere and two point sources. Circle fits can be ambiguous or biased by clipping, near-coincidence or noncircular shapes. Results do not measure image-based shadow detection or lamp identity.

```
all 398 [43.70928188  2.33889116]
separate 43 [66.80571821  1.75386266]
moderate 270 [48.60373986  2.21165369]
high 85 [16.47810047  3.03901284]
```

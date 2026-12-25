# Long observation and crossed interventions

Experimental frontend only. Each sequence follows one known material site in an analytic scene at 30 Hz. No video tensors, rendering engine, DIS, camera calibration, E10 calls or actual footage. Observations are exact correspondences with projected xy and simulated noisy YUV. The targets are displacement and brightness change 15 frames ahead plus current signed surface tilt (one axis) and scalar pigment reflectance. Units are sensor pixels, 0–255 luminance, degrees and reflectance fraction. The reference label includes sensor noise. Projection uses a simplified moving surface and synthetic periodic motion. Bloom and soft shadow are local response approximations. No physical penumbra, reflected illumination, arbitrary surface meshes, correspondence errors or full 3D normals.

## Reproduction

Python 3.12, NumPy and scikit-learn 1.8.0. Run from this folder.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python audit.py
python study.py
python net.py
python rolling.py
python ordered.py
python combined.py
```

Or decode both base64 weight files to run evaluations without training.

```python
from pathlib import Path
import base64
for name in ['history','mlp']:
    Path(name+'.npz').write_bytes(base64.b64decode(Path(name+'.b64').read_bytes()))
```

## Scope

See study.py ranges for the 26 controls. Reference is the midpoint of each range. Four noncentral values per factor hold all others at midpoint. The 325 possible pairs use four endpoint combinations each. Continuous random mixtures vary 4, 8 or 26 parameters. This does not exhaust higher-order interactions. Shared random phases and noise across interventions within a replicate control confounding. Train, validation and test have 6, 3 and 4 phase replicates respectively, plus 1200, 300, 600 random mixtures per complexity. Test rows sharing phases are correlated. Some parameters have effects only under specific lighting or motion.

12,030 training, 5,115 validation and 7,420 test histories. Training includes the reference case. The 1,800 mixed test histories contain 600 per complexity. summary.csv and conditions.csv report cumulative ridge fits (equal mass per complexity). neural.csv reports stages of a single MLP with randomized horizon masking and earlier example replay. per_case.csv gives final MLP scores at 120 s by intervention, aggregated across settings. The MLP uses nested time-window summaries of XY/YUV and visibility. After 25 epochs a stage advances if the last eight scaled validation losses span less than 4% of their mean. Validation averages the 4-frame, 15 s and 120 s horizons on the current difficulty. Stability is not a guarantee of retention. Checkpoint outputs were never used as inputs. The 26-way stage did not improve every metric.

## Long-track check

96 fresh trajectories for development, then 96 for replication. All controls vary. 7,216 timestamps per trajectory with 120 s warmup, 25 scheduled origins every 5 s, and 0.5 s label lookahead. Exclude hidden anchors, retain future latent targets through missingness. Scheduled windows overlap. Bootstrap samples whole development trajectories. Rolling MLP aggregates lose ordering within windows. The separate ordered estimator fits each track online using past changes at lags up to 5 s, with 10–120 s calibration histories. Missing internal samples use last known values. Fewer than 30 usable regression examples trigger a zero-change fallback. The benefit of long calibration includes more usable examples. The method changes between MLP and ordered regression, so cross-method comparisons do not isolate ordering alone.

The combined rule selected on development histories uses 1 s MLP displacement and 120 s ordered luminance. Replication results below show mean and P95 for each output. No deployment or real data claim.

```
level, epochs, validation loss 1 46 0.1689516304073284
level, epochs, validation loss 2 38 0.16147716515110297
level, epochs, validation loss 4 25 0.13611327615448562
level, epochs, validation loss 8 25 0.14567629494043
level, epochs, validation loss 26 25 0.2123944718058709
4 [ 0.53946514  7.77980689 13.14044996  0.09840202]
30 [ 0.43091221  6.02005043 13.24064306  0.0971233 ]
150 [ 0.3579302   6.03286592 13.5660361   0.09825174]
450 [ 0.37877243  6.12756315 13.31890002  0.09729794]
900 [ 0.42839786  6.22565074 13.03243722  0.09387674]
1800 [ 0.45448039  6.07726318 13.15648172  0.09284639]
3600 [ 0.43945421  6.07769401 13.19430966  0.09045138]
stage 26
4 2076 [ 0.52891659  8.28749751 15.42375465  0.14407007]
30 2076 [ 0.44007516  6.24850821 15.64029288  0.1437279 ]
150 2076 [ 0.46702702  6.39053982 15.59163175  0.14366351]
450 2076 [ 0.50436878  6.76046288 15.73060741  0.14419455]
900 2076 [ 0.54667063  7.01934896 15.86751228  0.14106239]
1800 2076 [ 0.5816211   6.99535412 15.97760336  0.14375934]
3600 2076 [ 0.5738733   6.99064424 15.94768623  0.14380284]
equal-track delta 120s minus 1s [1.31990639e-01 7.63603682e-01 3.65010267e-01 3.67114000e-06]
95% bootstrap [[ 0.10687057  0.50773122 -0.40637822 -0.00662192]
 [ 0.16026586  1.01113656  1.11435756  0.00639428]]
300 2076 [ 0.85730097 11.52822885] [ 4.19525818 49.64317887]
450 2076 [0.82681431 9.00003219] [ 3.55319869 35.08675589]
900 2076 [0.78455221 6.46772454] [ 2.96158644 23.73073794]
1800 2076 [0.56975211 5.85070304] [ 2.01093775 21.90688802]
3600 2076 [0.52651908 5.56635829] [ 1.86320234 20.13798695]
120s minus 10s equal track mean and 95% interval [-0.34020565 -5.84273001] [[-0.58319897 -8.15728543]
 [-0.13750624 -3.88747069]]
short MLP 2060 [0.41569058 5.90376543] [ 1.10309887 19.90808262]
10s ordered 2060 [ 0.71994599 10.06625612] [ 3.39246727 41.29581855]
120s ordered 2060 [0.53140899 5.18674295] [ 1.78429543 18.73653601]
combined 2060 [0.41569058 5.18674295] [ 1.10309887 18.73653601]

```

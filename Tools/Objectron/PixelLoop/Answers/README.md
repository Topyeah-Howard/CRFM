# Answer-only prediction pilot

This isolated frontend experiment never reads frames, DIS outputs or CR-Loop. Each example follows a known material point over four times (-3 through 0). A 62→48→32→3 tanh MLP learns the correction to the most recent change in projected x, y and luminance. Time +1 supplies labels only. Outputs are point displacement and change in Y, not a rendered image.

Each scene has five nonintersecting textured spheres, random rigid rotations, accelerating translations, a moving pinhole camera and a moving attenuated point light with ambient and diffuse shading. Occlusion is analytic ray/sphere intersection, without cast shadows. Units are pixels on a 192×144 sensor and luminance levels on 0–255. Only points seen throughout the four input times qualify. The all-point metric includes latent surface values at points hidden in the future. The visible subset excludes these.

Full inputs include static pigment YUV, four sets of projected xy, depth, normal, facing cosine, lamp distance, incidence cosine, gain, Y, and first and second differences of xyY. The ablation masks all but xyY histories and their differences. Both need exact correspondences. No future motion parameters enter the features.

Run with Python 3.12, NumPy, SciPy and scikit-learn 1.8.0.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python train.py
python check.py
```

To evaluate the supplied full model without retraining it, replace the train command with `python -c "import base64,pathlib; pathlib.Path('weights.npz').write_bytes(base64.b64decode(open('weights.b64').read()))"`. The check still trains the history-only control.

## Training and monitoring on 40 separate scenes

```
training points 43703 features 62
hold all / visible next frame: EPE px, Y MAE
11309 2.74114 3.22496
10933 2.74371 3.23722
constant change all / visible next frame: EPE px, Y MAE
11309 0.29266 0.77176
10933 0.2923 0.7751
constant acceleration all / visible next frame: EPE px, Y MAE
11309 0.0192 0.45301
10933 0.0192 0.45368
epoch 1 all / visible next frame: EPE px, Y MAE
11309 0.06609 0.61316
10933 0.06619 0.61432
epoch 10 all / visible next frame: EPE px, Y MAE
11309 0.02895 0.44315
10933 0.02887 0.44382
epoch 30 all / visible next frame: EPE px, Y MAE
11309 0.01741 0.27906
10933 0.01733 0.27932

```

## Fresh 60 scenes, one fixed seed

```
constant acceleration all / visible next frame: EPE px, Y MAE
16617 0.01884 0.38464
15947 0.01894 0.36958
full all / visible next frame: EPE px, Y MAE
16617 0.01744 0.22374
15947 0.0174 0.22163
xyY history all / visible next frame: EPE px, Y MAE
16617 0.01424 0.23854
15947 0.01424 0.2353
```

The history-only model had lower displacement error. Extra state helped luminance. This tests in-distribution synthetic prediction with ideal answers, without establishing real-video performance or unique recovery of physical laws.

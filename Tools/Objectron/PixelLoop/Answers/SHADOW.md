# Cast-shadow teacher experiment

Run OPENBLAS_NUM_THREADS=1 python shadow.py then python shadow_check.py with the parent dependencies. Alternatively decode shadow.b64 to shadow.npz with Python base64.decodebytes for the check. This is an isolated classifier. The motion predictor and E10 remain unchanged.

Each scene samples 400 points on a receiving plane. A moving sphere blocks rays to point lamps. The scalar shadow label is blocked direct luminance divided by total direct luminance before surface color, ambient fill and clipping. Any loss above 1e-6 counts as positive. The network predicts a binary class with threshold 0.5, not the fraction. Only four exact YUV samples per material point and three differences enter the network. No images or lamp geometry enter it.

Stages add dark material stripes, then moving light and exposure, then a second moving lamp of different color. Each level uses 80 training, 24 validation and 40 test seeds paired across stages and disjoint across splits. Replay is one third of later batches. From epoch 15 the last five validation F1 and false positive rate ranges must be below 0.012 and 0.006. Stability does not measure retention. Test results use the final model. Partial means only one lamp blocked, not area-light penumbra. Dark FPR excludes shadowed points. Repeat duplicates the current sample four times at inference as a diagnostic, not a physical static shadow benchmark.

No specular materials, soft shadows, bloom, sensor noise or real footage. The model misses many persistent or low-contrast shadows. Do not use these outputs to remove measured contours.

```
level epochs validation-F1 FPR 1 15 1.0 0.0
level epochs validation-F1 FPR 2 27 0.8518253400143164 0.0006815084052703317
level epochs validation-F1 FPR 3 24 0.8197320341047503 0.019650159018627895
level epochs validation-F1 FPR 4 15 0.7476635514018691 0.02617350700417793
level positives precision recall F1 FPR dark-FPR partial-recall
1 1727 1.0 0.55761 0.71599 0.0 nan nan
2 1727 0.92987 0.76781 0.8411 0.00701 0.01426 nan
3 1727 0.92681 0.7846 0.8498 0.0075 0.01511 nan
4 2706 0.94356 0.6116 0.74215 0.00745 0.00977 0.51189
2 history recall FPR 0.7678054429646787 0.007006235549639179
2 repeat recall FPR 0.46496815286624205 0.00546486372871856
3 history recall FPR 0.7845975680370585 0.007496672038113921
3 repeat recall FPR 0.4620729588882455 0.004554053107265466
4 history recall FPR 0.6116038433111604 0.007446968557243869
4 repeat recall FPR 0.172209903917221 0.0008274409508048744
```

# Objectron-inspired procedural scenes

Standalone frontend experiment. No CR-Loop integration. Category names follow https://github.com/google-research-datasets/Objectron . No downloaded meshes, footage or annotations are used.

Run with NumPy, SciPy and scikit-learn 1.8 in this folder.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python run.py
python sweep.py
```

To skip training, decode the archived weights with `base64 -d model.b64 > model.npz` before the sweep.

The five stages add book and cereal box, bottle and cup, laptop and camera, chair and shoe, then bike. Each class has 8 training, 3 validation and 4 held-out scene variants. Each variant samples 384 object points and 128 surrounding points with replacement. Dimensions, yaw, texture and surroundings vary within a shared primitive template. Earlier classes are replayed in full. A single MLP continues across stages. After at least 20 epochs the last six validation object MAEs must all be below 8 and each class range below 0.65 on a 255 scale. Failure by epoch 100 stops the run. These exploratory thresholds measure short-term stability.

The network receives pigment RGB, gloss, exposure, ambient RGB, normal XYZ and two sets of light RGB, strength, visibility, diffuse cosine and specular factor. No pixel answer, class ID or image input. Apply 2*x-1, two ReLU layers, then a linear output divided by 3. The teacher uses gamma 2.2 and signed YUV. Sensor noise is applied only to alternate evaluation labels. The supplied shading features simplify the prediction compared with Masked. The two MAEs are not a controlled comparison.

Training and primary testing independently vary lighting at sampled points for coverage. The separate sweep uses eight new variants per class with shared directional lights, exposure and ambient per scene. The low visibility subset pools points whose summed light visibility is below 0.7. A separate fixed chair scene moves both lights for 120 seconds at 1 Hz including endpoints. This measures instantaneous reconstruction, not temporal prediction.

Geometry is approximate at 72 cubed voxels. Orthographic views, smoothed normals, a support plane, back wall, simple clutter, procedural pigment and three shadow rays per light approximate spatial effects. No full indirect lighting, optical bloom, realistic glass, perspective lens or real footage. No claim of real-world accuracy, independent shadow inference or optical flow improvement.

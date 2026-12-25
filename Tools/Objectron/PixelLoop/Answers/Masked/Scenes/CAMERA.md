# Level 9 camera experiment

Standalone sensor-response regression on procedural scenes. Run camera.py then camera_pair.py with NumPy, scikit-learn and FFmpeg with libx264. Set OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to 1. camera.b64 archives the NPZ used in the paired check. To replace it after training use base64 camera.npz > camera.b64.

A pinhole camera samples two textured foreground shapes and a rear plane at three depths. Focal length, radial warp, depth-dependent aperture offsets, horizontal shutter displacement, simulated auto exposure and gray-world white balance are applied in modes 0 through 5. Mode 6 combines all six. Each stage replays all previous modes. Training uses seed 31 and validation uses 52. Six consecutive validation RGB channel MAEs below 8 with per-mode range under 0.65 are required after at least 15 epochs.

The network learns sensor response from center linear radiance, mean of 16 off-center rays, exposure and channel gain. Ray geometry, integration sample positions and gains come from the simulator. The target is gamma-coded channel intensity converted to YUV for evaluation. There is no image sequence input. This isolates the camera from material learning. No calibration, full mesh rendering, Level 8 chaining or CR-Loop changes.

Single-factor checks sample every 10 s. Crossed tests sample 121 instants over 120 s at 1 Hz. Mean and maximum are computed across per-time YUV MAEs on the 255 scale. Center-only replaces the neighboring ray mean with center radiance at inference. Separate labels simulate signal-dependent noise, H.264 CRF 25 4:2:0 and both. No noise or codec training. These 64 by 48 synthetic clips do not establish real camera accuracy.

camera_pair.py compares matched sharp and blurred targets with identical central radiance and gains. Half the mean absolute target gap lower-bounds the error of any deterministic predictor observing only those common inputs on equally weighted pairs. It does not bound a predictor given additional camera parameters.

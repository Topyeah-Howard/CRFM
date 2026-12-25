# Objectron sparse flow pilot

Use Python 3.12, numpy, opencv-python-headless==5.1.0.95 and grpcio-tools.
Compile a_r_capture_metadata.proto from the [Objectron schema](https://github.com/google-research-datasets/Objectron/tree/master/objectron/schema) in this directory with `python -m grpc_tools.protoc -I. --python_out=. a_r_capture_metadata.proto`. Follow the dataset license.

```bash
for id in cup/batch-16/47 cup/batch-37/28 cup/batch-5/39; do
  url=https://storage.googleapis.com/objectron/videos/$id
  curl -fSL "$url/video.MOV" -o "${id##*/}.MOV"
  curl -fSL "$url/geometry.pbdata" -o "${id##*/}.geo"
done
python objectron_flow.py 47 28 39
# Separate matched-resolution control
sed -e "/for key in ('ULTRAFAST'/i\    engines = {'FB640': engines['Farneback']}" -e "s/('ULTRAFAST', 'FAST', 'MEDIUM')/()/" objectron_flow.py > control.py
python control.py 47 28 39
```

Every tenth adjacent pair, native unrotated video. Project current static world points shared by ID through both AR poses. Exclude 10 px borders. Evaluate current-to-previous flow in source pixels. AR projections are estimates across the scene, including background. Occlusion and pose error can bias results. No segmentation, identity or depth scores. These three test clips are exploratory. Use fresh clips for confirmation.

Columns are clip, method, pairs, samples, mean EPE, P95 EPE, median ms including resize. Timings vary with contention (three concurrent single-thread runs, separate sequential control). DIS uses 640 px long side. Zero assumes no displacement.

```
47 zero 27 6336 17.857 36.633 0.0
47 Farneback 27 6336 16.944 35.631 729.601
47 ULTRAFAST 27 6336 4.319 16.137 18.056
47 FAST 27 6336 4.126 15.691 19.064
47 MEDIUM 27 6336 3.987 15.625 45.757
28 zero 27 3222 10.915 21.981 0.0
28 Farneback 27 3222 10.36 21.73 1134.451
28 ULTRAFAST 27 3222 2.621 6.008 27.534
28 FAST 27 3222 2.393 5.579 28.069
28 MEDIUM 27 3222 2.428 5.871 68.748
39 zero 25 937 12.981 26.922 0.0
39 Farneback 25 937 10.554 26.583 1642.265
39 ULTRAFAST 25 937 2.384 8.767 27.893
39 FAST 25 937 2.212 8.306 31.549
39 MEDIUM 25 937 1.911 7.815 76.692
47 zero 27 6336 17.857 36.633 0.0
47 FB640 27 6336 8.898 27.283 123.961
28 zero 27 3222 10.915 21.981 0.0
28 FB640 27 3222 4.686 14.919 220.922
39 zero 25 937 12.981 26.922 0.0
39 FB640 25 937 5.16 20.966 67.233
```

## Optional experiment

From a disposable copy of the restored frontend directory containing run.sh, apply `git apply /absolute/path/to/dis.patch` outside the repository. This changes the observer checksum in that copy. Keep the original for verification. Run `CRFM_FLOW=dis-medium bash run.sh video.MOV result`. Without the variable the original Farneback path runs. Only dense motion gating changes. Compare owner retention and gaps before adoption. Static objects under camera motion may never trigger the moving-subject gate. No E10 changes.

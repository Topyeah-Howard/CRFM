# Pixel-Loop pilot

This is an untrained experimental postprocessor for backward DIS Medium flow. It has no connection to the E10 execution path. All variants start from the same DIS field at 640 px long side. M combines local motion smoothing and a regularized brightness residual update. L removes a local brightness offset. E reduces smoothing at YUV edges and downweights chroma mismatch. MLE3 recomputes residuals three times with fixed coefficients. No radial lighting model or learned gates are used.

Follow the parent README for dependencies and compile the same AR proto here. Use Objectron under its dataset terms. Run from this directory.

```bash
set -e
for id in cup/batch-16/47 cup/batch-37/28 cup/batch-5/39 cup/batch-10/31 cup/batch-3/4 cup/batch-2/12; do
  n=${id##*/}
  case "$n" in 31|4|12) n=new$n ;; esac
  url=https://storage.googleapis.com/objectron/videos/$id
  curl -fSL "$url/video.MOV" -o "$n.MOV"
  curl -fSL "$url/geometry.pbdata" -o "$n.geo"
done
python test_pixel_loop.py
python evaluate.py 47 28 39 new31 new4 new12
```

Each row below reports clip, variant, adjacent pairs, sparse samples, mean endpoint error in native pixels, P95 error and number of pairs beating DIS in mean error. The first three clips repeat the earlier pilot. The last three are additional examples. Every tenth pair uses shared AR point IDs projected through both poses. Background is included and the AR reference itself is noisy. This does not measure segmentation, long-term tracking or 3D accuracy.

```
47 DIS 27 6336 3.98741 15.62475 0
47 M 27 6336 3.99544 15.50699 9
47 ML 27 6336 3.9831 15.61215 19
47 ME 27 6336 3.9951 15.50908 8
47 MLE 27 6336 3.98307 15.61243 19
47 MLE3 27 6336 3.98002 15.61782 18
28 DIS 27 3222 2.42817 5.87104 0
28 M 27 3222 2.42841 5.84569 14
28 ML 27 3222 2.41917 5.84126 19
28 ME 27 3222 2.42811 5.82803 13
28 MLE 27 3222 2.41931 5.84018 19
28 MLE3 27 3222 2.41455 5.79481 18
39 DIS 25 937 1.91095 7.81491 0
39 M 25 937 1.9237 8.03141 10
39 ML 25 937 1.89712 8.01224 17
39 ME 25 937 1.92374 8.03415 10
39 MLE 25 937 1.8976 8.01541 17
39 MLE3 25 937 1.89614 7.97971 14
new31 DIS 22 6456 1.75263 7.24552 0
new31 M 22 6456 1.74145 7.25602 14
new31 ML 22 6456 1.73859 7.28064 14
new31 ME 22 6456 1.74191 7.25722 14
new31 MLE 22 6456 1.73914 7.28173 14
new31 MLE3 22 6456 1.74942 7.32603 12
new4 DIS 11 613 1.64233 4.07736 0
new4 M 11 613 1.65315 4.03283 5
new4 ML 11 613 1.61264 3.97411 11
new4 ME 11 613 1.65246 4.02381 5
new4 MLE 11 613 1.61296 3.97245 11
new4 MLE3 11 613 1.59787 3.96943 9
new12 DIS 15 3016 1.70075 5.69504 0
new12 M 15 3016 1.69374 5.68573 10
new12 ML 15 3016 1.68837 5.71767 15
new12 ME 15 3016 1.69418 5.68504 10
new12 MLE 15 3016 1.68893 5.71721 15
new12 MLE3 15 3016 1.68984 5.74324 9
```
Across 20,580 samples, ML lowered pooled mean EPE from 2.54274 to 2.53227 px (0.41%). All six clip means improved, but three P95 values increased. Edge weighting and extra iterations did not improve pooled mean error over ML. Keep experimental.

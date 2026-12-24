set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
g++ -O3 -shared -fPIC -fopenmp vis.cpp -o vis.so
g++ -O3 -shared -fPIC fast.cpp -o libfast.so
g++ -O3 -shared -fPIC step.cpp -o step.so
sha256sum -c baseline.sha
python longview.py
python generate.py
python cache_features.py
python windows.py
for t in control live; do python train.py $t >$t.log; done
for t in old control live; do python evaluate.py $t; done
python aggregate.py
python verify.py
python gates.py
python audit.py
python baseline_check.py

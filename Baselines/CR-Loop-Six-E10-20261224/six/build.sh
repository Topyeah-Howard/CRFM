set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p new
g++ -O3 -shared -fPIC -fopenmp vis.cpp -o vis.so
pids=""
for i in 0 1 2 3 4;do python offline_check.py python augment.py $i >build$i.log & pids="$pids $!";done
for p in $pids;do wait "$p";done

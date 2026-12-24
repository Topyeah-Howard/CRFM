set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p tmp
pids=""
for i in 0 1 2 3;do python offline_check.py python paired.py $i & pids="$pids $!";done
for p in $pids;do wait "$p";done
python summarize.py >summary.log

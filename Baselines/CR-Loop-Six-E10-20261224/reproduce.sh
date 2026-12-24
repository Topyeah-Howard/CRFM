set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"
if [ ! -d CR-Loop/bank ];then
 (cd CR-Loop;mkdir -p cache; (cd dataset;g++ -O3 -shared -fPIC -fopenmp vis.cpp -o vis.so;python generate.py);python prepare.py)
fi
cd six
bash build.sh
bash train.sh
bash testgen.sh
bash eval.sh
bash roll.sh

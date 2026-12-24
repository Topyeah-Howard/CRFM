set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p tmp
pids=""
for i in 0 1 2 3;do python offline_check.py python roll.py $i & pids="$pids $!";done
for p in $pids;do wait "$p";done
python - <<'PY'
import pandas as pd
a=pd.concat([pd.read_csv('tmp/roll%d.csv'%j) for j in range(4)])
a.to_csv('roll_models.csv',index=False)
s=a.groupby(['motion','roll','axis','model'])[['pos','coord_dir','coord_amp','coord_hit','aux_dir','aux_amp','aux_hit']].mean().reset_index()
s.to_csv('roll.csv',index=False);print(s.query('axis=="Z"').round(5).to_string(index=False))
PY

#!/bin/bash
set -euo pipefail
if [ "$#" -lt 2 ];then echo 'bash run.sh VIDEO NEW_OUTPUT_DIRECTORY [--cap 576]'; exit 1;fi
root="$(cd "$(dirname "$0")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1 DO_NOT_TRACK=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$root/offline_check.py" python "$root/video_to_e10.py" "$@"
python "$root/audit.py" "$2"
python "$root/audit_links.py" "$2"

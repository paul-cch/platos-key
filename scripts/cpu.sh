#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=src
threads=${PLATOS_THREADS:-4}
if [[ "$threads" -lt 1 || "$threads" -gt 4 ]]; then
    echo "PLATOS_THREADS must be between 1 and 4" >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS=$threads MKL_NUM_THREADS=$threads OMP_NUM_THREADS=$threads
export OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 OPENBLAS_MAIN_FREE=1
export TOKENIZERS_PARALLELISM=false PLATOS_THREADS=$threads
exec nice -n 5 .venv/bin/python -u "$@"

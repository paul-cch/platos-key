#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=src
export OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false PLATOS_THREADS=4
exec nice -n 10 .venv/bin/python -u "$@"

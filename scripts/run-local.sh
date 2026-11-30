#!/usr/bin/env bash
# Resume the authorized CPU run after checkpoints and facts have been fetched.
set -euo pipefail

run() {
    local log=$1
    shift
    date -u +'%FT%TZ'
    /usr/bin/time -v scripts/cpu.sh "$@" > "cache/${log}.log" 2>&1
}

for model in qwen15 granite2; do
    if [[ ! -s "cache/${model}.npz" ]]; then
        run "$model" -m platos_key.extract "$model"
    fi
done
for branch in filtered unfiltered; do
    if ! .venv/bin/python -c 'import json, sys; assert sys.argv[1] in json.load(open("results/replication.json"))' "$branch" 2>/dev/null; then
        run "replication-$branch" -m platos_key.replicate --branch "$branch"
    fi
done
for model in qwen15 granite2; do
    if [[ ! -s "cache/directions-${model}.npz" ]]; then
        run "native-$model" -m platos_key.native "$model"
    fi
done
run native-summary -m platos_key.summarize_native
date -u +'%FT%TZ'

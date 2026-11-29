#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p results/raw
caffeinate -i bash -c '
until grep -q "ALL DONE" results/raw/tournament.log; do sleep 60; done
echo "tournament finished, starting $(date)"
for name in 1_fixed_strategies 2_memory 3_complex_static 6_long_tournament; do
    .venv/bin/python experiments/run.py "experiments/configs/$name.yaml" --workers 4
done
echo "ALL DONE $(date)"
' >> results/raw/daytime.log 2>&1

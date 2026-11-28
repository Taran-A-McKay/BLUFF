#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p results/raw
caffeinate -i bash -c '
for name in 1_fixed_strategies 2_memory 3_complex_static 4_learning_rates; do
    .venv/bin/python experiments/run.py "experiments/configs/$name.yaml" --workers 4
done
echo "ALL DONE $(date)"
' >> results/raw/overnight.log 2>&1

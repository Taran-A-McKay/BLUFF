#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p results/raw
KEEP_AWAKE=$(command -v caffeinate > /dev/null && echo "caffeinate -i")  # macOS only, stops the laptop sleeping
$KEEP_AWAKE bash -c '
for name in 1_fixed_strategies 2_memory 3_complex_static 4_learning_rates 5_tournament 6_long_tournament; do
    python experiments/run.py "experiments/configs/$name.yaml" --workers 4
done
echo "ALL DONE $(date)"
' 2>&1 | tee -a results/raw/run_all.log

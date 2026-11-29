#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p results/raw
caffeinate -i .venv/bin/python experiments/run.py experiments/configs/5_tournament.yaml --workers 4 \
    >> results/raw/tournament.log 2>&1
echo "ALL DONE $(date)" >> results/raw/tournament.log

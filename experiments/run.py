'''
Runs an experiment from its YAML config.

Usage
    python experiments/run.py experiments/configs/<name>.yaml [--workers 4] [--debug]

Results are saved to results/raw/<name>/. Runs that already finished are skipped, so the same
command picks up where a stopped experiment left off.
'''

import argparse
import logging
from pathlib import Path

from bluff.experiment import load_config, run_experiment

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "raw"


def main() -> None:
    '''
    Reads the command-line options, loads the config and runs the experiment.
    '''
    parser = argparse.ArgumentParser(description="Run a BLUFF experiment.")
    parser.add_argument("config", help="path to the experiment's YAML config")
    parser.add_argument("--workers", type=int, default=4, help="runs to play at the same time")
    parser.add_argument("--debug", action="store_true", help="print debug output")
    arguments = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if arguments.debug else logging.WARNING,
        format="[%(levelname)s] %(name)s | %(message)s",
    )
    config = load_config(arguments.config)
    run_experiment(config, arguments.config, RESULTS_DIR, arguments.workers)


if __name__ == "__main__":
    main()

'''
Draws every figure for an experiment where learners play each other and both keep learning
(the learning rate experiment and the tournaments).

Usage
    python experiments/plot_versus.py <experiment name> [--window 100]

Reads results/raw/<name>/ and saves figures to results/figures/<name>/. The standings figure
is only drawn when there are more than two players.
'''

import argparse
from pathlib import Path

from bluff.analysis.head_to_head import (
    VersusTable,
    plot_head_to_head,
    plot_standings,
    plot_versus_precision,
    plot_versus_strategies,
    plot_win_curves,
)
from bluff.analysis.metrics import load_experiment
from bluff.analysis.style import colours_for

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def main() -> None:
    '''
    Loads the experiment's runs and saves every figure.
    '''
    parser = argparse.ArgumentParser(description="Plot a learner-vs-learner experiment.")
    parser.add_argument("name", help="the experiment's name, as in its config")
    parser.add_argument("--window", type=int, default=100, help="games in each rolling average")
    arguments = parser.parse_args()

    runs = load_experiment(RESULTS_DIR / "raw" / arguments.name)
    output = RESULTS_DIR / "figures" / arguments.name
    output.mkdir(parents=True, exist_ok=True)
    players = VersusTable.from_runs(runs).players()
    colours = colours_for(players)
    window = arguments.window

    plot_head_to_head(runs, window, output / "head_to_head.png")
    if len(players) > 2:
        plot_standings(runs, window, colours, output / "standings.png")
    plot_win_curves(runs, window, "Win rate in every matchup", output / "win_curves.png")
    plot_versus_precision(runs, window, colours, output / "call_precision.png")
    plot_versus_strategies(runs, window, colours, output / "strategies.png")
    print(f"saved figures to {output}")


if __name__ == "__main__":
    main()

'''
Draws every figure for the memory experiment (learners with and without memory against one
opponent with a pattern).

Usage
    python experiments/plot_memory.py [<experiment name>] [--window 100]

Reads results/raw/<name>/ (2_memory by default) and saves figures to results/figures/<name>/.
'''

import argparse
from pathlib import Path

from bluff.analysis.curves import plot_learner_comparison
from bluff.analysis.memory import plot_call_grids, plot_memory_summary
from bluff.analysis.metrics import load_decisions, load_experiment
from bluff.analysis.style import colours_for

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def main() -> None:
    '''
    Loads the experiment's runs and saves every figure.
    '''
    parser = argparse.ArgumentParser(description="Plot the memory experiment.")
    parser.add_argument("name", nargs="?", default="2_memory", help="the experiment's name")
    parser.add_argument("--window", type=int, default=100, help="games in each rolling average")
    arguments = parser.parse_args()

    raw_dir = RESULTS_DIR / "raw" / arguments.name
    runs = load_experiment(raw_dir)
    decisions = {label: load_decisions(raw_dir, label) for label in runs}
    output = RESULTS_DIR / "figures" / arguments.name
    output.mkdir(parents=True, exist_ok=True)
    learners = [label.split(" vs ")[0] for label in runs]
    opponent = next(iter(runs)).split(" vs ")[1]
    colours = colours_for(learners)
    window = arguments.window

    comparisons = [
        ("win_rate", "Win rate with and without memory"),
        ("call_precision", "How often a call catches a real bluff"),
    ]
    for metric, title in comparisons:
        plot_learner_comparison(
            runs, learners, [opponent], metric, title, window, output / f"{metric}.png",
            colours=colours,
        )
    plot_memory_summary(runs, opponent, colours, window, output / "memory_summary.png")
    plot_call_grids(decisions, opponent, output / "call_grids.png")
    print(f"saved figures to {output}")


if __name__ == "__main__":
    main()

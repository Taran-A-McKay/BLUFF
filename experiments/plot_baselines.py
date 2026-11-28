'''
Draws every figure for a learners-vs-fixed-opponents experiment.

Usage
    python experiments/plot_baselines.py <experiment name> [--window 100]

Reads results/raw/<name>/ and saves figures to results/figures/<name>/.
'''

import argparse
from pathlib import Path

from bluff.analysis.curves import plot_learner_comparison, plot_matchup_grid
from bluff.analysis.heatmaps import (
    plot_confusion_matrices,
    plot_decision_heatmaps,
    plot_final_heatmap,
)
from bluff.analysis.metrics import load_decisions, load_experiment
from bluff.analysis.strategy_map import plot_strategy_map
from bluff.analysis.style import LEARNER_COLOURS
from bluff.analysis.summaries import plot_first_player, plot_learning_speed

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
SPEED_TARGET = 0.8


def main() -> None:
    '''
    Loads the experiment's runs and saves every figure.
    '''
    parser = argparse.ArgumentParser(description="Plot a learners-vs-opponents experiment.")
    parser.add_argument("name", help="the experiment's name, as in its config")
    parser.add_argument("--window", type=int, default=100, help="games in each rolling average")
    arguments = parser.parse_args()

    raw_dir = RESULTS_DIR / "raw" / arguments.name
    runs = load_experiment(raw_dir)
    decisions = {label: load_decisions(raw_dir, label) for label in runs}
    output = RESULTS_DIR / "figures" / arguments.name
    output.mkdir(parents=True, exist_ok=True)
    pairs = [label.split(" vs ") for label in runs]
    learners = [name for name in LEARNER_COLOURS if any(pair[0] == name for pair in pairs)]
    opponents = list(dict.fromkeys(pair[1] for pair in pairs))
    bluffers = [
        opponent for opponent in opponents
        if any(run["p2_bluff"].sum() > 0 for run in runs[f"{learners[0]} vs {opponent}"])
    ]
    window = arguments.window

    for learner in learners:
        name = learner.lower()
        plot_matchup_grid(runs, learner, opponents, window, output / f"grid_{name}.png")
        plot_decision_heatmaps(decisions, learner, opponents, output / f"decisions_{name}.png")
        if bluffers:
            plot_confusion_matrices(runs, learner, bluffers, output / f"confusion_{name}.png")

    comparisons = [
        ("win_rate", "Win rate of each learner", True, opponents),
        ("bluff_rate", "How often each learner bluffs when it can", True, opponents),
        ("call_precision", "How often a call catches a real bluff", True, bluffers),
        ("game_length", "Turns per game", False, opponents),
        ("point_lead", "Final point lead", False, opponents),
    ]
    for metric, title, rate, shown in comparisons:
        if shown:
            plot_learner_comparison(
                runs, learners, shown, metric, title, window, output / f"{metric}.png", rate
            )
    plot_strategy_map(runs, learners, opponents, window, output / "strategy_map.png")
    plot_learning_speed(
        runs, learners, opponents, SPEED_TARGET, window, output / "learning_speed.png"
    )
    plot_first_player(runs, learners, opponents, output / "first_player.png")
    plot_final_heatmap(
        runs, learners, opponents, "win_rate", f"Final win rate (last {window} games)", window,
        output / "final_win_rate.png",
    )
    print(f"saved figures to {output}")


if __name__ == "__main__":
    main()

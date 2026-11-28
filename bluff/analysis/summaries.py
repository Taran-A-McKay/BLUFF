'''
Figures that boil a whole run down to a few numbers per learner.

Contents, in order
- plot_learning_speed, games until each learner first holds a target win rate
- plot_first_player, each learner's win rate when it went first and when it went second
- games_to_reach, which finds that first game
'''

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bluff.analysis.metrics import Run, rolling_metric
from bluff.analysis.style import (
    AXIS,
    LEARNER_COLOURS,
    SECONDARY_INK,
    STYLE,
    add_footnote,
    save,
)


def plot_learning_speed(
    runs: dict[str, list[Run]],
    learners: list[str],
    opponents: list[str],
    target: float,
    window: int,
    path: Path,
) -> None:
    '''
    Saves one panel per opponent showing how many games each learner took to first reach a
    rolling win rate of target. The dot is the seed average and the line is the seed range.
    Learners that never reached it in some seed are marked "not reached" at the right edge.
    '''
    with plt.rc_context({**STYLE, "axes.grid.axis": "x"}):
        figure, axes = plt.subplots(
            1, len(opponents), figsize=(3.4 * len(opponents), 0.45 * len(learners) + 1.6),
            sharey=True, sharex=True, squeeze=False,
        )
        games = len(next(iter(runs.values()))[0]["episode"])
        for axis, opponent in zip(axes[0], opponents):
            for row, learner in enumerate(learners):
                reached = [
                    games_to_reach(run, target, window) for run in runs[f"{learner} vs {opponent}"]
                ]
                colour = LEARNER_COLOURS[learner]
                if any(value is None for value in reached):
                    axis.text(games, row, "not reached ", ha="right", va="center", fontsize=8,
                              color=SECONDARY_INK)
                    continue
                axis.plot([min(reached), max(reached)], [row, row], color=colour, alpha=0.5)
                axis.plot(np.mean(reached), row, "o", markersize=8, color=colour,
                          markeredgecolor="white", markeredgewidth=1.5)
            axis.set_title(f"vs {opponent}")
            axis.set_xlim(0, games)
            axis.set_xlabel("games played")
        axes[0, 0].set_yticks(range(len(learners)), learners)
        axes[0, 0].invert_yaxis()
        figure.suptitle(f"How fast each learner reaches {target:.0%} wins", x=0.01,
                        ha="left", fontsize=13)
        add_footnote(figure, f"First game where the {window}-game rolling win rate reaches "
                     f"{target:.0%}. Dot is the seed average, line is the seed range.")
        save(figure, path)


def plot_first_player(
    runs: dict[str, list[Run]], learners: list[str], opponents: list[str], path: Path
) -> None:
    '''
    Saves each learner's win rate in the second half of training, split by whether it took the
    first turn (filled dot) or the second (hollow dot), one panel per opponent. A gap between
    the two dots means going first matters.
    '''
    with plt.rc_context({**STYLE, "axes.grid.axis": "x"}):
        figure, axes = plt.subplots(
            1, len(opponents), figsize=(3.4 * len(opponents) + 1.2,
                                        0.45 * len(learners) + 1.6),
            sharey=True, sharex=True, squeeze=False,
        )
        for axis, opponent in zip(axes[0], opponents):
            for row, learner in enumerate(learners):
                first, second = first_player_win_rates(runs[f"{learner} vs {opponent}"])
                colour = LEARNER_COLOURS[learner]
                axis.plot([first, second], [row, row], color=AXIS, linewidth=1.5, zorder=1)
                axis.plot(first, row, "o", markersize=8, color=colour, zorder=2,
                          markeredgecolor="white", markeredgewidth=1.5,
                          label="went first" if row == 0 else None)
                axis.plot(second, row, "o", markersize=8, markerfacecolor="white", zorder=2,
                          markeredgecolor=colour, markeredgewidth=1.5,
                          label="went second" if row == 0 else None)
            axis.axvline(0.5, color=AXIS, linewidth=1)
            axis.set_xlim(0, 1)
            axis.set_title(f"vs {opponent}")
            axis.set_xlabel("win rate")
        axes[0, 0].set_yticks(range(len(learners)), learners)
        axes[0, 0].invert_yaxis()
        legend = axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=9)
        for handle in legend.legend_handles:
            handle.set_markeredgecolor(SECONDARY_INK)
            if handle.get_markerfacecolor() != "white":
                handle.set_markerfacecolor(SECONDARY_INK)
        figure.suptitle("Does going first help?", x=0.01, ha="left", fontsize=13)
        add_footnote(figure, "Win rate over the second half of training, all seeds combined.")
        save(figure, path)


def games_to_reach(run: Run, target: float, window: int) -> int | None:
    '''
    Returns the first game where the rolling win rate reaches target, counting only games after
    a full window, or None if it never does.
    '''
    win_rate = rolling_metric(run, "win_rate", window)
    reached = np.where(win_rate[window - 1:] >= target)[0]
    return int(reached[0] + window) if len(reached) else None


def first_player_win_rates(runs: list[Run]) -> tuple[float, float]:
    '''
    Returns player 1's win rate (ties count half) over the second half of training, for games
    where it went first and games where it went second, all seeds combined.
    '''
    scores = {1: [], 2: []}
    for run in runs:
        half = len(run["episode"]) // 2
        score = (run["winner"] == 1) + 0.5 * (run["winner"] == 0)
        for first in (1, 2):
            scores[first].append(score[half:][run["first_player"][half:] == first])
    return float(np.concatenate(scores[1]).mean()), float(np.concatenate(scores[2]).mean())

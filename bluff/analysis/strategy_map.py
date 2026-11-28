'''
The strategy map, which shows where an agent's strategy sits and how it moves while learning.

The map is a square. Across is how often the agent calls bluff when it can, and up is how often
it bluffs when it can. The four simple agents sit in the corners (Fair never does either, Wary
only calls, Sneaky only bluffs, Aggressive does both), so the square is the 2 by 2 table of
simple strategies drawn as a space. Each learner is drawn as a path from where it started to
where it ended up.

Contents, in order
- CORNERS, the simple agents' positions
- plot_strategy_map
- strategy_path, which turns runs into a path
'''

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bluff.analysis.metrics import Run, summarize
from bluff.analysis.style import (
    AXIS,
    LEARNER_COLOURS,
    PRIMARY_INK,
    SECONDARY_INK,
    STYLE,
    add_footnote,
    save,
)

CORNERS = {"Fair": (0, 0), "Wary": (1, 0), "Sneaky": (0, 1), "Aggressive": (1, 1)}
PATH_POINTS = 40  # points per path, enough to look smooth without clutter
FIRST_GAME = 20  # the path starts here, once there are enough games for a steady rate


def plot_strategy_map(
    runs: dict[str, list[Run]],
    learners: list[str],
    opponents: list[str],
    window: int,
    path: Path,
) -> None:
    '''
    Saves one strategy map per opponent, each with every learner's path. Paths start with a
    small hollow circle and end with a filled dot. The opponent's own corner is outlined.
    '''
    with plt.rc_context({**STYLE, "axes.grid": False}):
        figure, axes = plt.subplots(
            1, len(opponents), figsize=(3.7 * len(opponents) + 1.2, 3.9), squeeze=False
        )
        for axis, opponent in zip(axes[0], opponents):
            draw_square(axis, opponent)
            for learner in learners:
                calls, bluffs = strategy_path(runs[f"{learner} vs {opponent}"], window)
                colour = LEARNER_COLOURS[learner]
                axis.plot(calls, bluffs, color=colour, label=learner, alpha=0.9)
                axis.plot(calls[0], bluffs[0], "o", markersize=6, markerfacecolor="white",
                          markeredgecolor=colour, markeredgewidth=1.5)
                axis.plot(calls[-1], bluffs[-1], "o", markersize=8, color=colour,
                          markeredgecolor="white", markeredgewidth=1.5)
            axis.set_title(f"vs {opponent}")
        axes[0, 0].set_ylabel("bluffs when it can")
        for axis in axes[0]:
            axis.set_xlabel("calls when it can")
        axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.04, 1), fontsize=9)
        figure.suptitle("Where each learner's strategy goes", x=0.01, ha="left", fontsize=13)
        add_footnote(
            figure,
            f"Each path is the {window}-game rolling call and bluff rates, averaged over seeds. "
            "Hollow circle is the start, filled dot is the end.",
        )
        save(figure, path)


def draw_square(axis: plt.Axes, opponent: str) -> None:
    '''
    Draws the empty strategy square with the simple agents named in their corners. The
    opponent's corner, if it has one, gets a ring.
    '''
    axis.set_xlim(-0.08, 1.08)
    axis.set_ylim(-0.08, 1.08)
    axis.set_aspect("equal")
    axis.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor=AXIS, linewidth=1))
    axis.set_xticks([0, 0.5, 1])
    axis.set_yticks([0, 0.5, 1])
    for spine in axis.spines.values():
        spine.set_visible(False)
    for name, (x, y) in CORNERS.items():
        is_opponent = name == opponent
        axis.text(
            x, y + (0.045 if y == 1 else -0.045), name, ha="left" if x == 0 else "right",
            va="bottom" if y == 1 else "top", fontsize=8,
            color=PRIMARY_INK if is_opponent else SECONDARY_INK,
            fontweight="bold" if is_opponent else "normal",
        )
        if is_opponent:
            axis.plot(x, y, "o", markersize=12, markerfacecolor="none",
                      markeredgecolor=PRIMARY_INK, markeredgewidth=1.2)


def strategy_path(runs: list[Run], window: int) -> tuple[np.ndarray, np.ndarray]:
    '''
    Returns the (call rate, bluff rate) path for a matchup, averaged over seeds and thinned to
    PATH_POINTS points, starting at game FIRST_GAME.
    '''
    calls = summarize(runs, "call_rate", window).mean
    bluffs = summarize(runs, "bluff_rate", window).mean
    picks = np.linspace(FIRST_GAME - 1, len(calls) - 1, PATH_POINTS).astype(int)
    calls, bluffs = calls[picks], bluffs[picks]
    keep = ~(np.isnan(calls) | np.isnan(bluffs))
    return calls[keep], bluffs[keep]

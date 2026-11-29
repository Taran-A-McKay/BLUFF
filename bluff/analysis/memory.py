'''
Figures for the memory experiment, where LSTMs with different memory lengths play an opponent
with a pattern and are compared with learners that have no memory.

Contents, in order
- plot_memory_summary, final win rate and call precision against memory length
- plot_call_grids, when each learner calls, side by side
- seed_finals, a metric's final value in each seed
'''

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bluff.analysis.heatmaps import MIN_CHANCES, decision_rates, draw_decision_grid
from bluff.analysis.metrics import Run, rolling_metric
from bluff.analysis.style import (
    AXIS,
    SECONDARY_INK,
    STYLE,
    add_footnote,
    label_outer_panels,
    panel_figure,
    save,
)

MEMORY_PATTERN = re.compile(r"\(memory (\d+)\)")
SUMMARY_METRICS = (("win_rate", "win rate"), ("call_precision", "call precision"))


def plot_memory_summary(
    runs: dict[str, list[Run]], opponent: str, colours: dict[str, str], window: int, path: Path
) -> None:
    '''
    Saves two panels, final win rate and final call precision, against memory length. Learners
    with a memory length in their label (like "LSTM (memory 3)") are dots with their seed range.
    The other learners are drawn as dashed reference lines across the panel.
    '''
    learners = [label.split(" vs ")[0] for label in runs]
    lengths = {
        name: int(match.group(1))
        for name in learners if (match := MEMORY_PATTERN.search(name))
    }
    with plt.rc_context({**STYLE, "axes.grid.axis": "y"}):
        figure, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
        for axis, (metric, name) in zip(axes, SUMMARY_METRICS):
            for position, (learner, length) in enumerate(lengths.items()):
                finals = seed_finals(runs[f"{learner} vs {opponent}"], metric, window)
                axis.plot([position, position], [finals.min(), finals.max()],
                          color=colours[learner], alpha=0.5)
                axis.plot(position, finals.mean(), "o", markersize=9, color=colours[learner],
                          markeredgecolor="white", markeredgewidth=1.5)
            for learner in learners:
                if learner not in lengths:
                    finals = seed_finals(runs[f"{learner} vs {opponent}"], metric, window)
                    axis.axhline(finals.mean(), color=colours[learner], linestyle="--",
                                 linewidth=1.3)
                    axis.text(len(lengths) - 0.15, finals.mean(), learner, va="bottom",
                              ha="right", fontsize=8, color=SECONDARY_INK)
            if metric == "call_precision":
                axis.axhline(1 / 3, color=AXIS, linewidth=1)
            axis.set_xticks(range(len(lengths)), list(lengths.values()))
            axis.set_xlim(-0.5, len(lengths) - 0.1)
            axis.set_xlabel("LSTM memory length (decisions)")
            axis.set_title(f"Final {name}")
        figure.suptitle(f"How much memory it takes to read {opponent}", x=0.01, ha="left",
                        fontsize=13)
        add_footnote(figure, f"Last {window} games of each run. Dot is the seed average, line is "
                     "the seed range. Dashed lines are learners without a memory setting.")
        save(figure, path)


def plot_call_grids(
    decisions: dict[str, list[dict]], opponent: str, path: Path
) -> None:
    '''
    Saves one "calls when it can" heatmap per learner against the same opponent, by the
    opponent's hand size and the learner's point lead, so their calling patterns can be compared.
    '''
    learners = [label.split(" vs ")[0] for label in decisions]
    with plt.rc_context({**STYLE, "axes.grid": False}):
        figure, panels, columns = panel_figure(len(learners), 3.4, 3.1, 0.8)
        for axis, learner in zip(panels, learners):
            seeds = decisions[f"{learner} vs {opponent}"]
            image = draw_decision_grid(axis, decision_rates(seeds, "call"), seeds[0]["lead_limit"])
            axis.set_title(learner, fontsize=10)
        label_outer_panels(panels, columns, "its point lead", "opponent's hand size")
        colourbar = figure.colorbar(image, ax=panels, fraction=0.025, pad=0.02)
        colourbar.outline.set_visible(False)
        colourbar.ax.tick_params(colors=SECONDARY_INK, length=0)
        figure.suptitle(f"When each learner calls against {opponent}", x=0.01, ha="left",
                        fontsize=13)
        add_footnote(figure, "Share of chances to call where it called, from the last recorded "
                     f"games, all seeds combined. Blank cells had fewer than {MIN_CHANCES} "
                     "chances.")
        save(figure, path)


def seed_finals(seeds: list[Run], metric: str, window: int) -> np.ndarray:
    '''
    Returns the metric over the last window games of each seed.
    '''
    return np.array([rolling_metric(run, metric, window)[-1] for run in seeds])

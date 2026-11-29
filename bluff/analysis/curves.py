'''
Figures that show how a metric changes over the course of training.

Contents, in order
- plot_matchup_grid, one learner's win rate, calls and plays against each opponent
- plot_learner_comparison, every learner on one panel per opponent, for one metric
'''

from pathlib import Path

import matplotlib.pyplot as plt

from bluff.analysis.metrics import Run
from bluff.analysis.style import (
    AXIS,
    LEARNER_COLOURS,
    PLAY_COLOURS,
    PLAY_LABELS,
    PRIMARY_INK,
    SECONDARY_INK,
    STYLE,
    add_footnote,
    draw_metric,
    label_outer_panels,
    panel_figure,
    rolling_footnote,
    save,
)

BREAK_EVEN_PRECISION = 1 / 3  # a correct call gains 2 points of lead, a wrong one loses 1


def plot_matchup_grid(
    runs: dict[str, list[Run]], learner: str, opponents: list[str], window: int, path: Path
) -> None:
    '''
    Saves one learner's grid, styled after the v2 report. One row per opponent, with columns
    for win rate, how often it calls when it can, and the mix of its plays.
    '''
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(
            len(opponents), 3, figsize=(11, 2.4 * len(opponents)), sharex=True, squeeze=False
        )
        for row, opponent in enumerate(opponents):
            matchup_runs = runs[f"{learner} vs {opponent}"]
            draw_metric(axes[row, 0], matchup_runs, "win_rate", window, LEARNER_COLOURS[learner])
            axes[row, 0].axhline(0.5, color=AXIS, linewidth=1)
            draw_metric(axes[row, 1], matchup_runs, "call_rate", window, PRIMARY_INK)
            for metric, colour in PLAY_COLOURS.items():
                draw_metric(axes[row, 2], matchup_runs, metric, window, colour, PLAY_LABELS[metric])
            axes[row, 0].set_ylabel(f"vs {opponent}", color=PRIMARY_INK, fontsize=11)
            for axis in axes[row]:
                axis.set_ylim(-0.02, 1.02)
        for axis, title in zip(axes[0], ("Win rate", "Calls bluff (when it can)", "Play mix")):
            axis.set_title(title)
        axes[0, 2].legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=9)
        for axis in axes[-1]:
            axis.set_xlabel("game")
        figure.suptitle(f"{learner}, game by game", x=0.01, ha="left", fontsize=13)
        add_footnote(figure, rolling_footnote(runs, window))
        save(figure, path)


def plot_learner_comparison(
    runs: dict[str, list[Run]],
    learners: list[str],
    opponents: list[str],
    metric: str,
    title: str,
    window: int,
    path: Path,
    rate: bool = True,
    colours: dict[str, str] = LEARNER_COLOURS,
) -> None:
    '''
    Saves one panel per opponent with every learner's line for one metric, to compare how fast
    and how well each learner does. rate is True for metrics between 0 and 1, which get a fixed
    0 to 1 axis. Win rate gets a line at 0.5 (even), and call precision gets one at the 1/3
    break-even point where calling starts to pay off. colours maps each learner to its line
    colour, for learners that aren't one of the five standard ones.
    '''
    with plt.rc_context(STYLE):
        width, height = (3.6, 2.9) if len(opponents) > 1 else (6.5, 3.8)
        figure, panels, columns = panel_figure(
            len(opponents), width, height, 1.2, sharey=True, sharex=True
        )
        for axis, opponent in zip(panels, opponents):
            for learner in learners:
                matchup_runs = runs[f"{learner} vs {opponent}"]
                draw_metric(axis, matchup_runs, metric, window, colours[learner], learner)
            if metric == "win_rate":
                axis.axhline(0.5, color=AXIS, linewidth=1)
            if metric == "call_precision":
                axis.axhline(BREAK_EVEN_PRECISION, color=SECONDARY_INK, linewidth=1)
                axis.text(axis.get_xlim()[1], BREAK_EVEN_PRECISION, " break-even",
                          color=SECONDARY_INK, fontsize=8, va="bottom", ha="right")
            if metric == "point_lead":
                axis.axhline(0, color=AXIS, linewidth=1)
            axis.set_title(f"vs {opponent}")
            if rate:
                axis.set_ylim(-0.02, 1.02)
        label_outer_panels(panels, columns, "game", "")
        panels[columns - 1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=9)
        figure.suptitle(title, x=0.01, ha="left", fontsize=13)
        add_footnote(figure, rolling_footnote(runs, window))
        save(figure, path)

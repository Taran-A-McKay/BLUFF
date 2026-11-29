'''
Figures drawn as grids of coloured cells. Darker blue always means more.

Contents, in order
- plot_final_heatmap, a metric's final value for every learner and opponent
- plot_decision_heatmaps, how often a learner bluffs and calls in each situation
- plot_confusion_matrices, how a learner's calls turned out early, midway and late in training
- small helpers
'''

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bluff.analysis.metrics import Run, final_value
from bluff.analysis.style import (
    BLUE_RAMP,
    EMPTY_CELL,
    MAX_COLUMNS,
    PRIMARY_INK,
    SECONDARY_INK,
    STYLE,
    add_footnote,
    save,
)

MIN_CHANCES = 20  # cells with fewer chances than this are left blank, since the rate is noise
BLOCK_NAMES = ("Early", "Middle", "Late")
FINAL_SCALE_START = 0.5  # final win rate colours start at an even match, where differences are


def plot_final_heatmap(
    runs: dict[str, list[Run]],
    learners: list[str],
    opponents: list[str],
    metric: str,
    title: str,
    window: int,
    path: Path,
) -> None:
    '''
    Saves a grid of the metric's final value (last window games, averaged over seeds) with one
    row per learner and one column per opponent. The colours run from FINAL_SCALE_START to 1,
    so small differences near the top still show. Anything lower gets the lightest colour.
    '''
    values = np.array([
        [final_value(runs[f"{learner} vs {opponent}"], metric, window) for opponent in opponents]
        for learner in learners
    ])
    with plt.rc_context({**STYLE, "axes.grid": False}):
        figure, axis = plt.subplots(
            figsize=(1.4 * len(opponents) + 2, 0.55 * len(learners) + 1.4)
        )
        axis.imshow(values, cmap=BLUE_RAMP, vmin=FINAL_SCALE_START, vmax=1, aspect="auto")
        for row, column in np.ndindex(values.shape):
            shade = (values[row, column] - FINAL_SCALE_START) / (1 - FINAL_SCALE_START)
            axis.text(column, row, f"{values[row, column]:.2f}", ha="center", va="center",
                      color=cell_ink(shade), fontsize=10)
        axis.set_xticks(range(len(opponents)), [f"vs {name}" for name in opponents])
        axis.set_yticks(range(len(learners)), learners)
        clean_grid_axis(axis)
        axis.set_title(title, fontsize=12)
        add_footnote(figure, f"Averaged over seeds. Shading runs from {FINAL_SCALE_START} "
                     "(an even match) to 1.")
        save(figure, path)


def plot_decision_heatmaps(
    decisions: dict[str, list[dict]], learner: str, opponents: list[str], path: Path
) -> None:
    '''
    Saves a learner's decision heatmaps, a pair of panels per opponent, wrapped into rows of at
    most MAX_COLUMNS opponents. The top panel of each pair is how often it bluffed when it
    could, by its own hand size and point lead. The bottom panel is how often it called when it
    could, by the opponent's hand size and its point lead. decisions maps each
    matchup label to the decision counts of its seeds.
    '''
    rows = (
        ("bluff", "bluffs when it can", "its hand size"),
        ("call", "calls when it can", "opponent's hand size"),
    )
    columns = math.ceil(len(opponents) / math.ceil(len(opponents) / MAX_COLUMNS))
    blocks = math.ceil(len(opponents) / columns)
    with plt.rc_context({**STYLE, "axes.grid": False}):
        figure, axes = plt.subplots(
            2 * blocks, columns, figsize=(3.6 * columns + 1, 3.2 * blocks * 2),
            squeeze=False, layout="constrained",
        )
        for spare in range(len(opponents), blocks * columns):
            block, column = divmod(spare, columns)
            axes[2 * block, column].set_visible(False)
            axes[2 * block + 1, column].set_visible(False)
        for index, opponent in enumerate(opponents):
            block, column = divmod(index, columns)
            seeds = decisions[f"{learner} vs {opponent}"]
            for row, (kind, title, row_label) in enumerate(rows):
                axis = axes[2 * block + row, column]
                rates = decision_rates(seeds, kind)
                image = draw_decision_grid(axis, rates, seeds[0]["lead_limit"])
                axis.set_title(f"vs {opponent}, {title}", fontsize=10)
                axis.set_ylabel(row_label if column == 0 else "")
                axis.set_xlabel("its point lead" if row == 1 else "")
        colourbar = figure.colorbar(image, ax=axes, fraction=0.025, pad=0.02)
        colourbar.outline.set_visible(False)
        colourbar.ax.tick_params(colors=SECONDARY_INK, length=0)
        figure.suptitle(f"What {learner} learned to do, by situation", x=0.01, ha="left",
                        fontsize=13)
        add_footnote(
            figure,
            f"From the last recorded games of each run, all seeds combined. Blank cells had "
            f"fewer than {MIN_CHANCES} chances.",
        )
        save(figure, path)


def plot_confusion_matrices(
    runs: dict[str, list[Run]], learner: str, opponents: list[str], path: Path
) -> None:
    '''
    Saves a learner's call confusion matrices, one row per opponent and one column per third of
    training (early, middle, late). Each matrix splits two-card plays by whether they were a
    bluff and whether the learner called. Cells are shaded by their share of the row, so the
    top-left cell is "of the bluffs, how many were caught". The title gives the F1 score.
    '''
    with plt.rc_context({**STYLE, "axes.grid": False}):
        figure, axes = plt.subplots(
            len(opponents), 3, figsize=(8.5, 2.5 * len(opponents)), squeeze=False
        )
        for row, opponent in enumerate(opponents):
            seeds = runs[f"{learner} vs {opponent}"]
            for column, block_name in enumerate(BLOCK_NAMES):
                counts = confusion_counts(seeds, column)
                draw_confusion(axes[row, column], counts)
                axes[row, column].set_title(f"{block_name}   F1 {f1_score(counts):.2f}",
                                            fontsize=10)
            axes[row, 0].set_ylabel(f"vs {opponent}\n\nits opponent played", fontsize=9)
        figure.suptitle(f"How {learner}'s calls turned out", x=0.01, ha="left", fontsize=13)
        add_footnote(figure, "Each third of training, all seeds combined. "
                     "Shading is each cell's share of its row.")
        save(figure, path)


def decision_rates(seeds: list[dict], kind: str) -> np.ndarray:
    '''
    Combines the seeds' counts for one kind of decision ("bluff" or "call") and returns the
    rate in each cell, with NaN where there were fewer than MIN_CHANCES chances.
    '''
    chances = sum(np.array(seed["player1"][kind]["chances"]) for seed in seeds)
    taken = sum(np.array(seed["player1"][kind]["taken"]) for seed in seeds)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(chances >= MIN_CHANCES, taken / chances, np.nan)


def draw_decision_grid(axis: plt.Axes, rates: np.ndarray, lead_limit: int) -> plt.Artist:
    '''
    Draws one decision grid with hand size going up and point lead going across. Only hand
    sizes that ever had enough chances are shown. Returns the image for the colour bar.
    '''
    used_rows = np.where(~np.all(np.isnan(rates), axis=1))[0]
    shown = rates[used_rows[0]: used_rows[-1] + 1] if len(used_rows) else rates
    first_row = used_rows[0] if len(used_rows) else 0
    colormap = BLUE_RAMP.copy()
    colormap.set_bad(EMPTY_CELL)
    image = axis.imshow(np.ma.masked_invalid(shown), cmap=colormap, vmin=0, vmax=1,
                        origin="lower", aspect="auto")
    leads = list(range(-lead_limit, lead_limit + 1))
    ticks = [i for i, lead in enumerate(leads) if lead % 3 == 0]
    labels = [lead_label(leads[i], lead_limit) for i in ticks]
    axis.set_xticks(ticks, labels)
    hand_sizes = range(first_row, first_row + shown.shape[0])
    axis.set_yticks(range(shown.shape[0])[::2], list(hand_sizes)[::2])
    clean_grid_axis(axis)
    return image


def confusion_counts(seeds: list[Run], block: int) -> np.ndarray:
    '''
    Returns the 2 by 2 call counts for one third of training, summed over seeds.
    Rows are (bluff, real pair) and columns are (called, let go).
    '''
    totals = np.zeros((2, 2))
    for run in seeds:
        games = len(run["episode"])
        part = slice(block * games // 3, (block + 1) * games // 3)
        totals += [
            [run["p1_tp"][part].sum(), run["p1_fn"][part].sum()],
            [run["p1_fp"][part].sum(), run["p1_tn"][part].sum()],
        ]
    return totals


def draw_confusion(axis: plt.Axes, counts: np.ndarray) -> None:
    '''
    Draws one 2 by 2 confusion matrix with counts and row shares in the cells.
    '''
    row_totals = counts.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        shares = np.where(row_totals > 0, counts / row_totals, 0)
    axis.imshow(shares, cmap=BLUE_RAMP, vmin=0, vmax=1)
    for row, column in np.ndindex(counts.shape):
        axis.text(column, row, f"{int(counts[row, column]):,}\n{shares[row, column]:.0%}",
                  ha="center", va="center", fontsize=8.5, color=cell_ink(shares[row, column]))
    axis.set_xticks([0, 1], ["called", "let go"])
    axis.set_yticks([0, 1], ["bluff", "real pair"])
    clean_grid_axis(axis)


def f1_score(counts: np.ndarray) -> float:
    '''
    Returns the F1 score of the calls, treating "called a bluff" as a correct positive.
    '''
    true_positives, false_negatives = counts[0]
    false_positives = counts[1, 0]
    denominator = 2 * true_positives + false_positives + false_negatives
    return 2 * true_positives / denominator if denominator else 0.0


def lead_label(lead: int, lead_limit: int) -> str:
    '''
    Returns a point lead's tick label, marking the grouped end columns like "6+" and "-6 or less".
    '''
    if lead == lead_limit:
        return f"{lead}+"
    if lead == -lead_limit:
        return f"≤{lead}"
    return str(lead)


def cell_ink(value: float) -> str:
    '''
    Returns white text for dark cells and near-black text for light ones.
    '''
    return "#ffffff" if value > 0.55 else PRIMARY_INK


def clean_grid_axis(axis: plt.Axes) -> None:
    '''
    Removes the frame and tick marks around a grid, keeping the tick labels.
    '''
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)

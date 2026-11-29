'''
The shared look of every figure: colours, fonts, gridlines and a few drawing helpers.

Colours come from a palette that was checked for colourblind safety, used in its fixed order so
each learner always has the same colour. Text is always grey or near-black, never a data colour.

Contents, in order
- colours, and colours_for, which also shades variants of a learner
- STYLE, the matplotlib settings every figure uses
- panel_figure and label_outer_panels, for wrapping many panels into rows
- draw_metric, add_footnote and save
'''

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb

from bluff.analysis.metrics import Run, summarize

LEARNER_COLOURS = {  # fixed order from the palette, so a learner never changes colour
    "Tabular": "#257de0",
    "Linear": "#f47230",
    "DQN": "#00b894",
    "RNN": "#f2a600",
    "LSTM": "#ee7fac",
}
PLAY_COLOURS = {"pair_share": "#257de0", "bluff_share": "#f47230", "single_share": "#00b894"}
PLAY_LABELS = {"pair_share": "pair", "bluff_share": "bluff", "single_share": "single"}
PRIMARY_INK = "#191919"
SECONDARY_INK = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
EMPTY_CELL = "#f4f4f4"
MAX_COLUMNS = 3  # panels per row, so wide figures still read well at README size
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "blue_ramp", ["#eef5fe", "#b6d5f8", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"]
)

STYLE = {
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": SECONDARY_INK,
    "axes.titlecolor": PRIMARY_INK,
    "axes.titlesize": 11,
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": SECONDARY_INK,
    "ytick.color": SECONDARY_INK,
    "legend.frameon": False,
    "legend.labelcolor": SECONDARY_INK,
    "lines.linewidth": 1.8,
    "lines.solid_capstyle": "round",
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
}


def colours_for(names: list[str]) -> dict[str, str]:
    '''
    Returns a line colour for each name. The five standard learners keep their own colour.
    Variants of a learner, like "LSTM (memory 3)", get shades of that learner's colour from
    light to dark in the order given, so the shades follow the setting being varied.
    '''
    colours = {}
    variants = {}
    for name in names:
        if name in LEARNER_COLOURS:
            colours[name] = LEARNER_COLOURS[name]
        else:
            variants.setdefault(name.split(" (")[0], []).append(name)
    for base, group in variants.items():
        base_colour = np.array(to_rgb(LEARNER_COLOURS.get(base, SECONDARY_INK)))
        for step, name in enumerate(group):
            shift = np.interp(step, [0, max(len(group) - 1, 1)], [0.3, -0.45])
            target = np.ones(3) if shift > 0 else np.zeros(3)
            colours[name] = to_hex(base_colour + abs(shift) * (target - base_colour))
    return colours


def panel_figure(
    count: int, panel_width: float, panel_height: float, extra_width: float = 0, **options
) -> tuple[plt.Figure, list[plt.Axes], int]:
    '''
    Makes a figure with count panels wrapped into balanced rows of at most MAX_COLUMNS, and
    hides any spare panels in the last row. Returns the figure, the used panels in reading
    order and the number of columns. options go to plt.subplots.
    '''
    rows = math.ceil(count / MAX_COLUMNS)
    columns = math.ceil(count / rows)
    figure, axes = plt.subplots(
        rows, columns, figsize=(panel_width * columns + extra_width, panel_height * rows),
        squeeze=False, layout="constrained", **options,
    )
    panels = list(np.ravel(axes))
    for spare in panels[count:]:
        spare.set_visible(False)
    return figure, panels[:count], columns


def label_outer_panels(panels: list[plt.Axes], columns: int, xlabel: str, ylabel: str) -> None:
    '''
    Puts the y label only on the first panel of each row and the x label only on the lowest
    panel of each column.
    '''
    for index, axis in enumerate(panels):
        axis.set_ylabel(ylabel if index % columns == 0 else "")
        axis.set_xlabel(xlabel if index + columns >= len(panels) else "")


def draw_metric(
    axis: plt.Axes, runs: list[Run], metric: str, window: int, colour: str, label: str = ""
) -> None:
    '''
    Draws one metric's seed average as a line and its seed range as a light band.
    '''
    summary = summarize(runs, metric, window)
    axis.fill_between(
        summary.games, summary.low, summary.high, color=colour, alpha=0.12, linewidth=0
    )
    axis.plot(summary.games, summary.mean, color=colour, label=label or None)


def add_footnote(figure: plt.Figure, text: str) -> None:
    '''
    Adds small grey print under the figure, for how the numbers were made.
    '''
    figure.text(0.01, -0.02, text, color=SECONDARY_INK, fontsize=8, ha="left", va="top")


def rolling_footnote(runs: dict[str, list[Run]], window: int) -> str:
    '''
    Returns the standard footnote for figures with rolling averages over seeds.
    '''
    seeds = len(next(iter(runs.values())))
    return (
        f"Rolling average over the last {window} games. Line is the mean of {seeds} seeds, "
        "band is the lowest to highest seed."
    )


def save(figure: plt.Figure, path: Path) -> None:
    '''
    Lays out, saves and closes a figure. Figures made with constrained layout keep it.
    '''
    if figure.get_layout_engine() is None:
        figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)

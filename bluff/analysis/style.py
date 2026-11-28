'''
The shared look of every figure: colours, fonts, gridlines and a few drawing helpers.

Colours come from a palette that was checked for colourblind safety, used in its fixed order so
each learner always has the same colour. Text is always grey or near-black, never a data colour.

Contents, in order
- colours
- STYLE, the matplotlib settings every figure uses
- draw_metric, add_footnote and save
'''

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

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
    Lays out, saves and closes a figure.
    '''
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)

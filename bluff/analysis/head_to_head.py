'''
Figures for experiments where two learners play each other and both keep learning.

Matchups are laid out as a table with the first player (player 1) as the row and the second
player as the column. In the win figures blue means the row player is ahead and red means the
column player is ahead, with grey for an even match.

Contents, in order
- VersusTable, which works out the rows and columns of the table
- plot_head_to_head, each player's final win rate against each other player
- plot_standings, each player's average win rate against everyone else
- plot_win_curves, a small win rate curve for every matchup
- plot_versus_precision, both players' call precision for every matchup
- plot_versus_strategies, both players' paths on the strategy map for every matchup
- small helpers
'''

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from bluff.analysis.curves import BREAK_EVEN_PRECISION
from bluff.analysis.heatmaps import clean_grid_axis
from bluff.analysis.metrics import Run, final_value, summarize, swap_players
from bluff.analysis.strategy_map import draw_square, strategy_path
from bluff.analysis.style import (
    AXIS,
    EMPTY_CELL,
    PRIMARY_INK,
    SECONDARY_INK,
    STYLE,
    add_footnote,
    save,
)

ROW_AHEAD = "#257de0"
COLUMN_AHEAD = "#ec4647"
EVEN_GREY = "#efefef"
WIN_RAMP = LinearSegmentedColormap.from_list(
    "win_ramp", ["#a51f20", COLUMN_AHEAD, "#f6a5a5", EVEN_GREY, "#9cc6f5", ROW_AHEAD, "#0e3d7e"]
)
PANEL_SIZE = 1.9  # inches per small panel in the matchup grids
SECOND_PLAYER_DASHES = (0, (3, 1.5))  # the column player's line style, so self-play still reads


@dataclass(frozen=True)
class VersusTable:
    '''
    The rows (first players) and columns (second players) of a learner-vs-learner experiment,
    in the order they first appear in the config.
    '''

    rows: list[str]
    columns: list[str]

    @classmethod
    def from_runs(cls, runs: dict[str, list[Run]]) -> "VersusTable":
        '''
        Builds the table from matchup labels of the form "first vs second".
        '''
        pairs = [label.split(" vs ") for label in runs]
        return cls(
            rows=list(dict.fromkeys(pair[0] for pair in pairs)),
            columns=list(dict.fromkeys(pair[1] for pair in pairs)),
        )

    def players(self) -> list[str]:
        '''
        Returns every player once, rows first.
        '''
        return list(dict.fromkeys(self.rows + self.columns))


def plot_head_to_head(runs: dict[str, list[Run]], window: int, path: Path) -> None:
    '''
    Saves a square table of each player's final win rate (row) against each other player
    (column), over the last window games and averaged over seeds. A matchup played only one
    way round fills both cells, since one player's win rate is the other's loss rate. When it
    was played both ways round, the two orders are averaged.
    '''
    players = VersusTable.from_runs(runs).players()
    totals = np.zeros((len(players), len(players)))
    counts = np.zeros_like(totals)
    for label, seeds in runs.items():
        first, second = (players.index(name) for name in label.split(" vs "))
        totals[first, second] += final_value(seeds, "win_rate", window)
        counts[first, second] += 1
        totals[second, first] += final_value(both_sides(seeds), "win_rate", window)
        counts[second, first] += 1
    with np.errstate(invalid="ignore"):
        values = totals / counts
    spread = max(0.25, np.nanmax(np.abs(values - 0.5)))
    colormap = WIN_RAMP.copy()
    colormap.set_bad(EMPTY_CELL)
    with plt.rc_context({**STYLE, "axes.grid": False}):
        figure, axis = plt.subplots(
            figsize=(1.25 * len(players) + 2.2, 0.8 * len(players) + 1.2), layout="constrained"
        )
        image = axis.imshow(np.ma.masked_invalid(values), cmap=colormap, vmin=0.5 - spread,
                            vmax=0.5 + spread)
        for row, column in np.ndindex(values.shape):
            if not np.isnan(values[row, column]):
                strength = abs(values[row, column] - 0.5) / spread
                axis.text(column, row, f"{values[row, column]:.2f}", ha="center", va="center",
                          fontsize=10, color="#ffffff" if strength > 0.6 else PRIMARY_INK)
        axis.set_xticks(range(len(players)), [f"vs {name}" for name in players], rotation=30,
                        ha="right")
        axis.set_yticks(range(len(players)), players)
        clean_grid_axis(axis)
        colourbar = figure.colorbar(image, ax=axis, fraction=0.04, pad=0.03)
        colourbar.outline.set_visible(False)
        colourbar.ax.tick_params(colors=SECONDARY_INK, length=0)
        axis.set_title("Who beats whom", fontsize=13)
        add_footnote(figure, f"Win rate of the row player over the last {window} games, "
                     "averaged over seeds. Blue means the row player wins more.")
        save(figure, path)


def plot_standings(
    runs: dict[str, list[Run]], window: int, colours: dict[str, str], path: Path
) -> None:
    '''
    Saves each player's average final win rate against every other player (not counting games
    against a copy of itself), best at the top. The dot is the average over opponents and the
    line runs from its worst to its best matchup.
    '''
    results = {name: [] for name in VersusTable.from_runs(runs).players()}
    for label, seeds in runs.items():
        first, second = label.split(" vs ")
        if first != second:
            results[first].append(final_value(seeds, "win_rate", window))
            results[second].append(final_value(both_sides(seeds), "win_rate", window))
    order = sorted(results, key=lambda name: np.mean(results[name]), reverse=True)
    with plt.rc_context({**STYLE, "axes.grid.axis": "x"}):
        figure, axis = plt.subplots(figsize=(6.2, 0.45 * len(order) + 1.3), layout="constrained")
        for row, name in enumerate(order):
            axis.plot([min(results[name]), max(results[name])], [row, row], color=colours[name],
                      alpha=0.5)
            axis.plot(np.mean(results[name]), row, "o", markersize=9, color=colours[name],
                      markeredgecolor="white", markeredgewidth=1.5)
            axis.text(1.0, row, f"{np.mean(results[name]):.2f}", ha="right", va="center",
                      fontsize=9, color=SECONDARY_INK)
        axis.axvline(0.5, color=AXIS, linewidth=1)
        axis.set_yticks(range(len(order)), order)
        axis.invert_yaxis()
        axis.set_xlim(0, 1)
        axis.set_xlabel("win rate against the other learners")
        axis.set_title("Overall standings", fontsize=13)
        add_footnote(figure, f"Last {window} games, averaged over seeds. Dot is the average over "
                     "opponents, line is the worst to the best matchup.")
        save(figure, path)


def plot_win_curves(
    runs: dict[str, list[Run]], window: int, title: str, path: Path
) -> None:
    '''
    Saves a table of small win rate curves, one per matchup, with the row player's rolling win
    rate as the line. The area between the line and 0.5 is blue while the row player is ahead
    and red while the column player is ahead, so a back-and-forth arms race shows as stripes.
    The row player's final win rate is written in the corner.
    '''
    table = VersusTable.from_runs(runs)
    with plt.rc_context(STYLE):
        figure, panels = matchup_grid(table, runs)
        for label, seeds in runs.items():
            axis = panels[label]
            summary = summarize(seeds, "win_rate", window)
            games, mean = summary.games, summary.mean
            axis.fill_between(games, 0.5, mean, where=mean >= 0.5, color=ROW_AHEAD, alpha=0.35,
                              linewidth=0, interpolate=True)
            axis.fill_between(games, 0.5, mean, where=mean <= 0.5, color=COLUMN_AHEAD,
                              alpha=0.35, linewidth=0, interpolate=True)
            axis.plot(games, mean, color=PRIMARY_INK, linewidth=1)
            axis.axhline(0.5, color=AXIS, linewidth=0.8)
            axis.set_ylim(0, 1)
            axis.text(0.97, 0.06, f"{final_value(seeds, 'win_rate', window):.2f}",
                      transform=axis.transAxes, ha="right", va="bottom", fontsize=9,
                      color=PRIMARY_INK)
        figure.suptitle(title, x=0.01, ha="left", fontsize=13)
        seeds = len(next(iter(runs.values())))
        add_footnote(figure, f"Row player's {window}-game rolling win rate, averaged over {seeds} "
                     "seeds. Blue while the row player is ahead, red while the column player is.")
        save(figure, path)


def plot_versus_precision(
    runs: dict[str, list[Run]], window: int, colours: dict[str, str], path: Path
) -> None:
    '''
    Saves a table of small call precision curves, one per matchup, with the row player as a
    solid line and the column player as a dashed line. The grey line is the 1/3 break-even
    point where calling starts to pay off.
    '''
    table = VersusTable.from_runs(runs)
    with plt.rc_context(STYLE):
        figure, panels = matchup_grid(table, runs)
        for label, seeds in runs.items():
            axis = panels[label]
            first, second = label.split(" vs ")
            for name, sides, style in ((first, seeds, "-"),
                                       (second, both_sides(seeds), SECOND_PLAYER_DASHES)):
                summary = summarize(sides, "call_precision", window)
                axis.plot(summary.games, summary.mean, color=colours[name], linestyle=style,
                          linewidth=1.3)
            axis.axhline(BREAK_EVEN_PRECISION, color=SECONDARY_INK, linewidth=0.8)
            axis.set_ylim(0, 1)
        figure.suptitle("How often each player's calls catch a real bluff", x=0.01, ha="left",
                        fontsize=13)
        seeds = len(next(iter(runs.values())))
        add_footnote(figure, f"{window}-game rolling call precision, averaged over {seeds} seeds. "
                     "Solid line is the row player, dashed line is the column player. Grey line "
                     "is the 1/3 break-even.")
        save(figure, path)


def plot_versus_strategies(
    runs: dict[str, list[Run]], window: int, colours: dict[str, str], path: Path
) -> None:
    '''
    Saves a table of small strategy maps, one per matchup, with both players' paths. The row
    player is solid and the column player is dashed. Hollow circles are starts and filled dots
    are ends.
    '''
    table = VersusTable.from_runs(runs)
    with plt.rc_context({**STYLE, "axes.grid": False}):
        figure, panels = matchup_grid(table, runs, sharex=False)
        for label, seeds in runs.items():
            axis = panels[label]
            draw_square(axis, "")
            for text in axis.texts:
                text.set_visible(False)
            first, second = label.split(" vs ")
            for name, sides, style in ((first, seeds, "-"),
                                       (second, both_sides(seeds), SECOND_PLAYER_DASHES)):
                calls, bluffs = strategy_path(sides, window)
                axis.plot(calls, bluffs, color=colours[name], linestyle=style, linewidth=1.3)
                axis.plot(calls[0], bluffs[0], "o", markersize=4, markerfacecolor="white",
                          markeredgecolor=colours[name], markeredgewidth=1.2)
                axis.plot(calls[-1], bluffs[-1], "o", markersize=6, color=colours[name],
                          markeredgecolor="white", markeredgewidth=1)
            axis.set_xticks([0, 1])
            axis.set_yticks([0, 1])
        figure.suptitle("Where both players' strategies go", x=0.01, ha="left", fontsize=13)
        add_footnote(figure, "Across is how often a player calls when it can, up is how often "
                     "it bluffs when it can. Solid is the row player, dashed is the column "
                     f"player. {window}-game rolling rates, averaged over seeds.")
        save(figure, path)


def both_sides(seeds: list[Run]) -> list[Run]:
    '''
    Returns the runs seen from player 2's side.
    '''
    return [swap_players(run) for run in seeds]


def matchup_grid(
    table: VersusTable, runs: dict[str, list[Run]], sharex: bool = True
) -> tuple[plt.Figure, dict[str, plt.Axes]]:
    '''
    Makes a figure with one small panel per row and column of the table. Rows are named on the
    left of their first panel and columns along the top. Panels with no matchup are left empty,
    and tick labels only appear on the outermost played panels. Returns the figure and the
    played panels keyed by matchup label.
    '''
    figure, axes = plt.subplots(
        len(table.rows), len(table.columns),
        figsize=(PANEL_SIZE * len(table.columns) + 1, PANEL_SIZE * 0.8 * len(table.rows) + 1),
        squeeze=False, layout="constrained", sharex=sharex, sharey=True,
    )
    played = np.array([
        [f"{first} vs {second}" in runs for second in table.columns] for first in table.rows
    ])
    panels = {}
    for row, column in np.ndindex(axes.shape):
        axis = axes[row, column]
        label = f"{table.rows[row]} vs {table.columns[column]}"
        axis.tick_params(labelsize=7)
        if row == 0:
            axis.set_title(f"vs {table.columns[column]}", fontsize=9)
        if not played[row, column]:
            axis.set_facecolor("none")
            axis.grid(False)
            for spine in axis.spines.values():
                spine.set_visible(False)
        lowest = not played[row + 1:, column].any()
        leftmost = not played[row, :column].any()
        axis.tick_params(
            labelbottom=bool(played[row, column] and lowest),
            labelleft=bool(played[row, column] and leftmost),
            bottom=bool(played[row, column]), left=bool(played[row, column]),
        )
        if played[row, column]:
            panels[label] = axis
            if leftmost:
                axis.set_ylabel(table.rows[row], fontsize=9, color=PRIMARY_INK)
    return figure, panels

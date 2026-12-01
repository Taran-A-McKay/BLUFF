'''
Turning saved runs into the numbers the figures show.

Every metric is measured over a rolling window of games (window games ending at each game) and
then averaged across seeds. Rates are ratios of totals within the window (like calls divided by
chances to call), so games where something rarely happened don't get extra weight.

The metrics, all from player 1's point of view (the agent being studied, or the row player when
two learners meet. swap_players gives player 2's view)
- win_rate, games won (a tie counts as half)
- call_rate, how often it called when calling was allowed
- bluff_rate, how often it bluffed when it had two singles to bluff with
- pair_share, single_share and bluff_share, the mix of its plays
- call_precision, how often its calls caught a real bluff
- game_length, turns per game
- point_lead, its final points minus the opponent's

Contents, in order
- load_experiment and load_run, which read the CSVs, and load_decisions for the decision files
- METRICS and rolling_metric, which compute a metric for one run
- SeedSummary and summarize, which combine seeds
- swap_players, which lets every metric be measured from player 2's side
'''

import csv
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from bluff.experiment import Matchup, slugify

Run = dict[str, np.ndarray]


def load_experiment(experiment_dir: Path) -> dict[str, list[Run]]:
    '''
    Reads every run of an experiment. Returns {matchup label: [one Run per seed]} in the order
    the matchups appear in the experiment's config.
    '''
    with open(experiment_dir / "config.yaml") as file:
        raw = yaml.safe_load(file)
    matchups = [
        Matchup(learner, opponent)
        for learner in raw.get("learners", [])
        for opponent in raw.get("opponents", [])
    ]
    matchups += [Matchup(pair["player1"], pair["player2"]) for pair in raw.get("matchups", [])]
    runs = {}
    for matchup in matchups:
        paths = sorted((experiment_dir / matchup.slug()).glob("seed_*.csv"))
        if paths:
            runs[matchup.label()] = [load_run(path) for path in paths]
    return runs


def load_decisions(experiment_dir: Path, label: str) -> list[dict]:
    '''
    Reads the decision counts of every seed of one matchup (see decision_grids in
    bluff/experiment.py).
    '''
    paths = sorted((experiment_dir / slugify(label)).glob("seed_*_decisions.json"))
    decisions = []
    for path in paths:
        with open(path) as file:
            decisions.append(json.load(file))
    return decisions


def load_run(path: Path) -> Run:
    '''
    Reads one run's CSV into a dictionary of columns, each a numpy array with one value per game.
    '''
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    return {column: np.array([float(row[column]) for row in rows]) for column in rows[0]}


def windowed_sum(values: np.ndarray, window: int) -> np.ndarray:
    '''
    Returns, for each game, the total of values over the last window games (fewer at the start).
    '''
    totals = np.cumsum(values)
    shifted = np.concatenate([np.zeros(window), totals[:-window]]) if len(values) > window else 0
    return totals - shifted


def ratio_metric(
    numerator: Callable[[Run], np.ndarray], denominator: Callable[[Run], np.ndarray]
) -> Callable[[Run, int], np.ndarray]:
    '''
    Returns a metric function that divides the windowed totals of two columns. Windows where the
    denominator is 0 give NaN, so nothing is plotted there instead of a made-up 0.
    '''

    def metric(run: Run, window: int) -> np.ndarray:
        '''
        Returns the ratio of the two windowed totals for each game of the run.
        '''
        top = windowed_sum(numerator(run), window)
        bottom = windowed_sum(denominator(run), window)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(bottom > 0, top / bottom, np.nan)

    return metric


def ones(run: Run) -> np.ndarray:
    '''
    Returns 1 for every game, for metrics that are plain averages per game.
    '''
    return np.ones_like(run["episode"])


def plays(run: Run) -> np.ndarray:
    '''
    Returns player 1's number of plays in each game.
    '''
    return run["p1_pair"] + run["p1_single"] + run["p1_bluff"]


METRICS: dict[str, Callable[[Run, int], np.ndarray]] = {
    "win_rate": ratio_metric(
        lambda run: (run["winner"] == 1) + 0.5 * (run["winner"] == 0),
        ones,
    ),
    "call_rate": ratio_metric(
        lambda run: run["p1_call"], lambda run: run["p1_call"] + run["p1_no_call"]
    ),
    "bluff_rate": ratio_metric(lambda run: run["p1_bluff"], lambda run: run["p1_bluff_chances"]),
    "pair_share": ratio_metric(lambda run: run["p1_pair"], plays),
    "single_share": ratio_metric(lambda run: run["p1_single"], plays),
    "bluff_share": ratio_metric(lambda run: run["p1_bluff"], plays),
    "call_precision": ratio_metric(
        lambda run: run["p1_tp"], lambda run: run["p1_tp"] + run["p1_fp"]
    ),
    "game_length": ratio_metric(lambda run: run["turns"], ones),
    "point_lead": ratio_metric(lambda run: run["p1_points"] - run["p2_points"], ones),
}


def rolling_metric(run: Run, metric: str, window: int) -> np.ndarray:
    '''
    Returns the named metric for each game of one run, measured over the last window games.
    '''
    return METRICS[metric](run, window)


@dataclass(frozen=True)
class SeedSummary:
    '''
    A metric across seeds, game by game. mean is the average over seeds, and low and high are
    the lowest and highest seed, which the figures draw as a shaded band.
    '''

    games: np.ndarray
    mean: np.ndarray
    low: np.ndarray
    high: np.ndarray


def summarize(runs: list[Run], metric: str, window: int) -> SeedSummary:
    '''
    Computes a metric for every seed of a matchup and combines them into a SeedSummary.
    '''
    values = np.vstack([rolling_metric(run, metric, window) for run in runs])
    games = runs[0]["episode"]
    with np.errstate(all="ignore"):
        return SeedSummary(
            games=games,
            mean=np.nanmean(values, axis=0),
            low=np.nanmin(values, axis=0),
            high=np.nanmax(values, axis=0),
        )


def final_value(runs: list[Run], metric: str, window: int) -> float:
    '''
    Returns the metric over the last window games, averaged across seeds.
    '''
    return float(np.nanmean([rolling_metric(run, metric, window)[-1] for run in runs]))


def swap_players(run: Run) -> Run:
    '''
    Returns a copy of a run seen from player 2's side, with the p1_ and p2_ columns swapped and
    the winner and first player relabelled, so every metric can be measured for player 2.
    '''
    swapped = {}
    for column, values in run.items():
        if column.startswith("p1_"):
            swapped["p2_" + column[3:]] = values
        elif column.startswith("p2_"):
            swapped["p1_" + column[3:]] = values
        else:
            swapped[column] = values
    for column in ("winner", "first_player"):
        swapped[column] = np.where(run[column] == 0, 0, 3 - run[column])
    return swapped

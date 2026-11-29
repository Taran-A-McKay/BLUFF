'''
Tests for the analysis helpers that learner-vs-learner figures rely on.

Run with pytest from the project folder.
'''

import numpy as np

from bluff.analysis.metrics import rolling_metric, swap_players
from bluff.analysis.style import LEARNER_COLOURS, colours_for


def test_swapped_win_rates_add_up() -> None:
    '''
    Player 1's and player 2's win rates add up to 1 in every window, with ties counting half.
    '''
    run = {
        "episode": np.arange(1, 7, dtype=float),
        "winner": np.array([1, 2, 0, 1, 1, 2], dtype=float),
        "first_player": np.array([1, 2, 1, 2, 1, 2], dtype=float),
        "p1_points": np.array([15, 3, 7, 15, 15, 2], dtype=float),
        "p2_points": np.array([2, 15, 7, 4, 1, 15], dtype=float),
    }
    swapped = swap_players(run)
    assert np.array_equal(swapped["p1_points"], run["p2_points"])
    assert np.array_equal(swapped["first_player"], [2, 1, 2, 1, 2, 1])
    total = rolling_metric(run, "win_rate", 3) + rolling_metric(swapped, "win_rate", 3)
    assert np.allclose(total, 1)


def test_variant_colours() -> None:
    '''
    Standard learners keep their colour and variants of one learner each get a different shade.
    '''
    names = ["DQN", "LSTM (memory 1)", "LSTM (memory 10)", "LSTM (memory 20)"]
    colours = colours_for(names)
    assert colours["DQN"] == LEARNER_COLOURS["DQN"]
    assert len({colours[name] for name in names[1:]}) == 3

'''
Settings for the rules of a game of BLUFF.

Every rule that can be changed lives here with its default value. Experiments set their own
values through their YAML config, and the interactive mode builds one from the user's choices.
'''

from dataclasses import dataclass


@dataclass(frozen=True)
class GameSettings:
    '''
    The rules for one game of BLUFF.

    hand_size is the number of cards in every new hand.
    points_per_call is how many points a call is worth. A correct call moves this many points
    from the bluffer to the caller. A wrong call costs the caller this many points.
    points_per_empty is how many points a player scores for emptying their hand.
    points_to_win ends the game as soon as either player reaches it.
    turn_limit ends the game after this many turns if nobody has won. One turn is one player's
    call decision plus their play.
    hand_reward_weight scales the small reward learning agents get for getting rid of cards.
    It only affects learning, not the score.
    win_reward is added to the winner's last reward of the game and taken from the loser's.
    It only affects learning. At 0 the agents simply try to maximize their point lead.
    '''

    hand_size: int = 10
    points_per_call: int = 1
    points_per_empty: int = 3
    points_to_win: int = 15
    turn_limit: int = 100
    hand_reward_weight: float = 0.9
    win_reward: float = 0.0

'''
What a player can see when it makes a decision.

A player sees its own hand and score, the opponent's hand size and score, and whether the
opponent's last play was one card or two. It never sees the opponent's hand, and it never
learns whether an uncalled pair was real.

The Observation class also works out which actions are legal, so every agent uses the same rules.
'''

from dataclasses import dataclass

from bluff.game.actions import CALL_ACTIONS, Action

OBSERVATION_SIZE = 8
VECTOR_SCALES = (15.0, 10.0, 15.0, 10.0, 1.0, 1.0, 5.0, 10.0)  # typical max of each number


@dataclass(frozen=True)
class Observation:
    '''
    Everything one player knows at the moment it makes a decision.

    opponent_played_two is True when the opponent's last play was two cards (a pair or a bluff).
    It is False for a single, and at the start of a game before anyone has played.
    '''

    own_points: int
    own_hand_size: int
    opponent_points: int
    opponent_hand_size: int
    opponent_played_two: bool
    own_pairs: int
    own_singles: int

    def can_call(self) -> bool:
        '''
        Returns whether calling bluff is allowed. Only a two-card play can be a bluff.
        '''
        return self.opponent_played_two

    def legal_call_actions(self) -> tuple[Action, ...]:
        '''
        Returns the call actions allowed right now. NO_CALL is always allowed.
        '''
        if self.can_call():
            return CALL_ACTIONS
        return (Action.NO_CALL,)

    def legal_play_actions(self) -> tuple[Action, ...]:
        '''
        Returns the play actions allowed with the player's current hand.

        A pair needs at least one pair in hand. A single needs at least one single. A bluff
        needs two singles to pass off as a pair.
        '''
        legal_actions = []
        if self.own_pairs >= 1:
            legal_actions.append(Action.PAIR)
        if self.own_singles >= 1:
            legal_actions.append(Action.SINGLE)
        if self.own_singles >= 2:
            legal_actions.append(Action.BLUFF)
        return tuple(legal_actions)

    def to_vector(self) -> list[float]:
        '''
        Returns the observation as a list of OBSERVATION_SIZE numbers for neural agents.

        The order is own points, own hand size, opponent points, opponent hand size, the
        opponent's last play as two flags (one card, two cards), own pairs and own singles.
        '''
        played_two = 1.0 if self.opponent_played_two else 0.0
        return [
            float(self.own_points),
            float(self.own_hand_size),
            float(self.opponent_points),
            float(self.opponent_hand_size),
            1.0 - played_two,
            played_two,
            float(self.own_pairs),
            float(self.own_singles),
        ]

    def to_scaled_vector(self) -> list[float]:
        '''
        Returns to_vector() with each number divided by its VECTOR_SCALES entry, so most values
        land between 0 and 1. Learning agents train faster and more stably on scaled inputs.
        The scales match the default game settings (15 points to win, hands of 10 cards).
        '''
        return [value / scale for value, scale in zip(self.to_vector(), VECTOR_SCALES)]

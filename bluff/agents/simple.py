'''
Simple baseline agents that follow fixed rules and never learn.

Each one plays a single clear strategy, so they make good opponents for seeing whether a learning
agent can find and exploit a strategy. Whenever an agent's preferred play isn't legal with its
hand, it falls back to the next one in its order.

Classes, in order
- FairAgent never bluffs and never calls
- WaryAgent never bluffs and always calls
- SneakyAgent bluffs whenever it can and never calls
- AggressiveAgent bluffs whenever it can and always calls
- SequentialBluffAgent alternates between bluffing and playing honestly, and always calls
- RandomAgent picks a random legal action every time
'''

import random

from bluff.agents.base import Agent
from bluff.game.actions import Action
from bluff.game.observation import Observation


class FairAgent(Agent):
    '''
    Never bluffs and never calls. Plays pairs before singles.
    '''

    def make_call_action(self, observation: Observation) -> Action:
        '''
        Always lets the opponent's play go.
        '''
        return Action.NO_CALL

    def make_play_action(self, observation: Observation) -> Action:
        '''
        Plays a pair if it has one, otherwise a single.
        '''
        return play_honestly(observation)


class WaryAgent(Agent):
    '''
    Never bluffs and always calls when it can. Plays pairs before singles.
    '''

    def make_call_action(self, observation: Observation) -> Action:
        '''
        Calls every two-card play.
        '''
        return call_if_possible(observation)

    def make_play_action(self, observation: Observation) -> Action:
        '''
        Plays a pair if it has one, otherwise a single.
        '''
        return play_honestly(observation)


class SneakyAgent(Agent):
    '''
    Bluffs whenever it can and never calls.
    '''

    def make_call_action(self, observation: Observation) -> Action:
        '''
        Always lets the opponent's play go.
        '''
        return Action.NO_CALL

    def make_play_action(self, observation: Observation) -> Action:
        '''
        Bluffs if it has two singles, otherwise plays a pair, otherwise a single.
        '''
        return bluff_if_possible(observation)


class AggressiveAgent(Agent):
    '''
    Bluffs whenever it can and always calls when it can.
    '''

    def make_call_action(self, observation: Observation) -> Action:
        '''
        Calls every two-card play.
        '''
        return call_if_possible(observation)

    def make_play_action(self, observation: Observation) -> Action:
        '''
        Bluffs if it has two singles, otherwise plays a pair, otherwise a single.
        '''
        return bluff_if_possible(observation)


class SequentialBluffAgent(Agent):
    '''
    Alternates between bluffing and playing honestly, and always calls when it can.

    After a bluff its next play is honest. After an honest play it bluffs next if it can.
    The pattern restarts with a bluff at the start of every game.
    '''

    def __init__(self) -> None:
        '''
        Creates the agent, ready to bluff on its first play.
        '''
        self.bluffed_last = False

    def make_call_action(self, observation: Observation) -> Action:
        '''
        Calls every two-card play.
        '''
        return call_if_possible(observation)

    def make_play_action(self, observation: Observation) -> Action:
        '''
        Bluffs if its last play was honest and it has two singles, otherwise plays honestly.
        '''
        if not self.bluffed_last and Action.BLUFF in observation.legal_play_actions():
            self.bluffed_last = True
            return Action.BLUFF
        self.bluffed_last = False
        return play_honestly(observation)

    def reset(self) -> None:
        '''
        Restarts the pattern so the first play of the new game is a bluff.
        '''
        self.bluffed_last = False


class RandomAgent(Agent):
    '''
    Picks a random legal call and a random legal play every time.
    '''

    def __init__(self, seed: int | None = None) -> None:
        '''
        Creates the agent with its own random number generator, seeded for repeatable games.
        '''
        self.rng = random.Random(seed)

    def make_call_action(self, observation: Observation) -> Action:
        '''
        Returns a random legal call action.
        '''
        return self.rng.choice(observation.legal_call_actions())

    def make_play_action(self, observation: Observation) -> Action:
        '''
        Returns a random legal play action.
        '''
        return self.rng.choice(observation.legal_play_actions())


def play_honestly(observation: Observation) -> Action:
    '''
    Returns PAIR if the hand has a pair, otherwise SINGLE.
    '''
    if Action.PAIR in observation.legal_play_actions():
        return Action.PAIR
    return Action.SINGLE


def bluff_if_possible(observation: Observation) -> Action:
    '''
    Returns BLUFF if the hand has two singles, otherwise falls back to an honest play.
    '''
    if Action.BLUFF in observation.legal_play_actions():
        return Action.BLUFF
    return play_honestly(observation)


def call_if_possible(observation: Observation) -> Action:
    '''
    Returns CALL if the opponent's last play can be called, otherwise NO_CALL.
    '''
    if observation.can_call():
        return Action.CALL
    return Action.NO_CALL

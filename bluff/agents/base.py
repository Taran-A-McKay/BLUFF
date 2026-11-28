'''
The interface every BLUFF agent follows.

The game only ever talks to agents through these methods. Agents that don't learn can leave
store_experience and update empty.
'''

from abc import ABC, abstractmethod

from bluff.game.actions import Action
from bluff.game.observation import Observation


class Agent(ABC):
    '''
    Base class for every agent, from fixed-rule baselines to neural networks.
    '''

    @abstractmethod
    def make_call_action(self, observation: Observation) -> Action:
        '''
        Decides whether to call the opponent's last play a bluff.
        Returns one of observation.legal_call_actions().
        '''

    @abstractmethod
    def make_play_action(self, observation: Observation) -> Action:
        '''
        Decides which cards to play.
        Returns one of observation.legal_play_actions().
        '''

    def store_experience(
        self,
        observation: Observation,
        action: Action,
        reward: float,
        next_observation: Observation,
        done: bool,
    ) -> None:
        '''
        Receives one transition (what the agent saw, what it did, the reward it got, what it saw
        next, and whether the game ended). Learning agents save it to learn from. Does nothing
        by default.
        '''

    def update(self) -> None:
        '''
        Called at the end of every game. Learning agents train on their stored experience here.
        Does nothing by default.
        '''

    def reset(self) -> None:
        '''
        Called at the start of every game to clear anything that only matters within one game.
        Does nothing by default.
        '''

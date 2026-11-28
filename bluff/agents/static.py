'''
Static agents, which have a random fixed strategy and never learn.

A static agent always makes the same choice in the same situation, but which choice that is
comes from random weights. Different seeds give different strategies, some of which bluff or
call in only some situations. They fill in the space between the simple baselines.

Contents, in order
- StaticLinearAgent, a linear Q agent with random weights and learning switched off
'''

import random

from bluff.agents.linear import NUM_FEATURES, LinearQAgent, LinearQSettings
from bluff.game.actions import Action
from bluff.game.observation import Observation

WEIGHT_RANGE = 0.5  # weights are drawn evenly from -WEIGHT_RANGE to WEIGHT_RANGE, as in v1


class StaticLinearAgent(LinearQAgent):
    '''
    A linear Q agent with random weights that never changes. It never explores, so it always
    picks the action its weights rate highest.
    '''

    def __init__(self, seed: int | None = None) -> None:
        '''
        Draws the random weights. The same seed always gives the same strategy.
        '''
        rng = random.Random(seed)
        weights = {
            action: [rng.uniform(-WEIGHT_RANGE, WEIGHT_RANGE) for _ in range(NUM_FEATURES)]
            for action in Action
        }
        no_exploration = LinearQSettings(epsilon=0.0, epsilon_min=0.0)
        super().__init__(no_exploration, seed=seed, initial_weights=weights)

    def store_experience(
        self,
        observation: Observation,
        action: Action,
        reward: float,
        next_observation: Observation,
        done: bool,
    ) -> None:
        '''
        Does nothing, since static agents never learn.
        '''

    def update(self) -> None:
        '''
        Does nothing, since static agents never learn.
        '''

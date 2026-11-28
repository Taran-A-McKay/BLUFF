'''
Static agents, which have a random fixed strategy and never learn.

A static agent always makes the same choice in the same situation, but which choice that is
comes from random weights. Different seeds give different strategies, some of which bluff or
call in only some situations. They fill in the space between the simple baselines.

The frozen network agent is the most complex fixed opponent. Its network is nonlinear, so its
strategy can depend on combinations of things (like bluffing only when it's ahead and its hand
is small). A learner can still fully figure it out, since it never changes.

Contents, in order
- StaticLinearAgent, a linear Q agent with random weights and learning switched off
- FrozenNNSettings, the frozen network agent's settings
- FrozenNNAgent, a randomly initialized network that never trains
'''

import random
from dataclasses import dataclass

import torch
from torch import nn

from bluff.agents.base import Agent
from bluff.agents.dqn import QNetwork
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


INPUT_CENTER = 0.5  # subtracted from the scaled inputs so they spread around zero


@dataclass(frozen=True)
class FrozenNNSettings:
    '''
    Settings for FrozenNNAgent.

    hidden_size is the number of units in each of the network's two hidden layers.
    '''

    hidden_size: int = 32


class FrozenNNAgent(Agent):
    '''
    A feedforward network (the same shape as the DQN's) with random weights that never train.
    It always picks the legal action its network scores highest, with no exploration.

    Two changes from a normal random network make its choices depend on the situation. Its
    biases are set to zero and its inputs are centered around zero. With PyTorch's default
    random biases, the biases outweigh the inputs and most frozen networks end up copying a
    simple baseline (like always calling).
    '''

    def __init__(self, settings: FrozenNNSettings | None = None, seed: int | None = None) -> None:
        '''
        Builds the random network. The same seed always gives the same strategy. Seeding
        happens in a private random state, so it doesn't disturb any other agent's randomness.
        '''
        self.settings = settings if settings is not None else FrozenNNSettings()
        with torch.random.fork_rng():
            if seed is not None:
                torch.manual_seed(seed)
            self.network = QNetwork(self.settings.hidden_size)
        for layer in self.network.modules():
            if isinstance(layer, nn.Linear):
                nn.init.zeros_(layer.bias)
        self.network.requires_grad_(False)

    def make_call_action(self, observation: Observation) -> Action:
        '''
        Returns the legal call action the network scores highest.
        '''
        return self.best_action(observation, observation.legal_call_actions())

    def make_play_action(self, observation: Observation) -> Action:
        '''
        Returns the legal play action the network scores highest.
        '''
        return self.best_action(observation, observation.legal_play_actions())

    def best_action(self, observation: Observation, legal_actions: tuple[Action, ...]) -> Action:
        '''
        Runs the network on the centered, scaled observation and returns the highest scoring
        legal action.
        '''
        inputs = torch.tensor([observation.to_scaled_vector()]) - INPUT_CENTER
        scores = self.network(inputs)[0]
        return max(legal_actions, key=lambda action: scores[action].item())

'''
Deep Q-learning with a feedforward network (DQN).

The network takes the current scaled observation and outputs one Q-value per action. It has no
memory, so it only ever sees the present moment of the game. How it learns is shared with the
other neural agents and lives in neural.py.

Contents, in order
- DQNSettings, the agent's settings and defaults
- DQNAgent
- QNetwork, the feedforward network
'''

from dataclasses import dataclass

import torch
from torch import nn

from bluff.agents.neural import NeuralQAgent, NeuralQSettings
from bluff.game.actions import Action
from bluff.game.observation import OBSERVATION_SIZE, Observation


@dataclass(frozen=True)
class DQNSettings(NeuralQSettings):
    '''
    Settings for DQNAgent. All of them are described in NeuralQSettings.
    The network has two hidden layers of hidden_size units.
    '''


class DQNAgent(NeuralQAgent):
    '''
    A Q-learning agent whose Q-values come from a feedforward network.
    '''

    def __init__(self, settings: DQNSettings | None = None, seed: int | None = None) -> None:
        '''
        Creates the agent. settings defaults to DQNSettings().
        '''
        super().__init__(settings if settings is not None else DQNSettings(), seed)

    def build_network(self) -> nn.Module:
        '''
        Returns a new feedforward Q-network.
        '''
        return QNetwork(self.settings.hidden_size)

    def decision_state(self, observation: Observation, action_kind: str) -> list[float]:
        '''
        Returns the scaled observation. The DQN only ever sees the present moment.
        '''
        return observation.to_scaled_vector()

    def transition_states(
        self, observation: Observation, action: Action, next_observation: Observation
    ) -> tuple[list[float], list[float]]:
        '''
        Returns the scaled observation before and after the transition.
        '''
        return observation.to_scaled_vector(), next_observation.to_scaled_vector()


class QNetwork(nn.Module):
    '''
    A feedforward network with two hidden ReLU layers. Takes a batch of scaled observations,
    shape (batch, OBSERVATION_SIZE), and returns Q-values, shape (batch, number of actions).
    '''

    def __init__(self, hidden_size: int) -> None:
        '''
        Builds the layers. Input size and output size come from the game.
        '''
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(OBSERVATION_SIZE, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, len(Action)),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        '''
        Returns the Q-values for a batch of states.
        '''
        return self.layers(states)

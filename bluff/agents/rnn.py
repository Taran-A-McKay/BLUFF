'''
Deep Q-learning with a simple recurrent network (RNN).

The network reads the agent's recent observations one at a time, carrying a hidden state
forward, and turns the final hidden state into one Q-value per action. History handling and
learning are shared with the LSTM and live in recurrent.py and neural.py.

Contents, in order
- RNNAgent
- RNNNetwork
'''

import torch
from torch import nn

from bluff.agents.recurrent import RecurrentQAgent
from bluff.game.actions import Action
from bluff.game.observation import OBSERVATION_SIZE


class RNNAgent(RecurrentQAgent):
    '''
    A recurrent Q-learning agent built on a single simple RNN layer.
    '''

    def build_network(self) -> nn.Module:
        '''
        Returns a new RNN Q-network.
        '''
        return RNNNetwork(self.settings.hidden_size)


class RNNNetwork(nn.Module):
    '''
    One simple RNN layer followed by a hidden ReLU layer. Takes a batch of observation
    sequences, shape (batch, sequence length, OBSERVATION_SIZE), and returns Q-values,
    shape (batch, number of actions).
    '''

    def __init__(self, hidden_size: int) -> None:
        '''
        Builds the layers. Input size and output size come from the game.
        '''
        super().__init__()
        self.rnn = nn.RNN(OBSERVATION_SIZE, hidden_size, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, len(Action)),
        )

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        '''
        Returns the Q-values for a batch of sequences, using the output at the last step.
        '''
        outputs, _ = self.rnn(sequences)
        return self.head(outputs[:, -1])

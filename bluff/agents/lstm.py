'''
Deep Q-learning with an LSTM network.

An LSTM is a recurrent network with gates that decide what to remember and what to forget,
which helps it hold on to information over longer sequences than a simple RNN. History handling
and learning are shared with the RNN and live in recurrent.py and neural.py.

Contents, in order
- LSTMAgent
- LSTMNetwork
'''

import torch
from torch import nn

from bluff.agents.recurrent import RecurrentQAgent
from bluff.game.actions import Action
from bluff.game.observation import OBSERVATION_SIZE

NUM_LSTM_LAYERS = 2  # stacked LSTM layers, as in v2


class LSTMAgent(RecurrentQAgent):
    '''
    A recurrent Q-learning agent built on two stacked LSTM layers.
    '''

    def build_network(self) -> nn.Module:
        '''
        Returns a new LSTM Q-network.
        '''
        return LSTMNetwork(self.settings.hidden_size)


class LSTMNetwork(nn.Module):
    '''
    Two stacked LSTM layers followed by a hidden ReLU layer. Takes a batch of observation
    sequences, shape (batch, sequence length, OBSERVATION_SIZE), and returns Q-values,
    shape (batch, number of actions).
    '''

    def __init__(self, hidden_size: int) -> None:
        '''
        Builds the layers. Input size and output size come from the game.
        '''
        super().__init__()
        self.lstm = nn.LSTM(
            OBSERVATION_SIZE, hidden_size, num_layers=NUM_LSTM_LAYERS, batch_first=True
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, len(Action)),
        )

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        '''
        Returns the Q-values for a batch of sequences, using the output at the last step.
        '''
        outputs, _ = self.lstm(sequences)
        return self.head(outputs[:, -1])

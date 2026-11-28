'''
The shared base for the recurrent agents (RNN and LSTM).

A recurrent agent remembers the observations from its own decisions earlier in the game. Its
network input is the last sequence_length of them, ending with the current one. Early in a game,
when there aren't enough yet, the start is padded with zeros. A real observation is never all
zeros (one of its two "last play" flags is always 1), so padding can't be mistaken for a real one.

The same history is used for choosing actions and for training, and it's cleared every game.
The game always hands over a transition just before the agent's next decision, so the
transition's next state is exactly the sequence that decision will be made from.

Contents, in order
- RecurrentQSettings, the settings shared by the RNN and LSTM
- RecurrentQAgent, the shared base class
'''

from dataclasses import dataclass

from bluff.agents.neural import NeuralQAgent, NeuralQSettings
from bluff.game.actions import Action
from bluff.game.observation import OBSERVATION_SIZE, Observation

PADDING = [0.0] * OBSERVATION_SIZE


@dataclass(frozen=True)
class RecurrentQSettings(NeuralQSettings):
    '''
    Settings for the RNN and LSTM agents. Everything except sequence_length is described in
    NeuralQSettings. Defaults for gamma and exploration follow v2 of the project.

    sequence_length is how many of the agent's most recent observations the network sees.
    '''

    gamma: float = 0.95
    epsilon_decay: float = 0.995
    epsilon_min: float = 0.1
    hidden_size: int = 64
    sequence_length: int = 10


class RecurrentQAgent(NeuralQAgent):
    '''
    A neural Q-learning agent whose input is a history of recent observations. Subclasses only
    provide the network.
    '''

    def __init__(self, settings: RecurrentQSettings | None = None, seed: int | None = None) -> None:
        '''
        Creates the agent with an empty history. settings defaults to RecurrentQSettings().
        '''
        super().__init__(settings if settings is not None else RecurrentQSettings(), seed)
        self.history: list[list[float]] = []
        self.last_sequence: list[list[float]] = []

    def reset(self) -> None:
        '''
        Clears the history at the start of a new game.
        '''
        self.history = []
        self.last_sequence = []

    def decision_state(self, observation: Observation) -> list[list[float]]:
        '''
        Adds the observation to the history and returns the most recent sequence_length
        observations. Also remembers the sequence so the transition can use the same one.
        '''
        self.history.append(observation.to_scaled_vector())
        self.last_sequence = self.recent_sequence(self.history)
        return self.last_sequence

    def transition_states(
        self, observation: Observation, action: Action, next_observation: Observation
    ) -> tuple[list[list[float]], list[list[float]]]:
        '''
        Returns the sequence the action was chosen from, and the sequence the agent would see
        if its history continued with next_observation.
        '''
        state = self.last_sequence
        next_state = self.recent_sequence([*self.history, next_observation.to_scaled_vector()])
        return state, next_state

    def recent_sequence(self, history: list[list[float]]) -> list[list[float]]:
        '''
        Returns the last sequence_length entries of history, padded with zeros at the start
        if the history is shorter.
        '''
        length = self.settings.sequence_length
        recent = history[-length:]
        return [PADDING] * (length - len(recent)) + recent

'''
The shared base for every neural network agent (DQN, RNN and LSTM).

All three learn the same way and only differ in their network and in what they feed it. The
feedforward DQN feeds in the current observation. The RNN and LSTM feed in a short history of
observations. Subclasses fill in those two parts, and everything else lives here.

How they learn
- Every transition is saved to a replay buffer.
- At the end of each game the agent trains on updates_per_game random batches from the buffer.
- Learning targets come from a target network, a copy of the main network that is only synced
  every target_sync_steps training steps. This keeps the targets from shifting every step.
- Targets only use Q-values of actions that are legal at the agent's next decision.

Contents, in order
- NeuralQSettings, the settings every neural agent shares
- NeuralQAgent, the shared base class
'''

import copy
import random
from abc import abstractmethod
from dataclasses import dataclass

import torch
from torch import nn

from bluff.agents.base import Agent
from bluff.agents.q_learning import (
    action_mask,
    choose_epsilon_greedy,
    decay_epsilon,
    next_decision_actions,
)
from bluff.agents.replay_buffer import ReplayBuffer, Transition
from bluff.game.actions import Action
from bluff.game.observation import Observation


@dataclass(frozen=True)
class NeuralQSettings:
    '''
    Settings shared by every neural agent. Each agent's own settings class extends this one.

    learning_rate is the Adam optimizer's step size.
    gamma is how much future rewards count compared to immediate ones.
    epsilon is the starting chance of a random action. It's multiplied by epsilon_decay after
    every game and never goes below epsilon_min.
    hidden_size is the number of units in each hidden layer.
    buffer_size is how many transitions the replay buffer keeps.
    batch_size is how many transitions each training step uses.
    updates_per_game is how many training steps happen at the end of each game.
    target_sync_steps is how many training steps pass between target network syncs.
    '''

    learning_rate: float = 0.001
    gamma: float = 0.85
    epsilon: float = 1.0
    epsilon_decay: float = 0.98
    epsilon_min: float = 0.05
    hidden_size: int = 32
    buffer_size: int = 10_000
    batch_size: int = 32
    updates_per_game: int = 10
    target_sync_steps: int = 100


class NeuralQAgent(Agent):
    '''
    A Q-learning agent whose Q-values come from a neural network. Subclasses provide the
    network (build_network) and the network input (decision_state and transition_states).
    '''

    def __init__(self, settings: NeuralQSettings, seed: int | None = None) -> None:
        '''
        Builds the network, its target copy, the optimizer and an empty replay buffer.
        seed makes the starting weights and all random choices repeatable.
        '''
        self.settings = settings
        self.rng = random.Random(seed)
        if seed is not None:
            torch.manual_seed(seed)
        self.epsilon = settings.epsilon
        self.q_network = self.build_network()
        self.target_network = copy.deepcopy(self.q_network)
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=settings.learning_rate)
        self.replay_buffer = ReplayBuffer(settings.buffer_size)
        self.training_steps = 0

    @abstractmethod
    def build_network(self) -> nn.Module:
        '''
        Returns a new network that maps a batch of states to Q-values, one per action.
        '''

    @abstractmethod
    def decision_state(self, observation: Observation, action_kind: str) -> list:
        '''
        Returns the network input for a decision about to be made from observation.
        action_kind is "call" or "play".
        '''

    @abstractmethod
    def transition_states(
        self, observation: Observation, action: Action, next_observation: Observation
    ) -> tuple[list, list]:
        '''
        Returns the network inputs (state, next_state) for a transition, where state must match
        what decision_state returned when the action was chosen.
        '''

    def make_call_action(self, observation: Observation) -> Action:
        '''
        Picks a call action with epsilon-greedy.
        '''
        state = self.decision_state(observation, "call")
        return self.choose(state, observation.legal_call_actions())

    def make_play_action(self, observation: Observation) -> Action:
        '''
        Picks a play action with epsilon-greedy.
        '''
        state = self.decision_state(observation, "play")
        return self.choose(state, observation.legal_play_actions())

    def store_experience(
        self,
        observation: Observation,
        action: Action,
        reward: float,
        next_observation: Observation,
        done: bool,
    ) -> None:
        '''
        Saves the transition to the replay buffer, along with which actions are legal at the
        agent's next decision.
        '''
        state, next_state = self.transition_states(observation, action, next_observation)
        next_actions = next_decision_actions(action, next_observation)
        self.replay_buffer.add(
            Transition(
                state=state,
                action=int(action),
                reward=reward,
                next_state=next_state,
                next_legal_mask=action_mask(next_actions),
                done=done,
            )
        )

    def update(self) -> None:
        '''
        Runs updates_per_game training steps (once the buffer has a full batch), then lowers the
        exploration rate.
        '''
        if len(self.replay_buffer) >= self.settings.batch_size:
            for _ in range(self.settings.updates_per_game):
                self.train_step()
        self.epsilon = decay_epsilon(
            self.epsilon, self.settings.epsilon_decay, self.settings.epsilon_min
        )

    def train_step(self) -> None:
        '''
        Trains the network on one random batch from the replay buffer.

        For each transition the target is reward + gamma * (best legal next Q-value from the
        target network), or just the reward if the game ended. The loss is the mean squared
        error between the network's Q-value for the action taken and that target.
        '''
        batch = self.replay_buffer.sample(self.settings.batch_size, self.rng)
        states = torch.tensor([t.state for t in batch])
        actions = torch.tensor([t.action for t in batch])
        rewards = torch.tensor([t.reward for t in batch])
        next_states = torch.tensor([t.next_state for t in batch])
        next_legal = torch.tensor([t.next_legal_mask for t in batch])
        dones = torch.tensor([t.done for t in batch], dtype=torch.float32)

        q_taken = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target_network(next_states).masked_fill(~next_legal, float("-inf"))
            best_next_q = next_q.max(dim=1).values
            targets = rewards + self.settings.gamma * best_next_q * (1.0 - dones)

        loss = nn.functional.mse_loss(q_taken, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.training_steps += 1
        if self.training_steps % self.settings.target_sync_steps == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

    def choose(self, state: list, legal_actions: tuple[Action, ...]) -> Action:
        '''
        Returns an epsilon-greedy choice among legal_actions using the network's Q-values
        for state.
        '''
        with torch.no_grad():
            q_values = self.q_network(torch.tensor([state]))[0]
        return choose_epsilon_greedy(
            legal_actions,
            lambda action: q_values[action].item(),
            self.epsilon,
            self.rng,
        )

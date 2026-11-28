'''
Tabular Q-learning, the simplest learning agent (from v1 of the project).

The agent keeps a table with one Q-value for every (observation, action) pair it has seen.
Every observation is its own row, so it learns nothing about situations it hasn't been in yet.

Contents, in order
- TabularQSettings, the agent's settings and defaults
- TabularQAgent
'''

import random
from dataclasses import dataclass

from bluff.agents.base import Agent
from bluff.agents.q_learning import choose_epsilon_greedy, decay_epsilon, next_decision_actions
from bluff.game.actions import Action
from bluff.game.observation import Observation


@dataclass(frozen=True)
class TabularQSettings:
    '''
    Settings for TabularQAgent.

    learning_rate is how far each Q-value moves toward its new target (alpha).
    gamma is how much future rewards count compared to immediate ones.
    epsilon is the starting chance of a random action. It's multiplied by epsilon_decay after
    every game and never goes below epsilon_min.
    '''

    learning_rate: float = 0.1
    gamma: float = 0.9
    epsilon: float = 1.0
    epsilon_decay: float = 0.99
    epsilon_min: float = 0.05


class TabularQAgent(Agent):
    '''
    Learns a Q-value for every (observation, action) pair it sees, one transition at a time.
    Q-values start at 0.
    '''

    def __init__(self, settings: TabularQSettings | None = None, seed: int | None = None) -> None:
        '''
        Creates the agent with an empty Q-table.
        seed makes its random choices repeatable.
        '''
        self.settings = settings if settings is not None else TabularQSettings()
        self.rng = random.Random(seed)
        self.epsilon = self.settings.epsilon
        self.q_table: dict[tuple[Observation, Action], float] = {}

    def make_call_action(self, observation: Observation) -> Action:
        '''
        Picks a call action with epsilon-greedy.
        '''
        return self.choose(observation, observation.legal_call_actions())

    def make_play_action(self, observation: Observation) -> Action:
        '''
        Picks a play action with epsilon-greedy.
        '''
        return self.choose(observation, observation.legal_play_actions())

    def store_experience(
        self,
        observation: Observation,
        action: Action,
        reward: float,
        next_observation: Observation,
        done: bool,
    ) -> None:
        '''
        Updates the Q-value for (observation, action) right away with the Q-learning rule.

        The target is the reward plus gamma times the best Q-value of the next decision.
        If the game is over there is no next decision, so the target is just the reward.
        '''
        target = reward
        if not done:
            next_actions = next_decision_actions(action, next_observation)
            target += self.settings.gamma * max(
                self.q_value(next_observation, next_action) for next_action in next_actions
            )
        current = self.q_value(observation, action)
        self.q_table[(observation, action)] = current + self.settings.learning_rate * (
            target - current
        )

    def update(self) -> None:
        '''
        Lowers the exploration rate at the end of each game. Learning itself already happened
        in store_experience.
        '''
        self.epsilon = decay_epsilon(
            self.epsilon, self.settings.epsilon_decay, self.settings.epsilon_min
        )

    def choose(self, observation: Observation, legal_actions: tuple[Action, ...]) -> Action:
        '''
        Returns an epsilon-greedy choice among legal_actions using the Q-table.
        '''
        return choose_epsilon_greedy(
            legal_actions,
            lambda action: self.q_value(observation, action),
            self.epsilon,
            self.rng,
        )

    def q_value(self, observation: Observation, action: Action) -> float:
        '''
        Returns the stored Q-value, or 0 for a pair the agent hasn't seen.
        '''
        return self.q_table.get((observation, action), 0.0)

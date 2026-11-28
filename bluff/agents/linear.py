'''
Linear Q-learning, the feature-based learning agent (rebuilt from v1 of the project).

Each action has its own weight for each feature, and an action's Q-value is the weighted sum of
the features. Because similar situations have similar features, the agent can generalize to
situations it hasn't seen, unlike the tabular agent.

The features are the observation numbers scaled to roughly 0 to 1, plus a constant bias of 1.

Contents, in order
- LinearQSettings, the agent's settings and defaults
- LinearQAgent
- make_features, which turns an observation into the feature list
'''

import random
from dataclasses import dataclass

from bluff.agents.base import Agent
from bluff.agents.q_learning import choose_epsilon_greedy, decay_epsilon, next_decision_actions
from bluff.game.actions import Action
from bluff.game.observation import Observation

FEATURE_SCALES = (15.0, 10.0, 15.0, 10.0, 1.0, 1.0, 5.0, 10.0)  # matches Observation.to_vector
NUM_FEATURES = len(FEATURE_SCALES) + 1  # plus the bias


@dataclass(frozen=True)
class LinearQSettings:
    '''
    Settings for LinearQAgent.

    learning_rate is the step size for each weight update.
    gamma is how much future rewards count compared to immediate ones.
    epsilon is the starting chance of a random action. It's multiplied by epsilon_decay after
    every game and never goes below epsilon_min.
    '''

    learning_rate: float = 0.01
    gamma: float = 0.9
    epsilon: float = 1.0
    epsilon_decay: float = 0.99
    epsilon_min: float = 0.05


class LinearQAgent(Agent):
    '''
    Learns one weight per feature per action, updating after every transition.
    '''

    def __init__(
        self,
        settings: LinearQSettings | None = None,
        seed: int | None = None,
        initial_weights: dict[Action, list[float]] | None = None,
    ) -> None:
        '''
        Creates the agent. Weights start at 0 unless initial_weights is given, which has one
        list of NUM_FEATURES weights per action.
        seed makes its random choices repeatable.
        '''
        self.settings = settings if settings is not None else LinearQSettings()
        self.rng = random.Random(seed)
        self.epsilon = self.settings.epsilon
        if initial_weights is None:
            initial_weights = {action: [0.0] * NUM_FEATURES for action in Action}
        self.weights = {action: list(weights) for action, weights in initial_weights.items()}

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
        Moves the action's weights toward the Q-learning target right away.

        The target is the reward plus gamma times the best Q-value of the next decision, or just
        the reward if the game is over. Each weight moves by learning_rate times the error times
        its feature, so weights for features that were 0 don't change.
        '''
        target = reward
        if not done:
            next_actions = next_decision_actions(action, next_observation)
            target += self.settings.gamma * max(
                self.q_value(next_observation, next_action) for next_action in next_actions
            )
        features = make_features(observation)
        error = target - self.q_value(observation, action)
        action_weights = self.weights[action]
        for i, feature in enumerate(features):
            action_weights[i] += self.settings.learning_rate * error * feature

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
        Returns an epsilon-greedy choice among legal_actions using the current weights.
        '''
        return choose_epsilon_greedy(
            legal_actions,
            lambda action: self.q_value(observation, action),
            self.epsilon,
            self.rng,
        )

    def q_value(self, observation: Observation, action: Action) -> float:
        '''
        Returns the weighted sum of the observation's features for the given action.
        '''
        features = make_features(observation)
        return sum(weight * feature for weight, feature in zip(self.weights[action], features))


def make_features(observation: Observation) -> list[float]:
    '''
    Returns the bias (1.0) followed by the observation's numbers divided by FEATURE_SCALES.
    The scales use the default game settings, so most features land between 0 and 1.
    '''
    scaled = [value / scale for value, scale in zip(observation.to_vector(), FEATURE_SCALES)]
    return [1.0, *scaled]

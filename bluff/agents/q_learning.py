'''
Shared pieces for the agents that learn Q-values (tabular, linear and neural).

Contents, in order
- choose_epsilon_greedy picks an action, usually the best one and sometimes a random one
- next_decision_actions says which actions can follow a transition, for the Q-learning target
- action_mask turns a set of actions into True/False flags for neural agents
- decay_epsilon lowers the exploration rate after each game
'''

import random
from collections.abc import Callable

from bluff.game.actions import PLAY_ACTIONS, Action
from bluff.game.observation import Observation


def choose_epsilon_greedy(
    legal_actions: tuple[Action, ...],
    q_value: Callable[[Action], float],
    epsilon: float,
    rng: random.Random,
) -> Action:
    '''
    With probability epsilon returns a random legal action. Otherwise returns the legal action
    with the highest Q-value, picking at random between actions that tie.
    q_value is a function that returns the agent's Q-value for an action in the current state.
    '''
    if rng.random() < epsilon:
        return rng.choice(legal_actions)
    q_values = {action: q_value(action) for action in legal_actions}
    best_value = max(q_values.values())
    best_actions = [action for action, value in q_values.items() if value == best_value]
    return rng.choice(best_actions)


def next_decision_actions(action: Action, next_observation: Observation) -> tuple[Action, ...]:
    '''
    Returns the legal actions for the agent's next decision after taking action.

    Decisions alternate within a turn. A call is followed by a play, and a play is followed by
    a call on the agent's next turn. The Q-learning target only looks at Q-values of the actions
    that can actually come next, so call and play values never get mixed up.
    '''
    if action in PLAY_ACTIONS:
        return next_observation.legal_call_actions()
    return next_observation.legal_play_actions()


def action_mask(actions: tuple[Action, ...]) -> list[bool]:
    '''
    Returns one True or False per action (in Action order), True for the actions given.
    Neural agents use it to ignore the outputs for actions that can't be taken.
    '''
    return [action in actions for action in Action]


def decay_epsilon(epsilon: float, epsilon_decay: float, epsilon_min: float) -> float:
    '''
    Returns the exploration rate for the next game, multiplied by epsilon_decay but never
    below epsilon_min.
    '''
    return max(epsilon_min, epsilon * epsilon_decay)

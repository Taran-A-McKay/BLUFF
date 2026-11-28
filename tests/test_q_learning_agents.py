'''
Tests for the tabular, linear and static agents (including the frozen network).

Checks the Q-learning update on a single transition, that static agents never change, and that
a learning agent actually gets better against an opponent it can exploit.

Run with pytest from the project folder.
'''

import torch

from bluff.agents.linear import LinearQAgent, LinearQSettings
from bluff.agents.q_learning import next_decision_actions
from bluff.agents.simple import FairAgent, RandomAgent
from bluff.agents.static import FrozenNNAgent, StaticLinearAgent
from bluff.agents.tabular import TabularQAgent, TabularQSettings
from bluff.game.actions import Action
from bluff.game.environment import GameEnvironment
from bluff.game.observation import Observation

BEFORE_PLAY = Observation(0, 4, 0, 4, False, own_pairs=1, own_singles=2)
AFTER_CALL = Observation(1, 2, 0, 4, False, own_pairs=0, own_singles=2)


def test_tabular_update_moves_toward_target() -> None:
    '''
    With a Q-table of zeros, one update moves Q(s, a) to learning_rate times the reward.
    '''
    agent = TabularQAgent(TabularQSettings(learning_rate=0.5, gamma=0.9))
    agent.store_experience(BEFORE_PLAY, Action.PAIR, 2.0, AFTER_CALL, False)
    assert agent.q_value(BEFORE_PLAY, Action.PAIR) == 1.0


def test_target_only_uses_next_decision_actions() -> None:
    '''
    After a play the next decision is a call, and after a call the next decision is a play.
    '''
    after_two_card_play = Observation(0, 4, 0, 2, True, own_pairs=1, own_singles=2)
    assert next_decision_actions(Action.PAIR, after_two_card_play) == (Action.CALL, Action.NO_CALL)
    assert next_decision_actions(Action.CALL, BEFORE_PLAY) == (
        Action.PAIR,
        Action.SINGLE,
        Action.BLUFF,
    )


def test_linear_update_only_changes_the_chosen_action() -> None:
    '''
    A linear update changes the weights of the action taken and leaves the others alone.
    '''
    agent = LinearQAgent(LinearQSettings(learning_rate=0.1))
    agent.store_experience(BEFORE_PLAY, Action.PAIR, 1.0, AFTER_CALL, True)
    assert agent.q_value(BEFORE_PLAY, Action.PAIR) > 0.0
    assert agent.q_value(BEFORE_PLAY, Action.BLUFF) == 0.0


def test_static_agent_never_changes() -> None:
    '''
    A static agent has the same weights after 50 games, and the same seed gives the same agent.
    '''
    agent = StaticLinearAgent(seed=3)
    weights_before = {action: list(weights) for action, weights in agent.weights.items()}
    GameEnvironment(agent, RandomAgent(seed=1), seed=0).play_episodes(50)
    assert agent.weights == weights_before
    assert StaticLinearAgent(seed=3).weights == weights_before


def test_learning_agents_get_better_against_fair_agent() -> None:
    '''
    FairAgent never calls, so bluffing against it is free. Both learning agents should win
    clearly more often by the end of training than at the start.
    '''
    for agent in (TabularQAgent(seed=0), LinearQAgent(seed=0)):
        results = GameEnvironment(agent, FairAgent(), seed=0).play_episodes(600)
        first_wins = sum(result.winner == 0 for result in results[:150])
        last_wins = sum(result.winner == 0 for result in results[-150:])
        assert last_wins > first_wins + 30


def test_frozen_network_never_changes_and_is_repeatable() -> None:
    '''
    A frozen network agent makes the same choices with the same seed, and its weights are
    unchanged after playing.
    '''
    agent = FrozenNNAgent(seed=2)
    weights_before = [p.clone() for p in agent.network.parameters()]
    GameEnvironment(agent, RandomAgent(seed=1), seed=0).play_episodes(20)
    assert all(torch.equal(b, a) for b, a in zip(weights_before, agent.network.parameters()))

    observation = Observation(3, 4, 5, 6, True, own_pairs=1, own_singles=2)
    twin = FrozenNNAgent(seed=2)
    assert agent.make_play_action(observation) == twin.make_play_action(observation)
    assert agent.make_call_action(observation) == twin.make_call_action(observation)

'''
Tests for the neural network agents.

Checks the network shapes, that training actually changes the network, that seeds make runs
repeatable, and that an agent gets better against an opponent it can exploit.

Run with pytest from the project folder.
'''

import torch

from bluff.agents.dqn import DQNAgent, DQNSettings, QNetwork
from bluff.agents.lstm import LSTMAgent, LSTMNetwork
from bluff.agents.recurrent import PADDING, RecurrentQSettings
from bluff.agents.rnn import RNNAgent, RNNNetwork
from bluff.agents.simple import FairAgent, RandomAgent
from bluff.game.actions import Action
from bluff.game.environment import GameEnvironment
from bluff.game.observation import OBSERVATION_SIZE, Observation


def test_q_network_has_one_output_per_action() -> None:
    '''
    A batch of 4 observations gives a (4, 5) block of Q-values.
    '''
    q_values = QNetwork(hidden_size=32)(torch.zeros(4, OBSERVATION_SIZE))
    assert q_values.shape == (4, len(Action))


def test_dqn_training_changes_the_network() -> None:
    '''
    After a few games of experience, one training step changes the network's weights.
    '''
    agent = DQNAgent(seed=0)
    GameEnvironment(agent, RandomAgent(seed=1), seed=0).play_episodes(3)
    weights_before = [p.clone() for p in agent.q_network.parameters()]
    agent.train_step()
    weights_after = list(agent.q_network.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(weights_before, weights_after))


def test_dqn_same_seed_gives_same_games() -> None:
    '''
    Two DQN agents with the same seed play exactly the same games.
    '''
    runs = []
    for _ in range(2):
        agent = DQNAgent(DQNSettings(updates_per_game=2), seed=5)
        results = GameEnvironment(agent, RandomAgent(seed=1), seed=0).play_episodes(20)
        runs.append([result.points for result in results])
    assert runs[0] == runs[1]


def test_dqn_gets_better_against_fair_agent() -> None:
    '''
    FairAgent never calls, so bluffing against it is free. The DQN should win clearly more
    often by the end of training than in its first, mostly random, games.
    '''
    agent = DQNAgent(seed=0)
    results = GameEnvironment(agent, FairAgent(), seed=0).play_episodes(300)
    first_wins = sum(result.winner == 0 for result in results[:30])
    last_wins = sum(result.winner == 0 for result in results[-30:])
    assert last_wins > first_wins
    assert last_wins >= 25


def test_recurrent_networks_have_one_output_per_action() -> None:
    '''
    A batch of 4 sequences of 10 observations gives a (4, 5) block of Q-values.
    '''
    for network in (RNNNetwork(hidden_size=16), LSTMNetwork(hidden_size=16)):
        q_values = network(torch.zeros(4, 10, OBSERVATION_SIZE))
        assert q_values.shape == (4, len(Action))


def test_recurrent_history_ends_with_current_observation() -> None:
    '''
    The sequence a decision is made from ends with that decision's observation, is padded at
    the start, and is exactly the sequence saved for training. A new game clears the history.
    '''
    agent = RNNAgent(RecurrentQSettings(sequence_length=3), seed=0)
    first = Observation(0, 4, 0, 4, False, own_pairs=1, own_singles=2)
    second = Observation(0, 2, 0, 4, True, own_pairs=0, own_singles=2)
    agent.make_play_action(first)
    action = agent.make_call_action(second)
    state = agent.last_sequences["call"]
    assert state == [PADDING, first.to_scaled_vector(), second.to_scaled_vector()]

    agent.store_experience(second, action, 0.0, first, False)
    assert agent.replay_buffer.transitions[-1].state == state
    agent.reset()
    assert agent.history == []


def test_recurrent_agents_get_better_against_fair_agent() -> None:
    '''
    Both recurrent agents should win clearly more often by the end of training against
    FairAgent than in their first, mostly random, games.
    '''
    for agent in (RNNAgent(seed=0), LSTMAgent(seed=0)):
        results = GameEnvironment(agent, FairAgent(), seed=0).play_episodes(400)
        first_wins = sum(result.winner == 0 for result in results[:40])
        last_wins = sum(result.winner == 0 for result in results[-40:])
        assert last_wins > first_wins
        assert last_wins >= 30

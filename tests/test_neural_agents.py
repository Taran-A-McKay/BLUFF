'''
Tests for the neural network agents.

Checks the network shapes, that training actually changes the network, that seeds make runs
repeatable, and that an agent gets better against an opponent it can exploit.

Run with pytest from the project folder.
'''

import torch

from bluff.agents.dqn import DQNAgent, DQNSettings, QNetwork
from bluff.agents.simple import FairAgent, RandomAgent
from bluff.game.actions import Action
from bluff.game.environment import GameEnvironment
from bluff.game.observation import OBSERVATION_SIZE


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

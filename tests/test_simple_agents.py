'''
Tests that the simple baseline agents play the strategies they describe.

Each agent plays many full games, which checks that it never picks an illegal action (the
game raises an error if it does). Then a few exact situations check each strategy.

Run with pytest from the project folder.
'''

from bluff.agents.simple import (
    AggressiveAgent,
    FairAgent,
    RandomAgent,
    SequentialBluffAgent,
    SneakyAgent,
    WaryAgent,
)
from bluff.game.actions import Action
from bluff.game.environment import GameEnvironment
from bluff.game.observation import Observation

MIXED_HAND_AFTER_PAIR = Observation(0, 4, 0, 4, True, own_pairs=1, own_singles=2)
PAIRS_ONLY_AFTER_SINGLE = Observation(0, 4, 0, 4, False, own_pairs=2, own_singles=0)


def test_every_agent_plays_full_games_legally() -> None:
    '''
    Every baseline agent can play 200 games against a random agent without an illegal action.
    '''
    agents = [
        FairAgent(),
        WaryAgent(),
        SneakyAgent(),
        AggressiveAgent(),
        SequentialBluffAgent(),
        RandomAgent(seed=1),
    ]
    for agent in agents:
        GameEnvironment(agent, RandomAgent(seed=2), seed=0).play_episodes(200)


def test_fair_agent_never_bluffs_or_calls() -> None:
    '''
    FairAgent plays its pair and lets a callable play go.
    '''
    agent = FairAgent()
    assert agent.make_play_action(MIXED_HAND_AFTER_PAIR) == Action.PAIR
    assert agent.make_call_action(MIXED_HAND_AFTER_PAIR) == Action.NO_CALL


def test_wary_agent_calls_but_never_bluffs() -> None:
    '''
    WaryAgent calls a two-card play but can't call a single, and plays honestly.
    '''
    agent = WaryAgent()
    assert agent.make_call_action(MIXED_HAND_AFTER_PAIR) == Action.CALL
    assert agent.make_call_action(PAIRS_ONLY_AFTER_SINGLE) == Action.NO_CALL
    assert agent.make_play_action(MIXED_HAND_AFTER_PAIR) == Action.PAIR


def test_sneaky_and_aggressive_agents_bluff_when_they_can() -> None:
    '''
    Both bluffing agents bluff with two singles and fall back to a pair without them.
    Only AggressiveAgent calls.
    '''
    for agent in (SneakyAgent(), AggressiveAgent()):
        assert agent.make_play_action(MIXED_HAND_AFTER_PAIR) == Action.BLUFF
        assert agent.make_play_action(PAIRS_ONLY_AFTER_SINGLE) == Action.PAIR
    assert SneakyAgent().make_call_action(MIXED_HAND_AFTER_PAIR) == Action.NO_CALL
    assert AggressiveAgent().make_call_action(MIXED_HAND_AFTER_PAIR) == Action.CALL


def test_sequential_agent_alternates_and_restarts() -> None:
    '''
    SequentialBluffAgent goes bluff, honest, bluff, and starts with a bluff again after reset.
    '''
    agent = SequentialBluffAgent()
    plays = [agent.make_play_action(MIXED_HAND_AFTER_PAIR) for _ in range(3)]
    assert plays == [Action.BLUFF, Action.PAIR, Action.BLUFF]
    agent.reset()
    assert agent.make_play_action(MIXED_HAND_AFTER_PAIR) == Action.BLUFF

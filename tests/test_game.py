'''
Tests that the game follows the rules of BLUFF.

The first tests set up one exact situation each (a caught bluff, a wrong call, an emptied hand).
The last tests play many full games between random agents and check that nothing breaks.

Run with pytest from the project folder.
'''

import random

from bluff.agents.base import Agent
from bluff.game.actions import Action
from bluff.game.environment import GameEnvironment
from bluff.game.observation import Observation
from bluff.game.results import EpisodeResult
from bluff.game.settings import GameSettings


class ScriptedAgent(Agent):
    '''
    Always makes the same call and the same play. Used to set up exact situations.
    '''

    def __init__(self, call: Action = Action.NO_CALL, play: Action = Action.SINGLE) -> None:
        '''
        Creates an agent that always chooses the given call and play.
        '''
        self.call = call
        self.play = play

    def make_call_action(self, observation: Observation) -> Action:
        '''
        Returns the scripted call when it is legal, otherwise NO_CALL.
        '''
        return self.call if self.call in observation.legal_call_actions() else Action.NO_CALL

    def make_play_action(self, observation: Observation) -> Action:
        '''
        Returns the scripted play.
        '''
        return self.play


class RandomTestAgent(Agent):
    '''
    Picks a random legal action every time. Used to play many full games.
    '''

    def __init__(self, seed: int) -> None:
        '''
        Creates the agent with its own random number generator.
        '''
        self.rng = random.Random(seed)

    def make_call_action(self, observation: Observation) -> Action:
        '''
        Returns a random legal call action.
        '''
        return self.rng.choice(observation.legal_call_actions())

    def make_play_action(self, observation: Observation) -> Action:
        '''
        Returns a random legal play action.
        '''
        return self.rng.choice(observation.legal_play_actions())


def make_table(bluffer: Agent, caller: Agent) -> GameEnvironment:
    '''
    Returns a fresh game where player 0 holds 2 pairs and 4 singles and player 1 holds 5 pairs.
    '''
    environment = GameEnvironment(bluffer, caller, GameSettings(), seed=0)
    environment._start_episode()
    environment.players[0].deal(pairs=2, singles=4)
    environment.players[1].deal(pairs=5, singles=0)
    return environment


def test_caught_bluff_moves_points_from_bluffer_to_caller() -> None:
    '''
    A bluff that gets called costs the bluffer and rewards the caller.
    '''
    environment = make_table(ScriptedAgent(play=Action.BLUFF), ScriptedAgent(call=Action.CALL))
    result = EpisodeResult()
    environment._make_play(0, result)
    environment._make_call(1, result)
    assert environment.players[0].points == -1
    assert environment.players[1].points == 1
    assert result.call_outcomes[1].true_positives == 1


def test_wrong_call_costs_only_the_caller() -> None:
    '''
    Calling a real pair costs the caller and leaves the player who played it alone.
    '''
    environment = make_table(ScriptedAgent(play=Action.PAIR), ScriptedAgent(call=Action.CALL))
    result = EpisodeResult()
    environment._make_play(0, result)
    environment._make_call(1, result)
    assert environment.players[0].points == 0
    assert environment.players[1].points == -1
    assert result.call_outcomes[1].false_positives == 1


def test_single_cannot_be_called() -> None:
    '''
    After a single, the only legal call action is NO_CALL.
    '''
    environment = make_table(ScriptedAgent(play=Action.SINGLE), ScriptedAgent(call=Action.CALL))
    environment._make_play(0, EpisodeResult())
    observation = environment._observe(1)
    assert not observation.can_call()
    assert observation.legal_call_actions() == (Action.NO_CALL,)


def test_emptying_hand_scores_and_deals_new_hand() -> None:
    '''
    Playing the last cards scores points_per_empty and deals a full new hand right away.
    '''
    environment = make_table(ScriptedAgent(play=Action.PAIR), ScriptedAgent())
    environment.players[0].deal(pairs=1, singles=0)
    environment._make_play(0, EpisodeResult())
    assert environment.players[0].points == 3
    assert environment.players[0].hand_size() == 10


def test_legal_play_actions_match_hand() -> None:
    '''
    Pairs need a pair, singles need a single and bluffs need two singles.
    '''
    only_pairs = Observation(0, 4, 0, 4, False, own_pairs=2, own_singles=0)
    one_single = Observation(0, 1, 0, 4, False, own_pairs=0, own_singles=1)
    mixed_hand = Observation(0, 4, 0, 4, False, own_pairs=1, own_singles=2)
    assert only_pairs.legal_play_actions() == (Action.PAIR,)
    assert one_single.legal_play_actions() == (Action.SINGLE,)
    assert mixed_hand.legal_play_actions() == (Action.PAIR, Action.SINGLE, Action.BLUFF)


def test_new_game_starts_with_nothing_to_call() -> None:
    '''
    The last play of one game must not carry over into the next, so the first player of a new
    game has nothing to call.
    '''
    environment = GameEnvironment(RandomTestAgent(1), RandomTestAgent(2), seed=1)
    environment.play_episode()
    environment._start_episode()
    assert environment.last_play is None
    assert not environment._observe(0).can_call()


def test_random_games_follow_the_limits() -> None:
    '''
    Many full games between random agents finish within the turn limit, end with a winner who
    actually has more points, and never error.
    '''
    settings = GameSettings()
    environment = GameEnvironment(RandomTestAgent(1), RandomTestAgent(2), settings, seed=0)
    for result in environment.play_episodes(500):
        assert 1 <= result.turns <= settings.turn_limit
        if result.winner is None:
            assert result.points[0] == result.points[1]
        else:
            assert result.points[result.winner] > result.points[1 - result.winner]


def test_same_seed_gives_same_games() -> None:
    '''
    Two runs with the same seeds produce exactly the same results.
    '''
    first = GameEnvironment(RandomTestAgent(1), RandomTestAgent(2), seed=7).play_episodes(50)
    second = GameEnvironment(RandomTestAgent(1), RandomTestAgent(2), seed=7).play_episodes(50)
    assert [result.points for result in first] == [result.points for result in second]


class RecordingAgent(RandomTestAgent):
    '''
    A random agent that also records every decision it makes and every transition it gets.
    '''

    def __init__(self, seed: int) -> None:
        '''
        Creates the agent with empty records.
        '''
        super().__init__(seed)
        self.decisions = 0
        self.transitions: list[tuple[Observation, Action, float, Observation, bool]] = []

    def make_call_action(self, observation: Observation) -> Action:
        '''
        Counts the decision and returns a random legal call action.
        '''
        self.decisions += 1
        return super().make_call_action(observation)

    def make_play_action(self, observation: Observation) -> Action:
        '''
        Counts the decision and returns a random legal play action.
        '''
        self.decisions += 1
        return super().make_play_action(observation)

    def store_experience(
        self,
        observation: Observation,
        action: Action,
        reward: float,
        next_observation: Observation,
        done: bool,
    ) -> None:
        '''
        Records the transition.
        '''
        self.transitions.append((observation, action, reward, next_observation, done))


def test_rewards_add_up_to_final_point_lead() -> None:
    '''
    Every decision gets exactly one transition, each one starts where the last one ended, only
    the last is marked done, and the rewards add up to the player's final point lead. That last
    part means no point change (including the opponent's plays) falls between transitions.
    '''
    settings = GameSettings(hand_reward_weight=0.0)
    for seed in range(20):
        agents = [RecordingAgent(seed), RecordingAgent(seed + 100)]
        environment = GameEnvironment(agents[0], agents[1], settings, seed=seed)
        result = environment.play_episode()
        for index, agent in enumerate(agents):
            assert len(agent.transitions) == agent.decisions
            for earlier, later in zip(agent.transitions, agent.transitions[1:]):
                assert earlier[3] == later[0]
            assert [t[4] for t in agent.transitions].count(True) == 1
            assert agent.transitions[-1][4]
            point_lead = result.points[index] - result.points[1 - index]
            assert sum(t[2] for t in agent.transitions) == point_lead


def test_win_reward_goes_to_the_last_transition() -> None:
    '''
    With win_reward set, the winner's last reward is that much higher and the loser's that much
    lower than without it.
    '''
    rewards = []
    for win_reward in (0.0, 10.0):
        agents = [RecordingAgent(1), RecordingAgent(2)]
        settings = GameSettings(win_reward=win_reward)
        result = GameEnvironment(agents[0], agents[1], settings, seed=3).play_episode()
        rewards.append([agent.transitions[-1][2] for agent in agents])
    assert result.winner is not None
    loser = 1 - result.winner
    assert rewards[1][result.winner] == rewards[0][result.winner] + 10.0
    assert rewards[1][loser] == rewards[0][loser] - 10.0

'''
The game loop for BLUFF.

GameEnvironment runs games between two agents. On each turn the current player first decides
whether to call the opponent's last play a bluff, then plays cards. A play's outcome is only
known once the opponent has made their call, so each play is held as pending until then.

After every decision the environment hands the agent a transition (what it saw, what it did,
the reward and what it saw next) so learning agents can learn from it.

Contents, in order
- GameEnvironment, with play_episodes and play_episode first and the turn steps after
- PendingPlay, a small record of a play that is waiting for the opponent's call
'''

import logging
import random
from dataclasses import dataclass

from bluff.agents.base import Agent
from bluff.game.actions import Action
from bluff.game.observation import Observation
from bluff.game.player import Player
from bluff.game.results import EpisodeResult
from bluff.game.settings import GameSettings

logger = logging.getLogger(__name__)


class GameEnvironment:
    '''
    Runs games of BLUFF between two agents and passes each agent its transitions.
    '''

    def __init__(
        self,
        agent1: Agent,
        agent2: Agent,
        settings: GameSettings | None = None,
        seed: int | None = None,
    ) -> None:
        '''
        Sets up a table for two agents.
        settings defaults to GameSettings(). seed makes the dealing and the choice of who goes
        first repeatable. It does not seed the agents, which have their own seeds.
        '''
        self.players = [Player(agent1), Player(agent2)]
        self.settings = settings if settings is not None else GameSettings()
        self.rng = random.Random(seed)
        self.pending_play: PendingPlay | None = None

    def play_episodes(self, num_episodes: int) -> list[EpisodeResult]:
        '''
        Plays num_episodes games in a row and returns the result of each one.
        '''
        return [self.play_episode() for _ in range(num_episodes)]

    def play_episode(self) -> EpisodeResult:
        '''
        Plays one full game, lets both agents train on it, and returns the result.

        The game ends when a player reaches points_to_win or after turn_limit turns.
        '''
        self._start_episode()
        result = EpisodeResult()
        current_player = self.rng.randint(0, 1)

        for turn in range(1, self.settings.turn_limit + 1):
            result.turns = turn
            game_over = self._take_turn(current_player, result)
            if game_over:
                break
            current_player = 1 - current_player
        else:
            self._store_final_play()  # turn limit reached, so the last play never gets a call

        for player in self.players:
            player.agent.update()

        result.points = (self.players[0].points, self.players[1].points)
        if result.points[0] > result.points[1]:
            result.winner = 0
        elif result.points[1] > result.points[0]:
            result.winner = 1
        logger.debug(f"game over, points = {result.points}, turns = {result.turns}")
        return result

    def _start_episode(self) -> None:
        '''
        Resets both players, deals new hands and clears anything left over from the last game.
        '''
        self.pending_play = None
        for player in self.players:
            player.reset()
            player.deal(*self._generate_hand())

    def _take_turn(self, current_player: int, result: EpisodeResult) -> bool:
        '''
        Runs one turn for current_player, which is a call decision (if there is a play to call)
        followed by a play. Returns whether the game is over.
        '''
        if self.pending_play is not None:
            game_over = self._make_call(current_player, result)
            if game_over:
                return True
        return self._make_play(current_player, result)

    def _make_call(self, current_player: int, result: EpisodeResult) -> bool:
        '''
        Asks current_player whether to call the opponent's pending play, settles the points,
        and gives both players their transitions. Returns whether the game is over.

        A correct call moves points_per_call points from the bluffer to the caller. A wrong
        call costs the caller points_per_call points.
        '''
        caller = self.players[current_player]
        opponent_index = 1 - current_player
        opponent = self.players[opponent_index]
        pending = self.pending_play
        assert pending is not None

        observation = self._observe(current_player)
        call = caller.agent.make_call_action(observation)
        if call not in observation.legal_call_actions():
            raise ValueError(f"agent chose illegal call action {call.name}")

        was_bluff = pending.action == Action.BLUFF
        if call == Action.CALL and was_bluff:
            caller.points += self.settings.points_per_call
            opponent.points -= self.settings.points_per_call
        elif call == Action.CALL:
            caller.points -= self.settings.points_per_call

        if observation.can_call():
            result.action_counts[current_player][call] += 1
            result.call_outcomes[current_player].record(call == Action.CALL, was_bluff)
        logger.debug(f"player {current_player} call = {call.name}, was bluff = {was_bluff}")

        game_over = self._is_game_over()
        next_observation = self._observe(current_player)
        caller.agent.store_experience(
            observation,
            call,
            self._calculate_reward(observation, next_observation),
            next_observation,
            game_over,
        )
        opponent_next_observation = self._observe(opponent_index)
        opponent.agent.store_experience(
            pending.observation,
            pending.action,
            self._calculate_reward(pending.observation, opponent_next_observation),
            opponent_next_observation,
            game_over,
        )
        self.pending_play = None
        return game_over

    def _make_play(self, current_player: int, result: EpisodeResult) -> bool:
        '''
        Asks current_player which cards to play, takes them out of their hand, and refills the
        hand if it is now empty. Returns whether the game is over.

        Points for emptying a hand are scored right away, before the opponent can call. This
        means bluffing with your last two cards always pays, since a caught bluff only loses
        points_per_call. This is kept on purpose, but could be changed in future so the points
        wait until the call is settled.
        '''
        player = self.players[current_player]
        observation = self._observe(current_player)
        play = player.agent.make_play_action(observation)
        if play not in observation.legal_play_actions():
            raise ValueError(f"agent chose illegal play action {play.name}")

        player.remove_cards(play)
        result.action_counts[current_player][play] += 1
        logger.debug(f"player {current_player} play = {play.name}, cards = {player.hand_size()}")

        if player.has_empty_hand():
            player.points += self.settings.points_per_empty  # scored before any call, see docstring
            player.deal(*self._generate_hand())

        self.pending_play = PendingPlay(current_player, observation, play)
        if self._is_game_over():
            self._store_final_play()
            return True
        return False

    def _store_final_play(self) -> None:
        '''
        Gives the player who made the last play of the game its final transition, since the
        game ended before the opponent could call it.
        '''
        if self.pending_play is None:
            return
        pending = self.pending_play
        player = self.players[pending.player_index]
        next_observation = self._observe(pending.player_index)
        player.agent.store_experience(
            pending.observation,
            pending.action,
            self._calculate_reward(pending.observation, next_observation),
            next_observation,
            True,
        )
        self.pending_play = None

    def _observe(self, player_index: int) -> Observation:
        '''
        Returns what the given player can see right now.
        '''
        player = self.players[player_index]
        opponent = self.players[1 - player_index]
        opponent_played_two = (
            self.pending_play is not None
            and self.pending_play.player_index != player_index
            and self.pending_play.action in (Action.PAIR, Action.BLUFF)
        )
        return Observation(
            own_points=player.points,
            own_hand_size=player.hand_size(),
            opponent_points=opponent.points,
            opponent_hand_size=opponent.hand_size(),
            opponent_played_two=opponent_played_two,
            own_pairs=player.pairs,
            own_singles=player.singles,
        )

    def _calculate_reward(self, observation: Observation, next_observation: Observation) -> float:
        '''
        Returns the reward for going from observation to next_observation.

        The main part is the change in point lead (points gained minus points the opponent
        gained). A small extra part rewards getting rid of cards, scaled by hand_reward_weight.
        Refilling an empty hand counts against this part, which offsets some of the
        points_per_empty bonus.
        '''
        own_gain = next_observation.own_points - observation.own_points
        opponent_gain = next_observation.opponent_points - observation.opponent_points
        cards_played = observation.own_hand_size - next_observation.own_hand_size
        hand_reward = cards_played / self.settings.hand_size
        return (own_gain - opponent_gain) + self.settings.hand_reward_weight * hand_reward

    def _generate_hand(self) -> tuple[int, int]:
        '''
        Deals a new hand of hand_size cards. Picks a random number of pairs and fills the rest
        with singles. Returns (pairs, singles).
        '''
        pairs = self.rng.randint(0, self.settings.hand_size // 2)
        singles = self.settings.hand_size - 2 * pairs
        return pairs, singles

    def _is_game_over(self) -> bool:
        '''
        Returns whether either player has reached points_to_win.
        '''
        return any(player.points >= self.settings.points_to_win for player in self.players)


@dataclass(frozen=True)
class PendingPlay:
    '''
    A play that has been made but not yet called or let go by the opponent.
    Holds who played it, what they saw when they played it, and what they played.
    '''

    player_index: int
    observation: Observation
    action: Action

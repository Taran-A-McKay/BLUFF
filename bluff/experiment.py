'''
Loading experiment configs and running them.

An experiment is a YAML file listing seeds, the number of games, any game rule changes and the
matchups to play. Each (matchup, seed) pair is one run, saved as a CSV with one row per game.
Runs that already have a CSV are skipped, so a stopped experiment picks up where it left off.

Config keys
- name, description (description is optional)
- seeds, a list of run seeds
- episodes, games per run
- game, changes to GameSettings (optional)
- learners and opponents, two lists of agent specs. Every learner plays every opponent.
- matchups, a list of {player1: spec, player2: spec} for specific pairings (optional)
- record_last_games, how many games at the end of each run have every decision recorded
  for the decision heatmaps (optional, default DEFAULT_RECORD_LAST_GAMES)
See bluff/agents/registry.py for what an agent spec looks like.

Saved files, in results/raw/<name>/
- config.yaml, a copy of the config that made the results
- <matchup>/seed_<n>.csv, one per run, with the columns listed in CSV_COLUMNS
- <matchup>/seed_<n>_decisions.json, decision counts from the recorded games (see
  decision_grids)

Contents, in order
- Matchup and ExperimentConfig
- load_config
- run_experiment, plus run_one which plays a single run
- decision_grids, which counts recorded decisions by situation
- helpers for slugs and CSV rows
'''

import csv
import json
import logging
import re
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import torch
import yaml

from bluff.agents.registry import agent_label, make_agent
from bluff.game.actions import Action
from bluff.game.environment import GameEnvironment
from bluff.game.results import DecisionRecord, EpisodeResult
from bluff.game.settings import GameSettings

logger = logging.getLogger(__name__)

CONFIG_KEYS = {
    "name", "description", "seeds", "episodes", "game", "learners", "opponents", "matchups",
    "record_last_games",
}
SPEC_KEYS = {"type", "settings", "seed", "label"}
PLAYER2_SEED_OFFSET = 1000  # so two learners of the same type don't start identical
DEFAULT_RECORD_LAST_GAMES = 200
LEAD_LIMIT = 6  # point leads beyond this are grouped with it in the decision grids
PLAYER_COLUMNS = (
    "points", "call", "no_call", "pair", "single", "bluff", "bluff_chances", "tp", "fp", "fn", "tn"
)
CSV_COLUMNS = (
    "episode",
    "winner",
    "first_player",
    "turns",
    *[f"p{player}_{column}" for player in (1, 2) for column in PLAYER_COLUMNS],
)


@dataclass(frozen=True)
class Matchup:
    '''
    Two agent specs that play each other. player1 is the agent being studied.
    '''

    player1: dict[str, Any]
    player2: dict[str, Any]

    def label(self) -> str:
        '''
        Returns a readable name like "LSTM vs Fair".
        '''
        return f"{agent_label(self.player1)} vs {agent_label(self.player2)}"

    def slug(self) -> str:
        '''
        Returns the label as a folder-safe name like "lstm_vs_fair".
        '''
        return slugify(self.label())


@dataclass(frozen=True)
class ExperimentConfig:
    '''
    Everything needed to run one experiment, as read from its YAML file.
    '''

    name: str
    seeds: list[int]
    episodes: int
    game: GameSettings
    matchups: list[Matchup]
    description: str = ""
    record_last_games: int = DEFAULT_RECORD_LAST_GAMES
    raw: dict[str, Any] = field(default_factory=dict)


def load_config(path: str | Path) -> ExperimentConfig:
    '''
    Reads an experiment's YAML file and checks it. Stops with a clear error for a misspelled
    or missing key, an unknown agent type, or an unknown setting, before anything runs.
    '''
    with open(path) as file:
        raw = yaml.safe_load(file)

    unknown = set(raw) - CONFIG_KEYS
    if unknown:
        raise ValueError(f"unknown config keys {sorted(unknown)}, allowed: {sorted(CONFIG_KEYS)}")
    for key in ("name", "seeds", "episodes"):
        if key not in raw:
            raise ValueError(f"config is missing {key!r}")

    game_overrides = raw.get("game") or {}
    known_game = {f.name for f in fields(GameSettings)}
    if set(game_overrides) - known_game:
        raise ValueError(f"unknown game settings {sorted(set(game_overrides) - known_game)}")

    matchups = [
        Matchup(learner, opponent)
        for learner in raw.get("learners", [])
        for opponent in raw.get("opponents", [])
    ]
    matchups += [Matchup(pair["player1"], pair["player2"]) for pair in raw.get("matchups", [])]
    if not matchups:
        raise ValueError("config has no matchups (give learners and opponents, or matchups)")
    for matchup in matchups:
        for spec in (matchup.player1, matchup.player2):
            if set(spec) - SPEC_KEYS:
                raise ValueError(f"unknown agent spec keys {sorted(set(spec) - SPEC_KEYS)}")
            make_agent(spec, run_seed=0)  # builds once to catch bad types or settings early

    return ExperimentConfig(
        name=raw["name"],
        seeds=list(raw["seeds"]),
        episodes=int(raw["episodes"]),
        game=GameSettings(**game_overrides),
        matchups=matchups,
        description=raw.get("description", ""),
        record_last_games=int(raw.get("record_last_games", DEFAULT_RECORD_LAST_GAMES)),
        raw=raw,
    )


def run_experiment(
    config: ExperimentConfig, config_path: str | Path, results_dir: Path, workers: int
) -> Path:
    '''
    Runs every (matchup, seed) pair that doesn't have a saved CSV yet, using workers processes
    at once. Copies the config next to the results and returns the experiment's folder.
    '''
    output_dir = results_dir / config.name
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, output_dir / "config.yaml")

    jobs = [
        (config, matchup, seed, output_dir / matchup.slug() / f"seed_{seed}.csv")
        for matchup in config.matchups
        for seed in config.seeds
    ]
    pending = [job for job in jobs if not job[3].exists()]
    print(f"{config.name}: {len(jobs)} runs, {len(jobs) - len(pending)} already done", flush=True)

    start = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, label in enumerate(pool.map(run_one, pending), start=1):
            minutes = (time.time() - start) / 60
            print(f"  [{done}/{len(pending)}] {label} ({minutes:.1f} min)", flush=True)
    return output_dir


def run_one(job: tuple[ExperimentConfig, Matchup, int, Path]) -> str:
    '''
    Plays one run (one matchup with one seed) and saves its games as a CSV, plus the decision
    counts from its last record_last_games games. Each run uses a single CPU thread so that
    several runs can share the machine. Returns a progress label.
    '''
    config, matchup, seed, path = job
    torch.set_num_threads(1)
    player1 = make_agent(matchup.player1, seed)
    player2 = make_agent(matchup.player2, seed + PLAYER2_SEED_OFFSET)
    environment = GameEnvironment(player1, player2, config.game, seed=seed)
    recorded_games = min(config.record_last_games, config.episodes)
    results = environment.play_episodes(config.episodes - recorded_games)
    environment.record_decisions = True
    recorded = environment.play_episodes(recorded_games)
    results += recorded

    path.parent.mkdir(parents=True, exist_ok=True)
    decisions = [record for result in recorded for record in result.decisions]
    grids = decision_grids(decisions, config.game.hand_size)
    with open(path.with_name(f"{path.stem}_decisions.json"), "w") as file:
        json.dump(grids, file)
    temporary_path = path.with_suffix(".tmp")
    with open(temporary_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_COLUMNS)
        for episode, result in enumerate(results, start=1):
            writer.writerow(result_row(episode, result))
    temporary_path.rename(path)  # only a finished run gets the real name
    return f"{matchup.label()}, seed {seed}"


def decision_grids(decisions: list[DecisionRecord], hand_size: int) -> dict[str, Any]:
    '''
    Counts decisions by situation, for the decision heatmaps. For each player there are two
    grids of counts, each with one row per hand size (0 to hand_size) and one column per point
    lead (-LEAD_LIMIT to LEAD_LIMIT, with bigger leads grouped into the end columns).

    bluff rows are the player's own hand size. chances counts plays where it could bluff and
    taken counts the bluffs. call rows are the opponent's hand size. chances counts the times
    it could call and taken counts the calls.
    '''
    columns = 2 * LEAD_LIMIT + 1
    grids = {
        player: {
            kind: {
                "chances": [[0] * columns for _ in range(hand_size + 1)],
                "taken": [[0] * columns for _ in range(hand_size + 1)],
            }
            for kind in ("bluff", "call")
        }
        for player in ("player1", "player2")
    }
    for record in decisions:
        observation = record.observation
        lead = observation.own_points - observation.opponent_points
        column = max(-LEAD_LIMIT, min(LEAD_LIMIT, lead)) + LEAD_LIMIT
        player = grids["player1" if record.player_index == 0 else "player2"]
        if record.action in (Action.CALL, Action.NO_CALL):
            grid, row, taken = player["call"], observation.opponent_hand_size, Action.CALL
        elif Action.BLUFF in observation.legal_play_actions():
            grid, row, taken = player["bluff"], observation.own_hand_size, Action.BLUFF
        else:
            continue
        row = min(row, hand_size)
        grid["chances"][row][column] += 1
        grid["taken"][row][column] += int(record.action == taken)
    return {"lead_limit": LEAD_LIMIT, "hand_size": hand_size, **grids}


def result_row(episode: int, result: EpisodeResult) -> list[int]:
    '''
    Turns one game's result into a CSV row. winner is 1 or 2 for the winning player, 0 for a
    tie, and first_player is 1 or 2 for whoever took the first turn.
    '''
    winner = 0 if result.winner is None else result.winner + 1
    row = [episode, winner, result.first_player + 1, result.turns]
    for player in (0, 1):
        counts = result.action_counts[player]
        outcomes = result.call_outcomes[player]
        row += [
            result.points[player],
            counts[Action.CALL],
            counts[Action.NO_CALL],
            counts[Action.PAIR],
            counts[Action.SINGLE],
            counts[Action.BLUFF],
            result.bluff_chances[player],
            outcomes.true_positives,
            outcomes.false_positives,
            outcomes.false_negatives,
            outcomes.true_negatives,
        ]
    return row


def slugify(text: str) -> str:
    '''
    Returns text in lowercase with anything that isn't a letter or digit turned into "_".
    '''
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")

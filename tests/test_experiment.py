'''
Tests for loading experiment configs and running them.

Checks that config mistakes are caught before anything runs, that a tiny experiment saves the
files the figures need, and that the saved decision counts agree with the per-game counts.

Run with pytest from the project folder.
'''

import json
from pathlib import Path

import pytest

from bluff.analysis.metrics import load_decisions, load_experiment
from bluff.experiment import CSV_COLUMNS, load_config, run_experiment

TINY_CONFIG = '''
name: tiny
seeds: [0, 1]
episodes: 30
record_last_games: 10
learners:
  - type: linear
opponents:
  - type: random
  - type: frozen_nn
    seed: 2
'''


def write_config(folder: Path, text: str) -> Path:
    '''
    Writes a config file into folder and returns its path.
    '''
    path = folder / "config.yaml"
    path.write_text(text)
    return path


def test_config_mistakes_are_caught(tmp_path: Path) -> None:
    '''
    A misspelled key, an unknown agent type and an unknown setting each stop the load.
    '''
    mistakes = [
        TINY_CONFIG.replace("episodes", "episods"),
        TINY_CONFIG.replace("type: linear", "type: lienar"),
        TINY_CONFIG.replace("type: linear", "type: linear\n    settings: {learning_rat: 0.1}"),
    ]
    for text in mistakes:
        with pytest.raises(ValueError):
            load_config(write_config(tmp_path, text))


def test_tiny_experiment_saves_everything(tmp_path: Path) -> None:
    '''
    Every matchup and seed gets a CSV with one row per game and the expected columns, plus a
    decisions file. The recorded bluff chances match the per-game bluff_chances column.
    '''
    config_path = write_config(tmp_path, TINY_CONFIG)
    config = load_config(config_path)
    output = run_experiment(config, config_path, tmp_path / "raw", workers=1)

    runs = load_experiment(output)
    assert list(runs) == ["Linear vs Random", "Linear vs FrozenNN (seed 2)"]
    for label, seeds in runs.items():
        assert len(seeds) == 2
        assert tuple(seeds[0]) == CSV_COLUMNS
        assert len(seeds[0]["episode"]) == 30
        decisions = load_decisions(output, label)
        assert len(decisions) == 2
        recorded_chances = sum(map(sum, decisions[0]["player1"]["bluff"]["chances"]))
        assert recorded_chances == seeds[0]["p1_bluff_chances"][-10:].sum()


def test_finished_runs_are_skipped(tmp_path: Path) -> None:
    '''
    Running the same experiment again doesn't redo or change finished runs.
    '''
    config_path = write_config(tmp_path, TINY_CONFIG)
    config = load_config(config_path)
    output = run_experiment(config, config_path, tmp_path / "raw", workers=1)
    saved = sorted(output.rglob("seed_*.csv"))
    modified = [path.stat().st_mtime for path in saved]
    run_experiment(config, config_path, tmp_path / "raw", workers=1)
    assert [path.stat().st_mtime for path in saved] == modified
    assert json.loads(next(output.rglob("*_decisions.json")).read_text())["lead_limit"] == 6

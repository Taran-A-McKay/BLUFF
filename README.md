# BLUFF

**Can a learning agent figure out when to lie, and when its opponent is lying?**

BLUFF is a small two-player card game built around bluffing. This project trains five kinds of reinforcement learning agents to play it, from a simple Q-table up to recurrent neural networks, and looks at what strategies they discover against different opponents.

> **Draft.** The writing here is a placeholder and the figures come from a small test run (2 seeds, 600 games). Both will be replaced once the full experiments are done.

![Where each learner's strategy goes](results/figures/mini_baselines/strategy_map.png)

## The game

Each player holds a hand of cards made up of pairs and singles. On your turn you play one of three things.

- a **pair**, two matching cards
- a **single**, one card
- a **bluff**, two cards that don't match, played face down as if they were a pair

Your opponent only sees how many cards you played. After a two-card play they can **call bluff**. A correct call takes a point from the bluffer. A wrong call costs the caller a point. Emptying your hand scores 3 points and deals you a new hand. The first player to 15 points wins.

Bluffing gets rid of cards faster, but only if you don't get caught. So the best strategy depends entirely on who you're playing against.

## The agents

| Agent | What it is |
|---|---|
| **Tabular** | Q-learning with a table of every situation it has seen |
| **Linear** | Q-learning with a linear model over the game state |
| **DQN** | Deep Q-learning with a feedforward network |
| **RNN** | Deep Q-learning with a recurrent network that remembers recent turns |
| **LSTM** | Deep Q-learning with an LSTM network that remembers recent turns |

They learn against opponents that never change.

- **Simple opponents** that always or never bluff and always or never call (Fair, Wary, Sneaky, Aggressive), plus one that alternates between bluffing and playing honestly (SequentialBluff)
- **Complex opponents** that are randomly initialized networks that never learn (Frozen NN). They play a fixed but situation-dependent strategy that a learner can still figure out.

## Results

### Every learner finds the counter-strategy

Each learner starts out playing randomly and learns to beat each opponent. The deep Q-network learns fastest. The tabular agent is the slowest because it can't generalize from one situation to another.

![Win rate of each learner](results/figures/mini_baselines/win_rate.png)

![How fast each learner reaches 80% wins](results/figures/mini_baselines/learning_speed.png)

### Memory lets an agent read a pattern

SequentialBluff bluffs on every other two-card play. The feedforward DQN has no memory, so it calls everything. The LSTM learned to call mostly when the opponent's hand size says a bluff is due.

| DQN (no memory) | LSTM (memory) |
|---|---|
| ![DQN decisions](results/figures/mini_baselines/decisions_dqn.png) | ![LSTM decisions](results/figures/mini_baselines/decisions_lstm.png) |

Its calls get more accurate as it learns.

![How LSTM's calls turned out](results/figures/mini_baselines/confusion_lstm.png)

![How often a call catches a real bluff](results/figures/mini_baselines/call_precision.png)

## Running it

Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Run an experiment and draw its figures.

```bash
python experiments/run.py experiments/configs/mini_baselines.yaml --workers 4
python experiments/plot_baselines.py mini_baselines
```

Run the tests.

```bash
pytest
```

## Project layout

```
bluff/
  game/        the game rules, players and settings
  agents/      every agent, from fixed rules to neural networks
  analysis/    metrics and figures
  experiment.py  loading configs and running experiments
experiments/   one config per experiment, plus scripts to run and plot them
results/       saved figures
tests/         tests for the game, the agents and the experiment runner
original/      the two original Colab notebooks this project grew from
```

## History

This started as a course project in 2023 with tabular and feature-based Q-learning agents, then grew a year later into a comparison of neural network architectures. This repository rebuilds both versions as one project in PyTorch.

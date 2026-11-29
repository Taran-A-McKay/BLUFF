# BLUFF

**Can a learning agent figure out when to lie, and when its opponent is lying?**

BLUFF is a small two-player card game built around bluffing. This project trains five kinds of reinforcement learning agents to play it, from a simple Q-table up to recurrent neural networks, and looks at what strategies they discover against fixed opponents and against each other.

> **Draft.** The writing here is a placeholder and will be rewritten. The figures come from the full experiments.

![Where each learner's strategy goes](results/figures/1_fixed_strategies/strategy_map.png)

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

They learn against three kinds of opponents.

- **Simple opponents** that always or never bluff and always or never call (Fair, Wary, Sneaky, Aggressive), plus one that alternates between bluffing and playing honestly (SequentialBluff) and one that plays randomly
- **Complex opponents** that are randomly initialized networks that never learn (Frozen NN). They play a fixed but situation-dependent strategy that a learner can still figure out.
- **Each other**, where both players keep learning at the same time

## Results

Every result is averaged over 5 seeds (3 for the learner vs learner experiments).

### Every learner finds the counter-strategy

Against each simple opponent, every learner moves toward the strategy that beats it. It bluffs against Fair since Fair never calls, plays honestly against Wary since Wary always calls, and calls a lot against the opponents that bluff. The four neural and linear learners end up winning 91 to 100% of games against the simple opponents. The tabular agent is the slowest because it can't generalize from one situation to another.

![Final win rate against each fixed opponent](results/figures/1_fixed_strategies/final_win_rate.png)

![How fast each learner reaches 80% wins](results/figures/1_fixed_strategies/learning_speed.png)

### Neural networks handle complex opponents better

Against the frozen networks, the linear learner levels off at 87 to 94% while the DQN, RNN and LSTM reach 96 to 99%.

![Win rate against complex opponents](results/figures/3_complex_static/win_rate.png)

### Memory lets an agent read a pattern

SequentialBluff bluffs on every other two-card play, so a player who remembers the last few turns can tell when a bluff is due. The feedforward DQN has no memory, so it calls almost everything. Its calls catch a real bluff only 47% of the time. An LSTM that remembers just 1 decision does no better. With 3 decisions of memory it jumps to 69%, and with 10 or more it reaches 74%.

![Call precision against memory length](results/figures/2_memory/memory_summary.png)

The heatmaps show how. The DQN and the 1-step LSTM call at almost every hand size, while the LSTMs with longer memories mostly call only when the opponent's hand size says a bluff is due.

![When each learner calls against SequentialBluff](results/figures/2_memory/call_grids.png)

### Learners against learners

In a round robin tournament where both players keep learning for 5,000 games, the two learners with memory come out on top.

![Overall standings](results/figures/6_long_tournament/standings.png)

Some matchups never settle. Linear and DQN trade the lead back and forth for the whole run, an arms race where each one adapts to the other's latest strategy.

![Win rate in every matchup](results/figures/6_long_tournament/win_curves.png)

When two learners meet, the share of calls that catch a real bluff settles almost exactly at 1/3. That is the break-even point where calling neither wins nor loses on average, which is what you'd expect if each player bluffs just often enough to make the other indifferent about calling. The one exception is the tabular agent, whose bluffs stay predictable enough to catch more often.

![Call precision in every matchup](results/figures/6_long_tournament/call_precision.png)

When two LSTMs with different learning rates play each other, the slow learner (0.0001) loses to both faster ones, and the default (0.001) and fast (0.01) learners come out about even.

![LSTM learning rates against each other](results/figures/4_learning_rates/win_curves.png)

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
python experiments/run.py experiments/configs/1_fixed_strategies.yaml --workers 4
python experiments/plot_baselines.py 1_fixed_strategies
```

| Experiment | Config | Plot script |
|---|---|---|
| Learners vs simple opponents | `1_fixed_strategies.yaml` | `plot_baselines.py` |
| LSTM memory length | `2_memory.yaml` | `plot_memory.py` |
| Learners vs complex opponents | `3_complex_static.yaml` | `plot_baselines.py` |
| LSTM learning rates against each other | `4_learning_rates.yaml` | `plot_versus.py` |
| Tournament, 1,500 games | `5_tournament.yaml` | `plot_versus.py` |
| Tournament with self-play, 5,000 games | `6_long_tournament.yaml` | `plot_versus.py` |
| Quick test run | `mini_baselines.yaml` | `plot_baselines.py` |

Finished runs are skipped, so an interrupted experiment can be restarted with the same command. Figures are saved to `results/figures/<experiment>/`.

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
tests/         tests for the game, the agents, the experiment runner and the analysis
original/      the two original Colab notebooks this project grew from
```

## History

This started as a course project in 2023 with tabular and feature-based Q-learning agents, then grew a year later into a comparison of neural network architectures. This repository rebuilds both versions as one project in PyTorch.

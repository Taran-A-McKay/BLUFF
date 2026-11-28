# CLAUDE.md

Context for Claude working in this repo. Read this first.

## Who and why

This is Taran Allan's project. He's a cognitive science graduate (Carleton, 2025) applying to computational cognitive science / CS master's programs for Sept 2027.

This repo turns his strongest past project, "To Bluff or Not to Bluff", into one clean, well-documented GitHub project. Its first use is as the **code sample for his Mila supervision request** (Mila, Montreal; window closes Dec 1, 2026). It may also be linked from his CV, personal website and other applications. Reviewers will be ML professors skimming the repo, so clarity, structure and a strong README matter as much as the code.

## Where the code comes from

Both originals are Google Colab notebooks. Keep them untouched in `original/` for reference. The new project is built fresh from them.

1. **`original/Copy_of_USEFORREPORT.ipynb` (v1, Dec 2023).** First version, made with his friend and collaborator Suh. A two-player bluffing card game with tabular / feature-based Q-learning agents (`Agent`, `Player`, `two_player_game`, `get_state_action_features`, `reward_func`), plus stats and plotting (confusion matrices, win rates). Contains informal dev notes and some ChatGPT-sourced code.
2. **`original/COMP_4107_Project.ipynb` (v2, the following year, Taran alone, for the COMP 4107 neural networks course).** Builds on v1 by replacing the learning agents with neural networks.
   - Objectives (from the notebook): have a neural network learn to adapt competitive bluffing strategies to its opponent's play patterns; compare feedforward, simple RNN and LSTM architectures; study how hyperparameters (network and game design) affect performance and matchups.
   - Structure: `GameEnvironment` (game loop; actions are call / no_call and pair / single / bluff), `Player` (per-episode state, passes long-term info to agents), `Agent` ABC with `DQNAgent` (feedforward), `RNNAgent`, `LSTMAgent`, and baselines (`FairAgent`, `WaryAgent`, `SneakyAgent`, `AggresiveAgent`, `SequentialBluffAgent`, `FrozenNNAgent`, `RandomAgent`). Deep Q-learning with a replay buffer.
   - Includes demo matchups, an interactive Colab form section, and a large "OLD CODE" section (commented-out feedforward and PPO attempts).
   - Imports both TensorFlow/Keras and PyTorch. Worth settling on one framework.

**Credit:** Suh has told Taran he doesn't need to credit her, since he did most of the work and it's no longer related to her field. Ask Taran before adding any acknowledgement.

**Game rules:** don't guess them from the code. Ask Taran to explain the game, then check the code against his explanation.

## Goal

One single new project that merges v1 and v2 into a clean, runnable, well-organized codebase, moved from Colab to a normal Python project. What to keep, cut or add (e.g. whether the tabular Q-learning agent stays as a baseline, which framework, what experiments to show) is **Taran's call**. Propose options, don't decide.

A core part of the goal is **cleaning up the code so it's presentable**. Before the main cleanup, work with Taran to **define his code style** (naming, comments and docstrings, formatting, file and class organization, type hints, how experiments and configs are set up, and so on). Write it down in `STYLE.md` once agreed, then clean up the whole codebase consistently to that style. Ask Taran about each style choice. Don't impose a default (e.g. PEP 8 / Black) without his say, though it's fine to suggest one as a starting point.

Things that usually make a code sample strong: a clear README (what, why, how to run, key results with a figure or two), a sensible package layout, a `requirements.txt` / environment file, seeds for reproducibility, a single entry point or script per experiment, removal of dead code, docstrings where helpful.

## How Taran likes to work (important)

- Back-and-forth discussion, short turns. No info dumps.
- Check in and get confirmation before each next step. Don't over-assume or work too far ahead.
- Don't draft or produce something he didn't ask for. Ask his opinion before populating a list, plan or draft.
- When reviewing his writing, suggest targeted edits to his wording instead of rewriting it, and don't change too much at once. He wants to sound like himself, not generic or overly professional.
- In any prose written in his voice (e.g. the README), never use colons or semicolons, and no emojis.
- Feedback and suggestions should be the same whether there's 10 seconds or 10 years left. Don't cut corners because of a deadline.
- He's still getting comfortable with git. Explain git steps plainly when they come up.

## Wider context (for framing only)

Taran's research interest is how evolution and lifetime learning interact to shape the structure of minds (neuroevolution, the Baldwin effect, spatially embedded networks). BLUFF isn't that project, but it shows he can build and analyze learning agents (RL, DQN, recurrent architectures, opponent modelling). Don't force a connection in the README unless he wants one.

## Suggested first steps

1. Ask Taran to explain the game and what he's proudest of in each version.
2. Walk through both notebooks together and agree on scope.
3. Define Taran's code style together and save it as `STYLE.md`.
4. Agree on a repo layout, then migrate and clean up in small reviewed steps, following `STYLE.md`.

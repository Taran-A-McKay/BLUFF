# Code Style

This is the style the BLUFF codebase follows. Everything in the repo should match it, whether it was written by me or with help.

## Formatting

- Code is formatted with [Ruff](https://docs.astral.sh/ruff/) using 4-space indents and a line length of 100.
- Ruff's linter is also used to catch things like unused imports and unused variables.
- Run `ruff format .` and `ruff check .` before committing.

## Naming

- `snake_case` for functions, methods and variables
- `CapWords` for classes
- `UPPER_CASE` for constants
- Names are spelled out so a reader can follow them cold. Use `current_player`, `opponent` and `action_index` rather than `curr`, `opp` and `i_action`.
- Short names are fine where they are standard, like `i` in a loop.

## Docstrings

Every file, class and function gets a docstring. Docstrings go inside the thing they describe, as its first line, so editors and `help()` can see them. They're written plainly and say what the thing does, what goes in and what comes out.

Every file starts with a docstring that says what's in it and how it's organized.

```python
"""
Simple baseline agents that follow fixed rules and never learn.

Each agent always makes the same choice in the same situation. They are used as
opponents in the experiments to see how the learning agents adapt to them.

Classes, in order
- FairAgent never bluffs and never calls
- SneakyAgent bluffs whenever it can
- WaryAgent never bluffs and always calls
"""
```

Functions and classes follow the same idea.

```python
def make_call_action(self, full_state: torch.Tensor) -> str:
    """
    Decides whether to call the opponent's last play a bluff.
    full_state has shape (8,) and holds the public game state plus the player's own hand.
    Returns either "call" or "no_call".
    """
```

Type hints already show the types, so docstrings explain meaning and details like tensor shape instead.

## Type hints

Every function has type hints on its inputs and its return value.

## Comments

- `#` comments only ever go at the end of a line of code, never on their own line. That way it's always clear a comment is an explanation and not code meant to be switched back on.
- Comments explain why something is done when the code alone doesn't make it obvious.
- If an explanation is too long to fit at the end of the line, it goes in the docstring or gets shortened.
- No commented-out code. Old versions live in the git history.

```python
if can_bluff:  # needs two singles to pass them off as a pair
    valid_actions.append("bluff")
```

## Debug output

Debug output uses Python's `logging` module, never `print`. Each file gets its own logger, and messages are short "name = value" pairs.

```python
logger = logging.getLogger(__name__)

logger.debug(f"call action = {call_action}, opponent last play = {last_play}")
```

Debug output is off by default and turned on with the `--debug` flag. When it's on, every message comes out in the same format.

```
[DEBUG] bluff.game.environment | call action = call, opponent last play = bluff
```

`print` and the Rich terminal interface are only used for output meant for the user.

## Experiment settings

- Settings classes (`GameSettings` and one per agent type) define every setting, its type and its default.
- Each experiment has a YAML file in `experiments/configs/` with the values it uses, including the random seed.
- A small loader reads the YAML into the settings classes and stops with an error if a setting is misspelled or missing.
- Every run saves its config next to its results, so each figure can be traced back to exactly what made it.
- The interactive mode builds the same settings classes from the choices made in the interface.

## File organization

- One main idea per file. For example each neural agent has its own file.
- Every file follows the same order.
  1. Header docstring
  2. Imports
  3. Constants
  4. The main classes and functions, followed by their helpers

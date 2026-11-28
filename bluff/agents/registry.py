'''
Lets agents be created by name, so experiment configs can say "lstm" instead of importing classes.

An agent spec is a small dictionary, usually read from a YAML config.
- type is one of the names in AGENT_TYPES (required)
- settings changes the agent's default settings, like {learning_rate: 0.01} (optional)
- seed fixes the agent's own seed (optional). Fixed-strategy agents use it to pick which strategy
  they play, like frozen_nn with seed 2. Without it, the agent gets the run's seed.
- label is the name shown in results and figures (optional, defaults to a readable name)

Contents, in order
- AgentType, what the registry knows about one kind of agent
- AGENT_TYPES, every agent the configs can name
- make_agent and agent_label
'''

from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any

from bluff.agents.base import Agent
from bluff.agents.dqn import DQNAgent, DQNSettings
from bluff.agents.linear import LinearQAgent, LinearQSettings
from bluff.agents.lstm import LSTMAgent
from bluff.agents.recurrent import RecurrentQSettings
from bluff.agents.rnn import RNNAgent
from bluff.agents.simple import (
    AggressiveAgent,
    FairAgent,
    RandomAgent,
    SequentialBluffAgent,
    SneakyAgent,
    WaryAgent,
)
from bluff.agents.static import FrozenNNAgent, FrozenNNSettings, StaticLinearAgent
from bluff.agents.tabular import TabularQAgent, TabularQSettings


@dataclass(frozen=True)
class AgentType:
    '''
    How to build one kind of agent.

    build takes (settings or None, seed) and returns the agent. settings_class is the agent's
    settings class, or None if it has no settings. display_name is used in default labels.
    '''

    build: Callable[[Any, int | None], Agent]
    settings_class: type | None
    display_name: str


AGENT_TYPES: dict[str, AgentType] = {
    "fair": AgentType(lambda settings, seed: FairAgent(), None, "Fair"),
    "wary": AgentType(lambda settings, seed: WaryAgent(), None, "Wary"),
    "sneaky": AgentType(lambda settings, seed: SneakyAgent(), None, "Sneaky"),
    "aggressive": AgentType(lambda settings, seed: AggressiveAgent(), None, "Aggressive"),
    "sequential_bluff": AgentType(
        lambda settings, seed: SequentialBluffAgent(), None, "SequentialBluff"
    ),
    "random": AgentType(lambda settings, seed: RandomAgent(seed), None, "Random"),
    "static_linear": AgentType(
        lambda settings, seed: StaticLinearAgent(seed), None, "StaticLinear"
    ),
    "frozen_nn": AgentType(FrozenNNAgent, FrozenNNSettings, "FrozenNN"),
    "tabular": AgentType(TabularQAgent, TabularQSettings, "Tabular"),
    "linear": AgentType(LinearQAgent, LinearQSettings, "Linear"),
    "dqn": AgentType(DQNAgent, DQNSettings, "DQN"),
    "rnn": AgentType(RNNAgent, RecurrentQSettings, "RNN"),
    "lstm": AgentType(LSTMAgent, RecurrentQSettings, "LSTM"),
}


def make_agent(spec: dict[str, Any], run_seed: int) -> Agent:
    '''
    Builds the agent a spec describes. Uses the spec's own seed if it has one, otherwise
    run_seed. Stops with a clear error for an unknown type or setting name.
    '''
    agent_type = get_agent_type(spec)
    seed = spec.get("seed", run_seed)
    overrides = spec.get("settings", {})
    if agent_type.settings_class is None:
        if overrides:
            raise ValueError(f"agent type {spec['type']!r} has no settings to change")
        return agent_type.build(None, seed)
    known = {field.name for field in fields(agent_type.settings_class)}
    unknown = set(overrides) - known
    if unknown:
        raise ValueError(f"unknown settings for {spec['type']!r}: {sorted(unknown)}")
    return agent_type.build(agent_type.settings_class(**overrides), seed)


def agent_label(spec: dict[str, Any]) -> str:
    '''
    Returns the spec's label, or a readable default like "FrozenNN (seed 2)".
    '''
    if "label" in spec:
        return spec["label"]
    name = get_agent_type(spec).display_name
    if "seed" in spec:
        return f"{name} (seed {spec['seed']})"
    return name


def get_agent_type(spec: dict[str, Any]) -> AgentType:
    '''
    Returns the AgentType for the spec's type, or stops with the list of valid names.
    '''
    agent_type = spec.get("type")
    if agent_type not in AGENT_TYPES:
        raise ValueError(f"unknown agent type {agent_type!r}, choose from {sorted(AGENT_TYPES)}")
    return AGENT_TYPES[agent_type]

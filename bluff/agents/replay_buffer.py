'''
A replay buffer for the neural agents.

Neural agents don't learn from each transition the moment it happens. They save transitions
here and later train on random batches drawn from everything saved so far. Mixing old and new
transitions breaks up the strong links between back-to-back moves, which makes training steadier.

Contents, in order
- Transition, one saved step of experience
- ReplayBuffer
'''

import random
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Transition:
    '''
    One step of experience, ready for training.

    state and next_state are network inputs. For the feedforward DQN they are one scaled
    observation each. For the recurrent agents they are a short history of observations.
    next_legal_mask flags which actions the agent could take at its next decision.
    '''

    state: list
    action: int
    reward: float
    next_state: list
    next_legal_mask: list[bool]
    done: bool


class ReplayBuffer:
    '''
    Holds the most recent transitions up to a fixed capacity, dropping the oldest when full.
    '''

    def __init__(self, capacity: int) -> None:
        '''
        Creates an empty buffer that holds at most capacity transitions.
        '''
        self.transitions: deque[Transition] = deque(maxlen=capacity)

    def __len__(self) -> int:
        '''
        Returns the number of transitions currently stored.
        '''
        return len(self.transitions)

    def add(self, transition: Transition) -> None:
        '''
        Saves one transition.
        '''
        self.transitions.append(transition)

    def sample(self, batch_size: int, rng: random.Random) -> list[Transition]:
        '''
        Returns batch_size transitions picked at random without repeats.
        '''
        return rng.sample(self.transitions, batch_size)

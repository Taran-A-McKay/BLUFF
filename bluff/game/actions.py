'''
The five actions a player can take in BLUFF.

Each turn has two decisions. First the player decides whether to call the opponent's last play
a bluff (CALL or NO_CALL). Then they play cards (PAIR, SINGLE or BLUFF).

Each action's value is its index, which neural agents use as the position of its output.
'''

from enum import IntEnum


class Action(IntEnum):
    '''
    Every action in the game, numbered by its index.

    PAIR plays a real matching pair. SINGLE plays one card. BLUFF plays two unmatched singles
    while claiming they are a pair.
    '''

    CALL = 0
    NO_CALL = 1
    PAIR = 2
    SINGLE = 3
    BLUFF = 4


CALL_ACTIONS = (Action.CALL, Action.NO_CALL)
PLAY_ACTIONS = (Action.PAIR, Action.SINGLE, Action.BLUFF)

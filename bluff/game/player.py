'''
A player's seat at the table.

The Player class holds what belongs to one game, which is the hand and the score, and points to
the agent that makes the decisions. The agent keeps what it learns across games. The player is
reset at the start of every game.

Hands are abstract. A hand is just a count of pairs and a count of singles, with no ranks or suits.
'''

from bluff.agents.base import Agent
from bluff.game.actions import Action


class Player:
    '''
    One player in a game. Holds the hand and score and refers to the agent that decides.
    '''

    def __init__(self, agent: Agent) -> None:
        '''
        Creates a player with an empty hand and no points, controlled by the given agent.
        '''
        self.agent = agent
        self.pairs = 0
        self.singles = 0
        self.points = 0

    def reset(self) -> None:
        '''
        Clears the hand and score for a new game and tells the agent a new game is starting.
        '''
        self.pairs = 0
        self.singles = 0
        self.points = 0
        self.agent.reset()

    def deal(self, pairs: int, singles: int) -> None:
        '''
        Replaces the player's hand with a new one.
        '''
        self.pairs = pairs
        self.singles = singles

    def hand_size(self) -> int:
        '''
        Returns the number of cards in the player's hand.
        '''
        return 2 * self.pairs + self.singles

    def has_empty_hand(self) -> bool:
        '''
        Returns whether the player has no cards left.
        '''
        return self.hand_size() == 0

    def remove_cards(self, play: Action) -> None:
        '''
        Takes the cards for a play out of the player's hand.
        The play is assumed to be legal. A pair uses one pair, a single uses one single and a
        bluff uses two singles.
        '''
        if play == Action.PAIR:
            self.pairs -= 1
        elif play == Action.SINGLE:
            self.singles -= 1
        elif play == Action.BLUFF:
            self.singles -= 2
        else:
            raise ValueError(f"{play.name} is not a play action")

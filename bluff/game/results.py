'''
What gets recorded about each game, for the analysis and plots.

EpisodeResult is returned by GameEnvironment.play_episode. CallOutcomes counts how well one
player's call decisions went, as a confusion matrix.
'''

from dataclasses import dataclass, field

from bluff.game.actions import Action


@dataclass
class CallOutcomes:
    '''
    How one player's call decisions turned out, counted only when calling was allowed.

    true_positives are bluffs that were called. false_positives are real pairs that were called.
    false_negatives are bluffs that were let go. true_negatives are real pairs that were let go.
    '''

    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    true_negatives: int = 0

    def record(self, called: bool, was_bluff: bool) -> None:
        '''
        Adds one call decision to the counts.
        '''
        if called and was_bluff:
            self.true_positives += 1
        elif called:
            self.false_positives += 1
        elif was_bluff:
            self.false_negatives += 1
        else:
            self.true_negatives += 1


@dataclass
class EpisodeResult:
    '''
    The outcome of one game and a record of how both players played it.

    winner is 0 or 1 for the player with more points at the end, or None for a tie.
    action_counts has one dictionary per player counting how often each action was chosen.
    Call actions are only counted when calling was allowed, so forced NO_CALLs don't count.
    '''

    winner: int | None = None
    points: tuple[int, int] = (0, 0)
    turns: int = 0
    action_counts: list[dict[Action, int]] = field(
        default_factory=lambda: [dict.fromkeys(Action, 0), dict.fromkeys(Action, 0)]
    )
    call_outcomes: list[CallOutcomes] = field(
        default_factory=lambda: [CallOutcomes(), CallOutcomes()]
    )

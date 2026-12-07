"""States and the four fixed batting transitions used alongside the empirical branches."""
from dataclasses import dataclass
from numbers import Integral

LINEUP_SIZE=9


class ModelInputError(ValueError):
    """An input does not define the specified scoring model."""


class ProbabilityError(ModelInputError):
    """A hitter's probabilities are invalid or are not normalized."""


class NonAbsorbingLineupError(ModelInputError):
    """The batting order can never produce an out."""


class NumericalStabilityError(RuntimeError):
    """The deterministic solve did not meet its numerical validity checks."""


def _integer(value: object, name: str, lower: int, upper: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ModelInputError(f"{name} must be an integer in [{lower}, {upper}].")
    result = int(value)
    if not lower <= result <= upper:
        raise ModelInputError(f"{name} must be in [{lower}, {upper}], got {result}.")
    return result


@dataclass(frozen=True)
class State:
    outs: int
    bases: int
    next_batter: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "outs", _integer(self.outs, "outs", 0, 2))
        object.__setattr__(self, "bases", _integer(self.bases, "bases", 0, 7))
        object.__setattr__(self, "next_batter", _integer(self.next_batter, "next_batter", 0, 8))


@dataclass(frozen=True)
class Transition:
    """One plate appearance; terminal transitions have outs=3 and bases=0."""

    outs: int
    bases: int
    next_batter: int
    runs: int
    inning_ended: bool


def transition(state: State, event: str) -> Transition:
    """A walk or HBP forces runners. A triple or home run scores every incumbent."""
    j=(state.next_batter+1)%LINEUP_SIZE
    bases=state.bases
    if event in ('ubb','hbp'):
        # Only runners with an uninterrupted chain of occupied bases behind
        # them are forced. An unforced runner on second/third remains there.
        first, second, third = (bool(bases & bit) for bit in (1, 2, 4))
        runs = int(first and second and third)
        new_bases = 1
        if first or second:
            new_bases |= 2
        if third or (first and second):
            new_bases |= 4
        return Transition(state.outs, new_bases, j, runs, False)
    if event=='hr':
        return Transition(state.outs, 0, j, bases.bit_count() + 1, False)
    if event=='triple':
        return Transition(state.outs, 4, j, bases.bit_count(), False)
    raise ValueError(f"Expected a fixed batting outcome, received {event!r}")

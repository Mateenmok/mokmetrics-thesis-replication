"""Eight-event pooled empirical transition system for the initial Markov specification."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import fsum, isfinite
from numbers import Integral
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np

from .base import (
    ModelInputError, NonAbsorbingLineupError, NumericalStabilityError,
    ProbabilityError, State, transition,
)


M2_OUTCOME_NAMES = ("ubb", "hbp", "single", "double", "triple", "hr", "strikeout", "nonhit_nonK")
EMPIRICAL_EVENTS = ("single", "double", "strikeout", "nonhit_nonK")
FIXED_EVENTS = ("ubb", "hbp", "triple", "hr")
PROBABILITY_TOLERANCE = 1e-12
NUMERICAL_TOLERANCE = 1e-9


def _integer(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, Integral) or not low <= value <= high:
        raise ModelInputError(f"{name} must be an integer in [{low}, {high}].")
    return int(value)


def _probability(value, name):
    if isinstance(value, (bool, str, bytes)):
        raise ProbabilityError(f"{name} must be a finite numerical probability.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ProbabilityError(f"{name} must be a finite numerical probability.") from exc
    if not isfinite(result) or not 0 <= result <= 1:
        raise ProbabilityError(f"{name} must be finite and in [0,1].")
    return result


def _readonly(value):
    value.setflags(write=False)
    return value


@dataclass(frozen=True)
class M2Hitter:
    """Eight outcome frequencies in M2_OUTCOME_NAMES order.

    nonhit_nonK means (AB-H-SO+SF)/N, not a guaranteed out or pure contact
    statistic.  ROE, fielder's choices and eligible failed bunts can occur in
    this bucket.  Any actual-out behavior comes from its conditional kernel.
    """

    name: str
    probabilities: tuple[float, ...]

    def __post_init__(self):
        if not isinstance(self.name, str):
            raise ModelInputError("M2 hitter name must be a string.")
        try:
            supplied = tuple(self.probabilities)
        except TypeError as exc:
            raise ProbabilityError("Eight explicit M2 probabilities are required.") from exc
        if len(supplied) != 8:
            raise ProbabilityError("Eight explicit M2 probabilities are required.")
        p = tuple(_probability(v, n) for v,n in zip(supplied,M2_OUTCOME_NAMES))
        if abs(fsum(p)-1) > PROBABILITY_TOLERANCE:
            raise ProbabilityError("M2 probabilities do not sum to one within 1e-12.")
        object.__setattr__(self, "probabilities", p)

    @property
    def probability_sum(self):
        return fsum(self.probabilities)

    @property
    def nominal_nonhit_probability(self):
        return fsum(self.probabilities[6:])


@dataclass(frozen=True)
class JointBranch:
    """One joint final base/out state and legally credited runs for one PA."""

    probability: float
    outs_after: int
    bases_after: int
    runs: int

    def __post_init__(self):
        object.__setattr__(self, "probability", _probability(self.probability,"branch probability"))
        object.__setattr__(self, "outs_after", _integer(self.outs_after,"outs_after",0,3))
        object.__setattr__(self, "bases_after", _integer(self.bases_after,"bases_after",0,7))
        object.__setattr__(self, "runs", _integer(self.runs,"runs",0,4))


@dataclass(frozen=True)
class M2Kernel:
    """All 96 event/base/out empirical conditional distributions.

    Keys are (event_name, initial_outs, initial_base_mask).  All 24 initial
    base/out states are mandatory for each of single/double/strikeout/nonhit.
    The estimator must explicitly supply and document any pooled/fallback row.
    Missing rows never silently inherit an all-outs-interchangeable model.

    UBB, HBP, triple and HR retain baseline deterministic transitions.  Data
    validation, including force/third-out legality from source play details,
    is separate.  Aggregate branch counts alone cannot identify force plays.
    """

    empirical_rows: Mapping[tuple[str,int,int], Sequence[JointBranch]]
    label: str = "M2 joint empirical kernel"
    all_rows: Mapping[tuple[str,int,int], tuple[JointBranch,...]] = field(init=False,repr=False)
    transient_probabilities: np.ndarray = field(init=False,repr=False)
    terminal_probabilities: np.ndarray = field(init=False,repr=False)
    event_rewards: np.ndarray = field(init=False,repr=False)
    event_expected_outs: np.ndarray = field(init=False,repr=False)

    def __post_init__(self):
        if not isinstance(self.label,str) or not self.label:
            raise ModelInputError("A nonempty kernel label is required.")
        if not isinstance(self.empirical_rows,Mapping):
            raise ModelInputError("Empirical rows must be an explicit mapping.")
        required={(e,o,b) for e in EMPIRICAL_EVENTS for o in range(3) for b in range(8)}
        if set(self.empirical_rows) != required:
            missing=required-set(self.empirical_rows); extra=set(self.empirical_rows)-required
            raise ModelInputError(f"M2 kernel needs exactly96 empirical rows; missing={len(missing)}, extra={len(extra)}.")
        rows={}
        q=np.zeros((8,24,24)); terminal=np.zeros((8,24)); rewards=np.zeros((8,24)); outs_mean=np.zeros((8,24))
        copied={}
        for event_index,event in enumerate(M2_OUTCOME_NAMES):
            for o in range(3):
                for b in range(8):
                    key=(event,o,b)
                    if event in EMPIRICAL_EVENTS:
                        branches=tuple(self.empirical_rows[key])
                        copied[key]=branches
                    else:
                        result=transition(State(o,b,0),event)
                        branches=(JointBranch(1.0,result.outs,result.bases,result.runs),)
                    if not branches or not all(isinstance(v,JointBranch) for v in branches):
                        raise ModelInputError(f"{key} requires a nonempty sequence of JointBranch records.")
                    if abs(fsum(v.probability for v in branches)-1)>PROBABILITY_TOLERANCE:
                        raise ProbabilityError(f"Conditional branch probabilities for {key} do not sum to one.")
                    signatures=set()
                    for branch in branches:
                        signature=(branch.outs_after,branch.bases_after,branch.runs)
                        if signature in signatures:
                            raise ModelInputError(f"Duplicate joint outcome in {key}; aggregate it explicitly first.")
                        signatures.add(signature)
                        added=branch.outs_after-o
                        if added<0:
                            raise ModelInputError(f"Out count decreases in {key}.")
                        available=b.bit_count()+1
                        if branch.outs_after==3:
                            if branch.bases_after != 0:
                                raise ModelInputError(f"Terminal branch in {key} must clear bases.")
                            if branch.runs+added>available:
                                raise ModelInputError(f"Terminal runners/runs/outs exceed available participants in {key}.")
                            # Runs are SOURCE-CREDITED.  A legal timing play may
                            # score before a non-force third out.  Never zero it.
                        elif branch.bases_after.bit_count()+branch.runs+added != available:
                            raise ModelInputError(f"Nonterminal participant conservation fails in {key}.")
                        state=o*8+b
                        if branch.outs_after==3:
                            terminal[event_index,state]+=branch.probability
                        else:
                            q[event_index,state,branch.outs_after*8+branch.bases_after]+=branch.probability
                        rewards[event_index,state]+=branch.probability*branch.runs
                        outs_mean[event_index,state]+=branch.probability*added
                    rows[key]=branches
        object.__setattr__(self,"empirical_rows",MappingProxyType(copied))
        object.__setattr__(self,"all_rows",MappingProxyType(rows))
        object.__setattr__(self,"transient_probabilities",_readonly(q))
        object.__setattr__(self,"terminal_probabilities",_readonly(terminal))
        object.__setattr__(self,"event_rewards",_readonly(rewards))
        object.__setattr__(self,"event_expected_outs",_readonly(outs_mean))


@dataclass(frozen=True)
class M2InningSystem:
    Q: np.ndarray
    T: np.ndarray
    rewards: np.ndarray
    lineup: tuple[M2Hitter,...]
    kernel: M2Kernel
    probability_row_error: float


def build_m2_inning_system(lineup: Sequence[M2Hitter],kernel: M2Kernel) -> M2InningSystem:
    try:
        hitters=tuple(lineup)
    except TypeError as exc:
        raise ModelInputError("An M2 lineup must contain exactly nine M2Hitter records.") from exc
    if len(hitters)!=9 or not all(isinstance(h,M2Hitter) for h in hitters):
        raise ModelInputError("An M2 lineup must contain exactly nine M2Hitter records.")
    if not isinstance(kernel,M2Kernel):
        raise ModelInputError("An explicit validated joint M2Kernel is required.")
    p=np.asarray([h.probabilities for h in hitters])
    # s=24 base/out states; j=9 next hitters; d=24 possible next base/out states.
    mass=np.einsum('je,esd->sjd',p,kernel.transient_probabilities)
    terminal=np.einsum('je,es->sj',p,kernel.terminal_probabilities).reshape(216)
    rewards=np.einsum('je,es->sj',p,kernel.event_rewards).reshape(216)
    q=np.zeros((216,216));t=np.zeros((216,9))
    rows=np.arange(216);next_batter=(rows%9+1)%9
    flattened=mass.reshape((216,24))
    for destination in range(24):
        q[rows,destination*9+next_batter]=flattened[:,destination]
    t[rows,next_batter]=terminal
    error=float(np.max(abs(q.sum(axis=1)+t.sum(axis=1)-1)))
    if error>4*PROBABILITY_TOLERANCE:
        raise NumericalStabilityError("M2 transition probability rows fail normalization.")
    # Finite-state graph criterion: every transient state must be able to reach
    # a terminal edge.  This handles zero/multiple outs without assuming a
    # nominal OUT event necessarily records an out.
    reaches=terminal>0
    while True:
        expanded=reaches | np.any(q[:,reaches]>0,axis=1)
        if np.array_equal(expanded,reaches):break
        reaches=expanded
    if not np.all(reaches):
        raise NonAbsorbingLineupError(f"{int((~reaches).sum())} M2 transient states cannot reach an inning end.")
    return M2InningSystem(_readonly(q),_readonly(t),_readonly(rewards),hitters,kernel,error)

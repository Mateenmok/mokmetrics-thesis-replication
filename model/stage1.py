"""Exact M2 lineup scoring and eligible batting-turn exposure in complete innings.

The archived compiler supplies every baseball transition, run reward, and
terminal next-hitter label. The extension solves for expected state visits as
well as runs. The convention for bases is first=1, second=2, third=4.
"""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from math import fsum
from numbers import Integral
from pathlib import Path
import sys

import numpy as np

from .core import M2Hitter, M2Kernel, M2_OUTCOME_NAMES, build_m2_inning_system, JointBranch
from .base import NumericalStabilityError
from .paths import DATA
import csv

@lru_cache(maxsize=1)
def load_kernel():
    rows = {}
    with (DATA/'stage1_kernel.csv').open() as handle:
        for r in csv.DictReader(handle):
            key = r['event'], int(r['outs_before']), int(r['bases_before'])
            probability=float(r['probability'])
            assert abs(probability-int(r['count'])/int(r['cell_n']))<1e-14
            branch=JointBranch(probability,int(r['outs_after']),int(r['bases_after']),int(r['runs']))
            rows.setdefault(key,[]).append(branch)
    return M2Kernel(rows, label='2025 Retrosheet conditional movement')

@dataclass(frozen=True)
class HorizonResult:
    runs: float
    visits: np.ndarray  # slot, outs, base mask
    runs_by_slot: np.ndarray
    pa_by_slot: np.ndarray
    runs_by_event_slot: np.ndarray  # slot, event in M2_OUTCOME_NAMES order


def _hitters(probabilities):
    if len(probabilities) != 9:
        raise ValueError("Supply exactly nine M2 hitter probability vectors.")
    return tuple(
        M2Hitter(str(slot), tuple(vector))
        for slot, vector in enumerate(probabilities, start=1)
    )


def score_order(probabilities, kernel=None, horizons=(1, 8, 9), starting_slot=1):
    """Score a fixed order beginning with the one-based starting_slot.

    Returns {innings: HorizonResult}. 'PA' in these outputs is one modeled
    eligible batting turn; excluded actual events are not separately simulated.
    """
    hitters = _hitters(probabilities)
    if kernel is None:
        kernel = load_kernel()
    if isinstance(starting_slot, bool) or not isinstance(starting_slot, Integral) or not 1 <= starting_slot <= 9:
        raise ValueError("starting_slot must be an integer in 1 through 9.")
    horizons = tuple(horizons)
    if not horizons or any(isinstance(h, bool) or not isinstance(h, Integral) or h < 1 for h in horizons):
        raise ValueError("Supply one or more positive integer inning horizons.")
    requested = set(horizons)

    system = build_m2_inning_system(hitters, kernel)
    # Unit injections into zero-outs/bases-empty, one column per next hitter.
    starts = np.zeros((216, 9))
    starts[:9] = np.eye(9)
    coefficient = np.eye(216) - system.Q.T
    # Row i is the expected visits to ALL 216 states when slot i leads the half.
    visits_by_start = np.linalg.solve(coefficient, starts).T
    ends = visits_by_start @ system.T
    if (not np.isfinite(visits_by_start).all() or visits_by_start.min() < -1e-9
            or not np.allclose(ends.sum(axis=1), 1, atol=1e-9, rtol=0)
            or np.max(np.abs(coefficient @ visits_by_start.T - starts)) > 1e-9):
        raise NumericalStabilityError("Expected visit or next-hitter probabilities failed verification.")

    # No inning restart at slot 1: carry the third-out next-hitter distribution.
    lineup_start = np.eye(9)[starting_slot - 1]
    total_starts = np.zeros(9)
    event_probs = np.asarray([h.probabilities for h in hitters])
    results = {}
    for inning in range(1, max(requested) + 1):
        total_starts += lineup_start
        if inning in requested:
            state_visits = (total_starts @ visits_by_start).reshape(24, 9).T
            runs_by_event_slot = (state_visits @ kernel.event_rewards.T) * event_probs
            runs_by_slot = runs_by_event_slot.sum(axis=1)
            results[inning] = HorizonResult(
                float(runs_by_slot.sum()), state_visits.reshape(9, 3, 8),
                runs_by_slot, state_visits.sum(axis=1), runs_by_event_slot,
            )
        lineup_start = lineup_start @ ends
    return results


def score_order_blind(probabilities, kernel=None, horizons=(1, 8, 9)):
    """Compare the identical nine projected profiles under exchangeable PA draws.

    Equal player weight avoids feeding actual PA frequencies back into a
    benchmark. Using fsum keeps the result invariant to input order.
    """
    hitters = _hitters(probabilities)
    mean = tuple(
        fsum(h.probabilities[event] for h in hitters) / len(hitters)
        for event in range(len(M2_OUTCOME_NAMES))
    )
    return score_order([mean] * 9, kernel, horizons)

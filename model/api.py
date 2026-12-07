"""Public research API. Scores are expected team runs over complete offensive innings."""
import numpy as np
import pandas as pd

from .paths import DATA, ROOT
from .profiles import History, EVENTS
from .situational import Engine
from .stage1 import score_order
from .stealing import StealLaw
from .tilt import adjust


def load_rosters():
    """2026 starting nines from home games 1, 15, 30, 45, 60 and 75 of each team."""
    return pd.read_csv(ROOT / 'data/model/rosters.csv')


def baseline_probabilities():
    """The exposure-weighted mean of individual two-season, shrunken forecasts."""
    counts = pd.concat([pd.read_csv(DATA / f"counts_{y}.csv") for y in (2024, 2025)])
    exposure = counts.groupby("player_id")[EVENTS].sum().sum(axis=1)
    return np.average(History().probabilities(exposure.index, "equal_150"), axis=0, weights=exposure)


class FrozenModel:
    """Model 1.0 plus the paper's nested validation specifications."""
    def __init__(self):
        self.engine = Engine()
        self.history = History()
        self.law = StealLaw(2026)

    @staticmethod
    def batting_law(batting, variant="primary"):
        p = np.asarray(batting)
        if variant == "situational":
            return adjust(p, 2026)
        if variant in {"primary", "pooled", "model2", "model1"}:
            return np.broadcast_to(p[..., None, :], p.shape[:-1] + (24, 8))
        raise ValueError(f"Unknown model specification: {variant}")

    def rates(self, ids, groups, variant):
        return None if variant == "pooled" else self.law.probabilities(ids, groups, "individual_attempt")

    def score(self, batting, speed_groups, ids, innings=9, variant="primary"):
        if variant == "model1":
            return score_order(batting, horizons=(innings,))[innings].runs
        if variant == "model2":
            return self.engine.base.score(batting, speed_groups, horizon=innings, events=False)[0]
        return self.engine.score(self.batting_law(batting, variant), speed_groups,
                                 self.rates(ids, speed_groups, variant), innings)[0]

    def orientations(self, batting, speed_groups, ids, innings=9, variant="primary"):
        """Score the same circular order starting with each of the nine hitters, in input order."""
        if variant in {"model1", "model2"}:
            return np.array([self.score(np.roll(batting, -i, axis=0), np.roll(speed_groups, -i),
                                        np.roll(ids, -i), innings, variant) for i in range(9)])
        return self.engine.rotation(self.batting_law(batting, variant), speed_groups,
                                    self.rates(ids, speed_groups, variant), innings)

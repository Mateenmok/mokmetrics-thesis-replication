"""As-of-opening-day 2026 hitter event rates and Sprint Speed groups."""
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import DATA
EVENTS = ['UBB', 'HBP', '1B', '2B', '3B', 'HR', 'K', 'NH']
VARIANTS = {'one_150': (0., 150), 'equal_150': (1., 150), 'recent_150': (.5, 150),
            'one_300': (0., 300), 'recent_300': (.5, 300)}


class History:
    """Project hitters only from completed seasons. Missing speed uses pooled movement."""
    def __init__(self):
        old = pd.read_csv(DATA / 'counts_2024.csv').set_index('player_id')[EVENTS]
        last = pd.read_csv(DATA / 'counts_2025.csv').set_index('player_id')[EVENTS]
        self.league = last.sum().to_numpy(float) / last.to_numpy().sum()
        ids = old.index.union(last.index)
        self.player_index = dict(zip(ids, range(len(ids))))
        self.rates = {}
        for name, (weight, prior) in VARIANTS.items():
            alpha = (last.reindex(ids, fill_value=0).to_numpy() + weight * old.reindex(ids, fill_value=0).to_numpy()
                     + prior * self.league)
            self.rates[name] = np.vstack([alpha / alpha.sum(axis=1)[:, None], self.league])
        speeds = pd.read_csv(DATA / 'groups.csv').query('speed_year == 2025')
        self.speed_group = speeds.set_index('player_id')['group'].to_dict()

    def probabilities(self, ids, variant='one_150'):
        return self.rates[variant][[self.player_index.get(i, -1) for i in ids]]

    def groups(self, ids):
        return np.array([self.speed_group.get(i, -1) for i in ids], dtype=np.int32)

    def lineup(self, ids, variant='one_150'):
        ids = tuple(ids)
        return self.probabilities(ids, variant), self.groups(ids)

"""Compare regenerated sufficient statistics and fitted probabilities at full numerical precision."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from model.paths import ROOT

KEYS = {
    "stage1_kernel.csv": ["event","outs_before","bases_before","outs_after","bases_after","runs"],
    "batting_branches.csv":["event","outs","bases","group","d0","d1","d2","d3","outs_added","runs"],
    "standalone.csv":["year","state","next_state","family","d1","d2","d3","runs"],
    "counts_2024.csv":["player_id"],"counts_2025.csv":["player_id"],"groups.csv":["speed_year","player_id"],
    "decisions.csv.gz":["year","runner","state","decision"],"baseruns_events.csv":["year","event"],
    "baseruns_states.csv":["year","state"],"baseruns_totals.csv":["year"],
    "heldout_doubles.csv.gz":["game","outs","bases","group","scored"],
}


def check(path):
    target=ROOT/'data/model'
    for name,keys in KEYS.items():
        x=pd.read_csv(path/name).set_index(keys).sort_index()
        y=pd.read_csv(target/name).set_index(keys).sort_index()
        pd.testing.assert_frame_equal(x,y,check_dtype=False,atol=3e-14,rtol=1e-14)
        print(name,len(x))
    with np.load(path/'tilt.npz') as x, np.load(target/'tilt.npz') as y:
        for k in ('weights','tilt'):
            np.testing.assert_allclose(x[k],y[k],atol=1e-11,rtol=0)
    print("Situational probability tilt and weights match.")

if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('refit',type=Path,nargs='?',default=Path('build/refit'))
    check(parser.parse_args().refit)

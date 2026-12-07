"""Verify full permutation ledgers if available. The lightweight run skips this scan."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from analyses.lineups.orders import order_array, flat_index

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

def scan(folder, game=None):
    openings = pd.read_csv(DATA/"lineups/opening.csv")
    later = pd.read_csv(DATA/"lineups/later_order_ranges.csv")
    reference = pd.concat([openings,later]).set_index("game_pk")
    lineups = pd.read_csv(DATA/"model/rosters.csv").groupby("game_pk")
    if not reference.index.is_unique or set(reference.index) != set(lineups.groups):
        raise ValueError("The input ledgers and registered lineups must match one-to-one")
    orders = order_array()
    codes = orders.astype("int64") @ 9**np.arange(9,dtype="int64")
    if len(np.unique(codes)) != 362880 or not np.all(np.sort(orders, axis=1)==np.arange(9)):
        raise ValueError("The rotation map must contain each permutation exactly once")
    games = [game] if game else reference.index
    for key in games:
        x=np.load(folder/f"{key}.npy",mmap_mode="r",allow_pickle=False)
        if x.shape != (40320,9) or not np.isfinite(x).all():
            raise ValueError(f"{key}: expected a finite 40320 by 9 scoring array")
        r = reference.loc[key]
        ids = lineups.get_group(key).sort_values("slot").player_id.to_numpy()
        actual = x.flat[flat_index(np.searchsorted(np.sort(ids),ids))]
        expected = [r.actual_9,r.mean_9,r.best_9,r.worst_9,r.sd_162]
        np.testing.assert_allclose([actual,x.mean(),x.max(),x.min(),162*x.std()], expected, rtol=0,atol=1e-8)
        within = np.count_nonzero(162*(x.max()-x)<=1+1e-8)
        if within != r.within_one_count:
            raise ValueError(f"{key}: near-optimal count differs")
    print(f"Matched scoring summaries for {len(games):,} lineups and {len(games)*362880:,} order scores.")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--game",type=int)
    args=parser.parse_args()
    scan(args.folder,args.game)

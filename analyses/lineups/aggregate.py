"""Assemble manuscript summaries directly from user-regenerated scoring ledgers."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from model.api import load_rosters
from .reproduce import OUTPUT, decision_tables, strategy_table


def cohort(files, observed, expected, partial):
    if not files or (set(observed) != set(expected) and not partial):
        raise ValueError("The cohort is incomplete. Supply every roster, or use --partial for a subset.")
    if not set(observed).issubset(expected):
        raise ValueError("An unrecognized roster or team was found.")


def fixed(folder, out, partial):
    files = sorted(folder.glob("*_rules.csv"))
    frames = [pd.read_csv(file) for file in files]
    rosters = load_rosters().drop_duplicates("game_pk").set_index("game_pk")
    cohort(files, [int(file.name.split("_")[0]) for file in files], rosters.index, partial)
    rules = pd.concat(frames, ignore_index=True)
    results = [pd.read_csv(file.with_name(file.name.replace("_rules", "_summary"))) for file in files]
    summaries = pd.concat(results, ignore_index=True)
    summaries["home_game"] = summaries.game_pk.map(rosters.home_game)
    summaries.to_csv(out/"order_ranges.csv", index=False)
    strategy_table(rules).to_csv(out/"strategy_summary.csv", index=False)
    print(f"Summarized eight strategies and order ranges for {len(files)} regenerated ledgers.")


def posterior(folder, out, partial):
    files = sorted(folder.glob("*/evaluation.npz"))
    roster = load_rosters()
    cohort(files, [file.parent.name for file in files], roster.team.unique(), partial)
    scores, maxima, placements, teams = [], [], [], []
    methods = ["documented", "point_optimum", "expected_score", "downside"]
    for file in files:
        with np.load(file, allow_pickle=False) as run:
            team = str(run["team"])
            if team != file.parent.name or run["scores"].shape != (512, 4):
                raise ValueError("Policy decisions require all 512 evaluation draws for each selected club.")
            np.testing.assert_array_equal(run["methods"], methods)
            scores.append(run["scores"])
            maxima.append(run["maximum"])
            teams.append(team)
            costs = run["placement_costs"]
            if costs.shape != (512, 9, 9):
                raise ValueError("Each draw must include all 81 player-position constraints.")
            placements.append(pd.DataFrame(dict(team=team, player_id=np.repeat(run["ids"], 9),
                                 slot=np.tile(np.arange(1,10), 9), median_cost=np.median(costs, axis=0).ravel(),
                                 p_cost_within_one=np.mean(costs<=1+1e-8, axis=0).ravel())))
    policies, decisions = decision_tables(np.stack(scores), np.stack(maxima), teams, methods)
    policies.to_csv(out/"decision_results.csv", index=False)
    decisions.to_csv(out/"team_decisions.csv", index=False)
    pd.concat(placements, ignore_index=True).to_csv(out/"placement_posterior.csv", index=False)
    print(f"Summarized {512*len(teams)} paired policy evaluation draws.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["fixed","posterior"])
    cli.add_argument("--source", type=Path)
    cli.add_argument("--out", type=Path, default=OUTPUT/"regenerated")
    cli.add_argument("--partial", action="store_true", help="Produce a partial cohort for verification.")
    args = cli.parse_args()
    source = args.source or OUTPUT/("full" if args.mode=="fixed" else "posterior")
    args.out.mkdir(parents=True, exist_ok=True)
    (fixed if args.mode=="fixed" else posterior)(source, args.out, args.partial)

"""Reproduce the original Dodgers Stage 1 example in Chapter 4, including Eq. (4.2).

Source checkpoints: 2026-03-26 home opener, Stage 1 inputs/example_lock.json,
scoring/demo_orders.csv and scoring/demo_players.csv; published Ohtani branch equation.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from model.core import M2Hitter, build_m2_inning_system
from model.paths import DATA
from model.profiles import EVENTS, History
from model.stage1 import load_kernel, score_order


def reproduce():
    roster = pd.read_csv(DATA / "rosters.csv").query("team == 'LAD' and home_game == 1").sort_values("slot")
    assert roster.game_pk.unique().tolist() == [823974] and roster.slot.tolist() == list(range(1, 10))
    names = roster.name.tolist()
    assert [names[i] for i in (0, 1, 3, 8)] == ["Shohei Ohtani", "Kyle Tucker", "Freddie Freeman", "Miguel Rojas"]
    rates = History().probabilities(roster.player_id.tolist(), "one_150")
    kernel = load_kernel()

    # With Rojas on first and one out, Ohtani doubles; Rojas scores and Ohtani stays on second.
    hitters = [M2Hitter(name, tuple(p)) for name, p in zip(names, rates)]
    system = build_m2_inning_system(hitters, kernel)
    values = np.linalg.solve(np.eye(216) - system.Q, system.rewards)
    before = (8 + 1) * 9                # one out, first occupied, Ohtani due in slot one
    after = (8 + 2) * 9 + 1             # one out, second occupied, Tucker due in slot two
    row = pd.read_csv(DATA / "stage1_kernel.csv").query(
        "event == 'double' and outs_before == 1 and bases_before == 1 and "
        "outs_after == 1 and bases_after == 2 and runs == 1"
    ).iloc[0]
    p_double = rates[0, EVENTS.index("2B")]
    p_branch = p_double * row["count"] / row["cell_n"]
    contribution = p_branch * (row["runs"] + values[after])
    assert (row["count"], row["cell_n"]) == (141, 516)
    np.testing.assert_allclose(
        [p_double, values[after], contribution], [0.036717, 0.747783, 0.017536], atol=0.0000005, rtol=0
    )
    branch = dict(conditional_count=int(row["count"]), doubles_in_situation=int(row["cell_n"]),
                  p_double=p_double, p_joint=p_branch, immediate_runs=int(row["runs"]),
                  remaining_runs=values[after], weighted_runs=contribution,
                  all_branches_expected_runs=values[before])

    order = np.arange(9)
    swap = order.copy()
    swap[[0, 3]] = swap[[3, 0]]
    expected = {}
    exposure = {}
    number_on = np.array([mask.bit_count() for mask in range(8)])
    for label, arrangement in (("Ohtani first", order), ("Freeman first", swap)):
        run = score_order(rates[arrangement], kernel, horizons=(9,))[9]
        hr_runs = run.runs_by_event_slot[:, EVENTS.index("HR")].sum()
        expected[label] = dict(total=run.runs, home_runs=hr_runs, other_events=run.runs - hr_runs)
        exposure[label] = {
            names[index]: dict(turns=run.pa_by_slot[slot], inherited_runners=run.visits[slot].sum(axis=0) @ number_on)
            for slot, index in enumerate(arrangement) if index in (0, 3)
        }
    a, b = expected.values()
    change = {k: 162 * (b[k] - a[k]) for k in a}
    actual, swapped = exposure.values()
    player_changes = {name: {k: swapped[name][k] - v for k, v in data.items()}
                      for name, data in actual.items()}
    np.testing.assert_allclose(
        [player_changes[names[i]][metric] for i in (0, 3) for metric in ("turns", "inherited_runners")],
        [-0.341, 0.795, 0.339, -0.753], atol=0.0005, rtol=0,
    )
    np.testing.assert_allclose([a["total"], b["total"], a["home_runs"], b["home_runs"]],
                               [5.38795573075, 5.39037226759, 2.64197359302, 2.65628040509],
                               atol=6e-11, rtol=0)
    np.testing.assert_allclose([change["total"], change["home_runs"], change["other_events"]],
                               [0.39, 2.32, -1.93], atol=0.005, rtol=0)
    return dict(game_pk=823974, actual_order=names, prior_season=2025, prior_strength=150,
                ohtani_probabilities=dict(zip(EVENTS, rates[0])), scoring_double=branch,
                team_scoring_per_nine=expected, player_exposure_per_nine=exposure,
                freeman_first_minus_ohtani_first_exposure_per_nine=player_changes,
                freeman_first_minus_ohtani_first_per_162=change)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/ch4/stage1_illustration.json"))
    args = parser.parse_args()
    result = reproduce()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified Stage 1 branch and scoring decomposition: {args.out}")

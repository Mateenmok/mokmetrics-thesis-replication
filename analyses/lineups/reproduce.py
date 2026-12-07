"""Rebuild the formal paper's lineup summaries from compact, fitted-model outputs."""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "lineups"
OUTPUT = ROOT / "results" / "lineups"
TOL = 1e-8  # runs per 162 complete offensive games


def lower_decile(x):
    """Empirical mean over exactly the worst tenth, including the boundary fraction."""
    values = np.sort(x)
    count = 0.1 * len(values)
    i = int(count)
    return (values[:i].sum() + (count-i)*values[i]) / count


def decision_tables(scores, maximum, teams, methods):
    if scores.shape != (len(teams), 512, len(methods)) or maximum.shape != scores.shape[:2]:
        raise ValueError("Each team's four named policies require the same 512 draws.")
    rows = []
    for t, runs, best in zip(teams, scores, maximum):
        gains = 162*(runs-runs[:, [methods.index("documented")]])
        regret = 162*(best[:,None]-runs)
        if regret.min() < -TOL:
            raise ValueError("A reported search maximum is below a named order.")
        for j, policy in enumerate(methods):
            v = gains[:, j]
            lo, median, hi = np.quantile(v,[.025,.5,.975])
            rows.append(dict(team=t, method=policy, mean_gain_162=v.mean(), gain_median=median,
                             gain_lo95=lo, gain_hi95=hi, gain_lower_decile_mean=lower_decile(v),
                             prob_positive=np.mean(v>TOL), prob_within_one=np.mean(regret[:,j]<=1+TOL),
                             prob_wins=np.mean(regret[:,j]<=TOL)))
    decisions = pd.DataFrame(rows)
    eligible = decisions.query("method == 'expected_score'").copy()
    eligible["supported"] = (eligible.gain_median > 1) & (eligible.prob_positive >= .9)
    eligible = eligible.rename(columns={"gain_median":"median_gain_162"})
    return decisions, eligible


def strategy_table(x):
    by_game = x.pivot(index="game_pk",columns="strategy",values="score_9")
    assert by_game.shape[1] == 8 and by_game.notna().all().all()
    by_game["cohort"] = x.drop_duplicates("game_pk").set_index("game_pk").home_game.map(
        lambda n:"opening" if n==1 else "later")
    rows=[]
    for cohort, games in by_game.groupby("cohort"):
        for rule in x.strategy.unique():
            gain=162*(games[rule]-games.documented)
            loss=162*(games.exhaustive-games[rule])
            assert loss.min() >= -TOL
            rows.append(dict(cohort=cohort,strategy=rule,rosters=len(games),
                             gain_mean_162=gain.mean(),loss_mean_162=loss.mean(),
                             within_100=int((loss<=1+TOL).sum()),
                             pct_available_gain=100*gain.sum()/(loss+gain).sum()))
    return pd.DataFrame(rows)


def summarize(out):
    out.mkdir(exist_ok=True,parents=True)
    def read(name):
        return pd.read_csv(DATA/(name+".csv"),float_precision="round_trip")
    def write(frame,name):
        frame.to_csv(out/(name+".csv"),index=False,float_format="%.15g")
    pairs=read("swaps")
    assert len(pairs)==6480 and not pairs.duplicated(["game_pk","early_slot","late_slot"]).any()
    assert (pairs.groupby("game_pk").size()==36).all()
    x=pairs.swap_162
    sel=x.abs()>=1
    opposite=x*pairs.neutral_seven_swap_162<0
    family=read("profile_transport")
    np.testing.assert_equal(family[["game_pk","early_slot","late_slot"]].drop_duplicates().shape[0],2709)
    n_agents = len(family)
    swap_checks={"all_swaps":len(x),"above_one":int(sel.sum()),
                 "stronger_earlier_above_one":int(((x*pairs.quality_diff_162>0)&sel).sum()),
                 "opposing_material_preferences":int((opposite&sel&(pairs.neutral_seven_swap_162.abs()>=1)).sum()),
                 "profile_family_cases":n_agents,
                 "synthetic_direction":int((family.matched_synthetic_162*family.full_roster_162>0).sum()),
                 "real_pair_direction":int((family.real_pair_neutral7_162*family.full_roster_162>0).sum())}
    unc=read("swap_uncertainty")
    swap_checks.update(swap_interval_median_width=(unc.upper_975-unc.lower_025).median(),
                       swap_intervals_excluding_zero=int(((unc.upper_975<0)|(unc.lower_025>0)).sum()))
    op=read("opening")
    opening_checks={"opening_median_span":np.median(162*(op.best_9-op.worst_9)),
                    "opening_median_headroom":np.median(162*(op.best_9-op.actual_9)),
                    "opening_median_percentile":op.actual_midpercentile.median()}
    s=strategy_table(read("construction"))
    write(s,"strategy_summary")
    with np.load(DATA/"paired_scores.npz",allow_pickle=False) as z:
        policies,decisions=decision_tables(z["scores"],z["maximum"],z["teams"].tolist(),z["methods"].tolist())
    write(policies,"decision_results")
    write(decisions,"team_decisions")
    reserved=read("reserved_cells")
    m=reserved.selected_cost-reserved.exact_cost
    wrong=(reserved.selected_cost<=1+TOL)!=(reserved.exact_cost<=1+TOL)
    exposures=read("exposure_quality").pivot(index="team",columns="group",values="top3_quality_turns_9")
    p=read("placement_posterior").merge(read("neutral_quality"),on="player_id",validate="many_to_one")
    strong=p["quality_162"].eq(p.groupby("team")["quality_162"].transform("max"))
    roster=pd.read_csv(ROOT/"data/model/rosters.csv")
    groups=roster.groupby("game_pk")
    assert groups.ngroups==180 and groups.slot.nunique().eq(9).all() and groups.player_id.nunique().eq(9).all()
    assert len(set(groups.player_id.agg(lambda v:tuple(sorted(v)))))==179
    extra={"fixed_projection_orders":groups.ngroups*math.factorial(9),
           "top_three_extra_turns_162":162*(exposures.near-exposures.uniform).mean(),
           "draws_per_team":512,"supporting_teams":int(decisions.supported.sum()),
           "supporting_teams_95":int(((decisions.median_gain_162>1)&(decisions.prob_positive>=.95)).sum()),
           "flexible_slots":int((p.p_cost_within_one.ge(.8).groupby([p.team,p.slot]).sum()>=2).sum()),
           "strongest_median_ninth_cost":p.loc[(p.slot==9)&strong,"median_cost"].median(),
           "reserved_upper_error":read("reserved_orders").missing_gain_162.max(),
           "reserved_cell_p95_error":np.abs(m).quantile(.95),"reserved_cell_max_error":np.abs(m).max(),
           "reserved_false_costly":int((wrong & (m>0)).sum()),"reserved_false_affordable":int((wrong & (m<0)).sum())}
    values={**swap_checks,**opening_checks,**extra}
    checks={"all_swaps":6480,"above_one":2865,"stronger_earlier_above_one":2749,
            "opposing_material_preferences":6,"profile_family_cases":3236,
            "real_pair_direction":2792,"synthetic_direction":1625,
            "swap_intervals_excluding_zero":16,"supporting_teams":19,"supporting_teams_95":13,
            "flexible_slots":165,"reserved_false_costly":24,"reserved_false_affordable":0}
    for name,value in checks.items():
        assert values[name]==value,(name,values[name],value)
    for name,value,digits in [("opening_median_span",15.10,2),("opening_median_headroom",3.07,2),
                              ("swap_interval_median_width",5.54,2),("strongest_median_ninth_cost",5.17,2),
                              ("top_three_extra_turns_162",116,0),("reserved_cell_p95_error",.310,3)]:
        assert round(values[name],digits)==value,(name,values[name],value)
    points=policies.query("method=='point_optimum'")
    np.testing.assert_array_equal(np.round(100*points[["prob_positive","prob_within_one","prob_wins"]].mean(),1),
                                  [90.5,23.1,1.7])
    write(pd.DataFrame(values.items(),columns=["quantity","value"]),"checks")
    return values


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUTPUT)
    for name,value in summarize(parser.parse_args().out).items():
        print(f"{name}: {value:.8g}")

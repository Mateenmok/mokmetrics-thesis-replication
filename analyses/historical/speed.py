"""Direct standardization on common base/out/year strata with player-cluster intervals."""
from statistics import NormalDist
from collections import defaultdict
import numpy as np
import pandas as pd
STATE=["season","outs","base_mask"]
GROUP="quintile"
LABELS=["Slowest","Slower","Middle","Faster","Fastest"]
CRITICAL=NormalDist().inv_cdf(.975)
OUTCOMES={"score_from_first_double":("double_first","scored"),"score_from_second_single":("single_second","scored")}
def cluster_variance(observations, influence, clusters):
    sums = observations.assign(influence=influence).groupby(clusters).influence.sum()
    assert abs(sums.sum()) < 1e-9
    n = len(sums)
    assert n > 1
    return float(sums.pow(2).sum() * n / (n - 1))


def interval(estimate, variance):
    half = CRITICAL * np.sqrt(variance)
    return {"lo": estimate - half, "hi": estimate + half}


def one_comparison(frame, outcome, sample, period, min_n, tables):
    hit, response = OUTCOMES[outcome]
    cases = frame[frame.situation.eq(hit)]
    if period != "pooled":
        cases = cases[cases.season.eq(int(period))]
    matched = cases.dropna(subset=[GROUP]).copy()
    matched[GROUP] = matched[GROUP].astype(int)
    cell = matched.groupby([*STATE, GROUP])[response].agg(n="size", n_success="sum")
    ns = cell.n.unstack(GROUP, fill_value=0).reindex(columns=range(1, 6), fill_value=0)
    common = ns.min(axis=1) >= min_n
    mass = ns.sum(axis=1)
    weights = (mass[common] / mass[common].sum()).rename("weight")
    keys = dict(outcome=outcome, sample=sample, period=period)
    tables["coverage"].append(dict(**keys, all_n=len(cases), matched_n=len(matched),
                                    included_n=int(mass[common].sum()), unmatched_n=len(cases)-len(matched),
                                    omitted_n=int(mass[~common].sum()), cells=len(common),
                                    included_cells=int(common.sum()), minimum=min_n))
    if sample == "primary" and period == "pooled":
        for state, counts in ns.iterrows():
            tables["strata"].append(dict(outcome=outcome, **dict(zip(STATE, state)), included=bool(common[state]),
                                         weight=weights.get(state, 0), **{f"q{q}": counts[q] for q in counts.index}))
    cells = cell.join(weights, on=STATE, how="inner").reset_index()
    cells["p"] = cells.n_success / cells.n
    est = (cells.p * cells.weight).groupby(cells[GROUP]).sum()
    kept = matched.merge(cells[[*STATE, GROUP, "p", "n", "weight"]], on=[*STATE, GROUP], validate="many_to_one")
    assert len(kept) == mass[common].sum() and np.isclose(weights.sum(), 1)
    # Linearization conditional on the observed, common state mix and speed boundaries.
    kept["influence"] = kept.weight * (kept[response] - kept.p) / kept.n
    for q, group in kept.groupby(GROUP):
        cluster_var = cluster_variance(group, group.influence, "runner_id")
        tables["rates"].append(dict(**keys, quintile=q, label=LABELS[q-1], n=len(group),
                                     successes=int(group[response].sum()), runners=group.runner_id.nunique(),
                                     raw=group[response].mean(), adjusted=est[q], **interval(est[q], cluster_var),
                                     ))


def estimates(records):
    frame = pd.DataFrame(records)
    tables = defaultdict(list)
    for outcome in sorted(OUTCOMES, reverse=True):
        one_comparison(frame,outcome,"primary","pooled",5,tables)
    return [{k:v for k,v in row.items() if k in {"outcome","quintile","label","n","successes","runners","raw","adjusted","lo","hi"}} for row in tables["rates"]]

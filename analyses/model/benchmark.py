"""Order-invariant projected FanGraphs BaseRuns in a 27-physical-out environment."""
from pathlib import Path
import json
from itertools import permutations
import hashlib
from functools import lru_cache

import numpy as np
import pandas as pd

from model.api import FrozenModel, load_rosters
from model.paths import DATA
from model.stealing import STATES

EVENTS = ["UBB", "HBP", "1B", "2B", "3B", "HR", "K", "NH"]
RESIDUAL = ("SF", "FC", "GDP", "other_batting_out", "other_multi_out", "reaching_error")
EXCLUSIONS = ("SH", "IBB", "interference")
METRICS = ["sf", "gdp", "live", "bat_outs", "embedded_sb", "embedded_cs"]
RAW = ["pa", "h", "tb", "hr", "bb", "hbp", "ibb", "sb", "cs", "gdp", "sf", "sh"]
EVENT_COLUMNS = ["season", "inning", "complete_half", "is_pa", "event", "state_before",
                 "state_after", "sb_runner_ids", "cs_runner_ids", "runner1_after_base",
                 "runner2_after_base", "runner3_after_base", "game_pk", "half_inning"]


def formula(t):
    a = t.h + t.bb + t.hbp - 0.5*t.ibb - t.hr
    b = 1.1*(1.4*t.tb - 0.6*t.h - 3*t.hr + 0.1*(t.bb+t.hbp-t.ibb) + 0.9*(t.sb-t.cs-t.gdp))
    c = t.pa - t.bb - t.sf - t.sh - t.hbp - t.h + t.cs + t.gdp
    return pd.DataFrame({"a":a, "b":b, "c":c, "d":t.hr}, index=t.index)


def score(t):
    return t.a*t.b/(t.b+t.c)+t.d


def count_credits(series):
    return series.fillna("").astype(str).map(lambda v: len(v.split("|")) if v else 0)


def environment(ledger, out):
    t = pd.read_csv(ledger, usecols=EVENT_COLUMNS, dtype={"sb_runner_ids":str, "cs_runner_ids":str})
    t = t.loc[(t.inning <= 8) & (t.complete_half == 1) & t.season.eq(2025)].copy()
    t["out_count"] = t.state_after//8 - t.state_before//8
    t["sb"] = count_credits(t.sb_runner_ids)
    t["cs"] = count_credits(t.cs_runner_ids)
    t["type"] = t.event.replace({"uBB":"UBB", **dict.fromkeys(RESIDUAL,"NH")})
    batting = t.is_pa == 1
    assert set(t.loc[batting, "type"].unique()) == set(EVENTS+list(EXCLUSIONS))
    # A hitter left on base occupies a destination not occupied by an incumbent.
    occupied = np.array([int(i).bit_count() for i in range(8)])[t.state_after.to_numpy()%8]
    incumbents = np.column_stack([t[f"runner{b}_after_base"].between(1,3) for b in (1,2,3)]).sum(axis=1)
    t["live"] = occupied - incumbents
    assert t.loc[batting, "live"].isin([0,1]).all()
    assert (t.loc[~batting,"live"] == 0).all()
    t["bat_outs"] = t.out_count
    t["sf"] = (t.event == "SF").astype(int)
    t["gdp"] = (t.event == "GDP").astype(int)
    t["embedded_sb"], t["embedded_cs"] = t.sb, t.cs
    ent = []
    states = []
    counts = pd.read_csv(out / "decisions.csv.gz")
    for year, g in t.groupby("season"):
        bt = g[g.is_pa==1]
        st = g[g.is_pa==0]
        elig = bt[bt.type.isin(EVENTS)]
        by_type = bt.groupby("type")[METRICS].sum()
        freq = bt.groupby("type").size()
        for k in EVENTS + list(EXCLUSIONS):
            ent.append({"year":year, "event":k, "n":freq[k], **by_type.loc[k].astype(int)})
        reach = int(bt.live.sum())
        # Every prior eligible actor-state on the real event clock relates to an incumbent.
        hist = counts[counts.year==year].pivot_table(index="state",columns="decision",values="n",
                                                     aggfunc="sum",fill_value=0)
        by_state = g.groupby("state_before").size().reindex(STATES)
        np.testing.assert_array_equal(hist.sum(axis=1).to_numpy(), by_state.to_numpy())
        for state, r in hist.iterrows():
            states.append(dict(year=year, state=state, opportunities=int(r.sum()), supported_sb=int(r.s),
                               supported_cs=int(r.f), per_live_reach=r.sum()/reach))
        halves = g.groupby(["game_pk","inning","half_inning"]).out_count.sum()
        assert (halves==3).all()
        # Remaining runner actions include pickoffs and complex events. Count all legal physical
        # outs even when the official steal credit and physical out refer to different runners.
        canonical_sb = int(hist.s.sum())
        canonical_cs = int(hist.f.sum())
        d = dict(year=year, event="runner_only", n=len(st), bat_outs=st.out_count.sum(),
                 embedded_sb=st.sb.sum(), embedded_cs=st.cs.sum(), live=0, sf=0, gdp=0)
        ent.append(d)
        state_standalone = dict(year=year, all_live=reach, model_live=int(elig.live.sum()),
            all_physical_outs=int(g.out_count.sum()), eligible_batting=len(elig), noneligible_batting=len(bt)-len(elig),
            standalone_n=len(st), unsupported_standalone_outs=int(st.out_count.sum())-canonical_cs,
            unsupported_standalone_sb=int(st.sb.sum())-canonical_sb, unsupported_standalone_cs=int(st.cs.sum())-canonical_cs,
            half_innings=len(halves))
        for label, frame in [('events',pd.DataFrame(ent)), ('states',pd.DataFrame(states)), ('totals',pd.DataFrame([state_standalone]))]:
            frame.to_csv(out/f'baseruns_{label}.csv',index=False)


def profile_rows(players, env, opps, info, rates):
    event = env.set_index("event").loc[EVENTS]
    on_play = players[EVENTS].to_numpy() @ event[METRICS].div(event.n, axis=0).to_numpy()
    t = players.copy()
    t[METRICS] = on_play
    supported = np.einsum("s,nsk->nk",opps.set_index("state").loc[STATES,"per_live_reach"].to_numpy(),
                          rates[:,STATES,:])
    t["canonical_sb"] = t.live*supported[:,0]
    t["canonical_cs"] = t.live*supported[:,1]
    for name in ["sb","cs","outs"]:
        t["other_standalone_"+name] = t.live * info["unsupported_standalone_"+name]/info["all_live"]
    t["physical_outs"] = t.bat_outs + t.canonical_cs + t.other_standalone_outs
    t["sb"] = t.embedded_sb + t.canonical_sb + t.other_standalone_sb
    t["cs"] = t.embedded_cs + t.canonical_cs + t.other_standalone_cs
    t["pa"], t["ibb"], t["sh"] = 1., 0., 0.
    t["h"] = t[["1B","2B","3B","HR"]].sum(axis=1)
    t["tb"] = t["1B"] + 2*t["2B"] + 3*t["3B"] + 4*t.HR
    t["hr"], t["bb"], t["hbp"] = t.HR, t.UBB, t.HBP
    t[["a","b","c","d"]] = formula(t)
    return t



@lru_cache(maxsize=1)
def cycles():
    return np.asarray([(0,*x) for x in permutations(range(1,9))],dtype=int)


def evaluate(roster, model, all_orders=True):
    """Rebuild one projected point of Figure 4.1 from the same roster-seeded 512 cycles."""
    ids=roster.sort_values('slot').player_id.to_numpy()
    p,g=model.history.lineup(ids,'equal_150')
    env,states,info=[pd.read_csv(DATA/f'baseruns_{k}.csv') for k in ('events','states','totals')]
    players=pd.DataFrame(p,columns=EVENTS)
    frame=profile_rows(players,env,states,info.iloc[0],model.law.probabilities(ids,g,'pooled'))
    means=frame.mean()
    br=score(means)*27/means.physical_outs
    doc=model.score(p,g,ids)
    if not all_orders:return float(br),None,doc
    ids=np.sort(ids);p,g=model.history.lineup(ids,'equal_150');rates=model.law.probabilities(ids,g,'individual_attempt')
    salt=int.from_bytes(hashlib.sha256('|'.join(map(str,ids)).encode()).digest()[:8],'little')
    rng=np.random.default_rng(np.random.SeedSequence([972401,salt]))
    indices=np.sort(rng.choice(40320,size=512,replace=False))
    fixed=model.batting_law(p)
    scores=[model.engine.rotation(fixed[k],g[k],rates[k]).mean() for k in cycles()[indices]]
    return float(br),float(np.mean(scores)),doc

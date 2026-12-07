"""Controlled ability substitutions, state rewards, interactions and equal-OBP rearrangements."""
import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from model.paths import DATA as MODEL_DATA
from .full import DATA, OUTPUT, neutral, frozen, rotation

UNIT=np.eye(8)


def root(f,low,high):
    sign=f(low)
    if sign*f(high)>0: raise ValueError("The scoring contrast does not bracket a root.")
    for _ in range(38):
        mid=(low+high)/2
        if f(mid)*sign<=0: high=mid
        else: low=mid
    return (low+high)/2


def recipes(base):
    donors=np.r_[np.zeros(6),base[6:]/base[6:].sum()]
    bal=np.r_[base[:5]/base[:5].sum(),0.,-base[6:]/base[6:].sum()]
    return {"walk_for_K":.01*(UNIT[0]-UNIT[6]),"balanced_obp":.01*bal,
            "walk_obp":.01*(UNIT[0]-donors),"single_obp":.01*(UNIT[2]-donors),
            "walk_heavy":.02*(UNIT[0]-UNIT[2]),"single_heavy":.02*(UNIT[2]-UNIT[0]),
            "hr_for_single":.01*(UNIT[5]-UNIT[2]),"hr_for_double":.01*(UNIT[5]-UNIT[3]),
            "double_for_single":.01*(UNIT[3]-UNIT[2]),"triple_for_single":.001*(UNIT[4]-UNIT[2]),
            "other_nonhit_for_k":.01*(UNIT[7]-UNIT[6])}


def state_values(p,g,rates,out):
    base=p[0]; unit=recipes(base)
    # A completed batting action is forced for the comparison. Later innings are excluded.
    # A joint movement on that hit may include an immediate score and an out.
    batting=pd.read_csv(MODEL_DATA/"batting_branches.csv")
    cells=dict(tuple(batting.groupby(["outs","bases","event","group"])))
    events=["ubb","hbp","single","double","triple","hr","strikeout","nonhit_nonK"]
    bk=np.zeros((24,8,24));br=np.zeros((24,8))
    for s in range(24):
        o,m=divmod(s,8)
        for e,event in enumerate(events):
            q=cells.get((o,m,event,2),cells[(o,m,event,-1)])
            for row in q.itertuples():
                br[s,e]+=row.prob*row.runs
                if o+row.outs_added<3:
                    mask=sum(1<<(v-1) for v in (row.d0,row.d1,row.d2,row.d3) if 1<=v<=3)
                    bk[s,e,8*(o+row.outs_added)+mask]+=row.prob
    rk=np.zeros((24,24));rr=np.zeros(24);mass=np.zeros(24)
    for row in pd.read_csv(MODEL_DATA/"standalone.csv").query("year==2025").itertuples():
        s=row.state; o,m=divmod(s,8); dest=(row.d1,row.d2,row.d3); pi=row.probability
        if m in (1,2,5) and row.runs==0:
            j=int(m==2)
            if m!=5 or dest[2]==(3 if row.next_state<24 else -1):
                if row.family=="stolen_base" and dest[j]==j+2 and row.next_state//8==o: pi=rates[0,s,0]
                if row.family=="caught_stealing" and dest[j]==0 and row.next_state//8==o+1: pi=rates[0,s,1]
        mass[s]+=pi; rr[s]+=pi*row.runs
        if row.next_state<24: rk[s,row.next_state]+=pi
    q=rk+(1-mass[:,None])*np.einsum("e,set->st",base,bk)
    values=np.linalg.solve(np.eye(24)-q,rr+(1-mass)*(br@base))
    vectors={k:unit[k]/scale for k,scale in [("walk_for_K",.01),("balanced_obp",.01),("walk_obp",.01),
              ("single_obp",.01),("hr_for_single",.01),("hr_for_double",.01),("double_for_single",.01),
              ("triple_for_single",.001),("other_nonhit_for_k",.01)]}
    labels={"balanced_obp":"balanced_OBP","walk_obp":"walk_OBP","single_obp":"single_OBP",
            "hr_for_single":"HR_for_single","hr_for_double":"HR_for_double","other_nonhit_for_k":"NH_for_K"}
    vectors["single_for_walk"]=UNIT[2]-UNIT[0]
    rows=[]
    for k,v in vectors.items():
        immediate=br@v; later=np.einsum("e,set,t->s",v,bk,values)
        for s in range(24):
            rows.append((labels.get(k,k),s//8,s%8,values[s],immediate[s],later[s],immediate[s]+later[s]))
    names=["transfer","outs","mask","prior_inning_value","immediate","remaining","total"]
    current=pd.DataFrame(rows,columns=names).sort_values(names[:3])
    expected=pd.read_csv(DATA/"state_values.csv").sort_values(names[:3])
    np.testing.assert_array_equal(current[names[:3]],expected[names[:3]])
    np.testing.assert_allclose(current[names[3:]],expected[names[3:]],rtol=0,atol=1e-10)
    current.to_csv(out/"states_recomputed.csv",index=False)


def run(out):
    p,g,r=neutral();model=frozen();out.mkdir(exist_ok=True,parents=True)
    baseline,by_state=model.engine.score(model.batting_law(p),g,r)
    turns=by_state.sum(1);rr=recipes(p[0]);ids=np.full(9,-1)
    expected=pd.read_csv(DATA/"positional.csv"); rows=[]
    for key,a in expected.groupby("contrast"):
        x=p.copy();gg=g.copy();rates=r.copy()
        if key in rr: x[0]+=rr[key]
        else:
            if key not in ("hits_speed_only","speed_plus_group_attempts"):raise ValueError(key)
            gg[0]=4
            if key=="speed_plus_group_attempts": rates=model.rates(ids,gg,"primary")
        change=rotation(x,gg,rates)[-np.arange(9)%9]-baseline
        actual=np.column_stack([162*change,turns,100*change/turns])
        np.testing.assert_allclose(actual,a.sort_values("slot")[["gain_162","baseline_turns_9","gain_per100_turns"]],rtol=0,atol=1e-8)
        rows+= [(key,i+1,*v) for i,v in enumerate(actual)]
    pd.DataFrame(rows,columns=["contrast","slot","gain_162","baseline_turns_9","gain_per100_turns"]).to_csv(out/"position_recomputed.csv",index=False)
    def score(vectors,groups=None):
        x=p.copy();gg=g.copy()
        for j,delta in vectors.items():x[j]+=delta
        for j,newg in (groups or {}).items():gg[j]=newg
        return rotation(x,gg,model.rates(ids,gg,"primary"))
    single=rr["single_heavy"]; walk=rr["walk_heavy"];h=rr["hr_for_single"];ob=rr["balanced_obp"]
    interaction=162*(score({0:ob,1:2*h})-score({1:2*h})-score({0:ob})+baseline)
    walk_earlier=[162*(score({i:walk,j:single})[0]-score({j:walk,i:single})[0]) for i,j in combinations(range(9),2)]
    records={"OBP_power_mean_interaction":np.mean(interaction),"walk_earlier_wins":int(np.sum(np.array(walk_earlier)>0))}
    for rival in ("H10","Q5"):
        rel=lambda j:({j:h},{}) if rival=="H10" else ({},{j:4})
        v,gr=rel(0);target=score(v,gr).mean()
        match=root(lambda d:score({0:d*ob/.01}).mean()-target,0,.075)
        def pair(i,j,d):
            a,ag=rel(j);a[i]=d*ob/.01;b,bg=rel(i);b[j]=d*ob/.01
            return 162*(score(a,ag)[0]-score(b,bg)[0])
        vals=[pair(i,j,match) for i,j in combinations(range(9),2)]
        records[rival+"_quality_match_OBP"]=match
        records[rival+"_maximum_abs_placement_162"]=max(abs(x) for x in vals)
        if rival=="H10": records["first_fourth_equal_scoring_OBP"]=p[0,:6].sum()+root(lambda d:pair(0,3,d),-.035,.04)
    control=pd.read_csv(DATA/"controlled.csv").set_index(["contrast","statistic"]).value
    assert records["walk_earlier_wins"]==int(control["walk_earlier","positive"])
    np.testing.assert_allclose(records["OBP_power_mean_interaction"],control["obp_power_interaction","mean"],rtol=0,atol=1e-9)
    for rival in ("H10","Q5"):
        np.testing.assert_allclose(records[rival+"_maximum_abs_placement_162"],
                                   control[rival+"_matched_placement","maximum_absolute"],atol=1e-8,rtol=0)
    np.testing.assert_allclose([records["H10_quality_match_OBP"],records["Q5_quality_match_OBP"],
        records["OBP_power_mean_interaction"]],[.013192482046861,.0026512551552059,.069927893412478],atol=1e-8,rtol=0)
    pd.DataFrame(records.items(),columns=["quantity","value"]).to_csv(out/"tradeoffs_recomputed.csv",index=False)
    state_values(p,g,r,out)
    print(f"{len(rows)} position trials and 240 conditional state comparisons checked. Neutral baseline {baseline:.12f}.")


if __name__=="__main__":
    from pathlib import Path
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("--out",type=Path,default=OUTPUT)
    run(cli.parse_args().out)

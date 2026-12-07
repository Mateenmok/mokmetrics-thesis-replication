"""Recreate player-pair transport, uncertainty and constrained-position case studies."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from model.api import load_rosters
from model.reference import Reference
from .abilities import recipes,root
from .full import DATA,OUTPUT,profiles,neutral,rotation,orders,frozen
from .posterior import counts,shapes


def transport():
    p,g,r=neutral(); delta=recipes(p[0]); h=delta["hr_for_single"]; ob=delta["balanced_obp"]/.01
    def score(obj):
        x=p.copy(); gg=g.copy()
        for pos,(diff,group) in obj.items(): x[pos]+=diff;gg[pos]=group
        return rotation(x,gg,frozen().rates(np.full(9,-1),gg,"primary"))
    synthetic={}
    for family,rival in [("power",(h,2)),("speed",(np.zeros(8),4))]:
        target=score({0:rival}).mean()
        d=root(lambda n:score({0:(n*ob,2)}).mean()-target,0,.075)
        comp=(d*ob,2)
        for i,j in combinations(range(9),2):
            synthetic[family,i+1,j+1]=162*(score({i:comp,j:rival})[0]-score({i:rival,j:comp})[0])
    eligibility=[]
    old,last=counts()
    n=old.add(last,fill_value=0).sum(axis=1)
    for game,line in load_rosters().groupby("game_pk"):
        ids=line.sort_values("slot").player_id.to_numpy()
        b,q=frozen().history.lineup(ids,"equal_150")
        for i,j in combinations(range(9),2):
            od=b[j,:6].sum()-b[i,:6].sum(); orient=np.sign(od)
            if min(n.get(ids[i],0),n.get(ids[j],0))<100 or abs(od)<.005:continue
            for family,ok in [("power",orient*(b[j,5]-b[i,5])<=-.0025),
                              ("speed",min(q[i],q[j])>=0 and orient*(q[j]-q[i])<=-1)]:
                if ok:eligibility.append((game,i+1,j+1,family,orient,synthetic[family,i+1,j+1]))
    keys=["game_pk","early_slot","late_slot"]
    valid=pd.DataFrame(eligibility,columns=[*keys,"family","orientation","matched_synthetic_162"])
    return valid,keys


def calc_transport(folder,out):
    eligible,keys=transport()
    swaps=pd.concat([pd.read_csv(f) for f in folder.glob("*_swaps.csv")],ignore_index=True)
    joined=eligible.merge(swaps,on=keys,validate="many_to_one")
    joined["real_pair_neutral7_162"]=joined.orientation*joined.neutral_seven_swap_162
    joined["full_roster_162"]=joined.orientation*joined.swap_162
    k=keys+["family"]; v=["full_roster_162","real_pair_neutral7_162","matched_synthetic_162"]
    expected=pd.read_csv(DATA/"profile_transport.csv")
    check=expected[expected.game_pk.isin(swaps.game_pk)].sort_values(k)
    joined=joined.sort_values(k)
    np.testing.assert_array_equal(joined[k],check[k])
    np.testing.assert_allclose(joined[v],check[v],atol=1e-8,rtol=0)
    joined[k+v].to_csv(out/"profile_recomputed.csv",index=False)
    print(f"{len(joined)} pair/family comparisons verified.")


def chosen_swaps(lineups):
    # Roster and slot pair assignment uses no projected or observed scoring.
    frame=lineups[["team_id","home_game","game_pk"]].drop_duplicates().sort_values(["team_id","home_game"])
    rng=np.random.default_rng(910036)
    pairs=list(combinations(range(1,10),2))
    home=sorted(frame.home_game.unique())
    by={}
    for clubs in rng.permutation(frame.team_id.unique()).reshape(5,6):
        for t,row in zip(clubs,rng.permutation(36).reshape(6,6)):
            by[t]=[pairs[idx] for idx in row]
    return {s.game_pk:by[s.team_id][home.index(s.home_game)] for s in frame.itertuples()}


def uncertainty(lineups,out):
    selected=chosen_swaps(load_rosters()); rows=[]
    archived=pd.read_csv(DATA/"swap_uncertainty.csv").set_index("game_pk")
    for game,line in lineups.groupby("game_pk"):
        i,j=selected[game];ref=archived.loc[game]
        assert (i,j)==(ref.i,ref.j)
        ids=line.sort_values("slot").player_id.to_numpy()
        _,groups=frozen().history.lineup(ids,"equal_150"); rate=frozen().rates(ids,groups,"primary")
        samples=np.stack([np.random.default_rng(np.random.SeedSequence([9170036,int(pid)])).dirichlet(alpha,1000)
                          for pid,alpha in zip(ids,shapes(ids))],axis=1)
        sw=np.arange(9);sw[[i-1,j-1]]=sw[[j-1,i-1]]
        def totals(ix):
            e=frozen().engine
            overlay=e.closure(rate[ix])
            return np.array([e.readout(frozen().batting_law(draw[ix]),groups[ix],overlay,9)[0] for draw in samples])
        diff=162*(totals(sw)-totals(np.arange(9)))
        lo,hi=np.quantile(diff,[.025,.975])
        np.testing.assert_allclose([lo,hi],[ref.lower_025,ref.upper_975],atol=1e-8,rtol=0)
        rows.append((game,i,j,lo,hi))
    pd.DataFrame(rows,columns=["game_pk","i","j","lower_025","upper_975"]).to_csv(out/"swap_uncertainty_recomputed.csv",index=False)
    print(f"{len(rows)} paired swap intervals verified, 1,000 draws per lineup.")


def cases(lineups,folder,out):
    ref=Reference(); nb,ng,nr=neutral();pop=np.tile([m.bit_count() for m in range(8)],3)
    refdata=pd.read_csv(DATA/"case_exposures.csv")
    rows=[]
    for game,line in lineups[lineups.home_game.eq(1)].groupby("game_pk"):
        club=line.team.iloc[0]; q=refdata.query("team==@club").sort_values("slot")
        if q.empty:continue
        f,p,g,r,solo=profiles(line); who=f.quality_162.to_numpy().argmax()
        v=np.load(folder/f"{game}.npy",mmap_mode="r",allow_pickle=False).ravel()
        near=(v.max()-v)*162<=1+1e-8
        for j in range(9):
            indices=np.flatnonzero(orders()[:,j]==who)
            z=indices[v[indices].argmax()]; ix=orders()[z]
            direct=ref.solve(p[ix],g[ix],r[ix])
            start=direct["pa_start_visits"][j]
            bat=p[ix].copy(); gr=g[ix].copy();rt=r[ix].copy()
            bat[j]=nb[0];gr[j]=ng[0];rt[j]=nr[0]
            replaced=rotation(bat,gr,rt)[0]
            calc=[162*(v.max()-v[z]),int(near[indices].sum()),start.sum(),start@pop,replaced]
            cols=["penalty_162","near_best_slot_count","turns_9","inherited_runners_9","neutral_replacement_team_runs_9"]
            np.testing.assert_allclose(calc,q.iloc[j][cols].astype(float),rtol=0,atol=1e-8)
            rows.append((club,int(f.player_id.iloc[who]),j+1,*calc))
        if club=="HOU":
            joint=pd.read_csv(DATA/"joint_constraint.csv").iloc[0]
            cond=np.ones(len(v),dtype=bool)
            for pos in ["first","second"]:
                hitter=int(f.index[f["name"]==joint[f"{pos}_player"]][0])
                mask=orders()[:,int(joint[f"{pos}_slot"])-1]==hitter
                np.testing.assert_allclose(162*(v.max()-v[mask].max()),joint[f"{pos}_cost_162"],rtol=0,atol=1e-8)
                cond &= mask
            np.testing.assert_allclose(162*(v.max()-v[cond].max()),joint.joint_cost_162,rtol=0,atol=1e-8)
    if not rows:raise ValueError("The paper's opening case rosters are KC, HOU and COL.")
    pd.DataFrame(rows,columns=["team","player_id","slot",*cols]).to_csv(out/"case_recomputed.csv",index=False)
    print(f"{len(rows)} constrained assignments verified.")


def exposure(lineups, folder, out, group):
    """Replay actual turn totals in the selected orders to measure top-three exposure."""
    expected = pd.read_csv(DATA/"exposure_quality.csv").set_index(["team","group"])
    rows = []
    for game, line in lineups[lineups.home_game.eq(1)].groupby("game_pk"):
        club = line.team.iloc[0]
        frame, p, g, rates, _ = profiles(line)
        ranked = frame.sort_values(["quality_162","slot"], ascending=[False,True])
        best_three = ranked.index[:3].to_numpy()
        scores = np.load(folder/f"{game}.npy", allow_pickle=False, mmap_mode="r").ravel()
        near = 162*(scores.max()-scores) <= 1+1e-8
        selected = np.flatnonzero(near) if group == "near" else np.arange(len(scores))
        law = frozen().batting_law(p)
        sums = dict(near=0.0, uniform=0.0)
        count = dict(near=0, uniform=0)
        top = np.isin(orders(), best_three)
        for i in selected:
            order = orders()[i]
            runs, turns = frozen().engine.score(law[order], g[order], rates[order])
            if abs(runs-scores[i]) > 1e-9:
                raise ArithmeticError(f"Order {i} disagrees with its score ledger.")
            value = turns[top[i]].sum()
            if group == "both":
                sums["uniform"] += value
                count["uniform"] += 1
            if near[i]:
                sums["near"] += value
                count["near"] += 1
        for name in ("near","uniform"):
            if count[name]:
                value = sums[name]/count[name]
                np.testing.assert_allclose(value,expected.loc[(club,name),"top3_quality_turns_9"],atol=1e-8,rtol=0)
                rows.append((club,name,value))
    if not rows:
        raise ValueError("Exposure comparisons use the opening nine.")
    pd.DataFrame(rows,columns=["team","group","top3_quality_turns_9"]).to_csv(out/"exposure_recomputed.csv",index=False)
    print(f"{len(rows)} opportunity allocations verified.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("analysis",choices=["profiles","swap-draws","cases","exposure"])
    cli.add_argument("--ledger-dir",type=Path,default=OUTPUT/"full")
    cli.add_argument("--out",type=Path,default=OUTPUT);cli.add_argument("--team")
    cli.add_argument("--home-game",type=int,choices=[1,15,30,45,60,75])
    cli.add_argument("--exposure-group",choices=["near","both"],default="both")
    a=cli.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    f=load_rosters()
    if a.team: f=f[f.team==a.team]
    if a.home_game:f=f[f.home_game==a.home_game]
    if f.empty:cli.error("No matching roster.")
    if a.analysis=="profiles":
        if a.team or a.home_game:cli.error("Profile comparisons use the swap files in --ledger-dir to select the cohort.")
        calc_transport(a.ledger_dir,a.out)
    elif a.analysis=="cases":cases(f,a.ledger_dir,a.out)
    elif a.analysis=="exposure":exposure(f,a.ledger_dir,a.out,a.exposure_group)
    else:uncertainty(f,a.out)

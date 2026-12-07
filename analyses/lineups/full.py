"""Regenerate every fixed-input score, or analyze individual rosters, from fitted histories."""
import argparse
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import time

import numpy as np
import pandas as pd

from model.api import FrozenModel, load_rosters, baseline_probabilities, EVENTS
from .orders import order_array, flat_index, stable_example, role_order, assignment, search_swaps
from .reproduce import DATA, OUTPUT, TOL


@lru_cache(None)
def frozen():
    return FrozenModel()


@lru_cache(None)
def orders():
    return order_array()


def neutral():
    p=np.tile(baseline_probabilities(),(9,1))
    g=np.full(9,2,dtype=np.int32)
    r=frozen().rates(np.full(9,-1),g,"primary")
    return p,g,r


def rotation(p,g,r,variant="primary"):
    return frozen().engine.rotation(frozen().batting_law(p,variant),g,r)


def profiles(roster):
    frame=roster.sort_values("player_id").reset_index(drop=True).copy()
    ids=frame.player_id.to_numpy()
    p,g=frozen().history.lineup(ids,"equal_150")
    rates=frozen().rates(ids,g,"primary")
    pp,gg,rr=neutral()
    base=rotation(pp,gg,rr)
    if np.ptp(base)>1e-10: raise ValueError("Identical hitters have unequal opening values")
    contributions=[]
    for i in range(9):
        bat=pp.copy(); bat[0]=p[i]
        group=gg.copy(); group[0]=g[i]
        steal=rr.copy(); steal[0]=rates[i]
        contributions.append(162*(rotation(bat,group,steal)[-np.arange(9)%9]-base[0]))
    solo=np.array(contributions)
    frame["quality_162"]=solo.mean(axis=1)
    for j,event in enumerate(EVENTS): frame[event]=p[:,j]
    frame["obp"]=p[:,:6].sum(axis=1)
    frame["role_speed"]=np.where(g<0,2,g)
    frame["total_bases"]=p[:,2:6]@np.arange(1,5)
    return frame,p,g,rates,solo


def census(frame,p,g,rates,path):
    """Each cyclic class contains nine distinct choices of opening hitter."""
    cycles=orders()[::9]
    if len(cycles)!=40320 or not np.all(cycles[:,0]==0): raise ValueError("Enumeration convention")
    # A positional base-9 code is injective for a 9-slot assignment. Verify all
    # rows are legal and distinct independently of the rank function.
    table=orders()
    if not np.all(np.sort(table,axis=1)==np.arange(9)) or len(np.unique(table@(9**np.arange(9))))!=362880:
        raise ValueError("Missing, duplicate or invalid permutation")
    law=frozen().batting_law(p)
    scores=np.empty((40320,9))
    for i,order in enumerate(cycles):
        scores[i]=frozen().engine.rotation(law[order],g[order],rates[order])
    if not np.isfinite(scores).all() or np.min(scores)<=0: raise ValueError("Invalid order scores")
    path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_suffix(".tmp.npy")
    np.save(temp,scores,allow_pickle=False);temp.replace(path)


def construction(frame,solo,v):
    doc=tuple(np.argsort(frame.slot.to_numpy()))
    slot=frame.slot.to_numpy(); tabs=orders()
    choices={"documented":doc}
    for rule,field in [("obp","obp"),("hr","HR"),("quality","quality_162")]:
        choices[rule]=tuple(frame.sort_values([field,"slot"],ascending=[False,True]).index)
    choices["conventional"]=role_order(frame)
    choices["neutral_assignment"]=assignment(solo,slot)
    choices["local_swaps"]=search_swaps(doc,lambda order:v[flat_index(order)],slot)[0]
    selected=stable_example(np.flatnonzero(162*(v.max()-v)<=TOL),tabs,slot)
    choices["exhaustive"]=tuple(tabs[selected])
    return {rule:flat_index(order) for rule,order in choices.items()}


def placement(v):
    ix=np.empty((9,9),dtype=np.int32); cost=np.empty((9,9))
    tab=orders()
    for player in range(9):
        for pos in range(9):
            eligible=np.flatnonzero(tab[:,pos]==player)
            assert len(eligible)==40320
            choices=v[eligible];ix[player,pos]=eligible[int(choices.argmax())]
            cost[player,pos]=162*(v.max()-choices.max())
    return ix,cost


def evaluate_rows(frame,p,g,rates,solo,out):
    # The data vectors and documented order belong to the same nine throughout.
    game=int(frame.game_pk.iloc[0]); team=frame.team.iloc[0];home=int(frame.home_game.iloc[0])
    ledger=out/f"{game}.npy"
    census(frame,p,g,rates,ledger)
    v=np.load(ledger,mmap_mode="r",allow_pickle=False).ravel()
    named=construction(frame,solo,v); actual=v[named["documented"]]
    summary=dict(team=team,game_pk=game,n_orders=len(v),actual_9=actual,mean_9=v.mean(),
                 best_9=v.max(),worst_9=v.min(),within_one_count=np.sum(162*(v.max()-v)<=1+TOL),
                 actual_midpercentile=100*(np.sum(v<actual-TOL/162)+
                                             .5*np.sum(np.abs(v-actual)*162<=TOL))/len(v),sd_162=162*np.std(v))
    scores=[dict(team=team,home_game=home,game_pk=game,strategy=rule,score_9=v[adr]) for rule,adr in named.items()]
    expected=pd.read_csv(DATA/"construction.csv").query("game_pk==@game").set_index("strategy")
    for row in scores:
        np.testing.assert_allclose(row["score_9"],expected.loc[row["strategy"],"score_9"],atol=1e-10,rtol=0)
    if home==1:
        check=pd.read_csv(DATA/"opening.csv").query("game_pk==@game").iloc[0]
        for k in ["actual_9","mean_9","best_9","worst_9","within_one_count","actual_midpercentile","sd_162"]:
            np.testing.assert_allclose(summary[k],check[k],rtol=0,atol=1e-8)
    ix,cost=placement(v)
    pd.DataFrame([summary]).to_csv(out/f"{game}_summary.csv",index=False)
    pd.DataFrame(scores).to_csv(out/f"{game}_rules.csv",index=False)
    np.savez_compressed(out/f"{game}_placement.npz",best_indices=ix,cost_162=cost,
                        ids=frame.player_id.to_numpy(),names=np.asarray(list(named)),
                        named_indices=np.asarray(list(named.values())))


def run_swaps(frame,p,g,rates,solo):
    doc=np.argsort(frame.slot.to_numpy());basep,baseg,baser=neutral()
    ref=pd.read_csv(DATA/"swaps.csv").query("game_pk==@game",local_dict={"game":frame.game_pk.iloc[0]})
    def scores(order):
        pooled=rotation(p[order],g[order],None)[0]
        return np.array([rotation(p[order],g[order],rates[order])[0],
                         pooled,rotation(p[order],g[order],rates[order],"situational")[0]])
    base=scores(doc)
    vals=[]
    for i,j in combinations(range(9),2):
        sw=doc.copy();sw[[i,j]]=sw[[j,i]]
        delta=162*(scores(sw)-base)
        b=basep.copy();gg=baseg.copy();rr=baser.copy()
        b[[i,j]]=p[doc[[i,j]]];gg[[i,j]]=g[doc[[i,j]]];rr[[i,j]]=rates[doc[[i,j]]]
        swap=np.arange(9); swap[[i,j]]=swap[[j,i]]
        pair=162*(rotation(b[swap],gg[swap],rr[swap])[0]-rotation(b,gg,rr)[0])
        vals.append([frame.game_pk.iloc[0],i+1,j+1,*delta,solo[doc[j]].mean()-solo[doc[i]].mean(),pair])
    cols=["game_pk","early_slot","late_slot","swap_162","pooled_swap_162","situational_swap_162","quality_diff_162","neutral_seven_swap_162"]
    values=pd.DataFrame(vals,columns=cols)
    np.testing.assert_allclose(values[cols].to_numpy(),ref.sort_values(cols[1:3])[cols].to_numpy(),rtol=0,atol=1e-8)
    return values


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("analysis",choices=["census","swaps","smoke"])
    cli.add_argument("--team",help="Club abbreviation, e.g. KC")
    cli.add_argument("--home-game",type=int,choices=[1,15,30,45,60,75])
    cli.add_argument("--all",action="store_true",help="Run all 180 dates")
    cli.add_argument("--out",type=Path,default=OUTPUT/"full")
    args=cli.parse_args()
    if args.all and (args.team or args.home_game):cli.error("Choose a subset or --all.")
    if not args.all and args.team is None and args.home_game is None:cli.error("Specify --all, --team or --home-game.")
    selected=load_rosters()
    if args.team is not None:selected=selected[selected.team==args.team]
    if args.home_game is not None:selected=selected[selected.home_game==args.home_game]
    if selected.empty:cli.error("No matching roster")
    args.out.mkdir(exist_ok=True,parents=True)
    for game,roster in selected.groupby("game_pk"):
        start=time.monotonic(); f,p,g,r,solo=profiles(roster)
        if args.analysis=="census":evaluate_rows(f,p,g,r,solo,args.out)
        elif args.analysis=="swaps":
            run_swaps(f,p,g,r,solo).to_csv(args.out/f"{game}_swaps.csv",index=False)
        else:
            ix=np.argsort(f.slot)
            doc=rotation(p[ix],g[ix],r[ix])[0]
            ref=pd.read_csv(DATA/"construction.csv").query("game_pk==@game and strategy=='documented'")
            np.testing.assert_allclose(doc,ref.score_9.iloc[0],atol=1e-10,rtol=0)
        print(f"{game} {f.team.iloc[0]}: {args.analysis} verified in {time.monotonic()-start:.2f}s",flush=True)


if __name__=="__main__":
    main()

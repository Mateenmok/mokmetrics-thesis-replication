"""Rerun policy selection, held-out player-projection draws and the fixed audits."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .full import OUTPUT, DATA
from .posterior import Roster,TOL
from .constrained import refine
from .reproduce import decision_tables,lower_decile

POLICIES=["documented","point_optimum","expected_score","downside"]


def eval_actions(r,p,addresses):
    c,where=np.unique(addresses//9,return_inverse=True)
    runs=np.asarray([r.score_cycle(p,i) for i in c])
    return runs[where,addresses%9]


def choose(addresses,values):
    return int(addresses[np.flatnonzero(values>=np.max(values)-TOL)[0]])


def training(r):
    candidates=np.unique(np.asarray([*r.named.values(),r.point_best,*np.argsort(-r.ledger,kind="stable")[:16]],int))
    discovery=[r.search(p,candidates)["best"] for p in r.draws("discovery",32)]
    addresses=np.unique(np.r_[candidates,discovery])
    runs=np.stack([eval_actions(r,p,addresses) for p in r.draws("training",192)])
    gain=162*(runs-runs[:,[np.flatnonzero(addresses==r.named["documented"])[0]]])
    avg=choose(addresses,gain.mean(0));loss=162*(runs.max(1)[:,None]-runs)
    assert avg==choose(addresses,-loss.mean(0))
    lower=choose(addresses,np.apply_along_axis(lower_decile,0,gain))
    # All eight original policy labels seed each search, including the redundant regret optimum.
    return np.array([r.named["documented"],r.point_best,r.named["quality"],r.named[r.simple],
                     r.named["local_swaps"],avg,avg,lower])


def budget_draw(r,p,actions,exhaustive):
    raw=r.search(p,actions)
    _,high,cost,_=refine(r,p,actions)
    mx=max(raw["maximum"],high)
    actual_cost=np.minimum(raw["costs"]+162*(mx-raw["maximum"]),cost+162*(mx-high))
    if exhaustive:
        v=np.asarray([r.score_cycle(p,i) for i in range(40320)]).ravel()
        m=v.max();best=np.full((9,9),-np.inf)
        for j in range(9):np.maximum.at(best[:,j],r.orders[:,j],v)
        exact_cost=162*(m-best)
        check=(162*(m-mx),actual_cost-exact_cost)
        np.testing.assert_allclose(v[actions],raw["scores"],rtol=0,atol=1e-10)
        return raw["scores"],m,exact_cost,check
    return raw["scores"],mx,actual_cost,None


def run(club,ledger,out,n):
    r=Roster(club,ledger)
    actions=training(r)
    samples=r.draws("evaluation",n)
    gains=[];best=[];costs=[]; audits=[]
    for d,p in enumerate(samples):
        audit=d in (0,4) or (club in ("KC","HOU","COL") and d in (1,2,3))
        s,m,c,a=budget_draw(r,p,actions,audit)
        gains.append(s[[0,1,5,7]]);best.append(m);costs.append(c)
        if a is not None:
            if d==4:
                chk=pd.read_csv(DATA/"reserved_cells.csv").query("team==@club").sort_values(["player_id","slot"])
                np.testing.assert_allclose(chk.exact_cost,c.ravel(),atol=1e-8,rtol=0)
                np.testing.assert_allclose(chk.selected_cost-chk.exact_cost,a[1].ravel(),atol=1e-8,rtol=0)
            audits.append((d,a[0],np.max(np.abs(a[1]))))
    root=out/club;root.mkdir(exist_ok=True,parents=True)
    scores=np.asarray(gains); best=np.asarray(best); costs=np.asarray(costs)
    np.savez_compressed(root/"evaluation.npz",team=club,methods=POLICIES,actions=actions[[0,1,5,7]],
                        scores=scores,maximum=best,ids=r.ids,placement_costs=costs)
    pd.DataFrame(audits,columns=["draw","unrestricted_miss_162","max_placement_error_162"]).to_csv(root/"audit.csv",index=False)
    with np.load(DATA/"paired_scores.npz",allow_pickle=False) as ref:
        k=ref["teams"].tolist().index(club)
        np.testing.assert_allclose(scores,ref["scores"][k,:n],rtol=0,atol=1e-10)
        np.testing.assert_allclose(best,ref["maximum"][k,:n],rtol=0,atol=1e-10)
    if n==512:
        a,b=decision_tables(scores[None],best[None],[club],POLICIES)
        a.to_csv(root/"policies.csv",index=False);b.to_csv(root/"decision.csv",index=False)
        ref=pd.read_csv(DATA/"placement_posterior.csv").query("team==@club").sort_values(["player_id","slot"])
        np.testing.assert_allclose(np.median(costs,axis=0).ravel(),ref.median_cost,rtol=0,atol=1e-8)
        np.testing.assert_allclose(np.mean(costs<=1+TOL,axis=0).ravel(),ref.p_cost_within_one,rtol=0,atol=1e-8)
    print(f"{club}: verified {n} paired draws and {len(audits)} complete draw-specific censuses.",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);grp=cli.add_mutually_exclusive_group(required=True)
    grp.add_argument("--team");grp.add_argument("--all",action="store_true")
    cli.add_argument("--ledger-dir",type=Path,default=OUTPUT/"full")
    cli.add_argument("--out",type=Path,default=OUTPUT/"posterior")
    cli.add_argument("--draws",type=int,default=512,help="Use 1–512, in canonical order. Paper uses all 512.")
    args=cli.parse_args()
    if not 1<=args.draws<=512:cli.error("Use 1–512 evaluation draws.")
    for club in (pd.read_csv(DATA/"opening.csv").team if args.all else [args.team]):
        run(club,args.ledger_dir,args.out,args.draws)

"""Recalculate the Chapter 4 summaries, with optional upstream numerical recalculation."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from model.api import FrozenModel, load_rosters
from model.paths import DATA, ROOT
from model.stage1 import score_order_blind
from .benchmark import evaluate

EVIDENCE=ROOT/'data/model'
SLOTS=[f'slot{i}' for i in range(1,10)]
ARMS=['league','same_nine','model1','model2','model3','pooled','primary','situational']


def historical(field):
    data=field.copy()
    data['order']=list(map(tuple,data[SLOTS].to_numpy()))
    data['roster']=data.order.map(lambda o:tuple(sorted(o)))
    pairs=[];keys=[]
    for (team,roster), group in data.groupby(['team_id','roster']):
        arms={order:arm for order,arm in group.groupby('order') if len(arm)>=2}
        if len(arms)<2:continue
        idx=len(keys)
        keys.append(pd.concat([arm[['game_pk','team_id']] for arm in arms.values()]))
        for a,b in combinations(sorted(arms),2):
            difference=arms[b][['runs','primary','pooled','model1']].mean()-arms[a][['runs','primary','pooled','model1']].mean()
            pairs.append(dict(group=idx,team_id=team,**difference))
    p=pd.DataFrame(pairs)
    w=1/p.groupby('group').runs.transform('size')
    left=pd.concat(keys)
    saved=pd.read_csv(EVIDENCE/'historical_sides.csv')
    joined=left.merge(saved,on=['game_pk','team_id'],how='outer',indicator=True,validate='one_to_one')
    assert (joined._merge=='both').all()
    return dict(rosters=len(keys),pairs=len(p),sides=len(left),starters_only=int(joined.starter_only.sum()),clubs=int(p.team_id.nunique()),
                nontied=int(((p.runs!=0)&(p.primary!=0)).sum()),sign_matches=int((p.runs*p.primary>0).sum()),
                zero_MAE=float(np.average(p.runs.abs(),weights=w)),
                **{m+'_MAE':float(np.average((p.runs-p[m]).abs(),weights=w)) for m in ['primary','pooled','model1']})


def heldout():
    d=pd.read_csv(DATA/'heldout_doubles.csv.gz')
    branches=pd.read_csv(DATA/'batting_branches.csv').query("event=='double'")
    cells=branches.assign(home=branches.prob*(branches.d1==4)).groupby(['outs','bases','group']).home.sum().to_dict()
    def fitted(o,m,q):
        return cells.get((o,m,q),cells[o,m,-1])
    out={'n':int(d.n.sum())}
    all_loss={}
    for name,group in [('pooled',[-1]*len(d)),('speed',d.group)]:
        phat=np.array([fitted(o,m,q) for o,m,q in zip(d.outs,d.bases,group)])
        all_loss[name]=(phat-d.scored)**2
        out[name+'_brier']=float(np.average(all_loss[name],weights=d.n))
    delta=all_loss['speed']-all_loss['pooled']
    average=float(np.average(delta,weights=d.n))
    clus=((delta-average)*d.n).groupby(d.game).sum().to_numpy()
    se=np.sqrt(len(clus)/(len(clus)-1)*(clus@clus))/d.n.sum()
    out['paired_delta_ci']=[average-1.96*se,average+1.96*se]
    return out


def check_field(field,n,model):
    if n<=0:return
    # One representative row per distinct batting order; retain all sides in the aggregate.
    rows=field.drop_duplicates(SLOTS).head(n)
    league=score_order_blind([model.history.league]*9,horizons=(8,))[8].runs
    for r in rows.itertuples():
        ids=np.array([getattr(r,key) for key in SLOTS])
        p1,g=model.history.lineup(ids,'one_150')
        p2,_=model.history.lineup(ids,'equal_150')
        calc=[league,score_order_blind(p1,horizons=(8,))[8].runs,
              model.score(p1,g,ids,8,'model1'),model.score(p1,g,ids,8,'model2'),
              model.score(p1,g,ids,8,'pooled'),model.score(p2,g,ids,8,'pooled'),
              model.score(p2,g,ids,8),model.score(p2,g,ids,8,'situational')]
        np.testing.assert_allclose(calc,[getattr(r,k) for k in ARMS],rtol=0,atol=1e-9)
    print(f"Re-scored the eight comparison arms for {len(rows)} distinct orders.")


def run(out,side_checks,roster_checks):
    out.mkdir(parents=True,exist_ok=True)
    field=pd.read_csv(EVIDENCE/'validation_field.csv.gz')
    assert len(field)==4856 and not field.duplicated(['game_pk','team_id']).any()
    validation=[dict(specification=k,observed_mean=field.runs.mean(),predicted_mean=field[k].mean(),
                     RMSE=np.sqrt(np.mean((field[k]-field.runs)**2))) for k in ARMS]
    table=pd.DataFrame(validation)
    table.to_csv(out/'eight_inning_validation.csv',index=False)
    f=pd.read_csv(EVIDENCE/'fixed_nine.csv')
    diff=f.mean_9-f.common_br
    fixed=dict(n=len(f),mean_markov=f.mean_9.mean(),mean_baseruns=f.common_br.mean(),correlation=f.mean_9.corr(f.common_br),
               bias=diff.mean(),mae=diff.abs().mean(),rmse=np.sqrt(np.mean(diff**2)),low=diff.min(),high=diff.max())
    tags=pd.read_csv(EVIDENCE/'tagged_cells.csv')
    ttl=tags[['n','y','runner','runner_events','fixed','situational']].sum()
    tag={'reach_count':int(ttl.n),**{k:float(ttl[k]/ttl.n) for k in ['y','runner','runner_events','fixed','situational']}}
    tagged_state=tags.query('base == 2 and mask == 2 and outs == 0').iloc[0]
    tag['lone_second_zero_out']={k:float(tagged_state[k]/tagged_state.n) for k in ['y','fixed','situational']}
    d=dict(fixed_nine=fixed,tagged=tag,advancement=heldout(),same_nine_history=historical(field))
    assert np.isclose(table.iloc[6].RMSE,3.1073,atol=.00005,rtol=0)
    assert d['same_nine_history']['sign_matches']==46 and d['same_nine_history']['nontied']==103
    (out/'validation.json').write_text(json.dumps(d,indent=2)+'\n')
    if side_checks or roster_checks:
        model=FrozenModel()
        check_field(field,side_checks,model)
        if roster_checks:
            keyed=f.set_index('game_pk')
            for pk,roster in list(load_rosters().groupby('game_pk'))[:roster_checks]:
                vals=evaluate(roster,model)
                np.testing.assert_allclose(vals,keyed.loc[pk,['common_br','mean_9','doc_9']].astype(float),
                                           rtol=0,atol=2e-10)
            print(f"Compared benchmark, mean over 4,608 seeded orders and documented-order values on {min(len(f),roster_checks)} rosters.")
    print(out/'validation.json')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--out',type=Path,default=Path('build/ch4'))
    a.add_argument('--check-sides',type=int,default=0,help='Number of distinct orders to score for eight-inning validation')
    a.add_argument('--check-rosters',type=int,default=0,help='Number of fixed-nine rosters to rescore using sampled rotations')
    opt=a.parse_args()
    run(opt.out,opt.check_sides,opt.check_rosters)

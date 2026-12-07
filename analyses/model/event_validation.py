"""Pre-2026 event forecast comparisons from reconstructed 2026 observations."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from model.api import EVENTS, FrozenModel
from model.paths import DATA, ROOT
from .fit import eligible


def clustered(numerator,n,game):
    """Paired game-clustered sandwich interval for a per-opportunity difference."""
    estimate=numerator.sum()/n.sum()
    z=pd.Series(numerator-n*estimate).groupby(game).sum().to_numpy()
    ng=len(np.unique(game[n>0]))
    se=np.sqrt((z@z)*ng/(ng-1))/n.sum()
    return estimate,estimate-1.96*se,estimate+1.96*se


def run(historical,actions):
    model=FrozenModel()
    d=eligible(historical/'plate_appearances.csv.gz').query('season==2026')
    ids,idx=np.unique(d.player_id,return_inverse=True)
    event=d.event.map(dict(zip(EVENTS,range(8)))).to_numpy()
    rows=[]
    def emit(target,rate,n,estimate,lo=np.nan,hi=np.nan):
        rows.append(dict(target=target,specification=rate,n=int(n),estimate=estimate,low=lo,high=hi))
    for variant in ['one_150','recent_150','equal_150']:
        mat=model.history.probabilities(ids,variant)
        emit('eligible batting log loss',variant,len(d),-np.log(mat[idx,event]).mean())

    states=pd.read_csv(historical/'event_ledger.csv.gz',usecols=['game_pk','at_bat_index','is_pa','complete_half','state_before'])
    states=states.query('is_pa==1 and complete_half==1')
    d=d[d.inning<=8].merge(states,on=['game_pk','at_bat_index'],validate='one_to_one').sort_values(['game_pk','at_bat_index'])
    s=d.state_before.to_numpy()
    np.testing.assert_array_equal(s,d.outs_terminal_pre*8+d.bases_terminal_pre)
    ids,idx=np.unique(d.player_id,return_inverse=True)
    event=d.event.map(dict(zip(EVENTS,range(8)))).to_numpy()
    p=model.history.probabilities(ids,'equal_150')
    q=model.batting_law(p,'situational')
    losses=-np.log(q[idx,s,event])+np.log(p[idx,event])
    clusters=pd.DataFrame(dict(game=d.game_pk,n=1,loss=losses)).groupby('game')[['n','loss']].sum()
    ng=len(clusters); rng=np.random.default_rng(827153+2026)
    counts=rng.multinomial(ng,np.full(ng,1/ng),size=1500)
    total=counts@clusters.to_numpy()
    lo,hi=np.quantile(total[:,1]/total[:,0],[.025,.975])
    emit('situational minus fixed batting log loss','complete first eight innings',len(d),losses.mean(),lo,hi)

    x=pd.read_csv(actions).pivot_table(index=['game','runner','state'],columns='decision',values='n',aggfunc='sum',fill_value=0).reset_index()
    ids,idx=np.unique(x.runner,return_inverse=True);g=model.history.groups(ids)
    n=x[['bat','f','s','other']].sum(axis=1).to_numpy()
    a=(x.f+x.s).to_numpy();success=x.s.to_numpy()
    def loss(p,y,n):return -y*np.log(p)-(n-y)*np.log1p(-p)
    metrics={}
    for law in ['speed','individual_attempt','individual_full','individual_speed_success']:
        v=model.law.probabilities(ids,g,law)[idx,x.state,:]
        att=v.sum(axis=1)
        metrics[law]=(loss(att,a,n),loss(v[:,0]/att,success,a))
        if law=='individual_attempt':
            emit('expected clean steal attempts',law,n.sum(),np.sum(n*att))
            emit('observed clean steal attempts','physical actions',n.sum(),a.sum())
    for metric,new,old,k,den in [('attempt','individual_attempt','speed',0,n),('success','individual_full','individual_speed_success',1,a)]:
        estimate,lo,hi=clustered(metrics[new][k]-metrics[old][k],den,x.game.to_numpy())
        emit(metric+' log loss change',new+' minus '+old,den.sum(),estimate,lo,hi)
    pri=pd.read_csv(DATA/'decisions.csv.gz')
    for pid,tag in [(682829,'Elly De La Cruz'),(669127,'Shea Langeliers')]:
        v=pri[pri.runner==pid]
        emit('historical clean steal attempts',tag,v.n.sum(),v[v.decision.isin(['s','f'])].n.sum())
    return pd.DataFrame(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--historical',type=Path,default=Path('build/historical'))
    parser.add_argument('--actions',type=Path,default=Path('build/refit/heldout_actions.csv.gz'))
    parser.add_argument('--out',type=Path,default=Path('build/ch4/event_validation.csv'))
    a=parser.parse_args()
    frame=run(a.historical,a.actions)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    frame.to_csv(a.out,index=False)
    reference=pd.read_csv(ROOT/'data/model/event_validation.csv')
    pd.testing.assert_frame_equal(frame,reference,check_dtype=False,atol=2e-9,rtol=1e-12)
    print(f"All {len(frame)} prospective event diagnostics match.")

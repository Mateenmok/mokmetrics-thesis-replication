"""Prospective, hierarchical runner-action profiles for the separately versioned extension."""
from pathlib import Path
import numpy as np
import pandas as pd
from .paths import DATA
from .steal_events import MASKS, event_code
RUN = DATA / 'standalone.csv'
SPEED = DATA / 'groups.csv'
STATES=np.array([s for s in range(24) if s%8 in MASKS])
CANDIDATES=['pooled','speed','individual_attempt','individual_full','individual_speed_success']
GRID=np.linspace(-5.5,5.5,221)
def logistic(x):return 1/(1+np.exp(-x))
def logit(p):return np.log(p/(1-p))
def distribution(a,n,offset,sd):
    """Independent conditional intercepts integrated on a common log-odds grid."""
    logpost=np.broadcast_to(-GRID**2/(2*sd**2),(len(n),len(GRID))).copy()
    for j in range(n.shape[1]):
        eta=offset[:,j,None]+GRID
        logpost+=a[:,j,None]*eta-n[:,j,None]*np.logaddexp(0.,eta)
    w=np.exp(logpost-logpost.max(axis=1)[:,None]); w/=w.sum(axis=1)[:,None]
    mean=w@GRID
    return mean,np.sqrt(np.maximum(w@(GRID*GRID)-mean**2,0)),np.cumsum(w,axis=1)
def correction(offset,n,mean,eligible):
    off=offset[eligible]; w=n[eligible]
    lo=np.full(len(mean),-4.);hi=-lo
    for _ in range(44):
        m=(lo+hi)/2
        low=(w*logistic(off+m)).sum(axis=0)<w.sum(axis=0)*mean
        lo=np.where(low,m,lo);hi=np.where(low,hi,m)
    return np.where(w.sum(axis=0)>0,(hi+lo)/2,0)
class StealLaw:
    def __init__(self,year=2026,prior_scale=1.,seasons=2):
        self.year=year;self.prior_scale=prior_scale
        all_rows=pd.read_csv(DATA/'decisions.csv.gz')
        t=all_rows[(all_rows.year<year)&(all_rows.year>=year-seasons)]
        self.ids=np.sort(t.runner.unique());self.lookup={j:i for i,j in enumerate(self.ids)}
        sp=pd.read_csv(SPEED).query('speed_year==@year-1').set_index('player_id')
        self.speeds=sp.group.to_dict();self.q=np.array([self.speeds.get(int(i),-1) for i in self.ids],int)
        self.physical=np.zeros(24);self.pooled=np.zeros((24,2));self.free=np.zeros(24);self.free[:]=1
        for r in pd.read_csv(RUN).query('year==@year-1').itertuples():
            if r.state%8 not in MASKS:continue
            cat=event_code(r.state%8,r.state//8,r.family,(r.d1,r.d2,r.d3),r.next_state,r.runs)
            if cat:self.pooled[r.state,0 if cat=='s' else 1]+=r.probability
            else:self.free[r.state]-=r.probability
            self.physical[r.state]=r.physical_actions
        def build(table,column):
            idx=pd.MultiIndex.from_product([self.ids,STATES],names=['runner','state'])
            return table[table.decision.isin(column)].groupby(['runner','state']).n.sum().reindex(idx,fill_value=0).to_numpy().reshape(len(self.ids),len(STATES)).astype(float)
        self.n=build(t,['s','f','bat','other']);self.a=build(t,['s','f']);self.s=build(t,['s'])
        last=t[t.year==year-1]
        n0=build(last,['s','f','bat','other']); a0=build(last,['s','f']);s0=build(last,['s']);w=build(t,['s','f','bat']);w0=build(last,['s','f','bat'])
        np.testing.assert_allclose((s0.sum(axis=0)/n0.sum(axis=0)),self.pooled[STATES,0],atol=2e-14,rtol=0)
        np.testing.assert_allclose((a0.sum(axis=0)-s0.sum(axis=0))/n0.sum(axis=0),self.pooled[STATES,1],atol=2e-14,rtol=0)
        np.testing.assert_allclose(w0.sum(axis=0)/n0.sum(axis=0),self.free[STATES],atol=2e-14,rtol=0)
        self.base=np.stack([logit(a0.sum(0)/w0.sum(0)),logit(s0.sum(0)/a0.sum(0))])
        assert np.isfinite(self.base).all()
        self.groupcoef=[];self.groupadjust=[];self.playercoef=[];self.playersd=[];self.cdf=[];self.indadjust=[]
        for dim,(n,y,reference,gsd,psd) in enumerate([(w,self.a,w0,.8,.95),(self.a,self.s,a0,.5,.45)]):
            base=self.base[dim]
            gcounts=np.array([n[self.q==g].sum(axis=0) for g in range(5)])
            gy=np.array([y[self.q==g].sum(axis=0) for g in range(5)])
            g,_,_=distribution(gy,gcounts,np.tile(base,(5,1)),gsd)
            # Anchor speed effects to the previous-year league reference. Missing
            # speed is already exactly at its pooled intercept.
            qknown=self.q>=0
            group=np.r_[0.,g]
            goff=base+group[1+self.q,None]
            adj=correction(goff,reference,logistic(base),qknown)
            goff+=qknown[:,None]*adj
            ind,sd,cdf=distribution(y,n,goff,psd*prior_scale)
            has=n.sum(axis=1)>0
            corr=correction(goff+ind[:,None],reference,logistic(base),has)
            self.groupcoef.append(group);self.groupadjust.append(adj);self.playercoef.append(ind);self.playersd.append(sd);self.cdf.append(cdf);self.indadjust.append(corr)
    def coefficients(self,ids,dim,draw=None):
        ix=np.array([self.lookup.get(int(i),-1) for i in ids])
        observed=(ix>=0)&((self.n if dim==0 else self.a).sum(axis=1)[ix]>0)
        v=np.where(observed,self.playercoef[dim][ix],0.)
        if draw is not None:
            # Distinct deterministic quantiles keyed to draw, year, dimension and
            # player; a player uses the identical residual across all slots/states.
            prior=np.exp(-.5*(GRID/((.95,.45)[dim]*self.prior_scale))**2);prior=np.cumsum(prior/prior.sum())
            for k,id_ in enumerate(ids):
                if id_ <0:continue
                u=np.random.default_rng(np.random.SeedSequence([62041,int(self.year),int(id_),dim,int(draw)])).random()
                post=self.cdf[dim][ix[k]] if observed[k] else prior
                v[k]=GRID[min(len(GRID)-1,int(np.searchsorted(post,u)))]
        return v,observed
    def probabilities(self,player_ids,groups,candidate='individual_full',draw=None):
        ids=np.asarray(player_ids,int);groups=np.asarray(groups,int)
        assert ids.shape==groups.shape and ids.ndim==1 and np.isin(groups,range(-1,5)).all()
        if candidate not in CANDIDATES:raise ValueError(candidate)
        v=np.tile(self.pooled,(len(ids),1,1))
        if candidate=='pooled':return v
        w=[]
        for dim in range(2):
            gs=dim==0 or candidate!='individual_attempt'
            b=np.broadcast_to(self.base[dim],(len(ids),len(STATES))).copy()
            if gs:b+=self.groupcoef[dim][groups+1,None]+(groups>=0)[:,None]*self.groupadjust[dim]
            individual=candidate in ('individual_full','individual_attempt','individual_speed_success') if dim==0 else candidate=='individual_full'
            if individual:
                cf,observed=self.coefficients(ids,dim,draw)
                b+=cf[:,None]+observed[:,None]*self.indadjust[dim]
            w.append(logistic(b))
        a=w[0]*self.free[STATES];v[:,STATES,0]=a*w[1];v[:,STATES,1]=a*(1-w[1])
        assert np.isfinite(v).all() and np.all(v>=0) and np.all(v.sum(axis=2)<=self.free+1e-14)
        return v
    def profile_table(self):
        vals=self.probabilities(self.ids,self.q)
        groups=np.array(self.q)
        return pd.DataFrame(dict(runner=self.ids,group=groups,history_decisions=self.n.sum(1).astype(int),
            history_attempts=self.a.sum(1).astype(int),history_success=self.s.sum(1).astype(int),
            attempt_offset=self.playercoef[0],success_offset=self.playercoef[1],attempt_sd=self.playersd[0],success_sd=self.playersd[1],
            attempt_s1=vals[:,1].sum(1),success_s1=vals[:,1,0]/vals[:,1].sum(1)))

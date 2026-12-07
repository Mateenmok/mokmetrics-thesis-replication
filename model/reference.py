"""Absolute-identity physical-action linear equations; independent of native stealing closure.

Also exposes eventual scoring and reaching scoring position for an incumbent in any
one of the 594 states, for numerical comparison with a tagged-runner forecast.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from .reference_edges import Law, RUN, binflat

class Reference:
    def __init__(self):
        self.law=L=Law()
        r=pd.read_csv(RUN).query('year==2025')
        by={s:list(x.itertuples()) for s,x in r.groupby('state')}
        self.action=np.zeros(len(L.src),dtype=int)-1
        self.incumbent=self.action.copy()
        self.pooled=np.zeros((24,2))
        for source,(due,outs,*men) in enumerate(L.states):
            rows=np.flatnonzero((L.src==source)&~L.bat)
            state=L.state24[source];mask=state%8
            for ix,entry in zip(rows,by.get(state,[]),strict=True):
                assert L.weights[ix,0]==entry.probability
                if entry.runs or mask not in (1,2,5):continue
                base=2 if mask==2 else 1
                other=3 if mask==5 else 0
                acct=men[base-1]
                ds=(entry.d1,entry.d2,entry.d3)
                success=entry.family=='stolen_base' and ds[base-1]==base+1 and entry.next_state//8==outs
                caught=entry.family=='caught_stealing' and ds[base-1]==0 and entry.next_state//8==outs+1
                if not (success or caught):continue
                if other and ds[other-1]!=(other if entry.next_state<24 else -1):continue
                assert acct>=0
                action=int(caught)
                self.action[ix]=action
                self.incumbent[ix]=acct
                self.pooled[state,action]=entry.probability
        self.adjust=self.action>=0
        self.edges=np.flatnonzero(self.adjust)
        self.loc={(due,outs,*people):i for i,(due,outs,*people) in enumerate(L.states)}
    def probabilities(self,p,g,rates):
        L=self.law
        _,n=L.bat,L.n
        groups=np.where(L.cond,1+g[L.target],0)
        w=L.weights[np.arange(len(groups)),groups].copy()
        r=self.edges
        w[r]=rates[self.incumbent[r],L.st[r],self.action[r]]
        bat_mass=1-binflat(L.src[~L.bat],w[~L.bat],n)
        bat=L.bat
        w[bat]*=p[L.due[bat],L.event[bat]]*(bat_mass/L.pbat)[L.src[bat]]
        assert np.min(w)>=0 and np.max(np.abs(binflat(L.src,w,n)-1))<1e-12
        return w,bat_mass
    def solve(self,p,g,rates,horizon=9):
        l=self.law;n=l.n
        w,d=self.probabilities(p,g,rates)
        live=l.live;ended=~live
        T=binflat(l.src[live]*n+l.dest[live],w[live],n*n).reshape(n,n)
        E=binflat(l.src[ended]*9+l.nextslot[ended],w[ended],n*9).reshape(n,9)
        R=binflat(l.src,w*l.run,n)
        sol=np.linalg.solve(np.eye(n)-T,np.column_stack((R,E)))
        carry=sol[l.sole,1:];ir=sol[l.sole,0]
        start=np.eye(9)[0];total=np.zeros(9)
        for _ in range(horizon):
            total+=start
            start=start@carry
        seeds=np.zeros(n);seeds[l.sole]=total
        visits=np.linalg.solve((np.eye(n)-T).T,seeds)
        flow=visits[l.src]*w;rp=l.pre
        incoming=binflat(l.dest[rp],flow[rp],n)
        Rlive=binflat(l.src[rp]*n+l.dest[rp],w[rp],n*n).reshape(n,n)
        has_endpoint=np.linalg.solve(np.eye(n)-Rlive,d)
        ix=l.st_due*24+l.state24
        wh=self.edges
        counts=binflat((self.incumbent[wh]*24+l.st[wh])*2+self.action[wh],flow[wh],9*24*2).reshape(9,24,2)
        return dict(runs=total@ir,inning_runs=ir,end_slots=carry,
             visits=binflat(ix,visits*d,216).reshape(9,24),
             pa_start_visits=binflat(ix,(visits-incoming)*has_endpoint,216).reshape(9,24),
             canonical_actions_by_runner=counts,
             runner_only_runs=(flow[~l.bat]*l.run[~l.bat]).sum(),
             runner_only_endings=flow[~l.bat&ended].sum(),
             physical=visits,terminal=visits*d,carry_error=max(abs(carry.sum(axis=1)-1)),
             residual=np.max(abs(sol-np.column_stack((R,E))-T@sol)))
    def tagged(self,p,g,rates,tag):
        """For states holding tag, hit the 'scores' or 'occupies 2B/3B alive' boundary."""
        l=self.law
        w,_=self.probabilities(p,g,rates)
        states=np.flatnonzero((l.ids==tag).any(axis=1))
        ix=np.full(l.n,-1);ix[states]=np.arange(len(states))
        active=(ix[l.src]>=0)
        home=(l.scorers==tag).any(axis=1)&active
        advance=(l.ids[:,1:]==tag).any(axis=1)
        rhs=binflat(ix[l.src[home]],w[home],len(states))
        interior=l.live&(ix[l.dest]>=0)&active
        n=len(states)
        T=binflat(ix[l.src[interior]]*n+ix[l.dest[interior]],w[interior],n*n).reshape(n,n)
        f=np.linalg.solve(np.eye(n)-T,rhs)
        # RISP endpoint requires being alive there after a play. A direct score
        # from first does not create a live RISP state on that play.
        T[advance[states]]=0.
        r=np.linalg.solve(np.eye(n)-T,advance[states].astype(float))
        return {i:(fs,fr) for i,fs,fr in zip(states,f,r)}

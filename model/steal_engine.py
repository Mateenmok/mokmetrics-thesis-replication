"""Runner-specific stand-alone SB/CS overlay for the frozen Model 3 batting kernel.

The rate input has axes absolute lineup slot, state (8*outs+base mask), and
clean standalone success / failure. These are unconditional physical-action
probabilities. The incumbent runner, rather than the hitter due, selects the row.
"""
import ctypes as ct
from graphlib import TopologicalSorter
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
FROZEN=HERE
from .combined import Combined, RUN, f64, i32
from .paths import NATIVE_CACHE

ORIGIN={1:1,5:1,2:2}  # 1-based base of the one runner being individualized.

def eligibility(row):
    """Canonical success or retirement. All other observed transitions stay pooled."""
    mask=row.state%8;outs=row.state//8
    which=ORIGIN.get(mask)
    if which is None or row.runs!=0:return -1
    destinations=(row.d1,row.d2,row.d3)
    for event,family in enumerate(('stolen_base','caught_stealing')):
        if row.family!=family:continue
        expected=[]
        for b in range(1,4):
            if b==which:expected.append(which+1 if event==0 else 0)
            elif mask & (1<<(b-1)) and not (event==1 and outs==2):expected.append(b)
            else:expected.append(-1)
        if tuple(expected)!=destinations:continue
        o=outs+event
        next_state=24 if o==3 else o*8+sum(1<<(d-1) for d in expected if d>0)
        if row.next_state==next_state:return event
    return -1

def replace_steal_traits(attempt_source,efficiency_source):
    """Combine unconditional attempt hazard from one profile and success fraction from another."""
    activity=f64(attempt_source);success=f64(efficiency_source)
    if activity.shape!=success.shape or activity.shape[-2:]!=(24,2):raise ValueError('Shape must end in (24,2).')
    a=activity.sum(axis=-1);total=success.sum(axis=-1)
    if np.any((total==0)&(a>0)):raise ValueError('Missing conditional efficiency with positive attempts.')
    s=np.divide(success[...,0],total,out=np.zeros_like(a),where=total>0)
    return np.stack((a*s,a*(1.-s)),axis=-1)

def _native():
    src=HERE/'steal_closure.cpp';lib=NATIVE_CACHE/('mok-steal-'+hashlib.sha256(src.read_bytes()).hexdigest()[:16]+'.so')
    if not lib.exists():
        with tempfile.TemporaryDirectory(dir=lib.parent) as td:
            dest=Path(td)/'kernel.so'
            subprocess.run(['c++','-O3','-std=c++17','-fPIC','-shared',str(src),'-o',str(dest)],check=True)
            dest.replace(lib)
    dll=ct.CDLL(str(lib));fn=dll.make_closure
    I=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    D=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    fn.argtypes=[ct.c_int]+[I]*7+[D,D,I,I]+[D]*5+[ct.c_int]
    fn.restype=ct.c_int
    return dll,fn

class Individual:
    def __init__(self, batting_frame=None, runner_frame=None):
        frame=pd.read_csv(RUN).query('year==2025') if runner_frame is None else runner_frame.copy()
        self.base=Combined(batting_frame,frame)
        self.n=self.base.nstates
        groups={k:list(g.itertuples(index=False)) for k,g in frame.groupby('state')}
        self.pooled=np.zeros((24,2));self.active=np.zeros(24,dtype=bool)
        for s,group in groups.items():
            mask=s%8
            if mask not in ORIGIN:continue
            for t in (0,1):
                rows=[r.probability for r in group if eligibility(r)==t]
                if len(rows)!=1:raise ValueError(f'Expected a unique canonical branch for state {s}, outcome {t}.')
                self.pooled[s,t]=rows[0]
            self.active[s]=True
        if sum(self.active)!=9:raise ValueError('All supported states require two observed branches.')
        offsets=[0];targets=[];rewards=[];kinds=[];probs=[];ages=[];pred={k:set() for k in range(self.n)}
        for physical,s in enumerate(self.base.state24):
            mask=s%8;ages.append(self.base.state[physical][ORIGIN[mask]] if mask in ORIGIN else 0)
            for edge,r in zip(self.base.run_edges[physical],groups.get(s,[]),strict=True):
                dest,ds,reward,p=edge;assert p==r.probability and ds==(r.d1,r.d2,r.d3)
                if dest>=0:pred[dest].add(physical)
                targets.append(dest);rewards.append(reward);kinds.append(eligibility(r));probs.append(p)
            offsets.append(len(targets))
        self.ages=i32(ages)
        self.runner_ids=(np.arange(9)[:,None]-self.ages[None,:])%9
        self.closure_inputs=tuple(i32(x) for x in (list(TopologicalSorter(pred).static_order()),offsets,targets,rewards,kinds,ages,self.base.state24))+(f64(probs),)
        self.native_lib,self.close=_native()
        # Derive the packing pattern from structural reachability. A rare branch may
        # have zero weight in a resample, yet a counterfactual can still select it.
        neighbors=[set() for _ in range(self.n)]
        for to,starts in pred.items():
            for start in starts:neighbors[start].add(to)
        reachable=[{j} for j in range(self.n)]
        for s in reversed(self.closure_inputs[0]):
            for j in neighbors[s]:reachable[s].update(reachable[j])
        self.off=i32(np.r_[0,np.cumsum([len(ids) for ids in reachable])])
        self.col=i32([j for ids in reachable for j in sorted(ids)])

    def _evaluate(self,players,groups,runner_rates,horizon,detail):
        p,g=self.base._arguments(players,groups)
        if not isinstance(horizon,(int,np.integer)) or horizon<1:raise ValueError('Positive full-inning horizon required.')
        rates=np.broadcast_to(self.pooled,(9,24,2)) if runner_rates is None else runner_rates
        rates=f64(rates)
        if rates.shape!=(9,24,2) or not np.isfinite(rates).all() or (rates<0).any() or rates.max()>1:
            raise ValueError('Steal rates must be 9 × 24 × (SB, CS) unconditional action probabilities.')
        if (rates[:,~self.active]!=0).any():raise ValueError('Rates outside supported states must be zero.')
        n=self.n
        F=np.empty((9,n,n) if detail else 1)
        proceed=np.empty((9,len(self.col)));er=np.empty((9,n));end=np.empty_like(er);d=np.empty_like(er)
        rc=self.close(n,*self.closure_inputs,rates,self.off,self.col,proceed,er,end,d,F,int(detail))
        if rc:raise ValueError(f'Invalid action mass or closure, code {rc}.')
        out=np.zeros(528+9*n)
        rc=self.base.fn(*self.base.sizes,self.base.state24,*self.base.inputs,self.off,self.col,proceed,er,end,d,p,g,horizon,1,out)
        if rc:raise ArithmeticError('Frozen game evaluator failed its absorption / conservation checks.')
        tail,m=out[514:516]
        bound=0 if tail==0 else (tail*12/m*horizon*(horizon+1)/2 if m>0 else np.inf)
        if not np.isfinite(out).all() or bound>1e-8:raise ArithmeticError('Unable to bound truncation error.')
        if not detail:return out[0],out[1:217].reshape(9,24)
        visits=np.einsum('di,dij->dj',out[528:].reshape(9,n),F)
        terminal=visits*d
        # Expected numbers of target actions, keyed by the incumbent, not the batter.
        action_counts=np.zeros((9,24,2))
        for k in (0,1):
            byrunner=rates[self.runner_ids,self.base.state24[None,:],k]*visits
            np.add.at(action_counts[:,:,k],(self.runner_ids,np.broadcast_to(self.base.state24,(9,n))),byrunner)
        return dict(runs=out[0],physical_visits=visits,terminal_visits=terminal,
            visits=out[1:217].reshape(9,24),pa_start_visits=out[217:433].reshape(9,24),
            end_slots=out[433:514].reshape(9,9),inning_runs=out[516:525],runner_only_runs=out[525],
            runner_only_endings=out[526],run_error_bound=bound,max_tail=tail,min_out_probability=m,
            canonical_actions_by_runner=action_counts)
    def score(self,players,groups,runner_rates=None,horizon=9):
        return self._evaluate(players,groups,runner_rates,horizon,False)
    def detail(self,players,groups,runner_rates=None,horizon=9):
        return self._evaluate(players,groups,runner_rates,horizon,True)

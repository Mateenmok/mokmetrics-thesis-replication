"""Eventual scoring for a named incumbent, conditioned on information at reach time."""
import ctypes as ct
import hashlib
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from model.api import FrozenModel
from model.paths import ROOT, DATA, NATIVE_CACHE

EVENTS=['ubb','hbp','single','double','triple','hr','strikeout','nonhit_nonK']
BAT=DATA/'batting_branches.csv'
RUN=DATA/'standalone.csv'


def branches():
    batting=pd.read_csv(BAT)
    cells=dict(tuple(batting.groupby(['outs','bases','event','group'])))
    rows=[];weight=[];pooled=np.zeros((24,2))
    for s in range(24):
        o,m=divmod(s,8)
        for e,event in enumerate(EVENTS):
            for q in range(-1,5):
                cell=cells.get((o,m,event,q),cells[(o,m,event,-1)])
                assert abs(cell.prob.sum()-1)<1e-10
                for r in cell.itertuples():
                    rows.append([s,e,q+1,o+r.outs_added,r.d0,r.d1,r.d2,r.d3,-1]);weight.append(r.prob)
    for r in pd.read_csv(RUN).query('year==2025').itertuples():
        o,m=divmod(r.state,8); dest=[r.d1,r.d2,r.d3];t=-1
        # Determine canonical branches from physical destinations and source family,
        # independently from the full-game evaluator's labeled-state indexing.
        if m in (1,2,5) and r.runs==0:
            origin=2 if m==2 else 1
            if r.family=='stolen_base' and dest[origin-1]==origin+1 and r.next_state//8==o:t=0
            if r.family=='caught_stealing' and dest[origin-1]==0 and r.next_state//8==o+1:t=1
            if t>=0 and m==5 and dest[2]!=(3 if r.next_state<24 else -1):t=-1
        if t>=0:
            assert pooled[r.state,t]==0
            pooled[r.state,t]=r.probability
        rows.append([r.state,8,0,r.next_state//8,0,*dest,t]);weight.append(r.probability)
    return np.array(rows,'i4'),np.array(weight),pooled

def tag_kernel():
    src=ROOT/'model/tagged.cpp'
    lib=NATIVE_CACHE/('tagged-'+hashlib.sha256(src.read_bytes()).hexdigest()[:16]+'.so')
    if not lib.exists():
        with tempfile.TemporaryDirectory(dir=NATIVE_CACHE) as td:
            fresh=Path(td)/'tagged.so'
            subprocess.run(['c++','-O3','-std=c++17','-fPIC','-shared',str(src),'-o',str(fresh)],check=True)
            fresh.replace(lib)
    fun=ct.CDLL(str(lib)).tagged
    iarr=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    darr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    fun.argtypes=[ct.c_int,ct.c_int,iarr,darr,darr,darr,iarr,iarr,iarr,darr,iarr]
    fun.restype=ct.c_int
    return fun


def predict(current, occup, states):
    fm=FrozenModel()
    ids=np.column_stack((np.zeros(len(states),np.int32),current,occup))
    people,ix=np.unique(ids,return_inverse=True)
    ix=np.ascontiguousarray(ix.reshape(ids.shape),np.int32)
    states=np.ascontiguousarray(states,np.int32)
    desc,w,pooled=branches()
    g=fm.history.groups(people)
    actions=fm.law.probabilities(people,g,'individual_attempt')
    fn=tag_kernel()
    p_new=fm.history.probabilities(people,'equal_150')
    p_old=fm.batting_law(fm.history.probabilities(people,'one_150'))
    result={}
    for name,p,law,between in [
        ('runner',p_old,np.zeros_like(actions),False),
        ('runner_events',p_old,np.broadcast_to(pooled,actions.shape),True),
        ('fixed',fm.batting_law(p_new),actions,True),
        ('situational',fm.batting_law(p_new,'situational'),actions,True)
    ]:
        weights=w if between else np.where(desc[:,1]<8,w,0.)
        y=np.zeros((len(ix),2));depth=np.zeros(len(ix),np.int32)
        rc=fn(len(ix),len(desc),desc,weights,np.ascontiguousarray(p),np.ascontiguousarray(law),g,ix,states,y,depth)
        if rc:raise ArithmeticError(f"Tagged forecast failed at row {rc}")
        result[name]=y[:,0]
    return result

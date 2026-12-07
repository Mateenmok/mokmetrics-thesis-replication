"""Two-round constrained challenger search selected in the original development audit."""
from functools import lru_cache
from itertools import combinations
import numpy as np
from .posterior import arrays

@lru_cache(None)
def book():
    a,_=arrays()
    key=np.power(9,np.arange(9,dtype=np.int64))
    values=a.astype(np.int64)@key
    perm=np.argsort(values)
    return key,values,values[perm],perm

def refine(r,p,actions):
    # Start from a wider proxy search. The core uses the same joint evaluator as the primary trial.
    start,forced=r.proposals(p,128,6)
    seed=np.unique(np.concatenate([start,forced,r.point_cells,np.asarray(list(r.named.values())),actions])).astype(int)
    known={}
    def add(addr):
        for c in np.unique(np.asarray(addr,dtype=int)//9):
            if c not in known:known[c]=r.score_cycle(p,c)
    def indexed():
        cyc=np.fromiter(known,int)
        ix=(9*cyc[:,None]+np.arange(9)).ravel()
        return ix,np.fromiter((v for row in known.values() for v in row),dtype=float,count=len(ix))
    key,codes,ordered,ref=book()
    slots=np.arange(9)
    s1,s2=np.array(list(combinations(range(9),2))).T
    delta=r.solo(p)-r.point_solo
    add(seed)
    def adj(addresses):
        a=r.orders[addresses].astype(int)
        neighbors=codes[addresses,None]+(a[:,s2]-a[:,s1])*(key[s1]-key[s2])
        return ref[np.searchsorted(ordered,neighbors)]
    # The unconstrained hill climb qualifies this superset for direct global comparisons.
    old=-1
    while True:
        ix,v=indexed();best=int(min(ix[v==v.max()]))
        if best==old:break
        add(adj(np.array([best])).ravel());old=best
    # Two rounds of constrained neighborhood search. In every cell retain four proxy-favored
    # one-swap alternatives plus the two highest from the original fixed-score ledger.
    for _ in range(2):
        ix,v=indexed()
        cell=9*r.orders[ix]+slots
        mv=np.full(81,-np.inf)
        for j in range(9):np.maximum.at(mv,cell[:,j],v)
        win=np.full(81,2**31-1,dtype=np.int32)
        for j in range(9):
            col=cell[:,j];mask=v==mv[col];np.minimum.at(win,col[mask],ix[mask])
        assert np.max(win)<362880
        nb=adj(win)
        fit=(s1[None,:]!=(np.arange(81)%9)[:,None])&(s2[None,:]!=(np.arange(81)%9)[:,None])
        proxy=r.pointdiff[nb]+delta[r.orders[nb],slots].sum(axis=2)
        ranked=np.argsort(-np.where(fit,proxy,-np.inf),axis=1,kind='stable')[:,:4]
        fixed=np.argsort(-np.where(fit,r.pointdiff[nb],-np.inf),axis=1,kind='stable')[:,:2]
        add(np.take_along_axis(nb,np.concatenate([ranked,fixed],axis=1),axis=1).ravel())
    ix,v=indexed();champ=int(min(ix[v==v.max()]));mv=np.full((9,9),-np.inf)
    for j in range(9):np.maximum.at(mv[:,j],r.orders[ix,j],v)
    return champ,v.max(),162*(v.max()-mv),len(v)

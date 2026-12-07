"""Posterior challenger generation. Order addresses and original tie rules are preserved."""
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd
from model.api import EVENTS,load_rosters
from model.paths import DATA as MODEL_DATA
from .full import profiles, rotation, neutral
from .orders import order_array, flat_index

PHASES={"discovery":100132,"training":100192,"evaluation":100512}
TOL=1e-8
_LIBRARY_DIR=tempfile.TemporaryDirectory(prefix="lineup-nominate-")

@lru_cache(None)
def arrays():
    orders=np.ascontiguousarray(order_array(),dtype='uint8')
    return orders, np.ascontiguousarray(orders[::9],dtype='int32')

@lru_cache(None)
def nominate_fn():
    source=Path(__file__).with_name('nominate.cpp')
    dll=Path(_LIBRARY_DIR.name)/"nominate.so"
    subprocess.run(["c++","-O3","-shared","-fPIC","-std=c++17",str(source),"-o",str(dll)],check=True)
    func=ctypes.CDLL(str(dll)).nominate
    arr=lambda s:np.ctypeslib.ndpointer(dtype=s,flags='C_CONTIGUOUS')
    func.argtypes=[ctypes.c_int,arr('uint8'),arr('float64'),arr('float64'),ctypes.c_int,ctypes.c_int,arr('int32'),arr('int32')]
    func.restype=None
    return func


class Roster:
    def __init__(self,team,folder):
        self.team=team
        self.orders,self.cycles=arrays()
        rosters=load_rosters().query("team==@team and home_game==1")
        if len(rosters)!=9: raise ValueError(f"Unknown opening roster {team}")
        self.r,self.p,self.groups,self.rates,_=profiles(rosters)
        self.ids=self.r.player_id.to_numpy()
        game=int(rosters.game_pk.iloc[0])
        self.ledger=np.load(folder/f"{game}.npy",mmap_mode="r",allow_pickle=False).ravel()
        if self.ledger.size!=362880: raise ValueError("Incomplete point ledger")
        self.pointdiff=np.ascontiguousarray(162*(self.ledger-self.ledger.max()))
        self.point_best=int(self.ledger.argmax())
        with np.load(folder/f"{game}_placement.npz",allow_pickle=False) as z:
            np.testing.assert_array_equal(z["ids"],self.ids)
            self.named=dict(zip(z["names"].tolist(),z["named_indices"].tolist()))
            self.point_cells=z["best_indices"].ravel()
        self.base=neutral()
        self.point_solo=self.solo(self.p)
        self.simple="neutral_assignment"  # locked on opening-cohort comparison, before later games
        self.alpha=shapes(self.ids)
        np.testing.assert_allclose(self.alpha/self.alpha.sum(1)[:,None],self.p,rtol=0,atol=4e-15)

    def draws(self,phase,n):
        samples=np.stack([np.random.default_rng(np.random.SeedSequence([PHASES[phase],int(pid)])).dirichlet(a,n)
                          for pid,a in zip(self.ids,self.alpha)],axis=1)
        assert samples.min()>0 and np.max(np.abs(samples.sum(axis=2)-1))<2e-15
        return samples

    def score_cycle(self,p,idx):
        perm=self.cycles[idx]
        return rotation(p[perm],self.groups[perm],self.rates[perm])

    def solo(self,p):
        # Rotate a single incumbent at canonical position 0 through all nine possible starting slots.
        pp,gg,rr=self.base
        values=np.empty((9,9))
        for i in range(9):
            prob=pp.copy();prob[0]=p[i]
            g=gg.copy();g[0]=self.groups[i]
            rates=rr.copy();rates[0]=self.rates[i]
            values[i]=rotation(prob,g,rates)[(-np.arange(9))%9]*162
        return values

    def proposals(self,p,global_n=32,k=2):
        assert 0<global_n<=128 and 0<k<=8
        delta=np.ascontiguousarray(self.solo(p)-self.point_solo)
        global_ids=np.empty(global_n,np.int32);forced=np.empty(81*k,np.int32)
        nominate_fn()(len(self.orders),self.orders,self.pointdiff,delta,global_n,k,global_ids,forced)
        return global_ids,forced

    def search(self,p,actions,global_n=32,k=2):
        first,forced=self.proposals(p,global_n,k)
        seeds=np.unique(np.r_[first,forced,self.point_cells,list(self.named.values()),actions]).astype(int)
        evaluated={}
        def add(addresses):
            for cycle in np.unique(np.asarray(addresses,dtype=int)//9):
                if cycle not in evaluated:
                    evaluated[cycle]=self.score_cycle(p,cycle)
        add(seeds)
        previous=-1
        while True:
            best_cycle=max(evaluated,key=lambda c:(evaluated[c].max(),-c))
            champion=int(9*best_cycle+np.argmax(evaluated[best_cycle]))
            if champion==previous: break
            previous=champion
            arr=self.orders[champion].tolist()
            neighbors=[]
            for i in range(9):
                for j in range(i+1,9):
                    arr[i],arr[j]=arr[j],arr[i]
                    neighbors.append(flat_index(arr))
                    arr[i],arr[j]=arr[j],arr[i]
            add(neighbors)
        cycles=np.array(sorted(evaluated),int)
        indices=(9*cycles[:,None]+np.arange(9)).ravel()
        values=np.vstack([evaluated[c] for c in cycles]).ravel()
        best=self.orders[indices];constraints=np.full((9,9),-np.inf)
        for j in range(9):
            np.maximum.at(constraints[:,j],best[:,j],values)
        assert np.isfinite(constraints).all()
        fixed=np.asarray(actions,dtype=int)
        scores=values[np.searchsorted(indices,fixed)]
        return dict(best=champion,maximum=values.max(),scores=scores,costs=162*(values.max()-constraints),
                    solved=len(values),seed_best=int(first[0]))

@lru_cache(None)
def counts():
    previous=pd.read_csv(MODEL_DATA/"counts_2024.csv").set_index("player_id")[EVENTS]
    last=pd.read_csv(MODEL_DATA/"counts_2025.csv").set_index("player_id")[EVENTS]
    return previous,last

def shapes(ids):
    previous,last=counts()
    return (previous.reindex(ids,fill_value=0).to_numpy()+last.reindex(ids,fill_value=0).to_numpy()+
            150*last.sum().to_numpy()/last.to_numpy().sum())

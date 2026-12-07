"""Independent, absolute-lineup-slot implementation of the deterministic physical-action chain."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .combined import BAT, RUN, EVENTS
B=np.arange(9)

def binflat(k,w,n):
    return np.bincount(k,weights=w,minlength=n)

class Law:
    """Enumerate legal physical transitions directly from the two frozen CSVs."""
    def __init__(self):
        bat=pd.read_csv(BAT);run=pd.read_csv(RUN).query('year==2025')
        batcells=defaultdict(dict)
        for row in bat.itertuples(index=False):
            key=(EVENTS.index(row.event),row.outs,row.bases)
            ds=(row.d0,row.d1,row.d2,row.d3,row.outs_added,row.runs)
            batcells[key].setdefault(ds,{})[row.group]=row.prob
        runcells=defaultdict(list)
        for row in run.itertuples(index=False):
            runcells[row.state].append(((-1,row.d1,row.d2,row.d3),3 if row.next_state==24 else row.next_state//8,
                                        row.runs,row.probability))
        states=[(i,0,-1,-1,-1) for i in range(9)]
        index={s:i for i,s in enumerate(states)}
        rows=[];ws=[]
        for ix,(due,outs,*ids) in enumerate(states):
            assert due not in ids and len(set(k for k in ids if k>=0))==sum(k>=0 for k in ids)
            mask=sum(1<<i for i,id_ in enumerate(ids) if id_>=0);state=8*outs+mask
            prbat=1-sum(b[3] for b in runcells[state])
            def branch(ds,endouts,runs,event,qrunner,weights):
                isbat=event>=0;nextslot=(due+int(isbat))%9
                people=[due,*ids] if isbat else [-1,*ids]
                post=[-1,-1,-1];sc=[]
                for dest,person in zip(ds,people):
                    if dest==4:
                        assert person>=0;sc.append(person)
                    elif 1<=dest<=3:
                        assert person>=0 and post[dest-1]==-1;post[dest-1]=person
                assert len(sc)==runs
                if endouts<3:
                    signature=(nextslot,endouts,*post)
                    if signature not in index:
                        index[signature]=len(states);states.append(signature)
                    nxt=index[signature]
                else:
                    assert endouts==3 and post==[-1,-1,-1]
                    nxt=-1
                ambiguous=(isbat and endouts==3 and ds[0]==0 and 1+mask.bit_count()>endouts-outs+runs)
                rec=[ix,nxt,due,nextslot,event,qrunner,runs,ds[0],int(ambiguous),state,*((sc+[-1]*4)[:4])]
                rows.append(rec);ws.append(weights)
            for ds,aft,runs,prob in runcells[state]:
                branch(ds,aft,runs,-1,-1,np.full(6,prob))
            for e in range(8):
                selected=-1
                if e==2:selected=ids[1] if ids[1]>=0 else ids[0]
                elif e==3:selected=ids[0]
                for ds,mass in batcells[e,outs,mask].items():
                    weights=prbat*np.array([mass.get(i,mass[-1]) for i in [-1,0,1,2,3,4]])
                    branch(ds[:4],outs+ds[4],ds[5],e,selected,weights)
        self.states=np.array(states)
        self.n=len(states)
        assert self.n==594
        (self.src,self.dest,self.due,self.nextslot,self.event,self.target,self.run,
         self.d0,self.ambig,self.st,*who)=np.array(rows).T
        self.scorers=np.array(who).T
        self.weights=np.array(ws)
        self.live=self.dest>=0;self.bat=self.event>=0
        self.cond=self.target>=0
        self.state24=self.states[:,1]*8+sum((self.states[:,i]>=0)*(1<<(i-2)) for i in range(2,5))
        self.pbat=1-binflat(self.src[~self.bat],self.weights[~self.bat,0],self.n)
        self.st_due=self.states[:,0]
        self.ids=self.states[:,2:]
        self.pre=~self.bat & self.live
        self.sole=np.flatnonzero((self.ids==-1).all(axis=1)&(self.states[:,1]==0))
        assert np.array_equal(self.sole,np.arange(9))

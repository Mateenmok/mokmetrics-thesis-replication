"""Original legal joint advancement fitter, with explicit input and output locations."""
from collections import defaultdict
from itertools import product
import csv
from model.base import State, transition
import pandas as pd
MAPPING = {"uBB":"ubb", "HBP":"hbp", "1B":"single", "2B":"double", "3B":"triple",
           "HR":"hr", "K":"strikeout", **dict.fromkeys(("SF","FC","GDP","other_batting_out",
           "other_multi_out","reaching_error"),"nonhit_nonK")}
def get_branches(kernel):
    rows = defaultdict(dict)
    with kernel.open() as f:
        for row in csv.DictReader(f):
            before=8*int(row["outs_before"])+int(row["bases_before"])
            after=8*int(row["outs_after"])+int(row["bases_after"])
            q=float(row["probability"])
            assert abs(q-int(row["count"])/int(row["cell_n"]))<1e-14
            rows[row["event"],before][after,int(row["runs"])]=q
    assert len(rows)==96 and sum(map(len,rows.values()))==522
    for event in ("ubb","hbp","triple","hr"):
        for s in range(24):
            a=transition(State(s//8,s%8,0),event)
            rows[event,s]={((8*a.outs+a.bases),a.runs):1.0}
    assert all(abs(sum(v.values())-1)<1e-12 for v in rows.values())
    return rows


WEIGHT = 48
HITS = ("single", "double")
DESTS = ("d0", "d1", "d2", "d3")
DKEY = (*DESTS, "outs_added", "runs")
FEATURES = ["event","outs","bases","group"]
SITUATIONS = {"single_second":2, "double_first":1, "single_first":1}


def mask(dest):
    return sum(1 << (d-1) for d in dest if 0<d<4)


def base_list(b):
    return [i for i in range(1,4) if b & (1<<(i-1))]


def focal(event, b):
    if event=="single" and b&2:
        return 2
    if event in HITS and b&1:
        return 1
    return 0


def legal(dest, outs, b):
    ds=dest[:4]; added, runs=dest[4:]
    origins=[0,*base_list(b)]
    live=[d for d in ds if 0<d<4]
    assert len(set(live))==len(live) and ds.count(4)==runs
    assert all(ds[i]==0 for i in range(4) if i not in origins)
    assert 0<=outs+added<=3 and added>=0
    assert all(ds[i]==0 or ds[i]>=i for i in origins)
    surviving=[ds[i] for i in origins if ds[i]>0]
    assert surviving==sorted(surviving), (dest, b)
    if outs+added < 3:
        assert len(origins)==len(live)+added+runs
    else:
        assert not live and len(origins)>=added+runs


def joint(r):
    outs, b = divmod(int(r["state_before"]),8)
    eo, eb=divmod(int(r["state_after"]),8)
    ds=[0]+[int(r[f"runner{i}_after_base"] or 0) for i in (1,2,3)]
    # The batter is the only new identity and can occupy at most one base.
    survivors=set(base_list(eb)) - {d for d in ds if 0<d<4}
    runs=int(r["runs"]); own_run=r["batter_id"] in r["scoring_runner_ids"].split("|")
    assert len(survivors)<=1 and not (survivors and own_run)
    ds[0]=4 if own_run else next(iter(survivors),0)
    assert mask(ds)==eb
    dest=(*ds,eo-outs,runs)
    legal(dest,outs,b)
    return outs,b,dest


def donor_default(event,outs,b,end,runs):
    eo, eb = divmod(end,8)
    added=eo-outs
    origins=[0,*base_list(b)]
    if event in ("ubb","hbp"):
        ds=[1,0,0,0]
        for i in origins[1:]:
            ds[i]=i+1 if b & ((1<<i)-1)==(1<<i)-1 else i
    elif event in ("hr","triple"):
        ds=[4 if event=="hr" else 3,*[4 if i in origins else 0 for i in (1,2,3)]]
    else:
        choices=[]
        for dest in product(range(5),repeat=len(origins)):
            ds=[0]*4
            for i,d in zip(origins,dest):ds[i]=d
            try:
                legal((*ds,added,runs),outs,b)
            except AssertionError:
                continue
            if mask(ds)!=eb:continue
            # Generic field/strikeout fallback favors the batter retired, the
            # lead runner scoring and minimum displacement among legal mappings.
            weight = (ds[0]!=0, sum(i for i,d in enumerate(ds) if d==0 and i in origins),
                      sum(abs(d-i) for i,d in enumerate(ds) if 0<d<4),tuple(ds))
            choices.append((weight,ds))
        if not choices:
            raise ValueError((event,outs,b,end,runs))
        ds=min(choices)[1]
    result=(*ds,added,runs)
    legal(result,outs,b)
    assert mask(ds)==eb
    return result


def fitted_joint(training, directory):
    stage1=get_branches(directory/"stage1_kernel.csv"); results=[]; ta=defaultdict(int)
    for (ev,state),aggregates in sorted(stage1.items()):
        outs,b=divmod(state,8)
        counts=training[ev,outs,b,-1]; n=sum(counts.values())
        if ev in HITS:
            assert n>0
            baseline={branch:k/n for branch,k in counts.items()}
        else:
            baseline={}
            for (end,runs),q in aggregates.items():
                matches={branch:k for branch,k in counts.items() if
                         8*(outs+branch[4])+mask(branch[:4])==end and branch[5]==runs}
                if matches:
                    ct=sum(matches.values())
                    for branch,k in matches.items():baseline[branch]=q*k/ct
                    ta["archive_aggregate_matched"]+=1
                else:
                    branch=donor_default(ev,outs,b,end,runs)
                    baseline[branch]=q
                    ta["archive_aggregate_rule" if ev in ("ubb","hbp","triple","hr") else "archive_aggregate_missing_donor"]+=1
            for (end,runs),q in aggregates.items():
                fitted=sum(qb for branch,qb in baseline.items() if 8*(outs+branch[4])+mask(branch[:4])==end and branch[5]==runs)
                assert abs(q-fitted)<1e-11
        groups=range(-1,5) if focal(ev,b) else [-1]
        for g in groups:
            source_counts=training[ev,outs,b,g]; n_group=sum(source_counts.values())
            s=0
            for branch,pool in sorted(baseline.items()):
                q=(source_counts[branch]+WEIGHT*pool)/(n_group+WEIGHT) if g>=0 else pool
                assert q>0; s+=q
                results.append(dict(zip(FEATURES,(ev,outs,b,g)))|dict(zip(DKEY,branch))|
                               dict(prob=f"{q:.17g}",count=source_counts[branch],cell_n=n_group))
            assert abs(s-1)<1e-12
    pd.DataFrame(results).to_csv(directory/"batting_branches.csv",index=False)

"""Verify historical figures and published comparisons using aggregate or raw-rebuilt results."""
import argparse
import csv
import json
import math
from pathlib import Path

REFERENCE=Path(__file__).resolve().parents[2]/'data/historical'


def same(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            same(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b,strict=True):
            same(x,y)
    else:
        try:
            equal=math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-12)
        except (TypeError,ValueError):
            equal=a==b
        assert equal,(a,b)


def read(path):
    if path.suffix=='.csv':
        with path.open(newline='') as f:
            return list(csv.DictReader(f))
    return json.loads(path.read_text())


def verify(working):
    for p in REFERENCE.iterdir():
        if p.suffix in {'.csv','.json'}:
            same(read(p),read(working/p.name))
    f=read(working/'historical_results.json')
    team=read(working/'team_benchmarks.json')
    totals=f['totals']
    assert totals['games']==7288 and totals['complete_halves']==116432
    assert sum(v['n'] for v in f['re24'].values())==510734
    e=lambda s:f['re24'][str(s)]['remaining']/f['re24'][str(s)]['n']
    assert [round(e(1+k)-e(k),3) for k in (0,8,16)]==[.396,.261,.128]
    assert round((e(1)-e(8))/(e(2)-e(8)),3)==.704
    assert sum(f['converted_by_event'].values())==totals['converted']==47002
    assert round(100*totals['converted']/totals['opportunities'],1)==28.2
    assert round(100*totals['runs_on_homers']/totals['runs'],1)==40.8
    assert f['lone_third_one_out']['batted_out']=={'n':1630,'scored':804}
    assert f['risp_prediction']['at_bats']==26534 and f['risp_prediction']['hitters']==326
    assert round(f['risp_prediction']['delta_log_loss'],6)==.000023
    assert [round(v,1) for k,v in sorted(f['hypothetical_homer_runs_per_162'].items()) if k in ('3','4')]==[58.1,58.3]
    assert sum(int(r['pa']) for r in read(working/'f2_opportunities.csv'))==549224
    assert round(team['pooled']['wrc_plus']['slope']*10,3)==.387
    assert round(team['pooled']['baseruns_official_per_game']['correlation'],3)==.954
    assert team['residual_extrema']=={'KC':40,'TB':-38}
    print('Historical exposure, conversion, speed, RE24, RISP and benchmark estimates verified.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=REFERENCE)
    verify(p.parse_args().results)

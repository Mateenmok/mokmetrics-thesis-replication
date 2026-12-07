"""Refit the frozen 2026 model inputs from Retrosheet, Savant and the historical MLB ledgers."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
import gzip
import io
from itertools import groupby
from math import ceil
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd

from model.api import EVENTS
from model.steal_events import MASKS, event_code
from model.tilt import fit
from .movements import fitted_joint, focal, joint, MAPPING
from .benchmark import environment


def retrospective(path, directory):
    aggregate = Counter()
    with zipfile.ZipFile(path) as archive, archive.open('2025plays.csv') as stream:
        rows=csv.DictReader(io.TextIOWrapper(stream, encoding='utf-8-sig', newline=''))
        seen=set()
        for gid, record in groupby((x for x in rows if x['gametype']=='regular'),key=lambda r:r['gid']):
            assert gid not in seen
            seen.add(gid)
            game=list(record)
            for i,r in enumerate(game):
                def val(k): return int(r[k] or 0)
                if val('inning')>9 or r['pbp']!='full' or not val('pa'): continue
                if i==len(game)-1 and (val('outs_post')<3 or (val('inning')>=9 and r['top_bot']=='1' and val('score_h')+val('runs')>val('score_v'))): continue
                if val('single'): ev='single'
                elif val('double'): ev='double'
                elif val('k'): ev='strikeout'
                elif val('sf') or (val('ab') and not any(val(t) for t in ['triple','hr'])): ev='nonhit_nonK'
                else: continue
                def mask(when): return sum(1<<(b-1) for b in (1,2,3) if r[f'br{b}_{when}'])
                aggregate[ev,val('outs_pre'),mask('pre'),val('outs_post'),mask('post'),val('runs')]+=1
    assert len(aggregate)==522 and sum(aggregate.values())==156787
    totals=Counter()
    for key,n in aggregate.items(): totals[key[:3]]+=n
    columns='event outs_before bases_before outs_after bases_after runs count cell_n probability'.split()
    order=['single','double','strikeout','nonhit_nonK']
    with (directory/'stage1_kernel.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(columns)
        for key in sorted(aggregate,key=lambda k:(order.index(k[0]),*k[1:])):
            n=aggregate[key];total=totals[key[:3]];writer.writerow([*key,n,total,n/total])


def eligible(pa_path):
    pa=pd.read_csv(pa_path,usecols=['season','game_pk','at_bat_index','batter_id','credited_batter_id','nonab_interference_or_shift_award','plate_appearance_outcome','inning','outs_terminal_pre','bases_terminal_pre'])
    excluded={'intent_walk','sac_bunt','sac_bunt_double_play','catcher_interf'}
    positive={'walk':'UBB','hit_by_pitch':'HBP','single':'1B','double':'2B','triple':'3B','home_run':'HR','strikeout':'K','strikeout_double_play':'K'}
    other={'sac_fly','sac_fly_double_play','field_out','force_out','grounded_into_double_play','field_error','fielders_choice','fielders_choice_out','double_play','triple_play','batter_interference'}
    pa=pa[(pa.nonab_interference_or_shift_award==0)&~pa.plate_appearance_outcome.isin(excluded)].copy()
    assert set(pa.plate_appearance_outcome)<=set(positive)|other
    pa['player_id']=pa.credited_batter_id.fillna(pa.batter_id).astype(int)
    pa['event']=pa.plate_appearance_outcome.map(positive).fillna('NH')
    return pa


def batting(pa_path, speed_dir, event_path, out):
    pa=eligible(pa_path).query('season<2026')
    groups=[]
    for year in [2024,2025]:
        h=pa[pa.season==year].groupby(['player_id','event']).size().unstack(fill_value=0)
        h[EVENTS].to_csv(out/f'counts_{year}.csv')
        speed=pd.read_csv(speed_dir/f'sprint-speed-{year}.csv').dropna(subset='sprint_speed').query('competitive_runs >= 10')
        v=sorted(speed.sprint_speed);cuts=[v[ceil(i*len(v)/5)-1] for i in range(1,5)]
        groups.extend((year,int(s.player_id),bisect_left(cuts,s.sprint_speed)) for s in speed.itertuples())
    speed=pd.DataFrame(groups,columns=['speed_year','player_id','group'])
    speed.to_csv(out/'groups.csv',index=False)
    events=pd.read_csv(event_path,usecols=['game_pk','at_bat_index','state_before','is_pa','complete_half']).query('is_pa==1 and complete_half==1')
    t=pa[pa.inning<=8].merge(events,on=['game_pk','at_bat_index'],validate='one_to_one')
    assert (t.state_before==t.outs_terminal_pre*8+t.bases_terminal_pre).all()
    _,who=np.unique(t[['season','player_id']].to_numpy(),axis=0,return_inverse=True)
    ix=np.ravel_multi_index((who,t.state_before,t.event.map(dict(zip(EVENTS,range(8))))),(max(who)+1,24,8))
    a=np.bincount(ix,minlength=(max(who)+1)*24*8).reshape(-1,24,8)
    tilt,w,_,_=fit(a,100);np.savez_compressed(out/'tilt.npz',tilt=tilt,weights=w)
    return {(y,i):g for y,i,g in groups}


def family(ev):
    if ev in {'SB','CS','multiple_attempts','wild_pitch','passed_ball'}:
        return {'SB':'stolen_base','CS':'caught_stealing'}.get(ev,ev)
    if ev.startswith('pickoff_error'): return 'pickoff_error'
    if ev.startswith('pickoff_'): return 'pickoff'
    return 'other'


def physical(event_path, reach_path, speed, out):
    with gzip.open(reach_path,'rt') as f:
        starts={(int(r['game_pk']),int(r['reach_at_bat_index']),int(r['reach_action_index'])):
                (int(r['original_runner_id']), [(int(i),int(a),int(pre),int(post)) for i,a,pre,post in re.findall(r'(\d+):(\d+):(\d+)>(\d+)',r['substitution_path'])])
                for r in csv.DictReader(f) if int(r['inning'])<=9}
    donors=defaultdict(Counter); physical=Counter(); move=Counter();decisions=Counter();heldout_decisions=Counter();held=Counter()
    with gzip.open(event_path,'rt') as f:
        prev=None
        for r in csv.DictReader(f):
            year=int(r['season']); gid=int(r['game_pk']);inn=int(r['inning']);a=int(r['action_index']);ix=int(r['at_bat_index'])
            if inn>9:continue
            q=(gid,inn,r['half_inning'])
            if q!=prev:incumbents={};prev=q
            state=int(r['state_before']);outcount,mask=divmod(state,8);pa=r['is_pa']=='1'
            def identity(b):
                original,subs=incumbents[int(r[f'runner{b}_slot_before'])]
                for i,j,old,new in subs:
                    if (i,j)<=(ix,a):
                        assert original==old
                        original=new
                return original
            kind=MAPPING.get(r['event'])
            if year>=2025 and pa and kind and not (r['half_end']=='1' and (r['walkoff']=='1' or r['complete_half']=='0')):
                o,b,branch=joint(r)
                gbase=focal(kind,b)
                group=speed.get((year-1,identity(gbase)),-1) if gbase else -1
                if year==2025 and kind in ('single','double','strikeout','nonhit_nonK'):
                    donors[kind,o,b,-1][branch]+=1
                    if group>=0:donors[kind,o,b,group][branch]+=1
                if year==2026 and kind=='double' and b&1:
                    held[gid,o,b,group,int(branch[1]==4)]+=1
            if inn<=8 and r['complete_half']=='1':
                ds=tuple(int(r[f'runner{i}_after_base']) if r[f'runner{i}_after_base'] else -1 for i in (1,2,3))
                if mask in MASKS:
                    key=event_code(mask,outcount,r['event'],ds,int(r['state_after']),int(r['runs'])) if not pa else None
                    decision=key or ('bat' if pa else 'other')
                    who=identity(MASKS[mask])
                    if year<=2025:decisions[year,who,state,decision]+=1
                    else:heldout_decisions[gid,who,state,decision]+=1
                if year==2025:
                    physical[state]+=1
                    if not pa:move[state,int(r['state_after']),family(r['event']),*ds,int(r['runs'])]+=1
            if (gid,ix,a) in starts:incumbents[int(r['batting_order_position'])]=starts[gid,ix,a]
    def save(name,rows,columns):pd.DataFrame(rows,columns=columns.split()).to_csv(out/name,index=False)
    save('heldout_actions.csv.gz',[(*k,v) for k,v in sorted(heldout_decisions.items())],'game runner state decision n')
    save('decisions.csv.gz',[(*k,v) for k,v in sorted(decisions.items())],'year runner state decision n')
    save('heldout_doubles.csv.gz',[(*k,v) for k,v in sorted(held.items())],'game outs bases group scored n')
    save('standalone.csv',[(2025,*k,v,physical[k[0]],v/physical[k[0]]) for k,v in sorted(move.items())],
         'year state next_state family d1 d2 d3 runs training_count physical_actions probability')
    fitted_joint(donors,out)


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--historical',type=Path,default=Path('build/historical'))
    ap.add_argument('--pa',type=Path);ap.add_argument('--events',type=Path);ap.add_argument('--reaches',type=Path)
    ap.add_argument('--speed-dir',type=Path,default=Path('data/raw/statcast'))
    ap.add_argument('--retrosheet',type=Path,default=Path('data/raw/retrosheet/2025plays.zip'))
    ap.add_argument('--out',type=Path,default=Path('build/refit'))
    args=ap.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    event=args.events or args.historical/'event_ledger.csv.gz'
    retrospective(args.retrosheet,out)
    speed=batting(args.pa or args.historical/'plate_appearances.csv.gz',args.speed_dir,event,out)
    physical(event,args.reaches or args.historical/'opportunity_ledger.csv.gz',speed,out)
    environment(event,out)
    print("Rebuilt the 2026 fitted model inputs in",out)
if __name__=='__main__':main()

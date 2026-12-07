"""Rebuild the eight-inning, fixed-nine and conditional-reach populations from authorized source files."""
import argparse
import csv
from collections import Counter
import gzip
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from model.paths import ROOT
from .validate import EVIDENCE, SLOTS
from .tagged import predict


def load(path):
    with gzip.open(path,'rt') as f:return json.load(f)


def starters(side):
    result={}
    for player in side['players'].values():
        code=int(player.get('battingOrder',0))
        if code in range(100,1000,100):
            slot=code//100
            assert slot not in result
            result[slot]=player['person']
    assert len(result)==9
    return [result[j] for j in range(1,10)]


def raw_populations(raw):
    games=[]
    for d in load(raw/'schedule.json.gz')['dates']:
        for g in d['games']:
            if g['gameType']=='R' and g['status']['detailedState'] in {'Final','Completed Early'}:
                games.append((g['gameDate'],g['gamePk'],g['teams']['home']['team']['id'],g['officialDate']))
    games=pd.DataFrame(games,columns=['time','pk','home','date']).sort_values(['time','pk']).drop_duplicates('pk')
    games['home_game']=games.groupby('home').cumcount()+1
    # Abbreviations on the paper are presentation labels. Club IDs control selection.
    club=pd.read_csv(EVIDENCE/'rosters.csv').set_index('team_id').team.to_dict()
    rows=[];nines=[];orders={}; starter_only={}
    for game in games.itertuples():
        feed=load(raw/f'game-{game.pk}.json.gz')['liveData']
        for side,half in [('home','bottom'),('away','top')]:
            box=feed['boxscore']['teams'][side]
            team=box['team']['id']
            start=starters(box)
            ids=[p['id'] for p in start];orders[game.pk,team]=np.array(ids)
            if side=='home' and game.home_game in [1,15,30,45,60,75]:
                nines.extend(dict(game_pk=game.pk,team_id=team,team=club[team],home_game=game.home_game,
                                  date=game.date,slot=k,player_id=p['id'],name=p['fullName']) for k,p in enumerate(start,1))
            plays=[p for p in feed['plays']['allPlays'] if p['about']['halfInning']==half and p['about']['inning']<=8]
            ended={p['about']['inning']:p['count']['outs'] for p in plays}
            if len(ended)!=8 or set(ended.values())!={3}:continue
            runs=sum(i[side].get('runs',0) for i in feed['linescore']['innings'][:8])
            assert runs==plays[-1]['result'][side+'Score']
            observed=set()
            for p in plays:
                observed.add(p['matchup']['batter']['id'])
                observed.update(r['details']['runner']['id'] for r in p['runners'] if 'runner' in r['details'])
                observed.update(e['player']['id'] for e in p['playEvents'] if e.get('details',{}).get('eventType')=='offensive_substitution' and e.get('player',{}).get('id'))
            starter_only[game.pk,team]=int(observed.issubset(set(ids)))
            rows.append(dict(game_pk=game.pk,team_id=team,runs=runs,**dict(zip(SLOTS,ids))))
    return orders,pd.DataFrame(rows),pd.DataFrame(nines),starter_only


def tag_cohort(hist,orders):
    starts={}
    with gzip.open(hist/'opportunity_ledger.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            if int(r['season'])!=2026 or int(r['inning'])>8:continue
            k=tuple(int(r[c]) for c in ('game_pk','reach_at_bat_index','reach_action_index'))
            assert k not in starts
            sub=[tuple(map(int,t)) for t in re.findall(r'(\d+):(\d+):(\d+)>(\d+)',r['substitution_path'])]
            starts[k]=(int(r['original_runner_id']),int(r['reach_base'][0]),int(r['outcome']=='scored'),sub)
    prev=None;episodes={};lookup={k:v.copy() for k,v in orders.items()}
    states=[];people=[];agenda=[];scores=[]
    with gzip.open(hist/'event_ledger.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            if r['season']!='2026' or int(r['inning'])>8 or r['is_pa']!='1':continue
            g,ab,act=[int(r[k]) for k in ('game_pk','at_bat_index','action_index')]
            slot=int(r['batting_order_position']);order=lookup[g,int(r['batting_team_id'])]
            order[slot-1]=int(r['batter_id'])
            half=(g,r['inning'],r['half_inning'])
            if half!=prev:episodes={};prev=half
            if r['complete_half']!='1' or (g,ab,act) not in starts:continue
            pid,b,y,subs=starts[g,ab,act];assert order[slot-1]==pid
            o,m=divmod(int(r['state_after']),8)
            occupant=np.zeros(3,dtype=int);occupant[b-1]=pid
            for j in (1,2,3):
                d=r[f'runner{j}_after_base']
                if d not in ('1','2','3'):continue
                oldslot=int(r[f'runner{j}_slot_before'])
                original,changes=episodes[oldslot]
                for bat,action,before,after in changes:
                    if (bat,action)>(ab,act):break
                    assert before==original;original=after
                occupant[int(d)-1]=original
            assert sum(1<<j for j in range(3) if occupant[j])==m
            episodes[slot]=(pid,subs)
            states.append((b,o,m));people.append(occupant);scores.append(y)
            agenda.append(order[(np.arange(9)+slot)%9].copy())
    states=np.array(states)
    pred=predict(np.array(agenda),np.array(people),states)
    table=pd.DataFrame(states,columns=['base','outs','mask']).assign(n=1,y=scores,**pred)
    return table.groupby(['base','outs','mask'],as_index=False).sum()


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--mlb-2026',type=Path,default=Path('data/raw/mlb/2026'))
    a.add_argument('--historical',type=Path,default=Path('build/historical'))
    a.add_argument('--out',type=Path,default=Path('build/ch4/cohorts'))
    a.add_argument('--tags',action='store_true',help='Also score all 50,871 tagged reaches in four specifications')
    q=a.parse_args();q.out.mkdir(parents=True,exist_ok=True)
    orders,field,nines,unsub=raw_populations(q.mlb_2026)
    for f,name,xy in [(nines,'rosters.csv',['game_pk','slot']),(field,'validation_field.csv.gz',['game_pk','team_id'])]:
        expected=pd.read_csv(EVIDENCE/name).set_index(xy).sort_index()
        actual=f.set_index(xy).sort_index()
        # Player names can change retrospectively. IDs define the scientific unit.
        cols=[c for c in actual.columns if c!='name']
        pd.testing.assert_frame_equal(actual[cols],expected[cols],check_dtype=False)
        f.to_csv(q.out/name,index=False)
    repeated=pd.read_csv(EVIDENCE/'historical_sides.csv')
    np.testing.assert_array_equal([unsub[pk,t] for t,pk in repeated[['team_id','game_pk']].to_numpy()],repeated.starter_only)
    print(f"Verified {len(field)} observed team sides, {nines.game_pk.nunique()} home nines and all repeated-order substitution flags.",flush=True)
    if q.tags:
        z=tag_cohort(q.historical,orders)
        sav=pd.read_csv(EVIDENCE/'tagged_cells.csv')[z.columns]
        pd.testing.assert_frame_equal(z,sav,atol=1e-8,rtol=1e-12)
        z.to_csv(q.out/'tagged_cells.csv',index=False)
        print(f"Verified {z.n.sum()} held-out tagged runners in {len(z)} cells under all four scoring laws.")
if __name__=='__main__':main()

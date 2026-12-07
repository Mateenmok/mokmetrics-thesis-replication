"""Compute Chapters 1–2 results using locally reconstructed research ledgers and speed exports."""
import argparse
import bisect
import csv
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from operator import itemgetter

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'data_acquisition'))
from play_by_play import event_counts
from sources import sources, verified
from . import risp, speed


def emit(path, records):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=records[0], lineterminator='\n')
        w.writeheader()
        w.writerows(records)


def groups(path):
    with gzip.open(path,'rt',newline='') as f:
        for pk, rows in groupby(csv.DictReader(f), itemgetter('game_pk')):
            yield pk,list(rows)


def speed_lookup(raw, files):
    import io
    result={}
    for year in range(2024,2027):
        source=verified(raw,files[f'statcast/sprint-speed-{year}.csv'])
        rows=csv.DictReader(io.StringIO(source.decode('utf-8-sig')))
        qualified={int(r['player_id']):float(r['sprint_speed']) for r in rows
                   if r['sprint_speed'] and int(r['competitive_runs'])>=10}
        ordered=sorted(qualified.values())
        cuts=[ordered[math.ceil(len(ordered)*q/5)-1] for q in range(1,5)]
        for i,s in qualified.items():
            result[year,i]=1+bisect.bisect_left(cuts,s)
    return result


def score_category(e, a):
    if e in {'single','double','triple'}:
        return 'non_hr_hit'
    if e=='home_run':
        return 'home_run'
    if e in {'fielders_choice','sac_bunt_double_play','triple_play','field_out','force_out','fielders_choice_out',
             'grounded_into_double_play','double_play','sac_fly','sac_bunt','sac_fly_double_play'}:
        if a['is_pa']=='1' and int(a['state_after'])//8 > int(a['state_before'])//8:
            return 'out'
    return 'other'


def run(raw, ledgers, out):
    files={r['file']:r for r in sources()}
    speeds=speed_lookup(raw,files)
    exposure=defaultdict(Counter)
    hitter=defaultdict(lambda:[0]*5)
    re=defaultdict(Counter)
    rate=defaultdict(Counter)
    all_counts=Counter()
    score_types=Counter()
    lone=defaultdict(Counter)
    third=defaultdict(Counter)
    speed_rows=[]
    source_games=(groups(ledgers/(name+'.csv.gz')) for name in ('plate_appearances','event_ledger'))
    episodes=iter(groups(ledgers/'opportunity_ledger.csv.gz'))
    next_ep=next(episodes,None)
    for (pk,pas),(action_pk,actions) in zip(*source_games,strict=True):
        assert pk==action_pk
        opportunities=[]
        if next_ep and next_ep[0]==pk:
            opportunities=next_ep[1]
            next_ep=next(episodes,None)
        all_counts['games']+=1
        for p in pas:
            slot=int(p['batting_order_position'])
            mask=int(p['bases_before'])
            exposure[slot].update(pa=1,risp=bool(mask&6),no_out=p['outs_before']=='0',runners=mask.bit_count())
            e=event_counts(p['plate_appearance_outcome'])
            ab=e['atBats']-int(p['nonab_interference_or_shift_award'])
            h=e['hits']
            c=hitter[int(p['season']),int(p['credited_batter_id'])]
            for i,n in enumerate((1,ab,h,ab*bool(mask&6),h*bool(mask&6))):
                c[i]+=n
        mapping={(a['at_bat_index'],a['action_index']):i for i,a in enumerate(actions)}
        for a in actions:
            state=int(a['state_before'])
            n=int(a['runs'])
            all_counts.update(runs=n,home_runs=(a['event']=='HR'),runs_on_homers=n*(a['event']=='HR'))
            if a['primary']=='1':
                re[state].update(n=1,remaining=int(a['runs_remaining_before']))
                all_counts['complete_halves']+=int(a['half_end'])
                if state==12 and a['is_pa']=='1':
                    event=a['event']
                    batted=event in {'other_batting_out','other_multi_out','GDP','FC','SF','SH','reaching_error'}
                    tags=[]
                    if event=='K':
                        tags.append('K')
                    if batted and int(a['state_after'])//8>1:
                        tags.append('batted_out')
                    if batted or event in {'1B','2B','3B'}:
                        tags.append('ball_in_play')
                    for t in tags:
                        third[t].update(n=1,scored=a['runner3_after_base']=='4')
        for r in opportunities:
            i=mapping[r['reach_at_bat_index'],r['reach_action_index']]
            j=mapping[r['end_at_bat_index'],r['end_action_index']]
            slot=actions[i]['batting_order_position']
            scored=r['outcome']=='scored'
            all_counts.update(opportunities=1,converted=scored)
            if scored:
                score_types[score_category(r['end_event'],actions[j])]+=1
            current=int(r['original_runner_id'])
            replacements=[]
            for change in filter(None,r['substitution_path'].split('|')):
                ab,ai,pair=change.split(':')
                old,new=map(int,pair.split('>'))
                replacements.append(((int(ab),int(ai)),old,new))
            seen=set()
            for a in actions[i+1:j+1]:
                pos=(int(a['at_bat_index']),int(a['action_index']))
                while replacements and replacements[0][0]<=pos:
                    _,old,new=replacements.pop(0)
                    assert current==old
                    current=new
                state=int(a['state_before'])
                base=next(b for b in (1,2,3) if a[f'runner{b}_slot_before']==slot)
                if state in (1,2):
                    seen.add(state)
                if a['event'] not in ('1B','2B','3B'):
                    continue
                immediate=a[f'runner{base}_after_base']=='4'
                label='Single' if a['event']=='1B' else 'Double or triple'
                rate[label,base].update(n=1,scored=immediate)
                situation={('1B',2):'single_second',('2B',1):'double_first'}.get((a['event'],base))
                if situation:
                    yr=int(a['season'])
                    speed_rows.append(dict(situation=situation,runner_id=current,game_pk=pk,
                                           season=yr,outs=state//8,base_mask=state%8,
                                           quintile=speeds.get((yr,current)),scored=int(immediate)))
            for base in seen:
                lone[base].update(n=1,scored=scored)
    assert next_ep is None and all_counts['games']==7288
    games=2*all_counts['games']
    out.mkdir(parents=True,exist_ok=True)
    emit(out/'f2_opportunities.csv',[dict(position=s,pa=r['pa'],team_games=games,pa_per_game=r['pa']/games,
        risp_pa=r['risp'],risp_pct=100*r['risp']/r['pa'],zero_out_pa=r['no_out'],zero_out_pct=100*r['no_out']/r['pa'])
        for s,r in sorted(exposure.items())])
    emit(out/'f2_conversion_hit.csv',[dict(hit=h,runner_base=b,n=c['n'],scored_on_play=c['scored'],pct=100*c['scored']/c['n'])
         for (h,b),c in sorted(rate.items())])
    emit(out/'f2_conversion_speed.csv',speed.estimates(speed_rows))
    sample_game=json.loads(verified(raw,files['mlb/2024/game-747219.json.gz']))
    boxes=sample_game['liveData']['boxscore']['teams']
    example={}
    for side in ('away','home'):
        r=boxes[side]['teamStats']['batting']
        example[side]=dict(runs=r['runs'],hits=r['hits'],extra_base_hits=r['doubles']+r['triples']+r['homeRuns'])
    result=dict(
        chapter1_example=dict(game_pk=747219,**example),
        totals=dict(all_counts),converted_by_event=dict(score_types),
        re24={s:dict(r) for s,r in sorted(re.items())},lone_zero_out={b:dict(c) for b,c in lone.items()},
        lone_third_one_out={k:dict(v) for k,v in third.items()},
        hypothetical_homer_runs_per_162={s:.05*(c['runners']+c['pa'])*162/games for s,c in exposure.items()},
        risp_prediction=risp.evaluate(hitter))
    (out/'historical_results.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print('Historical outputs written to',out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=Path('data/raw'))
    p.add_argument('--ledgers',type=Path,default=Path('build/historical'))
    p.add_argument('--out',type=Path,default=Path('build/historical'))
    a=p.parse_args()
    run(a.raw,a.ledgers,a.out)

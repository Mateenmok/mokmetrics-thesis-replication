"""Reconstruct three official MLB ledgers from verified local sources; see docs/data.md."""
import argparse
import csv
import gzip
import json
import os
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from play_by_play import (
    ACTION_FIELDS, OPPORTUNITY_FIELDS, ROW_FIELDS, additional_gdp,
    reconstruct, reconstruct_game, track_game,
)
from sources import HERE, sources, verified

OUTPUTS = {
    'plate_appearances': ROW_FIELDS,
    'event_ledger': ACTION_FIELDS,
    'opportunity_ledger': OPPORTUNITY_FIELDS,
}


def season_inputs(raw, files, year):
    prefix = f'mlb/{year}/'
    schedule = json.loads(verified(raw, files[prefix + 'schedule.json.gz']))
    games = {}
    for d in schedule['dates']:
        for g in d['games']:
            if g['status']['codedGameState'] != 'F':
                continue
            assert g['gameType'] == 'R' and int(g['season']) == year
            rec = {'game_pk': g['gamePk'], 'season': year}
            for side in ('home', 'away'):
                rec[side] = {'team_id': g['teams'][side]['team']['id'],
                             'runs': g['teams'][side]['score'],
                             'hits': g['linescore']['teams'][side]['hits']}
            if g['gamePk'] in games and rec != games[g['gamePk']]:
                raise ValueError('Conflicting final schedule rows')
            games[g['gamePk']] = rec
    official = {}
    for key, info in files.items():
        if not key.startswith(prefix) or not key.endswith('-gamelog.json'):
            continue
        for s in json.loads(verified(raw, info))['stats'][0]['splits']:
            k = s['game']['gamePk'], s['team']['id']
            fields = ('runs','plateAppearances','groundIntoDoublePlay','stolenBases','caughtStealing')
            values = {f: s['stat'][f] for f in fields}
            if k in official and official[k] != values:
                raise ValueError('Conflicting official batting credit')
            official[k] = values
    assert len(games) == {2024:2429,2025:2430,2026:2429}[year]
    return games, official


def run(raw, destination, years, limit):
    if not __debug__:
        raise ValueError('Run without Python -O; archive integrity checks require assertions.')
    files = {s['file']:s for s in sources()}
    corrections = {(r['game_pk'],r['at_bat_index']):r for r in json.loads((HERE/'reviewed_corrections.json').read_text())}
    counts = Counter()
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        with ExitStack() as stack:
            writers = {}
            for name, fields in OUTPUTS.items():
                f=stack.enter_context(gzip.open(Path(tmp)/(name+'.csv.gz'),'wt',encoding='utf-8',newline='',compresslevel=3))
                writers[name]=csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
                writers[name].writeheader()
            observed_corrections = set()
            selected_games = set()
            for y in years:
                games, official = season_inputs(raw, files, y)
                selected_games.update(games)
                for pk in sorted(games)[:limit]:
                    key = f'mlb/{y}/game-{pk}.json.gz'
                    feed=json.loads(verified(raw,files[key]))
                    pas, audit = reconstruct_game(feed, games[pk], key, corrections)
                    if audit['discrepancies']:
                        raise ValueError(audit)
                    observed_corrections.update((pk,x['at_bat_index']) for x in pas if x['state_source']!='MLB feed')
                    actions, derived = reconstruct(feed,{r['at_bat_index']:r for r in pas},Counter(),additional_gdp(feed,official))
                    for club, row in derived.items():
                        for f,v in official[pk,club].items():
                            assert row[f]==v,(pk,club,f,row[f],v)
                    string_actions=[{k:str(v) for k,v in r.items()} for r in actions]
                    opportunities, _, _ = track_game(feed,string_actions,{'game_pk':pk,'season':y})
                    for name,rows in zip(OUTPUTS,(pas,actions,opportunities)):
                        writers[name].writerows(rows)
                        counts[name]+=len(rows)
                    counts['games']+=1
            if limit is None:
                assert observed_corrections=={k for k in corrections if k[0] in selected_games}
        for name in OUTPUTS:
            os.replace(Path(tmp)/(name+'.csv.gz'),destination/(name+'.csv.gz'))
    print(json.dumps(dict(counts),indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=Path('data/raw'))
    p.add_argument('--out',type=Path)
    p.add_argument('--season',nargs='+',type=int,choices=(2024,2025,2026),default=[2024,2025,2026])
    p.add_argument('--limit',type=int,help='First N official game IDs in each requested season, for an integration test')
    a=p.parse_args()
    if len(set(a.season))!=len(a.season) or a.limit is not None and a.limit<1:
        p.error('Choose distinct seasons and a positive game limit')
    target=a.out or Path('build/historical' if not a.limit and len(a.season)==3 else 'build/historical-sample')
    run(a.raw,target,a.season,a.limit)

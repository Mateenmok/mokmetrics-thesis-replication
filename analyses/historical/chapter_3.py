"""Reconstruct the 90 historical batting and scoring benchmarks from source snapshots."""
import argparse
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'data_acquisition'))
from sources import sources, verified

ALIAS={'SDP':'SD','KCR':'KC','CHW':'CWS','TBR':'TB','ARI':'AZ','SFG':'SF','WSN':'WSH'}


def query(html, predicate):
    match=re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>',html.decode('utf-8'),re.S)
    if not match:
        raise ValueError('Missing full-precision JSON in saved FanGraphs document')
    queries=json.loads(match.group(1))['props']['pageProps']['dehydratedState']['queries']
    found=[q for q in queries if predicate(q['queryKey'])]
    if len(found)!=1:
        raise ValueError('Leaderboard filter did not resolve to exactly one result')
    return found[0]['state']['data']


def compare(rows, field):
    x=[r[field] for r in rows]
    y=[r['runs_per_game'] for r in rows]
    slope,intercept=statistics.linear_regression(x,y)
    values=dict(correlation=statistics.correlation(x,y),slope=slope,intercept=intercept)
    if field!='wrc_plus':
        values.update(mae=statistics.mean(abs(a-b) for a,b in zip(x,y)),
                      rmse=math.sqrt(statistics.mean((a-b)**2 for a,b in zip(x,y))))
    return values


def build(raw, out):
    files={r['file']:r for r in sources()}
    read=lambda name:verified(raw,files[name])
    rows=[]
    for year in (2024,2025,2026):
        def desired(k):
            if k[0]!='leaders/major-league/data':
                return False
            s=k[1]
            return (s['season']==s['season1']==year and s['stats']=='bat' and s['team']=='0,ts'
                    and s['type']==1 and s['month']==0 and s['level']=='mlb' and not s['postseason']
                    and s['lg']==['all'])
        fg=query(read(f'fangraphs/advanced-{year}.html.gz'),desired)['data']
        bs=query(read(f'fangraphs/standings-{year}.html'),lambda k:k==['/standings/base-runs/data',year])
        teams=json.loads(read(f'mlb/{year}/teams.json'))['teams']
        totals=json.loads(read(f'mlb/{year}/team-season-totals.json'))['stats'][0]['splits']
        advanced={ALIAS.get(r['TeamNameAbb'],r['TeamNameAbb']):r for r in fg}
        published={ALIAS.get(r['abbName'],r['abbName']):r for r in bs}
        byid={r['id']:r for r in teams}
        assert len(totals)==len(byid)==len(published)==len(advanced)==30
        for t in sorted(totals,key=lambda r:r['team']['id']):
            team=t['team']['id']
            abbr=byid[team]['abbreviation']
            r=t['stat']
            a,z=advanced[abbr],published[abbr]
            assert a['Season']==year and z['G']==r['gamesPlayed'] and a['R']==z['RS']==r['runs']
            h,bb,hbp,ibb,hr,tb=[r[k] for k in ('hits','baseOnBalls','hitByPitch','intentionalWalks','homeRuns','totalBases')]
            sb,cs,gdp,pa,sf,sh=[r[k] for k in ('stolenBases','caughtStealing','groundIntoDoublePlay','plateAppearances','sacFlies','sacBunts')]
            A=h+bb+hbp-.5*ibb-hr
            B=1.1*(1.4*tb-.6*h-3*hr+.1*(bb+hbp-ibb)+.9*(sb-cs-gdp))
            C=pa-bb-sf-sh-hbp-h+cs+gdp
            g=r['gamesPlayed']
            rows.append(dict(season=year,team_id=team,team=abbr,games=g,runs=r['runs'],wrc_plus=a['wRC+'],
                             wrc_per_game=a['wRC']/g,baseruns_official_per_game=z['bsrRpG'],
                             runs_per_game=r['runs']/g,baseruns_raw_per_game=(A*B/(B+C)+hr)/g))
    out.mkdir(parents=True,exist_ok=True)
    with (out/'f3_benchmarks.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])[:-1],extrasaction='ignore',lineterminator='\n');w.writeheader();w.writerows(rows)
    result={str(yr):{col:compare([r for r in rows if yr=='pooled' or r['season']==yr],col)
            for col in ('wrc_plus','wrc_per_game','baseruns_official_per_game','baseruns_raw_per_game')}
            for yr in (2024,2025,2026,'pooled')}
    # Three published table cells per club are enough to reproduce Table 3.1.
    result['case_study']=[dict(team=r['team'],wrc_plus=round(r['wrc_plus'],1),
                               baseruns=round(r['baseruns_official_per_game'],2),actual=round(r['runs_per_game'],2))
                          for r in rows if r['season']==2026 and r['team'] in {'WSH','TEX'}]
    result['residual_extrema']={code:next(round((r['runs_per_game']-r['baseruns_official_per_game'])*r['games'])
                                    for r in rows if r['season']==2024 and r['team']==code) for code in ('KC','TB')}
    (out/'team_benchmarks.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(f'Computed {len(rows)} team-seasons.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=Path('data/raw'))
    p.add_argument('--out',type=Path,default=Path('build/historical'))
    a=p.parse_args()
    build(a.raw,a.out)

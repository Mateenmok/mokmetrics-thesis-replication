"""Historical plate, physical-action and continuing-runner reconstruction. All IDs are MLBAM IDs."""
from collections import Counter, defaultdict
import collections
import itertools

BASE_NAMES = ['Bases empty', 'Runner on first', 'Runner on second', 'Runners on first and second',
              'Runner on third', 'Runners on first and third', 'Runners on second and third', 'Bases loaded']

BASE_CODES = {'1B': 1, '2B': 2, '3B': 3}

PA_EVENTS = {
 'single', 'double', 'triple', 'home_run', 'walk', 'intent_walk', 'hit_by_pitch',
 'strikeout', 'strikeout_double_play', 'field_out', 'force_out', 'grounded_into_double_play',
 'fielders_choice', 'fielders_choice_out', 'double_play', 'triple_play', 'sac_fly',
 'sac_bunt', 'sac_fly_double_play', 'sac_bunt_double_play', 'catcher_interf',
 'field_error', 'batter_interference',
}

NON_PA_EVENTS = {
 'caught_stealing_2b', 'caught_stealing_3b', 'caught_stealing_home', 'pickoff_1b',
 'pickoff_2b', 'pickoff_3b', 'pickoff_caught_stealing_2b', 'pickoff_caught_stealing_3b',
 'pickoff_caught_stealing_home', 'runner_double_play', 'other_advance', 'wild_pitch',
 'passed_ball', 'balk', 'stolen_base_2b', 'stolen_base_3b', 'stolen_base_home', 'game_advisory', 'other_out',
 'pickoff_error_1b', 'pickoff_error_2b', 'pickoff_error_3b',
}

COUNT_FIELDS = ['plateAppearances', 'atBats', 'hits', 'doubles', 'triples', 'homeRuns',
                'baseOnBalls', 'intentionalWalks', 'hitByPitch', 'strikeOuts', 'sacBunts', 'sacFlies']

ROW_FIELDS = ['season','game_pk','official_date','batting_team_id','batting_team','is_home',
 'batter_id','batter_name','batting_order_position','inning','half_inning','at_bat_index',
 'team_pa_ordinal','team_inning_pa_ordinal','outs_before','bases_before','runner_first_id',
 'runner_second_id','runner_third_id','state_id','outs_terminal_pre','bases_terminal_pre',
 'is_team_opening_pa','is_first_pa_in_half_inning','automatic_runner_at_start',
 'plate_appearance_outcome','intra_pa_runner_events','lineup_slot_validation','source_file',
 'nonab_interference_or_shift_award','credited_batter_id','raw_feed_bases_before',
 'raw_feed_bases_terminal_pre','state_source']

def mask(bases): return sum(1 << (b-1) for b in bases)

def slot(code):
    s = int(code) // 100
    if not 1 <= s <= 9: raise ValueError(f'Invalid batting-order code {code}')
    return s

def nonab_award(event, description=''):
    # A few official interference/shift awards are labeled field_error in
    # the feed; their official boxscores record a PA but no AB. Preserve the
    # source event label and expose this narrow, auditable classification.
    text=description.lower()
    return event=='field_error' and ('interference error' in text or 'defensive shift violation error' in text)

def event_counts(event, description=''):
    c = collections.Counter(plateAppearances=1)
    hit = event in {'single','double','triple','home_run'}
    if hit: c['hits'] = 1
    if event in {'double','triple','home_run'}:
        c[{'double':'doubles','triple':'triples','home_run':'homeRuns'}[event]] = 1
    if event in {'walk','intent_walk'}: c['baseOnBalls'] = 1
    if event == 'intent_walk': c['intentionalWalks'] = 1
    if event == 'hit_by_pitch': c['hitByPitch'] = 1
    if event.startswith('strikeout'): c['strikeOuts'] = 1
    if event.startswith('sac_bunt'): c['sacBunts'] = 1
    if event.startswith('sac_fly'): c['sacFlies'] = 1
    if event not in {'walk','intent_walk','hit_by_pitch','catcher_interf','sac_fly',
                     'sac_bunt','sac_fly_double_play','sac_bunt_double_play'} and not nonab_award(event,description):
        c['atBats'] = 1
    return c

def apply_moves(bases, moves):
    """Joint, simultaneous base updates for an action; never sample movements."""
    result = dict(bases)
    # MLB may record several legs for one runner within the SAME action,
    # e.g. forced first-to-second then second-to-third. Keep that runner's
    # final leg, and update all runners jointly to avoid fictitious collisions.
    last = {r['details']['runner']['id']: r for r in moves}
    result = {b:p for b,p in result.items() if p not in last}
    for r in last.values():
        end = BASE_CODES.get(r['movement'].get('end'))
        if not r['movement'].get('isOut') and end is not None:
            runner = r['details']['runner']['id']
            if end in result and result[end] != runner:
                raise ValueError(f'Two runners on base {end}')
            result[end] = runner
    return result

def reconstruct_game(data, schedule, source_file, corrections=None):
    pk = data['gamePk']; gd = data['gameData']; ld = data['liveData']
    assert pk == schedule['game_pk']
    assert gd['game']['type'] == 'R' and gd['status']['codedGameState'] == 'F'
    season = int(gd['game']['season'])
    assert season == schedule['season']
    box = ld['boxscore']['teams']; all_plays = ld['plays']['allPlays']
    mapping = {}; action_conflicts = []
    for side in ('away','home'):
        assert gd['teams'][side]['id'] == schedule[side]['team_id']
        mapping[side] = {p['person']['id']: slot(p['battingOrder'])
                         for p in box[side]['players'].values() if p.get('battingOrder')}
    rows=[]; events=collections.Counter(); no_pa=collections.Counter()
    totals={'away':collections.Counter(),'home':collections.Counter()}
    last_half=None; bases={}; outs=0; ordinals=collections.Counter(); half_ordinals=collections.Counter()
    seen=set(); automatic_placements=0; turn_index=0
    for play in all_plays:
        index = play['atBatIndex']; about=play['about']; event=play.get('result',{}).get('eventType')
        if index in seen: raise ValueError(f'Duplicate play {pk}/{index}')
        seen.add(index)
        if event in PA_EVENTS:
            assert about['isComplete'], (pk,index,'incomplete PA')
        half=(int(about['inning']), bool(about['isTopInning']))
        side='away' if half[1] else 'home'
        if half!=last_half:
            bases={}; outs=0; last_half=half
        initial=dict(bases); initial_outs=outs; started=False; automatic=False
        movements=collections.defaultdict(list)
        for r in play.get('runners',[]): movements[int(r['details']['playIndex'])].append(r)
        actions=sorted(play.get('playEvents',[]),key=lambda e:e['index'])
        if len({e['index'] for e in actions})!=len(actions): raise ValueError('Duplicate action index')
        runner_events=0; terminal_bases=dict(bases); terminal_outs=outs; inherited_k_batter=None
        # A completed batting turn begins at its first pitch/on-field action,
        # after administrative substitutions and automatic-runner placement.
        for action in actions:
            ai=action['index']; typ=action.get('details',{}).get('eventType'); moves=movements.get(ai,[])
            if typ=='runner_placed':
                if started: raise ValueError(f'Late automatic placement {pk}/{index}')
                base=int(action['base']); runner=action['player']['id']
                bases[base]=runner; automatic=True; automatic_placements+=1
            elif typ in {'offensive_substitution','defensive_substitution','defensive_switch','pitching_substitution'}:
                player=action.get('player',{}).get('id')
                code=action.get('battingOrder')
                if code and player:
                    assigned=slot(code)
                    candidates=[s for s in ('away','home') if player in mapping[s]]
                    if len(candidates)==1 and mapping[candidates[0]][player]!=assigned:
                        action_conflicts.append({'at_bat_index':index,'player':player,'box_slot':mapping[candidates[0]][player],'action_slot':assigned})
                old=action.get('replacedPlayer',{}).get('id')
                if (typ=='offensive_substitution' and action.get('position',{}).get('code')=='11'
                        and action.get('count',{}).get('strikes',0)>=2 and old
                        and inherited_k_batter is None):
                    inherited_k_batter=old
                if typ=='offensive_substitution' and old and player:
                    bases={b:(player if p==old else p) for b,p in bases.items()}
            actual = bool(action.get('isPitch') or moves or typ in PA_EVENTS)
            if actual and not started:
                initial=dict(bases); initial_outs=outs; started=True
            if moves:
                terminal_bases=dict(bases); terminal_outs=outs
                nums=[r['movement'].get('outNumber') for r in moves if r['movement'].get('isOut')]
                outs=max([outs]+[n for n in nums if n is not None])
                # On a third-out force play MLB can omit meaningless advances
                # by other runners; no post-third-out base state is needed.
                bases={} if outs==3 else apply_moves(bases,moves)
                if typ not in PA_EVENTS: runner_events+=1
        if not started:
            initial=dict(bases); initial_outs=outs
        completed = event in PA_EVENTS
        if not completed and event not in NON_PA_EVENTS:
            raise ValueError(f'Unclassified result {pk}/{index}: {event!r}')
        if completed:
            batter=play['matchup']['batter']; batter_id=batter['id']
            if batter_id not in mapping[side]: raise ValueError(f'Missing actual lineup slot {pk}/{batter_id}')
            lineup_slot=mapping[side][batter_id]
            expected=ordinals[side]%9+1
            if lineup_slot!=expected: raise ValueError(f'Lineup continuity {pk}/{index}: source={lineup_slot}, expected={expected}')
            ordinals[side]+=1; half_ordinals[half]+=1
            assert 0<=initial_outs<=2 and 0<=mask(initial)<=7
            assert len(initial)==len(set(initial.values()))
            is_opening=ordinals[side]==1
            if is_opening: assert half[0]==1 and initial_outs==0 and mask(initial)==0 and lineup_slot==1
            raw_initial_mask=mask(initial);raw_terminal_mask=mask(terminal_bases)
            correction=(corrections or {}).get((pk,index))
            state_source='MLB feed'
            if correction:
                assert raw_initial_mask==correction['raw_bases_before'],(pk,index,'correction no longer matches raw source')
                assert raw_terminal_mask==correction['raw_bases_terminal_pre']
                relocation={int(k):int(v) for k,v in correction['base_relocation'].items()}
                initial={relocation.get(b,b):p for b,p in initial.items()}
                terminal_bases={relocation.get(b,b):p for b,p in terminal_bases.items()}
                assert mask(initial)==correction['corrected_bases_before']
                assert mask(terminal_bases)==correction['corrected_bases_terminal_pre']
                state_source=correction['correction_id']
            row=dict(zip(ROW_FIELDS,[season,pk,gd['datetime']['officialDate'],gd['teams'][side]['id'],
                gd['teams'][side]['name'],int(side=='home'),batter_id,batter.get('fullName',''),lineup_slot,
                half[0],'top' if half[1] else 'bottom',index,ordinals[side],half_ordinals[half],initial_outs,
                mask(initial),initial.get(1,''),initial.get(2,''),initial.get(3,''),initial_outs*8+mask(initial),
                terminal_outs,mask(terminal_bases),int(is_opening),int(half_ordinals[half]==1),int(automatic),
                event,runner_events,'boxscore assignment + substitution/continuity checks',source_file,
                int(nonab_award(event,play['result'].get('description',''))),
                inherited_k_batter if event.startswith('strikeout') and inherited_k_batter else batter_id,
                raw_initial_mask,raw_terminal_mask,state_source]))
            rows.append(row); totals[side].update(event_counts(event,play['result'].get('description',''))); events[event]+=1
        else: no_pa[event]+=1
        # API postOn* and count.outs are the recorded end of this allPlays turn,
        # not the primary start-state. Carry these through all non-PA events too.
        bases={b:play['matchup'][field]['id'] for b,field in [(1,'postOnFirst'),(2,'postOnSecond'),(3,'postOnThird')]
               if play.get('matchup',{}).get(field)}
        outs=play['count']['outs']
        assert 0<=outs<=3
        if outs==3: bases={}
    discrepancies=[]
    for side in ('away','home'):
        official=box[side]['teamStats']['batting']
        for metric in COUNT_FIELDS:
            if totals[side][metric]!=official.get(metric,0):
                discrepancies.append({'game_pk':pk,'side':side,'metric':metric,'reconstructed':totals[side][metric],'official':official.get(metric,0)})
        if official['runs']!=schedule[side]['runs'] or official['hits']!=schedule[side]['hits']:
            raise ValueError(f'Feed/schedule score or hits mismatch {pk}/{side}')
    assert len(rows)==sum(totals[s]['plateAppearances'] for s in totals)
    if action_conflicts: raise ValueError(f'Substitution changes source-slot assignment: {pk}: {action_conflicts}')
    audit={'game_pk':pk,'season':season,'plate_appearances':len(rows),'all_play_records':len(all_plays),
           'no_pa_records':dict(no_pa),'event_counts':dict(events),'automatic_runner_placements':automatic_placements,
           'discrepancies':discrepancies,'official':{s:box[s]['teamStats']['batting'] for s in ('away','home')}}
    return rows,audit

OUTCOMES = {'walk':'uBB', 'intent_walk':'IBB', 'hit_by_pitch':'HBP', 'single':'1B',
            'double':'2B', 'triple':'3B', 'home_run':'HR', 'strikeout':'K',
            'strikeout_double_play':'K', 'grounded_into_double_play':'GDP', 'sac_fly':'SF',
            'sac_fly_double_play':'SF', 'sac_bunt':'SH', 'sac_bunt_double_play':'SH',
            'field_error':'reaching_error', 'fielders_choice':'FC', 'catcher_interf':'interference'}

ACTION_FIELDS = ('season game_pk inning half_inning at_bat_index action_index batting_team_id '
          'batting_order_position batter_id credited_batter_id is_pa is_opening_pa pa_start_state '
          'state_before state_after event source_event source_movement_types clean_event attribution_reason '
          'runs runs_remaining_before runs_remaining_pa_start half_end complete_half walkoff shortened extra primary '
          'runner1_slot_before runner2_slot_before runner3_slot_before '
          'pa_start_runner1_slot pa_start_runner2_slot pa_start_runner3_slot '
          'runner1_after_base runner2_after_base runner3_after_base sb_slots cs_slots '
          'sb_runner_ids cs_runner_ids scoring_runner_ids').split()

def check(condition, message, key):
    if not condition:
        raise ValueError(f'{key}: {message}')

def classify(terminal, source, types, new_outs, n_sb, n_cs, award=False):
    """One physical play gets one joint run value. Compounds retain their own reason."""
    if terminal:
        event = OUTCOMES.get(source)
        if event is None:
            if source in {'batter_interference'}:
                event = 'interference'
            elif new_outs == 1 and source in {'force_out','field_out','fielders_choice_out',
                                              'double_play','triple_play'}:
                event = 'other_batting_out'
            elif new_outs >= 2 and source in {'double_play','triple_play','field_out','force_out','fielders_choice_out'}:
                event = 'other_multi_out'
            else:
                raise ValueError(f'Unclassified PA {source}, {new_outs} outs')
        if award:
            event = 'interference'
        other = types - {source}
        # A runner thrown out taking an extra base on a batted ball belongs to the hit's joint outcome.
        hit_or_bip = event in {'1B','2B','3B','HR','GDP','SF','SH','other_batting_out','FC','other_multi_out'}
        if hit_or_bip:
            other = other - {'other_out'}
        if source in {'strikeout_double_play','sac_fly_double_play','sac_bunt_double_play'}:
            return event, 0, 'compound_multi_out'
        if other:
            return event, 0, 'same_action_' + '|'.join(sorted(other))
        return event, 1, 'joint_batting_play'
    n = n_sb + n_cs
    if n:
        which = 'SB' if n_sb else 'CS'
        if n > 1:
            return 'multiple_attempts', 0, 'multiple_runner_attempts'
        if len(types) > 1:
            return which, 0, 'joint_runner_action'
        if which=='CS' and new_outs==0:
            return which, 0, 'official_CS_no_out'
        return which, 1, 'single_runner_attempt'
    if len(types) > 1:
        return 'other_runner_action', 0, 'joint_runner_action'
    return next(iter(types)), 1, 'runner_action'

def joined(vals):
    return '|'.join(map(str, vals))

def attempts(moves):
    # MLB can report multiple legs of one play per runner. One credit per runner and named target.
    sbs, css = {}, {}
    for move in moves:
        d = move['details']
        typ = (d.get('movementReason') or '').removeprefix('r_')
        rid = d['runner']['id']
        if typ.startswith('stolen_base_'):
            sbs[rid, typ.rsplit('_',1)[1]] = rid
        elif 'caught_stealing_' in typ:
            css[rid, typ.rsplit('_',1)[1]] = rid
    return list(sbs.values()), list(css.values())

def runner_dest(before, after, scored, moves):
    """For occupied pre-event bases: 0=out, 1–3=base, 4=legal score, ''=unresolved/stranded."""
    by_id = {rid: b for b, rid in after.items()}
    outs = {m['details']['runner']['id'] for m in moves if m['movement']['isOut']}
    return [4 if before.get(b) in scored else 0 if before.get(b) in outs
            else by_id.get(before.get(b),'') for b in (1,2,3)]

def select_half(game, half, last_half, final_outs):
    inning, top = half
    shortened = 'early' in game['gameData']['status']['detailedState'].lower()
    box = game['liveData']['boxscore']['teams']
    home_won = box['home']['teamStats']['batting']['runs'] > box['away']['teamStats']['batting']['runs']
    complete = final_outs == 3
    walkoff = half == last_half and not top and home_won and inning >= 9 and not shortened
    return (int(complete), int(walkoff), int(shortened), int(inning > 9),
            int(complete and inning <= 8 and not shortened))

def additional_gdp(game, official):
    """Locate a scoring-credit GDP among generic double plays using a unique official team-game residual."""
    pk=game['gamePk']
    residual={side:official[(pk,team['id'])]['groundIntoDoublePlay']
              for side,team in game['gameData']['teams'].items() if side in {'away','home'}}
    candidates=defaultdict(list)
    for p in game['liveData']['plays']['allPlays']:
        side='away' if p['about']['isTopInning'] else 'home'
        typ=p['result']['eventType']; desc=p['result'].get('description','').lower()
        if typ=='grounded_into_double_play':residual[side]-=1
        if typ=='double_play' and ('grounds into' in desc or 'ground bunts into' in desc):
            candidates[side].append(p['atBatIndex'])
    credit=set()
    for side,n in residual.items():
        if n:
            check(n==1 and len(candidates[side])==1,'ambiguous game-log GDP credit',(pk,side))
            credit.update(candidates[side])
    return credit

def reconstruct(game, frozen, counters, added_gdp=frozenset()):
    pk = game['gamePk']
    gd, ld = game['gameData'], game['liveData']
    season = int(gd['game']['season'])
    check(gd['game']['type']=='R' and gd['status']['codedGameState']=='F','not final regular season',pk)
    plays = ld['plays']['allPlays']
    box = ld['boxscore']['teams']
    mappings = {side:{p['person']['id']:slot(p['battingOrder']) for p in box[side]['players'].values()
                      if p.get('battingOrder')} for side in ('away','home')}
    plays_seen=set()
    last_half = (plays[-1]['about']['inning'], plays[-1]['about']['isTopInning'])
    scores = [0,0]
    out_rows = []
    team_counts=defaultdict(Counter)
    def half_key(p):
        return p['about']['inning'], p['about']['isTopInning']
    for half, group in itertools.groupby(plays,half_key):
        inning, top = half
        side = 'away' if top else 'home'
        team = gd['teams'][side]['id']
        roster = mappings[side]
        si = int(not top)
        half_plays=list(group)
        flags=select_half(game,half,last_half,half_plays[-1]['count']['outs'])
        rows=[]
        bases={}
        outs=0
        start_score=scores[si]
        for play in half_plays:
            ix=play['atBatIndex']
            src=play['result'].get('eventType')
            pa=src in PA_EVENTS
            batter=play['matchup']['batter']['id']
            key=(pk,ix)
            fr=frozen.get(ix)
            check(pa==(fr is not None),'published PA census',key)
            if fr:
                plays_seen.add(ix)
                check(src==fr['plate_appearance_outcome'] and int(fr['batter_id'])==batter,'outcome or batter',key)
            moves_by=defaultdict(list)
            for m in play.get('runners',[]):
                moves_by[m['details']['playIndex']].append(m)
            batter_indices={m['details']['playIndex'] for ms in moves_by.values() for m in ms
                            if m['details']['runner']['id']==batter and m['movement']['originBase'] is None}
            check((not pa and not batter_indices) or (pa and len(batter_indices)==1 and max(batter_indices)==max(moves_by)),
                  'terminal action ambiguous',key)
            raw_terminal_ix=next(iter(batter_indices),None)
            seen_indices=set()
            start_state=None; pre_slots=None
            turn_start_score=scores[si]
            # Source corrections belong to the preceding event's POST and this turn's PRE.
            # Set the corrected prior row before assigning event transitions; old data remain intact.
            correction=fr and fr['state_source']!='MLB feed'
            if correction:
                check(rows and rows[-1]['is_pa']==1 and mask(bases)==int(fr['raw_feed_bases_before']),
                      'unexpected correction boundary',key)
                bases={b:int(fr[f'{nm}_id']) for b,nm in [(1,'runner_first'),(2,'runner_second'),(3,'runner_third')]
                       if fr[f'{nm}_id']}
                prev=rows[-1]; prev['state_after']=outs*8+mask(bases)
                # The runner's initial identity, used to reconstruct its final base, belongs to the previous play.
                for b,runner in prev['_pre_bases'].items():
                    dest=next((new_b for new_b,r in bases.items() if r==runner),None)
                    if dest:prev[f'runner{b}_after_base']=dest
                counters['corrected_boundaries']+=1
            for act in play.get('playEvents',[]):
                ai=act['index']; typ=act['details'].get('eventType')
                if typ=='runner_placed':
                    check(start_state is None,'late auto-runner',key)
                    bases[int(act['base'])]=act['player']['id']
                    counters['placed_runners']+=1
                elif typ=='offensive_substitution' and act.get('replacedPlayer') and act.get('player'):
                    old=act['replacedPlayer']['id']; new=act['player']['id']
                    bases={b:(new if r==old else r) for b,r in bases.items()}
                ms=moves_by.get(ai,[])
                if start_state is None and (act.get('isPitch') or ms or typ in PA_EVENTS):
                    start_state=outs*8+mask(bases)
                    pre_slots=[roster[bases[b]] if b in bases else '' for b in (1,2,3)]
                if not ms: continue
                seen_indices.add(ai)
                terminal=pa and ai==raw_terminal_ix
                before=dict(bases); oldouts=outs
                nums=[m['movement']['outNumber'] for m in ms if m['movement']['isOut'] and m['movement']['outNumber'] is not None]
                outs=max([outs]+nums)
                check(0<=oldouts<3 and oldouts<=outs<=3,'illegal out state',key)
                bases=apply_moves(bases,ms) if outs!=3 else {}
                scored=[m['details']['runner']['id'] for m in ms if m['details']['isScoringEvent']]
                check(len(scored)==len(set(scored)),'duplicate scorer',key)
                n=len(scored);scores[si]+=n
                if outs<3:
                    check(len(before)+int(terminal)==len(bases)+outs-oldouts+n,'runner conservation',key)
                event_types={m['details']['eventType'] for m in ms}
                sb,cs=attempts(ms)
                label,clean,reason=classify(terminal,src,event_types,outs-oldouts,len(sb),len(cs),
                    terminal and nonab_award(src,play['result'].get('description','')))
                if not terminal and typ and len(event_types)==1 and typ not in event_types:
                    clean,reason=0,'conflicting_action_labels'
                if terminal and ix in added_gdp:
                    check(label=='other_multi_out' and outs-oldouts==2,'invalid GDP adjudication',key)
                    label='GDP'
                    counters['additional_game_log_credited_GDP']+=1
                if terminal:
                    check(start_state==int(fr['state_id']) and oldouts*8+mask(before)==int(fr['outs_terminal_pre'])*8+int(fr['bases_terminal_pre']),
                          'frozen starting or terminal state mismatch',key)
                else:
                    check(start_state is not None,'missing turn start',key)
                pa_slots=pre_slots if terminal else ['']*3
                term_state=24 if outs==3 else outs*8+mask(bases)
                row=dict(zip(ACTION_FIELDS,[season,pk,inning,'top' if top else 'bottom',ix,ai,team,roster[batter],batter,
                    int(fr['credited_batter_id']) if terminal else '',int(terminal),
                    int(fr['is_team_opening_pa']) if terminal else 0,start_state if terminal else '',oldouts*8+mask(before),term_state,
                    label,src if terminal else (typ or joined(sorted(event_types))),joined(sorted(event_types)),clean,reason,n,
                    scores[si]-n,turn_start_score if terminal else '',0,*flags,
                    *(roster[before[b]] if b in before else '' for b in (1,2,3)),*pa_slots,
                    *runner_dest(before,bases,scored,ms),joined(roster[r] for r in sb),joined(roster[r] for r in cs),
                    joined(sb),joined(cs),joined(scored)],strict=True))
                row['_pre_bases']=before
                rows.append(row)
                team_counts[team].update(runs=n,stolenBases=len(sb),caughtStealing=len(cs),
                                         groundIntoDoublePlay=int(terminal and label=='GDP'),
                                         plateAppearances=int(terminal))
            check(set(moves_by)==seen_indices,'movement lacked action',key)
            check(outs==play['count']['outs'],'outs vs MLB',key)
            post={b:play['matchup'][k]['id'] for b,k in enumerate(('postOnFirst','postOnSecond','postOnThird'),1)
                  if k in play['matchup']} if outs<3 else {}
            check(bases==post,'post-state vs official feed',key)
            for j,label in enumerate(('awayScore','homeScore')):
                if label in play['result']:
                    check(play['result'][label]==scores[j],f'play-end score {label}',key)
        # A game advisory can appear by itself without any physical event.
        if not rows: continue
        line=ld['linescore']['innings'][inning-1][side]
        check(scores[si]-start_score==line.get('runs',0),'official half-inning runs',(pk,half))
        for r in rows:
            del r['_pre_bases']
            r['runs_remaining_before']=scores[si]-r['runs_remaining_before']
            if r['is_pa']:r['runs_remaining_pa_start']=scores[si]-r['runs_remaining_pa_start']
        rows[-1]['half_end']=1
        for a,b in zip(rows,rows[1:]):
            check(a['state_after']==b['state_before'],'within-half state continuity',(pk,a['at_bat_index'],b['at_bat_index']))
            check(a['runs_remaining_before']==a['runs']+b['runs_remaining_before'],'run telescoping',(pk,half))
        check(rows[-1]['runs_remaining_before']==rows[-1]['runs'],'last event remaining runs',(pk,half))
        counters['half_innings']+=1
        if not flags[0]:counters['unfinished_halves']+=1
        if flags[1]:counters['walkoffs']+=1
        out_rows.extend(rows)
    check(plays_seen==set(frozen),'missing published PAs',pk)
    for s in ('home','away'):
        tid=gd['teams'][s]['id']
        for stat in ('runs','plateAppearances'):
            check(team_counts[tid][stat]==box[s]['teamStats']['batting'][stat],f'official {stat}',(pk,s))
    counters['games']+=1
    return out_rows, team_counts

BAGS = ('1B', '2B', '3B')

OPPORTUNITY_FIELDS = ('season team_id game_pk inning half_inning reach_at_bat_index reach_action_index '
          'original_runner_id reach_event reach_base final_runner_id substitutions '
          'substitution_path outcome end_at_bat_index end_action_index end_event scored_on_home_run').split()

TOTALS = ('official_runs scored left_on_base eliminated scored_on_home_run automatic_placed '
          'automatic_scored automatic_eliminated automatic_left_on_base home_run_batter_runs '
          'other_immediate_batter_runs continuing_reaches substitutions walkoff_stranded').split()

def require(ok, reason, key):
    if not ok:
        raise ValueError(f'{key}: {reason}')

def finish(row, player, outcome, ix, ai, event, hr=False):
    row.update(final_runner_id=player, outcome=outcome, end_at_bat_index=ix, end_action_index=ai,
               end_event=event, scored_on_home_run=int(hr), substitutions=len(row['substitution_path']))
    row['substitution_path'] = '|'.join(row['substitution_path'])

def track_game(game, event_rows, feed):
    pk = game['gamePk']
    gd, ld = game['gameData'], game['liveData']
    year = int(gd['game']['season'])
    require((pk, year) == (feed['game_pk'], feed['season']) and gd['game']['type'] == 'R'
            and gd['status']['codedGameState'] == 'F', 'unexpected source game', pk)
    ledger = {(int(r['at_bat_index']), int(r['action_index'])): r for r in event_rows}
    require(len(ledger) == len(event_rows), 'duplicate frozen action', pk)
    opportunities = []
    totals = defaultdict(Counter)
    official_player_runs = defaultdict(Counter)
    diagnostics = Counter()
    scorers = defaultdict(Counter)
    for side in ('away', 'home'):
        team = gd['teams'][side]['id']
        box = ld['boxscore']['teams'][side]
        totals[team]['official_runs'] = box['teamStats']['batting']['runs']
        for p in box['players'].values():
            n = p.get('stats', {}).get('batting', {}).get('runs', 0)
            if n:
                official_player_runs[team][p['person']['id']] = n

    for (inning, top), turns in itertools.groupby(ld['plays']['allPlays'],
            key=lambda t: (t['about']['inning'], t['about']['isTopInning'])):
        side, half = ('away', 'top') if top else ('home', 'bottom')
        team = gd['teams'][side]['id']
        c = totals[team]
        active = {}  # Current runner ID -> originating opportunity, or None for an automatic runner.
        half_runs = 0
        closed = False
        for turn in turns:
            ix = turn['atBatIndex']
            batter = turn['matchup']['batter']['id']
            moves = defaultdict(list)
            for leg in turn.get('runners', []):
                moves[leg['details']['playIndex']].append(leg)
            for action in turn['playEvents']:
                ai = action['index']
                key = (pk, ix, ai)
                typ = action['details'].get('eventType')
                if typ == 'runner_placed':
                    require(not closed, 'runner placement in closed half', key)
                    player = action['player']['id']
                    require(player not in active, 'duplicate placement', key)
                    active[player] = None
                    c['automatic_placed'] += 1
                if typ == 'offensive_substitution':
                    old = action.get('replacedPlayer', {}).get('id')
                    if old in active:
                        new = action['player']['id']
                        require(new not in active, 'substitute already running', key)
                        episode = active.pop(old)
                        active[new] = episode
                        if episode is not None:
                            episode['substitution_path'].append(f'{ix}:{ai}:{old}>{new}')
                            c['substitutions'] += 1
                        else:
                            diagnostics['automatic_substitutions'] += 1
                legs = moves.pop(ai, [])
                if not legs:
                    continue
                require(not closed, 'new movement after half ended', key)
                ref = ledger.pop((ix, ai))
                is_pa = ref['is_pa'] == '1'
                end_half = ref['half_end'] == '1'
                event = ref['source_event']
                require(int(ref['batting_team_id']) == team and int(ref['batter_id']) == batter
                        and int(ref['inning']) == inning and ref['half_inning'] == half,
                        'action mismatches frozen ledger', key)
                if is_pa:
                    require(event == turn['result']['eventType'], 'terminal event mismatch', key)
                by_runner = defaultdict(list)
                for leg in legs:
                    by_runner[leg['details']['runner']['id']].append(leg)
                batter_legs = by_runner.pop(batter) if is_pa else []
                credited = [m['details']['runner']['id'] for m in legs if m['details']['isScoringEvent']]
                require(len(credited) == len(set(credited)) and len(credited) == int(ref['runs'])
                        and credited == [int(v) for v in ref['scoring_runner_ids'].split('|') if v],
                        'scorer mismatch with frozen ledger', key)
                scorers[team].update(credited)
                half_runs += len(credited)
                for player, runner_legs in by_runner.items():
                    require(player in active, f'movement by untracked runner {player}; active {list(active)}', key)
                    retired = any(m['movement']['isOut'] for m in runner_legs)
                    scored = player in credited
                    require(not (retired and scored), 'out and run for same runner', key)
                    if not (retired or scored):
                        continue
                    if retired:
                        require(any(m['movement']['isOut'] and m['movement']['outNumber'] in (1, 2, 3)
                                    for m in runner_legs), 'retirement lacks a credited out number', key)
                    outcome = 'scored' if scored else 'eliminated'
                    entry = active.pop(player)
                    if entry is None:
                        c['automatic_' + outcome] += 1
                    else:
                        hr = scored and is_pa and event == 'home_run'
                        finish(entry, player, outcome, ix, ai, event, hr)
                        c[outcome] += 1
                        c['scored_on_home_run'] += int(hr)
                if is_pa:
                    require(batter not in active and batter_legs[0]['movement']['originBase'] is None,
                            'batter identity/first leg inconsistent', key)
                    end = batter_legs[-1]['movement']['end']
                    retired = any(m['movement']['isOut'] for m in batter_legs)
                    scored = batter in credited
                    require(not (retired and scored), 'batter both retired and scored', key)
                    # Identical eligibility rule to Chapter 3 (build_baserunners.py).
                    safe = not retired and not scored and end in BAGS
                    if scored:
                        c['home_run_batter_runs' if event == 'home_run' else 'other_immediate_batter_runs'] += 1
                    if safe and not end_half:
                        episode = dict(season=year, team_id=team, game_pk=pk, inning=inning, half_inning=half,
                            reach_at_bat_index=ix, reach_action_index=ai, original_runner_id=batter,
                            reach_event=event, reach_base=end, substitution_path=[])
                        opportunities.append(episode)
                        active[batter] = episode
                        c['continuing_reaches'] += 1
                    elif safe:
                        diagnostics['safe_batter_on_final_action'] += 1
                if end_half:
                    for player, entry in active.items():
                        if entry is None:
                            c['automatic_left_on_base'] += 1
                        else:
                            finish(entry, player, 'left_on_base', ix, ai, event)
                            c['left_on_base'] += 1
                            c['walkoff_stranded'] += int(ref['walkoff'] == '1')
                    active.clear()
                    closed = True
            require(not moves, 'unmatched play index in raw movements', (pk, ix))
            if not closed:
                post = {r['id'] for name in ('postOnFirst', 'postOnSecond', 'postOnThird')
                        if (r := turn['matchup'].get(name))}
                require(set(active) == post, f'post-play occupants differ: tracked {sorted(active)}; feed {sorted(post)}', (pk, ix))
                diagnostics['continuing_turn_endpoints_checked'] += 1
        require(not active, 'unresolved runners at half boundary', (pk, inning, half))
        require(half_runs == ld['linescore']['innings'][inning - 1][side].get('runs', 0),
                'linescore half runs differ', (pk, inning, half))
        diagnostics['half_linescores_checked'] += 1
    require(not ledger, 'unmatched frozen action', pk)
    for team, c in totals.items():
        require(c['scored'] + c['left_on_base'] + c['eliminated'] == c['continuing_reaches'],
                'opportunity outcomes do not partition reaches', (pk, team))
        require(c['scored'] + c['home_run_batter_runs'] + c['other_immediate_batter_runs']
                + c['automatic_scored'] == c['official_runs'], 'official team run reconciliation', (pk, team))
        require(c['automatic_placed'] == c['automatic_left_on_base'] + c['automatic_eliminated']
                + c['automatic_scored'], 'unresolved automatic runners', (pk, team))
        require(scorers[team] == official_player_runs[team], 'official individual scorers differ', (pk, team))
        diagnostics['team_game_box_scores_checked'] += 1
    return opportunities, totals, diagnostics

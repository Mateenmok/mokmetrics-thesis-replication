"""Canonical rotating-order enumeration and construction rules used in the exhaustive study."""
import itertools
import math
from functools import lru_cache
from itertools import combinations

import numpy as np

ORDERS = math.factorial(9)
EPS = 1e-8

def order_array():
    """Inside each anchored cycle, axes rotate the first batter left, from zero through eight."""
    cycles = np.array([(0, *tail) for tail in itertools.permutations(range(1, 9))], dtype='uint8')
    return np.stack([np.roll(cycles, -opener, axis=1) for opener in range(9)], axis=1).reshape(ORDERS, 9)


def flat_index(order):
    """Rank unanchored batting order without constructing all permutations."""
    order = tuple(int(x) for x in order)
    if sorted(order) != list(range(9)):
        raise ValueError('Expected a permutation of roster numbers 0 to 8')
    anchor = order.index(0)
    cycle = order[anchor:] + order[:anchor]
    rank = sum(sum(x < cycle[i] for x in cycle[i + 1:]) * math.factorial(8 - i) for i in range(1, 9))
    return rank * 9 + (-anchor % 9)


def stable_example(ids, order_table, doc_slot_by_player):
    if len(ids) == 1:
        return int(ids[0])
    # Columns earlier in the lineup take priority.
    candidate_orders = doc_slot_by_player[order_table[ids]].astype('uint8')
    lexindices = np.lexsort(candidate_orders[:, ::-1].T)
    return int(ids[lexindices[0]])


def role_order(r):
    eligible = list(range(9))
    slots = {}
    def ranked(field, options):
        return sorted(options,key=lambda h:(-r[field].iat[h],r.slot.iat[h]))
    def take(position,hitter):
        slots[position]=hitter
        eligible.remove(hitter)
    take(4,ranked('HR',eligible)[0])
    take(3,ranked('quality_162',eligible)[0])
    leadoff=ranked('obp',eligible)[:3]
    take(1,min(leadoff,key=lambda h:(-r.role_speed.iat[h],-r.obp.iat[h],r.slot.iat[h])))
    second=ranked('obp',eligible)[:3]
    take(2,min(second,key=lambda h:(r.K.iat[h],-r.obp.iat[h],r.slot.iat[h])))
    take(5,ranked('total_bases',eligible)[0])
    return tuple(slots[j] for j in range(1,6)) + tuple(ranked('quality_162',eligible))


def assignment(values,documented_slots):
    """Suffix DP, followed by lexicographic reconstruction with one global tolerance."""
    full=(1<<9)-1
    @lru_cache(None)
    def best(mask):
        if mask==full:
            return 0.
        j=mask.bit_count()
        return max(values[i,j]+best(mask|(1<<i)) for i in range(9) if not mask&(1<<i))
    optimum=best(0)
    prefix=0.; mask=0; order=[]
    for j in range(9):
        for i in np.argsort(documented_slots):
            i=int(i)
            if not mask&(1<<i) and prefix+values[i,j]+best(mask|(1<<i))>=optimum-EPS:
                mask|=1<<i; order.append(i); prefix+=values[i,j]
                break
        else:
            raise ValueError('No valid assignment')
    assert len(set(order))==9 and abs(prefix-optimum)<=EPS+1e-12
    return tuple(order)


def search_swaps(initial,score,doc_slots):
    cache={}
    def find(order):
        if order not in cache:
            cache[order]=score(order)
        return cache[order]
    current=initial; path=[]; examined=0
    while True:
        v=find(current)
        path.append((current,v))
        candidates=[]
        for i,j in combinations(range(9),2):
            new=list(current);new[i],new[j]=new[j],new[i];new=tuple(new)
            cp=find(new); examined+=1
            if 162*(cp-v)>EPS:
                candidates.append((new,cp))
        if not candidates:
            break
        mx=max(cp for new,cp in candidates)
        current=min((new for new,cp in candidates if 162*(mx-cp)<=EPS),key=lambda a:tuple(doc_slots[i] for i in a))
    return current,len(cache),examined,path

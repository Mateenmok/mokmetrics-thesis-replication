"""Fixed-nine deterministic evaluator with physical runner-only actions before the batting endpoint."""
from collections import defaultdict
import ctypes as ct
from functools import lru_cache
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
from .paths import DATA, NATIVE_CACHE
BAT = DATA / "batting_branches.csv"
RUN = DATA / "standalone.csv"
EVENTS = ["ubb", "hbp", "single", "double", "triple", "hr", "strikeout", "nonhit_nonK"]
P = ["p_" + x for x in ["UBB", "HBP", "1B", "2B", "3B", "HR", "K", "NH"]]


def i32(a):
    return np.ascontiguousarray(a, dtype=np.int32)


def f64(a):
    return np.ascontiguousarray(a, dtype=np.float64)


def sparse_rows(matrix):
    row, col = np.nonzero(matrix)
    return i32(np.r_[0, np.cumsum(np.bincount(row, minlength=len(matrix)))]), i32(col), f64(matrix[row, col])


class Combined:
    def __init__(self, batting_frame=None, runner_frame=None):
        bf = pd.read_csv(BAT) if batting_frame is None else batting_frame.copy()
        rf = pd.read_csv(RUN).query("year == 2025") if runner_frame is None else runner_frame.copy()
        bat = defaultdict(dict)
        for r in bf.itertuples(index=False):
            cell = bat[EVENTS.index(r.event), r.outs, r.bases]
            ds = (r.d0,r.d1,r.d2,r.d3)
            active = [True]+[bool(r.bases & (1<<b)) for b in range(3)]
            live = [d for d in ds if 1<=d<=3]
            going = [d for d in ds if d>0]
            assert all(0<=d<=4 and (present or d==0) for present,d in zip(active,ds))
            assert all(d<=0 or d>=b for b,d in enumerate(ds))
            assert going==sorted(going) and len(live)==len(set(live)) and r.runs==ds.count(4)
            assert 0<=r.outs_added<=3-r.outs and r.outs_added<=sum(active)-r.runs
            if r.outs+r.outs_added==3:
                assert not live  # Batting census clears stranded identities on half termination.
            else:
                assert len(live)+r.runs+r.outs_added==sum(active)
            key = (*ds, r.outs_added, r.runs)
            groups = cell.setdefault(key, {})
            assert r.group not in groups and np.isfinite(r.prob) and 0 <= r.prob <= 1
            groups[r.group] = r.prob
        assert len(bat) == 192
        self.bat = {}
        for k, cell in bat.items():
            branches = []
            for move, groups in cell.items():
                probs = [groups[-1]] + [groups.get(g, groups[-1]) for g in range(5)]
                branches.append((move, probs))
            assert np.allclose(np.sum([p for _, p in branches], axis=0), 1, rtol=0, atol=2e-12)
            self.bat[k] = branches
        attempt_keys = defaultdict(list)
        self.actions = defaultdict(list)
        self.pbat = np.ones(24)
        for r in rf.itertuples(index=False):
            ds = (r.d1, r.d2, r.d3)
            assert 0 <= r.probability <= 1 and 0 <= r.next_state <= 24
            assert r.runs == sum(d == 4 for d in ds)
            assert all(d == -1 for b,d in enumerate(ds) if not(r.state & (1<<b)))
            remaining=[d for d in ds if 1<=d<=3]
            advancing=[d for d in ds if d>0]
            assert all(d<=0 or d>=b for b,d in enumerate(ds,1))
            assert len(remaining)==len(set(remaining)) and advancing==sorted(advancing)
            assert all(-1<=d<=4 for d in ds)
            if r.next_state == 24:
                assert not remaining
                assert ds.count(0)==3-r.state//8
            else:
                mask = sum(1 << (d-1) for d in ds if 1 <= d <= 3)
                assert r.next_state % 8 == mask
                assert all(d >= 0 for b,d in enumerate(ds) if r.state & (1<<b))
                assert r.next_state//8 == r.state//8+sum(d==0 for d in ds)
            if r.state % 8 == 1 and r.family in ("stolen_base","caught_stealing"):
                attempt_keys[r.state].append(len(self.actions[r.state]))
            self.actions[r.state].append((ds, int(r.next_state), int(r.runs), float(r.probability)))
            self.pbat[r.state] -= r.probability
        assert self.pbat.min() >= -1e-12
        self.pbat = np.maximum(self.pbat, 0)
        self.state = [(0, 0, 0, 0)]
        self.index = {self.state[0]: 0}

        def target(outs, destinations, actors, batting):
            occupied = [0, 0, 0]
            placed = []
            for d, age in zip(destinations, actors):
                if 1 <= d <= 3:
                    assert occupied[d-1] == 0
                    occupied[d-1] = 1 + age % 9 if batting else age
                    placed.append(occupied[d-1])
            assert all(placed) and len(set(placed)) == len(placed)
            key = (outs, *occupied)
            if key not in self.index:
                self.index[key] = len(self.state)
                self.state.append(key)
            return self.index[key]

        bat_offset, step_offset = [0], [0]
        states24, step_to, ev, gain, focal, wb, dest_step, added_out = [], [], [], [], [], [], [], []
        self.bat_edges = []
        self.run_edges = []
        for outs, *source in self.state:
            mask = sum(1 << b for b, age in enumerate(source) if age)
            s24 = 8 * outs + mask
            states24.append(s24)
            moves, destinations = [], {}
            for e in range(8):
                lead = (source[1] or source[0]) if e == 2 else (source[0] if e == 3 else 0)
                for move, probs in self.bat[e, outs, mask]:
                    ds, delta, runs = move[:4], move[4], move[5]
                    nt = target(outs+delta, ds, [0]+source, True) if outs+delta < 3 else -1
                    if nt >= 0 and nt not in destinations:
                        destinations[nt] = len(step_to)
                        step_to.append(nt)
                    ev.append(e)
                    added_out.append(int(delta > 0))
                    gain.append(runs)
                    focal.append(lead)
                    wb.append(probs)
                    dest_step.append(destinations[nt] if nt >= 0 else -1)
                    moves.append((nt, ds, e, lead, probs, runs))
            self.bat_edges.append(moves)
            bat_offset.append(len(ev))
            step_offset.append(len(step_to))
            runner_moves = []
            for ds, ns, runs, p in self.actions[s24]:
                nt = target(ns//8, ds, source, False) if ns < 24 else -1
                runner_moves.append((nt, ds, runs, p))
            self.run_edges.append(runner_moves)
        n = len(self.state)
        self.nstates = n
        q = np.zeros((n,n))
        terminal = np.zeros(n)
        runner_runs = np.zeros(n)
        for s, branches in enumerate(self.run_edges):
            for nt, _, runs, p in branches:
                runner_runs[s] += p*runs
                if nt < 0:
                    terminal[s] += p
                else:
                    q[s,nt] += p
        self.state24 = i32(states24)
        self._base_q,self._base_er,self._base_end = q, runner_runs, terminal
        self._attempt_q = np.zeros_like(q)
        self._attempt_er = np.zeros(n)
        self._attempt_end = np.zeros(n)
        self._attempt_mass = np.zeros(n)
        for s,state in enumerate(states24):
            for j in attempt_keys[state]:
                nt,_,r,p = self.run_edges[s][j]
                self._attempt_mass[s]+=p
                self._attempt_er[s]+=r*p
                if nt<0:
                    self._attempt_end[s]+=p
                else:
                    self._attempt_q[s,nt]+=p
        self.direct = self.pbat[self.state24]
        # All live actions progress runners or record an out. The transient inverse
        # also supports an estimated same-state action, provided absorption is certain.
        F = np.linalg.solve(np.eye(n)-q,np.eye(n))
        self.F = F
        proceed = F*self.direct
        proceed[np.abs(proceed) < 1e-18] = 0
        er, end = F @ runner_runs, F @ terminal
        assert proceed.min() >= 0 and np.allclose(proceed.sum(axis=1)+end, 1, rtol=0, atol=2e-13)
        self.overlay = {True:(*sparse_rows(proceed),f64(er),f64(end),f64(self.direct)),
                        False:(*sparse_rows(np.eye(n)),np.zeros(n),np.zeros(n),np.ones(n))}
        self.inputs = tuple(i32(x) for x in (bat_offset, step_offset, step_to, ev, gain, focal, dest_step, added_out)) + (f64(wb),)
        self.sizes = (n, len(ev), len(step_to))
        self.proceed, self.event_runs, self.event_end = proceed, er, end
        src = HERE / "combined.cpp"
        lib = NATIVE_CACHE / ("mok-stage3-" + hashlib.sha256(src.read_bytes()).hexdigest()[:16] + ".so")
        if not lib.exists():
            with tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp)/"native.so"
                subprocess.run(["c++","-O3","-std=c++17","-fPIC","-shared",str(src),"-o",str(dest)],check=True)
                dest.replace(lib)
        self.dll = ct.CDLL(str(lib))
        self.fn = self.dll.forecast
        I = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        D = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        self.fn.argtypes = [ct.c_int]*3+[I]*9+[D,I,I,D,D,D,D,D,I,ct.c_int,ct.c_int,D]
        self.fn.restype = ct.c_int

    def _attempt_delta(self, factors):
        factors=f64(factors)
        if factors.shape!=(9,) or not np.isfinite(factors).all() or np.any(factors<=0):
            raise ValueError("Expected nine strictly positive per-runner SB/CS activity multipliers.")
        # Only lone-first cells have positive attempt mass. Relative age is fixed
        # throughout runner-only actions, and changes only after a completed batting turn.
        ages=np.array([s[1] for s in self.state])
        return factors[(np.arange(9)[:,None]-ages[None,:])%9]-1.

    def _attempt_direct(self,factors):
        return self.direct-self._attempt_delta(factors)*self._attempt_mass

    def _attempt_overlay(self,factors):
        delta=self._attempt_delta(factors)
        d=self._attempt_direct(factors)
        if np.min(d)<=0:
            raise ValueError("Attempt multiplier exhausts available batting probability.")
        rowptr,idx=self.overlay[True][:2]
        row=np.repeat(np.arange(self.nstates),np.diff(rowptr))
        kernels=[]; rewards=[]; ends=[]; Fs=[]
        for slot in range(9):
            F=np.linalg.solve(np.eye(self.nstates)-self._base_q-delta[slot,:,None]*self._attempt_q,np.eye(self.nstates))
            survive=F*d[slot]
            reward=F@(self._base_er+delta[slot]*self._attempt_er)
            end=F@(self._base_end+delta[slot]*self._attempt_end)
            packed=survive[row,idx]
            mass=np.bincount(row,weights=packed,minlength=self.nstates)+end
            assert np.max(np.abs(mass-1.))<5e-13 and np.min(packed)>=0 and np.min(end)>=0
            kernels.append(packed);rewards.append(reward);ends.append(end);Fs.append(F)
        return (rowptr,idx,f64(kernels),f64(rewards),f64(ends),f64(d)),np.stack(Fs)

    def _arguments(self, players, groups):
        p, g = f64(players), i32(groups)
        if p.shape!=(9,8) or not np.isfinite(p).all() or p.min()<0 or not np.allclose(p.sum(axis=1),1,rtol=0,atol=2e-10):
            raise ValueError("Each of nine hitters requires a normalized nonnegative eight-event probability vector.")
        if g.shape!=(9,) or np.any((g<-1)|(g>4)) or np.any(g!=np.asarray(groups)):
            raise ValueError("Nine speed groups required, coded -1 (pooled) or 0 through 4.")
        return p,g

    def _evaluate(self, players, groups, horizon, events, attempt_factors=None):
        p,g = self._arguments(players,groups)
        if not isinstance(horizon,(int,np.integer)) or horizon < 1:
            raise ValueError("Horizon must be a positive number of complete offensive innings.")
        overlay = self.overlay[bool(events)]
        F = self.F if events else None
        if attempt_factors is not None:
            if not events:
                raise ValueError('Attempt factors require runner actions.')
            overlay,F = self._attempt_overlay(attempt_factors)
        out = np.zeros(528+9*self.nstates)
        rc = self.fn(*self.sizes,self.state24,*self.inputs,*overlay,p,g,horizon,int(attempt_factors is not None),out)
        if rc != 0:
            raise ArithmeticError("Forward integration failed to absorb or preserve probability mass.")
        tail, p_out = out[514:516]
        bound = 0 if tail == 0 else (tail*12 / p_out * horizon*(horizon+1)/2 if p_out>0 else float("inf"))
        if not np.isfinite(out).all() or bound > 1e-8:
            raise ArithmeticError("Unable to certify expected-runs truncation error below 1e-8.")
        return out,bound,F

    def detail(self,players,groups,horizon=9,events=True,attempt_factors=None):
        out,bound,F = self._evaluate(players,groups,horizon,events,attempt_factors)
        tail,p_out=out[514:516]
        raw = out[528:].reshape(9,self.nstates)
        physical = raw if F is None else raw@F if F.ndim==2 else np.einsum('si,sij->sj',raw,F)
        terminal = physical if F is None else physical*self.direct if F.ndim==2 else physical*self._attempt_direct(attempt_factors)
        return dict(physical_visits=physical,terminal_visits=terminal,runs=out[0],visits=out[1:217].reshape(9,24),pa_start_visits=out[217:433].reshape(9,24),
                    end_slots=out[433:514].reshape(9,9),max_tail=tail,min_out_probability=p_out,
                    run_error_bound=bound,inning_runs=out[516:525],runner_only_runs=out[525],runner_only_endings=out[526])

    def score(self,players,groups,horizon=9,events=True,attempt_factors=None):
        out,_,_ = self._evaluate(players,groups,horizon,events,attempt_factors)
        return out[0],out[1:217].reshape(9,24)

    def tag_probability(self, players, groups, due, outs, ages, tag_base, events=True):
        """Labeled runner's probability of later scoring. Ages on 1st/2nd/3rd are relative to due."""
        p,g = self._arguments(players,groups)
        if not(0 <= due < 9 and tag_base in (1,2,3) and ages[tag_base-1]):
            raise ValueError("A live tagged runner and a legal due hitter are required.")
        start = self.index[(outs,*ages)]
        @lru_cache(None)
        def fate(slot,s,base):
            value = 0.
            for nt, ds, _, prob in self.run_edges[s] if events else ():
                d = ds[base-1]
                if d==4:
                    value += prob
                elif nt>=0 and 1<=d<=3:
                    value += prob*fate(slot,nt,d)
            scale = self.direct[s] if events else 1.
            for nt, ds, e, age, probs, _ in self.bat_edges[s]:
                d = ds[base]
                if d==4 or (nt>=0 and 1<=d<=3):
                    k = 1+g[(slot-age)%9] if age else 0
                    weight = scale*p[slot,e]*probs[k]
                    if weight:
                        value += weight*(1. if d==4 else fate((slot+1)%9,nt,d))
            return value
        return fate(due,start,tag_base)

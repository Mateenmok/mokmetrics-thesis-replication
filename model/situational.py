"""Isolated state-conditional batting adapter for the archived deterministic Model 3.

Each completed turn consults the state where batting occurs, after zero or more
standalone runner events. Conditional movements, closure and inning carry are
those of the archived engine. Nothing is patched in the archived source tree.
"""
import ctypes
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
from .steal_engine import Individual, FROZEN, f64, i32
from .paths import NATIVE_CACHE


def compile_situational_lookup():
    source = (FROZEN / "combined.cpp").read_text()
    old = "players[8*slot+event[j]]"
    new = "players[(slot*24+state24[s])*8+event[j]]"
    if source.count(old) != 1:
        raise RuntimeError("Frozen source no longer matches the verified probability lookup")
    source = source.replace(old, new)
    digest = hashlib.sha256(source.encode()).hexdigest()[:20]
    library = NATIVE_CACHE / ("mok-situational-" + digest + ".so")
    if not library.exists():
        with tempfile.TemporaryDirectory(dir=library.parent) as tmp:
            src = Path(tmp) / "situational.cpp"
            out = Path(tmp) / "situational.so"
            src.write_text(source)
            subprocess.run(["c++", "-O3", "-std=c++17", "-fPIC", "-shared", str(src), "-o", str(out)], check=True)
            out.replace(library)
    return ctypes.CDLL(str(library))


class Engine:
    def __init__(self, batting_frame=None, runner_frame=None):
        self.ind = Individual(batting_frame, runner_frame)
        self.base = self.ind.base
        self.dll = compile_situational_lookup()
        self.forecast = self.dll.forecast
        self.forecast.argtypes = self.base.fn.argtypes
        self.forecast.restype = ctypes.c_int
        n = self.ind.n
        self.tmp = np.empty((9, len(self.ind.col)))
        self.reward = np.empty((9, n))
        self.ends = np.empty_like(self.reward)
        self.direct = np.empty_like(self.reward)
        self.fake = np.empty(1)
        self.out = np.zeros(528+9*n)

    def closure(self, rates, keep=True):
        """Cached closures own their arrays; use keep=False for one immediate score."""
        if rates is None:
            return self.base.overlay[True], 0
        ind = self.ind
        rates = f64(rates)
        if (rates.shape != (9, 24, 2) or not np.isfinite(rates).all() or
            np.any(rates < 0) or np.any(rates[:, ~ind.active] != 0)):
            raise ValueError("Expected legal nine by 24 steal-action pairs")
        rc = ind.close(ind.n,*ind.closure_inputs,rates,ind.off,ind.col,
                       self.tmp,self.reward,self.ends,self.direct,self.fake,0)
        if rc:
            raise ArithmeticError(f"Invalid runner closure {rc}")
        values=(self.tmp,self.reward,self.ends,self.direct)
        if keep:
            values=tuple(x.copy() for x in values)
        return (ind.off,ind.col,*values),1

    def readout(self,p,g,overlay,horizon):
        """Return borrowed output memory; overwritten by the next call."""
        b = self.base
        p = f64(p)
        if p.shape != (9,24,8) or np.any(p<0) or not np.isfinite(p).all() or np.max(abs(p.sum(axis=2)-1))>2e-10:
            raise ValueError("Need eight normalized batting probabilities at each of 24 states for nine hitters")
        groups=i32(g)
        if groups.shape!=(9,) or np.any(groups!=g) or np.min(groups)<-1 or np.max(groups)>4:
            raise ValueError("Invalid speed groups")
        if int(horizon)!=horizon or horizon<1:
            raise ValueError("Use a positive complete-inning horizon")
        self.out.fill(0)
        arr,by_slot=overlay
        result=self.forecast(*b.sizes,b.state24,*b.inputs,*arr,p,groups,horizon,by_slot,self.out)
        if result:
            raise ArithmeticError(f"Forecast failed with code {result}")
        tail, minout = self.out[514:516]
        bound = tail*12/minout*horizon*(horizon+1)/2 if minout>0 else np.inf
        if not np.isfinite(bound) or bound>1e-8 or np.max(abs(self.out[433:514].reshape(9,9).sum(axis=1)-1))>1e-10:
            raise ArithmeticError("Inning carry or truncation bound failed")
        return self.out

    def score(self,p,g,rates=None,horizon=9):
        out=self.readout(p,g,self.closure(rates,keep=False),horizon)
        return float(out[0]),out[1:217].reshape(9,24).copy()

    def rotation(self,p,g,rates=None,horizon=9):
        out=self.readout(p,g,self.closure(rates,keep=False),horizon)
        carry=out[433:514].reshape(9,9)
        innings=out[516:525]
        totals=np.zeros(9)
        for _ in range(horizon):
            totals=innings+carry@totals
        if abs(totals[0]-out[0])>1e-10:
            raise ArithmeticError("Inconsistent alternative opener recurrence")
        return totals

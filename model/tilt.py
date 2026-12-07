"""Portable positive-tilt fitter and deployment for shared situational batting tendencies."""
from functools import lru_cache
from pathlib import Path
import numpy as np

from .paths import DATA
EVENTS = ['UBB', 'HBP', '1B', '2B', '3B', 'HR', 'K', 'NH']
FEATURES = ['one_out','two_outs','first','second','third','first_open_RISP',
            'first_before_two_outs','third_before_two_outs']

def features():
    states=np.arange(24)
    outs=states//8;mask=states%8
    first=(mask&1)>0;second=(mask&2)>0;third=(mask&4)>0
    return np.stack((outs==1,outs==2,first,second,third,~first & (second|third),
                     first & (outs<2),third & (outs<2)),axis=1).astype(float)

def balance(p,tilt,weights,tol=3e-14):
    """Match each hitter's eight target probabilities under their supplied state frequencies."""
    shape=p.shape[:-1]
    flat=np.asarray(p,dtype=float).reshape(-1,8)
    if not (np.all(np.isfinite(flat)) and np.min(flat)>=0 and np.max(abs(flat.sum(axis=1)-1))<1e-10):
        raise ValueError("Expected finite, nonnegative eight-outcome distributions summing to one")
    w=np.asarray(weights,float).reshape(-1,24,1)
    factors=np.exp(tilt-np.max(tilt))
    intercept=flat.copy()
    for it in range(150):
        q=intercept[:,None,:]*factors
        q/=q.sum(axis=-1,keepdims=True)
        marginal=np.sum(q*w,axis=1)
        if np.max(abs(marginal-flat))<tol:
            return q.reshape((*shape,24,8))
        intercept*=np.divide(flat,marginal,out=np.ones_like(flat),where=marginal>0)
        intercept/=intercept.sum(axis=1,keepdims=True)
    raise RuntimeError("Probability margins did not converge")

@lru_cache(maxsize=24)
def load_law(year,variant='primary'):
    if year != 2026 or variant != "primary":
        raise ValueError("Only the 2026 primary situational sensitivity is used in the paper.")
    with np.load(DATA/"tilt.npz") as f:
        return f['tilt'], f['weights']

def adjust(p,year,variant='primary'):
    """Return hitter x state x event probabilities with arbitrary leading hitter dimensions."""
    return balance(np.asarray(p),*load_law(int(year),variant))

def fit(counts,ridge):
    """Profile out unpenalized hitter-season intercepts, ridge-shrink shared centered logits."""
    counts=counts.astype(float)
    n_s=counts.sum(axis=-1)
    n=counts.sum(axis=(1,2))
    p=counts.sum(axis=1)/n[:,None]
    w=n_s/n[:,None]
    x=features()
    assert np.linalg.matrix_rank(np.column_stack([np.ones(24),x]))==1+x.shape[1]
    # Orthonormal zero-sum basis treats all eight event classes symmetrically under ridge.
    h=np.zeros((7,8))
    for k in range(1,8):
        h[k-1,:k]=1/np.sqrt(k*(k+1));h[k-1,k]=-k/np.sqrt(k*(k+1))
    se=counts.sum(axis=0)
    def evaluate(a):
        b=a.reshape(x.shape[1],7)
        tilt=x@b@h
        q=balance(p,tilt,w,tol=1e-11)
        loss=-np.sum(counts*np.log(np.maximum(q,1e-300)))+.5*ridge*np.sum(b*b)
        score=x.T@((n_s[:,:,None]*q).sum(axis=0)-se)@h.T+ridge*b
        return loss/n.sum(),score.ravel()/n.sum()
    # Full-memory BFGS with a covariance-based starting metric and Armijo backtracking.
    # This small 56-parameter optimization needs no external nonlinear solver.
    dims=x.shape[1]*7
    ni=n.sum()
    league=counts.sum(axis=(0,1))/ni
    xm=w@x
    xc=(x.T*n_s.sum(axis=0))@x/ni-(xm.T*n)@xm/ni
    ec=h@(np.diag(league)-np.outer(league,league))@h.T
    metric=np.linalg.inv(np.kron(xc,ec)+ridge*np.eye(dims)/ni)
    a=np.zeros(dims);loss,grad=evaluate(a)
    for it in range(180):
        if abs(grad).max()<2e-9:break
        step=-(metric@grad);slope=step@grad
        if slope>=0:raise RuntimeError("Non-descent step")
        for backtrack in range(25):
            t=2.**-backtrack
            newloss,newgrad=evaluate(a+t*step)
            if newloss<=loss+1e-4*t*slope+3e-15:break
        else:raise RuntimeError("Line search failed")
        s=t*step;g=newgrad-grad;curv=g@s
        if curv>1e-18:
            rot=np.eye(dims)-np.outer(s,g)/curv
            metric=rot@metric@rot.T+np.outer(s,s)/curv
        a+=s;loss,grad=newloss,newgrad
    else:raise RuntimeError("Fit did not reach gradient tolerance")
    b=a.reshape(x.shape[1],7)
    return x@b@h,n_s.sum(axis=0)/ni,b@h,dict(iterations=it,max_gradient=float(abs(grad).max()),loss=float(loss))

"""Chronological 2025 training and 2026 evaluation of individual RISP adjustments."""
import math
import numpy as np
AG = [0, 50, 100, 200, 400, 800, math.inf]
LG = [0, .10, .25, .50, 1]

def cohort(years, yr, cut, old=0):
    # Qualification always uses the last full season. History uses no target data.
    l1 = years[yr]
    l2 = years.get(yr-1, {}) if old else {}
    league = sum([x[1] for x in l1.values()]) + old * sum([x[1] for x in l2.values()])
    elig = sorted(i for i, (_, v) in l1.items() if v[0] >= cut)
    nxt = years[yr+1]
    ids = np.array([i for i in elig if i in nxt and nxt[i][1][3] > 0])
    source = np.array([l1[i][1] + (old*l2[i][1] if i in l2 else 0.) for i in ids])
    targets = np.array([nxt[i][1] for i in ids])
    return dict(ids=ids, names=[l1[i][0] for i in ids], n=targets[:,3], h=targets[:,4],
                src=source, league=league, last_pa=np.array([l1[i][1][0] for i in ids]),
                eligible=len(elig), missing=sum(i not in nxt for i in elig),
                zero=sum(i in nxt and nxt[i][1][3] == 0 for i in elig), yr=yr,
                both=sum(i in l2 for i in ids))


def prior_inputs(src, league, A):
    # Compute prior-only probability components; no target hit, exposure, or league statistic required.
    _, ab, h, n, r = src.T
    pa, lab, lh, ln, lr = league
    mu, mu_r = lh/lab, lr/ln
    shift = mu_r-mu
    overall = np.divide(h,ab,out=np.full_like(h,mu),where=ab>0)
    prev_r = np.divide(r,n,out=np.full_like(r,mu_r),where=n>0)
    stable = np.full_like(h,mu) if math.isinf(A) else ((h+A*mu)/(ab+A) if A else overall.copy())
    excess = np.where(n>0,prev_r-overall-shift,0)*n/(n+100)
    return overall, prev_r, stable, stable+shift, excess, np.full_like(h,mu_r)


def clip(p):
    return np.clip(p, .000001, .999999)


def predictions(c, locked_A, locked_L):
    u, r, s, b, d, league = prior_inputs(c["src"],c["league"],200)
    lu, lr, ls, lb, ld, ll = prior_inputs(c["src"],c["league"],locked_A)
    # Requested additional controls: learn overall ability without using any prior RISP result.
    # Reuse the locked A; add the prior aggregate RISP-minus-non-RISP difference.
    _, ab, h, nr, hr = c["src"].T
    _, lab, lh, lnr, lhr = c["league"]
    non_mu = (lh-lhr)/(lab-lnr)
    non_ab, non_h = ab-nr, h-hr
    non_raw = np.divide(non_h,non_ab,out=np.full_like(h,non_mu),where=non_ab>0)
    non_stable = np.full_like(h,non_mu) if math.isinf(locked_A) else ((non_h+locked_A*non_mu)/(non_ab+locked_A) if locked_A else non_raw.copy())
    p = {"league_risp":league,"raw_overall":u,"raw_risp":r,"raw_nonrisp":non_raw,
         "locked_nonrisp_context":non_stable+league-non_mu,"stable_overall_no_context":s,
         "fixed_baseline":b}
    for lam in LG[1:]:
        p[f"fixed_risp_{int(lam*100):03d}"] = b+lam*d
    p.update({"locked_baseline":lb, "locked_risp_025":lb+.25*ld,"locked_selected":lb+locked_L*ld})
    return {k:clip(x) for k,x in p.items()}


def losses(h,n,p):
    return np.column_stack(( -h*np.log(p) - (n-h)*np.log1p(-p),
                             h*(1-p)**2 + (n-h)*p**2,
                             abs(h/n-p)))


def metrics(h,n,p):
    return losses(h,n,p).sum(0) / [n.sum(), n.sum(),len(n)]


def train(c):
    rows = []
    h,n = c["h"],c["n"]
    def ev(A,L,stage):
        *_, b,d,ll = prior_inputs(c["src"],c["league"],A)
        vals = metrics(h,n,clip(b+L*d))
        rows.append(dict(target_season=2025,stage=stage,prior_AB=A,split_weight=L,
                         log_loss=vals[0],brier=vals[1],hitter_mae=vals[2]))
        return vals[0]
    A = min(AG,key=lambda a:(ev(a,0,"overall_prior"),-a))
    L = min(LG,key=lambda x:(ev(A,x,"split_weight"),x))
    return A,L,rows


def evaluate(counts):
    years = {}
    for (season, player), row in sorted(counts.items()):
        years.setdefault(season, {})[player] = ("", np.array(row, dtype=float))
    shrinkage, weight, _ = train(cohort(years, 2024, 200))
    c = cohort(years, 2025, 200)
    h, n = c["h"], c["n"]
    p = predictions(c, shrinkage, weight)
    delta = losses(h,n,p["locked_selected"])[:,0] - losses(h,n,p["locked_baseline"])[:,0]
    m = len(delta)
    draw = np.random.default_rng(281406).multinomial(m, np.full(m,1/m), size=4000)
    lo, hi = np.percentile((draw @ delta)/(draw @ n), [2.5,97.5])
    return dict(hitters=m, at_bats=int(n.sum()), delta_log_loss=float(delta.sum()/n.sum()),
                low=float(lo), high=float(hi))

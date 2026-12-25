"""Revision analyses for the LFR / IAT-II PCS study (Python).

Uses the data generator, removal plans, exact posterior and importance sampler of
LFR_IATII_V4.py (the code that produced the baseline study) and the same settings:
MCMC 14,000 iterations (2,000 burn-in, 12,000 retained), IS 12,000 draws,
Gamma(1,1.5) baseline priors, t0 = 0.5, base seed 20261113.

Modules
  additional : near-exponential P2 (0.80,0.05) and near-Rayleigh P3 (0.05,0.80)
               configurations, 12 scenarios x 1000 replications each.
  bootstrap  : chi-square versus parametric-bootstrap calibrated profile intervals,
               S06, S40, S91 under P1-P3, 300 replications, 399 bootstrap samples.
  priors     : exact-posterior prior sensitivity (Original, Flat, Weak, Misspecified),
               S04, S06, S31 under P1-P3, 1000 replications, 4,000 exact draws.

The classical fits and profile intervals below are vectorized (numpy) versions of
classical() and _projection() in LFR_IATII_V4.py, with the same bisection rules;
validate() compares them with the original functions. The MCMC chains are those of
mcmc() in LFR_IATII_V4.py with the baseline seed rule (replicate seed + 30,000,000);
the optional --vectorized flag runs the chains of a chunk together with identical draws.
Replicate seeds: 20261113 + 100000*scenario + replicate (+100,000,000 for P2,
+200,000,000 for P3), exactly as in the baseline study for P1.

Usage
  python LFR_revision_analyses.py --module validate
  python LFR_revision_analyses.py --module additional --workers 4 --out revision_results [--vectorized]
  python LFR_revision_analyses.py --module bootstrap  --workers 4 --out revision_results
  python LFR_revision_analyses.py --module priors     --workers 4 --out revision_results
  python LFR_revision_analyses.py --module tables     --out revision_results
Pilot: add --reps 20 (and --boot 19 for the bootstrap module).
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse, json, math, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy.special import gammaln, logsumexp
import LFR_IATII_V4 as v

SEED = v.SEED; T0 = v.T0; PARAMS = v.PARAMS
KEEP, BURN, IS_N = 12000, 2000, 12000
CHI = 3.841458820694124                     # chi-square(1) 0.95 quantile
GROUPS = {'P1': np.array([.60, .40]), 'P2': np.array([.80, .05]), 'P3': np.array([.05, .80])}
GROUP_OFFSET = {'P1': 0, 'P2': 100_000_000, 'P3': 200_000_000}
EXTRA_SCENARIOS = ['S01', 'S02', 'S03', 'S04', 'S05', 'S06', 'S31', 'S36', 'S37', 'S38', 'S39', 'S40']
PRIORS = {'Original': (1., 1.5), 'Flat': (1., 0.), 'Weak': (1., .5), 'Misspecified': (9., 3.)}
VECTORIZED = os.environ.get('LFR_VECTORIZED', '0') == '1'
CS = np.array([[1., 0.], [0., 1.], [T0, T0 * T0 / 2], [1., T0]])

# ----------------------------------------------------------------- design
def baseline_design():
    here = Path(__file__).resolve().parent
    return pd.read_csv(here / 'Scenario_design.csv').to_dict('records')

def calibrate(n, m, scheme, par, seed, cal=600, q1=.35, q2=.80):
    """Same rule as design() in LFR_IATII_V4.py, applied to the given scheme and parameters."""
    rng = np.random.default_rng(seed); t = dict(n=n, m=m, Scheme=scheme, T1=np.inf, T2=np.inf)
    t['T1'] = float(np.quantile([v.simulate(t, rng, par)[2] for _ in range(cal)], q1))
    t['T2'] = float(max(np.quantile([v.simulate(t, rng, par)[2] for _ in range(cal)], q2), t['T1'] * (1 + 1e-8)))
    return t['T1'], t['T2']

# S91 (n=30, m=20, R1): small-sample scenario whose thresholds give mostly Case III samples
# with 10-13 observed failures, comparable with the Data III samples of Section 7.
S91_THRESHOLDS = {'P1': (0.33817366584207076, 0.7331407756612118),
                  'P2': (0.27366536136363195, 0.6607997340523558),
                  'P3': (0.6952702908373044, 1.1140274636623404)}

def group_design(group, ids, path=None):
    """Scenarios for one parameter configuration. P1 reuses the baseline thresholds; P2/P3 are
    calibrated separately for each scheme; S91 uses the fixed thresholds above."""
    if path is not None and Path(path).exists():
        d = json.loads(Path(path).read_text())
        if all(s in d for s in ids): return [d[s] for s in ids]
    base = {s['Scenario']: s for s in baseline_design()}; par = GROUPS[group]; out = {}
    for k, sid in enumerate(ids):
        if sid == 'S91': s = dict(n=30, m=20, Scheme='R1', Group=group, Scenario='S91')
        else: s = dict(base[sid]); s['Group'] = group
        if sid == 'S91': s['T1'], s['T2'] = S91_THRESHOLDS[group]
        elif group != 'P1':
            s['T1'], s['T2'] = calibrate(s['n'], s['m'], s['Scheme'], par, SEED + 800_001 + GROUP_OFFSET[group] // 1000 + int(sid[1:]))
        out[sid] = {k2: (float(x) if isinstance(x, (np.floating, float)) else x) for k2, x in s.items()}
    if path is not None:
        old = json.loads(Path(path).read_text()) if Path(path).exists() else {}
        old.update(out); Path(path).write_text(json.dumps(old, indent=1))
    return [out[s] for s in ids]

def seed_of(group, sc, i): return SEED + GROUP_OFFSET[group] + int(sc['Scenario'][1:]) * 100000 + i

# ----------------------------------------------------------------- batch containers
def pack(samples, kind):
    """kind 0: likelihood design (1, y); kind 1: spacing design (dy, d(y^2)/2)."""
    K = len(samples); Bm = max(1, max(len(s[0]) for s in samples))
    X = np.zeros((K, Bm, 2)); M = np.zeros((K, Bm), bool); D = np.array([s[4] for s in samples], float)
    for k, s in enumerate(samples):
        y = s[0]; B = len(y)
        if not B: continue
        if kind == 0: X[k, :B, 0] = 1.; X[k, :B, 1] = y
        else:
            prev = np.r_[0, y[:-1]]; X[k, :B, 0] = y - prev; X[k, :B, 1] = (y * y - prev * prev) / 2
        M[k, :B] = True
    return X, M, D

def _u(a, b, X): return a[:, None] * X[..., 0] + b[:, None] * X[..., 1]

def pv(a, b, X, M, D, kind):
    u = _u(a, b, X); bad = (a < 0) | (b < 0) | (a + b <= 0) | np.any((u <= 0) & M, axis=1)
    uu = np.where(M, np.where(u > 0, u, 1.), 1.)
    t = np.log(uu) if kind == 0 else np.log(-np.expm1(-uu))
    val = -D[:, 0] * a - D[:, 1] * b + np.sum(np.where(M, t, 0.), axis=1)
    return np.where(bad, -np.inf, val)

def pd_(a, b, da, db, X, M, D, kind):
    u = _u(a, b, X); w = da[:, None] * X[..., 0] + db[:, None] * X[..., 1]
    bad = np.any((u <= 0) & M, axis=1); uu = np.where(M & (u > 0), u, 1.)
    t = w / uu if kind == 0 else w * np.exp(-uu) / (-np.expm1(-uu))
    val = -D[:, 0] * da - D[:, 1] * db + np.sum(np.where(M, t, 0.), axis=1)
    return np.where(bad, np.inf, val)

def profile(z, c, X, M, D, kind):
    """Vectorized _profile(): maximum of the objective on {p >= 0: c'p = z}."""
    K = len(z); c0, c1 = c; B = M.sum(axis=1); z = np.asarray(z, float)
    if c0 == 0 or c1 == 0:
        fa = z / c0 if c0 > 0 else np.zeros(K); fb = z / c1 if c1 > 0 else np.zeros(K)
        da = np.full(K, 1. if c0 == 0 else 0.); db = np.full(K, 1. if c1 == 0 else 0.)
        out = np.full(K, np.nan); edge = pd_(fa, fb, da, db, X, M, D, kind) <= 0
        out[edge] = pv(fa[edge], fb[edge], X[edge], M[edge], D[edge], kind)
        act = ~edge
        if act.any():
            Xa, Ma, Da = X[act], M[act], D[act]; fa_, fb_, da_, db_ = fa[act], fb[act], da[act], db[act]
            hi = np.maximum(1., B[act] / (Da[:, 0] * da_ + Da[:, 1] * db_)); lo = np.zeros_like(hi)
            grow = np.ones(len(hi), bool)
            for _ in range(80):
                g = pd_(fa_ + hi * da_, fb_ + hi * db_, da_, db_, Xa, Ma, Da, kind)
                grow &= ~(g <= 0)
                if not grow.any(): break
                hi = np.where(grow, hi * 2, hi)
            for _ in range(32):
                mid = (lo + hi) / 2; g = pd_(fa_ + mid * da_, fb_ + mid * db_, da_, db_, Xa, Ma, Da, kind) > 0
                lo = np.where(g, mid, lo); hi = np.where(g, hi, mid)
            mid = (lo + hi) / 2; out[act] = pv(fa_ + mid * da_, fb_ + mid * db_, Xa, Ma, Da, kind)
        return out
    out = np.full(K, -np.inf); pos = z > 0
    if not pos.any(): return out
    idx = np.flatnonzero(pos); Xa, Ma, Da = X[idx], M[idx], D[idx]; a = z[idx] / c0; b = z[idx] / c1; zero = np.zeros(len(idx))
    res = np.full(len(idx), np.nan)
    e0 = pd_(zero, b, a, -b, Xa, Ma, Da, kind) <= 0
    res[e0] = pv(zero[e0], b[e0], Xa[e0], Ma[e0], Da[e0], kind)
    e1 = (~e0) & (pd_(a, zero, a, -b, Xa, Ma, Da, kind) >= 0)
    res[e1] = pv(a[e1], zero[e1], Xa[e1], Ma[e1], Da[e1], kind)
    r = ~(e0 | e1)
    if r.any():
        ar, br, Xr, Mr, Dr = a[r], b[r], Xa[r], Ma[r], Da[r]; lo = np.zeros(r.sum()); hi = np.ones(r.sum())
        for _ in range(32):
            w = (lo + hi) / 2; g = pd_(ar * w, br * (1 - w), ar, -br, Xr, Mr, Dr, kind) > 0
            lo = np.where(g, w, lo); hi = np.where(g, hi, w)
        w = (lo + hi) / 2; res[r] = pv(ar * w, br * (1 - w), Xr, Mr, Dr, kind)
    out[idx] = res
    return out

def projection(P, X, M, D, kind, crit=None):
    """Vectorized _projection(): profile intervals for alpha, beta, S(t0), h(t0).
    crit: (K,4) critical values (default chi-square(1) 0.95)."""
    K = len(P); ans = np.full((K, 4, 2), np.nan)
    crit = np.full((K, 4), CHI) if crit is None else np.asarray(crit, float)
    top = pv(P[:, 0], P[:, 1], X, M, D, kind)
    for j in range(4):
        c = CS[j]; cut = top - crit[:, j] / 2; center = P @ c
        lower = np.zeros(K); need = ~(profile(np.zeros(K), c, X, M, D, kind) >= cut)
        if need.any():
            lo = np.zeros(need.sum()); hi = center[need].copy(); Xn, Mn, Dn, cn = X[need], M[need], D[need], cut[need]
            for _ in range(32):
                mid = (lo + hi) / 2; g = profile(mid, c, Xn, Mn, Dn, kind) < cn
                lo = np.where(g, mid, lo); hi = np.where(g, hi, mid)
            lower[need] = (lo + hi) / 2
        lo = center.copy(); hi = np.maximum(2 * center, .1); grow = np.ones(K, bool)
        for _ in range(80):
            grow &= ~(profile(hi, c, X, M, D, kind) < cut)
            if not grow.any(): break
            hi = np.where(grow, hi * 2, hi)
        for _ in range(32):
            mid = (lo + hi) / 2; g = profile(mid, c, X, M, D, kind) >= cut
            lo = np.where(g, mid, lo); hi = np.where(g, hi, mid)
        upper = (lo + hi) / 2
        if j == 2: ans[:, j, 0] = np.exp(-upper); ans[:, j, 1] = np.exp(-lower)
        else: ans[:, j, 0] = lower; ans[:, j, 1] = upper
    bad = ~np.all(np.isfinite(P), axis=1); ans[bad] = np.nan
    return ans

# ----------------------------------------------------------------- batch classical fits
def _grad(P, X, M, D, kind):
    u = _u(P[:, 0], P[:, 1], X); uu = np.where(M, u, 1.)
    w = 1 / uu if kind == 0 else np.exp(-uu) / (-np.expm1(-uu))
    w = np.where(M, w, 0.)
    return np.stack([(w * X[..., 0]).sum(1), (w * X[..., 1]).sum(1)], 1) - D

def _hess(P, X, M, kind):
    u = _u(P[:, 0], P[:, 1], X); uu = np.where(M, u, 1.)
    w = 1 / uu ** 2 if kind == 0 else np.exp(-uu) / np.expm1(-uu) ** 2
    w = np.where(M, w, 0.); x0, x1 = X[..., 0], X[..., 1]
    return -np.stack([np.stack([(w * x0 * x0).sum(1), (w * x0 * x1).sum(1)], 1),
                      np.stack([(w * x0 * x1).sum(1), (w * x1 * x1).sum(1)], 1)], 1)

def fit_mle(samples):
    """Vectorized classical(s,'MLE'): profile along alpha*D1 + beta*D2/2 = B."""
    X, M, D = pack(samples, 0); K = len(samples); B = M.sum(1).astype(float); P = np.full((K, 2), np.nan)
    ok = B > 0
    if not ok.any(): return P
    sc = B[ok, None] / D[ok]; a, b = sc[:, 0], sc[:, 1]; Y = X[ok, :, 1]; Mo = M[ok]
    d = np.where(Mo, b[:, None] * Y - a[:, None], 0.)
    der = lambda w: np.sum(np.where(Mo, d / (a[:, None] + w[:, None] * d), 0.), 1)
    w = np.where(der(np.zeros(len(a))) <= 0, 0., np.where(der(np.ones(len(a))) >= 0, 1., np.nan))
    r = np.isnan(w)
    if r.any():
        lo = np.zeros(len(a)); hi = np.ones(len(a))
        for _ in range(60):
            mid = (lo + hi) / 2; g = der(mid) > 0; lo = np.where(g, mid, lo); hi = np.where(g, hi, mid)
        w[r] = ((lo + hi) / 2)[r]
    P[ok] = sc * np.stack([1 - w, w], 1)
    return P

def fit_mps(samples):
    """Vectorized classical(s,'MPS'): axis optima, KKT check, interior Newton ascent."""
    X, M, D = pack(samples, 1); K = len(samples); B = M.sum(1).astype(float); P = np.full((K, 2), np.nan)
    ok = B > 0
    if not ok.any(): return P
    Xo, Mo, Do = X[ok], M[ok], D[ok]; sc = B[ok, None] / Do; n = len(sc); axes = []
    for j in range(2):
        unit = np.zeros((n, 2)); unit[:, j] = sc[:, j]
        fn = lambda x: _grad(unit * x[:, None], Xo, Mo, Do, 1)[:, j]
        hi = np.ones(n); grow = np.ones(n, bool)
        for _ in range(200):
            grow &= fn(hi) > 0
            if not grow.any(): break
            hi = np.where(grow, hi * 2, hi)
        lo = np.full(n, 1e-12)
        for _ in range(80):
            mid = (lo + hi) / 2; g = fn(mid) > 0; lo = np.where(g, mid, lo); hi = np.where(g, hi, mid)
        axes.append(unit * ((lo + hi) / 2)[:, None])
    g0 = _grad(axes[0], Xo, Mo, Do, 1)[:, 1] * sc[:, 1]; g1 = _grad(axes[1], Xo, Mo, Do, 1)[:, 0] * sc[:, 0]
    out = np.where((g0 <= 1e-9)[:, None], axes[0], np.where((g1 <= 1e-9)[:, None], axes[1], np.nan))
    r = np.isnan(out[:, 0])
    if r.any():
        Xr, Mr, Dr = Xo[r], Mo[r], Do[r]; p = .5 * sc[r]; f = pv(p[:, 0], p[:, 1], Xr, Mr, Dr, 1)
        for _ in range(200):
            g = _grad(p, Xr, Mr, Dr, 1); H = _hess(p, Xr, Mr, 1)
            step = -np.linalg.solve(H, g[..., None])[..., 0]; t = np.ones(len(p)); acc = np.zeros(len(p), bool)
            for _ in range(60):
                q = p + t[:, None] * step; q = np.where(q > 0, q, p / 2)
                fq = pv(q[:, 0], q[:, 1], Xr, Mr, Dr, 1); good = (fq >= f - 1e-15) & ~acc
                p = np.where(good[:, None], q, p); f = np.where(good, fq, f); acc |= good
                if acc.all(): break
                t = np.where(acc, t, t / 2)
            if np.max(np.abs(_grad(p, Xr, Mr, Dr, 1) * sc[r])) < 1e-11: break
        out[r] = p
    P[ok] = out
    return P

def fit(samples, method): return fit_mle(samples) if method == 'MLE' else fit_mps(samples)

def intervals(samples, P, method, crit=None):
    X, M, D = pack(samples, 0 if method == 'MLE' else 1)
    return projection(P, X, M, D, 0 if method == 'MLE' else 1, crit)

# ----------------------------------------------------------------- Bayesian pieces
def exact_general(samples, shape, rate):
    """Exact posterior means under independent Gamma(shape, rate) priors (rate 0: flat)."""
    out = np.empty((len(samples), 4))
    for k, s in enumerate(samples):
        y, D = s[0], s[4]; B = len(y); lc = np.r_[0., np.full(B, -np.inf)]
        for i, x in enumerate(y, 1): lc[1:i + 1] = np.logaddexp(lc[1:i + 1], lc[:i] + np.log(x))
        kk = np.arange(B + 1); sh = np.column_stack((shape + B - kk, shape + kk)); r = D + rate
        lw = lc + (gammaln(sh) - sh * np.log(r)).sum(1); w = np.exp(lw - logsumexp(lw)); mu = w @ (sh / r)
        S = w @ np.exp(-sh @ np.log1p(np.array([T0, T0 * T0 / 2]) / r)); out[k] = np.r_[mu, S, mu[0] + T0 * mu[1]]
    return out

def exact_draws(s, shape, rate, N, rng):
    y, D = s[0], s[4]; B = len(y); lc = np.r_[0., np.full(B, -np.inf)]
    for i, x in enumerate(y, 1): lc[1:i + 1] = np.logaddexp(lc[1:i + 1], lc[:i] + np.log(x))
    kk = np.arange(B + 1); sh = np.column_stack((shape + B - kk, shape + kk)); r = D + rate
    lw = lc + (gammaln(sh) - sh * np.log(r)).sum(1); w = np.exp(lw - logsumexp(lw)); j = rng.choice(B + 1, N, p=w)
    return np.column_stack((rng.gamma(sh[j, 0], 1 / r[0]), rng.gamma(sh[j, 1], 1 / r[1])))

def mcmc_many(samples, inits, rate, seeds, keep=KEEP, burn=BURN, vectorized=False):
    """Posterior draws for several data sets with mcmc() of LFR_IATII_V4.py (one chain per data
    set, seed = data-set seed + 30,000,000, as in the baseline study). vectorized=True runs the
    same chains simultaneously with identical random-number streams (np.random legacy
    Mersenne Twister, as used by numba) and gives the same draws."""
    if not vectorized:
        out = [v.mcmc(s[0], s[4] + rate, np.asarray(ini, float), int(sd), keep, burn) for s, ini, sd in zip(samples, inits, seeds)]
        return np.stack([o[0] for o in out], 1), np.array([o[1] for o in out])
    K = len(samples); T = burn + keep; Z = np.empty((K, T, 2)); U = np.empty((K, T, 2))
    for k, sd in enumerate(seeds):
        st = np.random.RandomState(int(sd)); z = Z[k]; u = U[k]
        for i in range(T):
            for j in range(2): z[i, j] = st.normal(); u[i, j] = st.random()
    X, Msk, D = pack(samples, 0); Y = X[..., 1]; r = D + rate; B = Msk.sum(1)
    ylast = np.array([s[0][-1] if len(s[0]) else 0. for s in samples]); Bm = Y.shape[1]
    def target(e0, e1):
        bad = (np.abs(e0) > 700) | (np.abs(e1) > 700); a = np.exp(np.where(bad, 0, e0)); b = np.exp(np.where(bad, 0, e1))
        val = e0 + e1 - r[:, 0] * a - r[:, 1] * b; scale = a + b * ylast; aa = a / scale; bb = b / scale; prod = np.ones(K)
        for j in range(Bm): prod = np.where(Msk[:, j], prod * (aa + bb * Y[:, j]), prod)
        okp = prod > 1e-250
        with np.errstate(divide='ignore'):
            v1 = val + B * np.log(scale) + np.log(np.where(okp, prod, 1.))
        if not okp.all():
            L = np.where(Msk, np.log(a[:, None] + b[:, None] * Y), 0.).sum(1); v1 = np.where(okp, v1, val + L)
        v1 = np.where(B == 0, val, v1); return np.where(bad, -np.inf, v1)
    e = np.log(np.asarray(inits, float)); lp = target(e[:, 0], e[:, 1]); sdv = np.full((K, 2), .12)
    acc = np.zeros((K, 2)); batch = np.zeros((K, 2)); draws = np.empty((keep, K, 2))
    for i in range(T):
        for j in range(2):
            cand = e[:, j] + Z[:, i, j] * sdv[:, j]
            val = target(cand, e[:, 1]) if j == 0 else target(e[:, 0], cand)
            with np.errstate(divide='ignore'): ok = np.log(U[:, i, j]) < val - lp
            e[ok, j] = cand[ok]; lp = np.where(ok, val, lp)
            if i < burn: batch[:, j] += ok
            else: acc[:, j] += ok
        if i < burn and (i + 1) % 50 == 0:
            sdv *= np.exp(np.clip(batch / 50 - .4, -.2, .2)); batch[:] = 0
        if i >= burn: draws[i - burn] = np.exp(e)
    return draws, acc / keep

def shortest_cols(V, mass=.95):
    """Shortest intervals for columns of V (n x ...), same rule as v.shortest without weights."""
    x = np.sort(V, axis=0); n = len(x); k = math.ceil(mass * n); width = x[k - 1:] - x[:n - k + 1]
    i = np.argmin(width, axis=0); lo = np.take_along_axis(x, i[None], 0)[0]; hi = np.take_along_axis(x, (i + k - 1)[None], 0)[0]
    return lo, hi

# ----------------------------------------------------------------- module: additional configurations
def _rows(sc, group, i, method, est, ci, truth, case, B):
    out = []
    for k in range(4):
        lo, hi = ci[k]; valid = np.isfinite(lo) and np.isfinite(hi) and hi >= lo and np.isfinite(est[k])
        out.append((group, sc['Scenario'], i, case, B, method, PARAMS[k], truth[k], est[k], lo, hi, valid,
                    bool(valid and lo <= truth[k] <= hi), hi - lo if valid else np.nan))
    return out
COLS = ['Group', 'Scenario', 'Replicate', 'Case', 'B', 'Method', 'Parameter', 'True', 'Estimate', 'Lower', 'Upper', 'Valid', 'Covered', 'Length']

def additional_job(args):
    group, sc, reps, chunk, out = args
    f = Path(out) / 'additional' / f'{group}_{sc["Scenario"]}.csv'
    if f.exists(): return str(f)
    par = GROUPS[group]; truth = v.quantities(par); rows = []; diag = []
    for start in range(1, reps + 1, chunk):
        ids = list(range(start, min(reps, start + chunk - 1) + 1))
        S = [v.simulate(sc, np.random.default_rng(seed_of(group, sc, i)), par) for i in ids]
        fits = {m: fit(S, m) for m in ('MLE', 'MPS')}; cis = {m: intervals(S, fits[m], m) for m in fits}
        inits = np.array([fits['MLE'][k] if np.all(fits['MLE'][k] > 0) else [1 / s[2], 1 / s[2] ** 2] for k, s in enumerate(S)])
        dr, acc = mcmc_many(S, inits, v.RATE, [seed_of(group, sc, i) + 30000000 for i in ids], vectorized=VECTORIZED)
        Q = v.quantities(dr); est_mc = Q.mean(0); lo, hi = shortest_cols(Q)
        for k, (i, s) in enumerate(zip(ids, S)):
            case, B = s[5], len(s[0])
            for m in ('MLE', 'MPS'): rows += _rows(sc, group, i, m, v.quantities(fits[m][k]), cis[m][k], truth, case, B)
            rows += _rows(sc, group, i, 'B_MCMC', est_mc[k], np.column_stack((lo[k], hi[k])), truth, case, B)
            e, ci, ess, mw = v.importance(s, inits[k], np.random.default_rng(seed_of(group, sc, i) + 40000000), IS_N, v.RATE)
            rows += _rows(sc, group, i, 'B_IS', e, ci, truth, case, B)
            diag.append((group, sc['Scenario'], i, acc[k, 0], acc[k, 1], ess, mw))
    f.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(diag, columns=['Group', 'Scenario', 'Replicate', 'Accept_alpha', 'Accept_beta', 'IS_ESS', 'IS_max_weight']).to_csv(f.with_name(f.stem + '_diag.csv'), index=False)
    pd.DataFrame(rows, columns=COLS).to_csv(f, index=False); return str(f)

# ----------------------------------------------------------------- module: bootstrap calibration
def boot_critical(s, sc, p, method, par_seed, nboot):
    """95% quantiles of 2*(objective drop) at the fitted-model values, from bootstrap samples
    generated under the same censoring design and refitted."""
    rng = np.random.default_rng(par_seed); S = [v.simulate(sc, rng, p) for _ in range(nboot)]
    S = [x for x in S if len(x[0]) > 0]
    if len(S) < math.ceil(.9 * nboot): return np.full(4, np.nan)
    P = fit(S, method); X, M, D = pack(S, 0 if method == 'MLE' else 1); kind = 0 if method == 'MLE' else 1
    top = pv(P[:, 0], P[:, 1], X, M, D, kind); z = CS @ p; stat = np.empty((len(S), 4))
    for j in range(4): stat[:, j] = np.maximum(0, 2 * (top - profile(np.full(len(S), z[j]), CS[j], X, M, D, kind)))
    good = np.all(np.isfinite(stat), 1)
    if good.sum() < math.ceil(.9 * nboot): return np.full(4, np.nan)
    return np.quantile(stat[good], .95, axis=0, method='median_unbiased')

def bootstrap_job(args):
    group, sc, reps, nboot, out = args
    f = Path(out) / 'bootstrap' / f'{group}_{sc["Scenario"]}.csv'
    if f.exists(): return str(f)
    par = GROUPS[group]; truth = v.quantities(par); ids = list(range(1, reps + 1))
    S = [v.simulate(sc, np.random.default_rng(seed_of(group, sc, i)), par) for i in ids]; rows = []; crit_rows = []
    for jm, m in enumerate(('MLE', 'MPS'), 1):
        P = fit(S, m); chi = intervals(S, P, m)
        crit = np.array([boot_critical(s, sc, P[k], m, seed_of(group, sc, i) + 20000000 + jm, nboot) for k, (i, s) in enumerate(zip(ids, S))])
        okc = np.all(np.isfinite(crit), 1); bt = np.full_like(chi, np.nan)
        if okc.any(): bt[okc] = intervals([S[k] for k in np.flatnonzero(okc)], P[okc], m, np.maximum(crit[okc], 1e-10))
        for k, (i, s) in enumerate(zip(ids, S)):
            q = v.quantities(P[k]); rows += _rows(sc, group, i, m + '-Chi2', q, chi[k], truth, s[5], len(s[0]))
            rows += _rows(sc, group, i, m + '-Boot', q, bt[k], truth, s[5], len(s[0]))
            crit_rows.append((group, sc['Scenario'], i, m, *crit[k]))
    f.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(crit_rows, columns=['Group', 'Scenario', 'Replicate', 'Method', *['Critical_' + q for q in PARAMS]]).to_csv(f.with_name(f.stem + '_critical.csv'), index=False)
    pd.DataFrame(rows, columns=COLS).to_csv(f, index=False); return str(f)

# ----------------------------------------------------------------- module: prior sensitivity
def priors_job(args):
    group, sc, reps, ndraw, out = args
    f = Path(out) / 'priors' / f'{group}_{sc["Scenario"]}.csv'
    if f.exists(): return str(f)
    par = GROUPS[group]; truth = v.quantities(par); rows = []
    S = [v.simulate(sc, np.random.default_rng(seed_of(group, sc, i)), par) for i in range(1, reps + 1)]
    for jp, (name, (shape, rate)) in enumerate(PRIORS.items(), 1):
        E = exact_general(S, shape, np.array([rate, rate]))
        for k, s in enumerate(S):
            i = k + 1; d = v.quantities(exact_draws(s, shape, np.array([rate, rate]), ndraw, np.random.default_rng(seed_of(group, sc, i) + 10000000 + jp)))
            lo, hi = shortest_cols(d); rows += _rows(sc, group, i, 'Prior-' + name, E[k], np.column_stack((lo, hi)), truth, s[5], len(s[0]))
    f.parent.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows, columns=COLS).to_csv(f, index=False); return str(f)

# ----------------------------------------------------------------- summaries and LaTeX tables
def summarize(x, keys):
    out = []
    for key, z in x.groupby(keys, sort=False):
        e = z.Estimate - z['True']; ok = np.isfinite(e); iv = z.Valid.astype(bool)
        out.append(dict(zip(keys, key if isinstance(key, tuple) else (key,)), N=len(z), Bias=e[ok].mean(), RMSE=np.sqrt((e[ok] ** 2).mean()),
                        CP=z.Covered.astype(bool).sum() / len(z), CP_valid=z.Covered[iv].astype(bool).mean() if iv.any() else np.nan, AIL=z.Length[iv].mean(), Valid=int(iv.sum())))
    return pd.DataFrame(out)

def f4(x, d=4): return '--' if not np.isfinite(x) else f'{x:.{d}f}'
NAMES = dict(alpha=r'$\alpha$', beta=r'$\beta$', S=r'$S(0.5)$', h=r'$h(0.5)$')

def tables(out):
    out = Path(out); tex = []
    des = json.loads((out / 'design.json').read_text()) if (out / 'design.json').exists() else {}
    A = sorted((out / 'additional').glob('P*_S??.csv')) if (out / 'additional').exists() else []
    if A:
        x = pd.concat(pd.read_csv(f) for f in A); sm = summarize(x, ['Group', 'Scenario', 'Method', 'Parameter']).set_index(['Group', 'Scenario', 'Method', 'Parameter'])
        sm.reset_index().to_csv(out / 'Additional_summary.csv', index=False)
        t = [r'\begin{tabular}{lrrcrrrr}', r'\toprule', r'& & & & \multicolumn{2}{c}{P2} & \multicolumn{2}{c}{P3} \\', r'\cmidrule(lr){5-6}\cmidrule(lr){7-8}',
             r'Scenario & $n$ & $m$ & Scheme & $T_1$ & $T_2$ & $T_1$ & $T_2$ \\', r'\midrule']
        for sid in EXTRA_SCENARIOS:
            a, b = des.get(f'P2|{sid}'), des.get(f'P3|{sid}')
            if a and b: t.append(f"{sid} & {a['n']} & {a['m']} & $\\mathbf{{R}}_{a['Scheme'][1]}$ & {a['T1']:.4f} & {a['T2']:.4f} & {b['T1']:.4f} & {b['T2']:.4f} \\\\")
        tex += ['% Thresholds for P2 and P3'] + t + [r'\bottomrule', r'\end{tabular}', '']
        for g in ('P2', 'P3'):
            tex.append(f'% Scenario-specific estimation results under {g}')
            for sid in EXTRA_SCENARIOS:
                if (g, sid, 'MLE', 'alpha') not in sm.index: continue
                s = des[f'{g}|{sid}']
                for k, q in enumerate(PARAMS):
                    lead = f"{s['n']} & {s['m']} & $\\mathbf R_{s['Scheme'][1]}$" if k == 0 else ' &  & '
                    cells = [f4(sm.loc[(g, sid, m, q), c], 4) for m in ('MLE', 'MPS', 'B_MCMC', 'B_IS') for c in ('Bias', 'RMSE', 'CP', 'AIL')]
                    tex.append(f"{lead} & {NAMES[q]} & " + ' & '.join(cells) + r' \\')
                tex.append(r'\addlinespace[2pt]')
            tex.append('')
    Bf = sorted((out / 'bootstrap').glob('P*_S??.csv')) if (out / 'bootstrap').exists() else []
    if Bf:
        x = pd.concat(pd.read_csv(f) for f in Bf); sm = summarize(x, ['Group', 'Scenario', 'Method', 'Parameter']).set_index(['Group', 'Scenario', 'Method', 'Parameter'])
        sm.reset_index().to_csv(out / 'Bootstrap_summary.csv', index=False); tex.append('% Bootstrap comparison rows')
        lab = {'MLE-Chi2': r'MLE-$\chi^2$', 'MLE-Boot': 'MLE-Boot', 'MPS-Chi2': r'MPS-$\chi^2$', 'MPS-Boot': 'MPS-Boot'}
        for g in ('P1', 'P2', 'P3'):
            for sid in ('S06', 'S40', 'S91'):
                for jm, m in enumerate(lab):
                    if (g, sid, m, 'alpha') not in sm.index: continue
                    lead = (g if sid == 'S06' and jm == 0 else '') + ' & ' + (sid if jm == 0 else '')
                    tex.append(f"{lead} & {lab[m]} & " + ' & '.join(f4(sm.loc[(g, sid, m, q), c], 3) for q in PARAMS for c in ('CP', 'AIL')) + r' \\')
                tex.append(r'\addlinespace[2pt]')
            tex.append(r'\midrule')
        p1 = x[(x.Group == 'P1')]; bc = summarize(p1, ['Case', 'Method', 'Parameter']); bc.to_csv(out / 'Bootstrap_P1_by_case.csv', index=False)
        cnt = p1[(p1.Method == 'MLE-Chi2') & (p1.Parameter == 'alpha')].groupby('Case').size(); tex.append(f'% P1 pooled case counts: {cnt.to_dict()}')
        for c in ('I', 'II', 'III'):
            tex.append(f"% Case {c}: RMSE beta MPS={f4(bc[(bc.Case == c) & (bc.Method == 'MPS-Chi2') & (bc.Parameter == 'beta')].RMSE.iloc[0])}, MLE={f4(bc[(bc.Case == c) & (bc.Method == 'MLE-Chi2') & (bc.Parameter == 'beta')].RMSE.iloc[0])}")
        z = bc[bc.Method == 'MPS-Chi2'].CP_valid; tex.append(f'% MPS chi2 conditional CP range by case: {z.min():.4f} to {z.max():.4f}')
        zb = bc[bc.Method == 'MPS-Boot'].CP_valid; tex.append(f'% MPS boot conditional CP range by case: {zb.min():.4f} to {zb.max():.4f}')
        s91 = x[(x.Scenario == 'S91') & (x.Case == 'III') & (x.B >= 10) & (x.B <= 13)]
        n91 = s91[(s91.Method == 'MLE-Chi2') & (s91.Parameter == 'alpha')].groupby('Group').size(); tex.append(f'% S91 Case III, 10<=B<=13 counts: {n91.to_dict()}')
        c91 = summarize(s91, ['Group', 'Method', 'Parameter']) if len(s91) else pd.DataFrame(columns=['Method', 'CP_valid']); c91.to_csv(out / 'S91_conditional.csv', index=False)
        for cal in ('Chi2', 'Boot') if len(s91) else ():
            z = c91[c91.Method.str.endswith(cal)].CP_valid; tex.append(f'% S91 conditional CP ({cal}): {z.min():.4f} to {z.max():.4f}')
        tex.append('')
    Pf = sorted((out / 'priors').glob('P*_S??.csv')) if (out / 'priors').exists() else []
    if Pf:
        x = pd.concat(pd.read_csv(f) for f in Pf); sm = summarize(x, ['Group', 'Method', 'Parameter']).set_index(['Group', 'Method', 'Parameter'])
        sm.reset_index().to_csv(out / 'Prior_summary.csv', index=False); tex.append('% Prior sensitivity rows (pooled over S04, S06, S31)')
        for g in ('P1', 'P2', 'P3'):
            for jn, name in enumerate(PRIORS):
                cells = ' & '.join(f4(sm.loc[(g, 'Prior-' + name, q), c], 3) for q in PARAMS for c in ('RMSE', 'CP'))
                tex.append(f"{g if jn == 0 else ''} & {name} & {cells} \\\\")
            tex.append(r'\midrule')
    (out / 'Revision_tables.tex').write_text('\n'.join(tex)); return out / 'Revision_tables.tex'

# ----------------------------------------------------------------- validation and driver
def validate(n=60):
    """Compare the vectorized fits and profile intervals with classical()/profile_intervals()."""
    worst = 0.
    for g in ('P1', 'P2', 'P3'):
        sc = dict(baseline_design()[5]); sc['T1'], sc['T2'] = (1.2, 2.0) if g != 'P3' else (1.0, 1.6)
        S = [v.simulate(sc, np.random.default_rng(seed_of(g, sc, i)), GROUPS[g]) for i in range(1, n + 1)]
        for m in ('MLE', 'MPS'):
            P = fit(S, m); C = intervals(S, P, m)
            for k, s in enumerate(S):
                p, _ = v.classical(s, m); c = v.profile_intervals(p, s, m)
                worst = max(worst, np.max(np.abs(p - P[k])), np.nanmax(np.abs(c - C[k])))
    print(f'Maximum absolute difference from the original functions: {worst:.2e}'); return worst

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--module', choices=['validate', 'additional', 'bootstrap', 'priors', 'tables'], required=True)
    ap.add_argument('--out', default='revision_results'); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--reps', type=int, default=None); ap.add_argument('--boot', type=int, default=399)
    ap.add_argument('--chunk', type=int, default=250); ap.add_argument('--groups', default='')
    ap.add_argument('--scenarios', default='')
    ap.add_argument('--vectorized', action='store_true', help='run the MCMC chains of a chunk simultaneously (same draws)')
    a = ap.parse_args(); global VECTORIZED; VECTORIZED = a.vectorized
    if a.vectorized: os.environ['LFR_VECTORIZED'] = '1'
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.module == 'validate': validate(); return
    if a.module == 'tables': print(tables(out)); return
    djson = out / 'design.json'; des = json.loads(djson.read_text()) if djson.exists() else {}
    def design_for(g, ids):
        todo = [s for s in ids if f'{g}|{s}' not in des]
        for s in group_design(g, todo) if todo else []: des[f'{g}|{s["Scenario"]}'] = s
        djson.write_text(json.dumps(des, indent=1)); return [des[f'{g}|{s}'] for s in ids]
    sel = lambda xs, allowed: [x for x in xs if not allowed or x in allowed.split(',')]
    if a.module == 'additional':
        jobs = [(g, sc, a.reps or 1000, a.chunk, str(out)) for g in sel(['P2', 'P3'], a.groups) for sc in design_for(g, sel(EXTRA_SCENARIOS, a.scenarios))]; fn = additional_job
    elif a.module == 'bootstrap':
        jobs = [(g, sc, a.reps or 300, a.boot, str(out)) for g in sel(['P1', 'P2', 'P3'], a.groups) for sc in design_for(g, sel(['S06', 'S40', 'S91'], a.scenarios))]; fn = bootstrap_job
    else:
        jobs = [(g, sc, a.reps or 1000, 4000, str(out)) for g in sel(['P1', 'P2', 'P3'], a.groups) for sc in design_for(g, sel(['S04', 'S06', 'S31'], a.scenarios))]; fn = priors_job
    t = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(fn, jobs): print(r, f'{time.time() - t:.0f}s', flush=True)
    print(tables(out))

if __name__ == '__main__':
    main()

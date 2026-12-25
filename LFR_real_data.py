"""Real-data analysis for the LFR / IAT-II PCS study (Python).

1. Complete samples: maximum likelihood fits of the LFR, exponential, Rayleigh, Weibull,
   gamma, Gompertz (nondecreasing hazard), lognormal and log-logistic distributions;
   AIC, BIC, Kolmogorov-Smirnov distance and parametric-bootstrap KS p-values
   (3,000 bootstrap samples per fitted model, parameters re-estimated in each sample).
2. The 17 artificially censored IAT-II PCS samples (archived fixed inputs below):
   MLE and MPS with profile intervals (LFR_IATII_V4.py), exact posterior means, MCMC
   (14,000 iterations, 2,000 burn-in) and IS (12,000 draws) under Gamma(1,1.5) priors.
3. Scale-aware prior sensitivity: Gamma(1,1.5) priors on s*alpha and s^2*beta, s = sample mean.
4. Figure Real_data_fit.pdf (empirical/fitted CDF, Q-Q plot, likelihood contours).

Usage:  python LFR_real_data.py --out real_results [--boot 3000]
Requires LFR_IATII_V4.py and LFR_revision_analyses.py in the same folder.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import digamma, gammaln, gammainc, gammaincinv
from scipy.stats import norm
import LFR_IATII_V4 as v
import LFR_revision_analyses as ra

SEED_REAL = 20261127

# Complete datasets (Appendix B) and the archived censored samples of Section 7.
DATA = {
 'I': np.array([0.014,0.034,0.059,0.061,0.069,0.08,0.123,0.142,0.165,0.21,0.381,0.464,0.479,0.556,0.574,0.839,0.917,0.969,0.991,1.064,1.088,1.091,1.174,1.27,1.275,1.355,1.397,1.477,1.578,1.649,1.702,1.893,1.932,2.001,2.161,2.292,2.326,2.337,2.628,2.785,2.811,2.886,2.993,3.122,3.248,3.715,3.79,3.857,3.912,4.1,4.106,4.116,4.315,4.51,4.58,5.267,5.299,5.583,6.065,9.701]),
 'II': np.array([0.374,2.405,2.169,2.301,2.506,5.119,1.26,0.495,1.933,1.373,1.092,0.09,1.295,0.008,0.564,0.959,4.446,0.084,0.921,1.76,1.022,3.087,1.926,3.926,1.395,0.134,1.892,2.135,1.414,0.688,2.32,8.596,1.858,1.921,0.686,0.058,0.061,1.284,2.971,2.808,3.669,3.492,0.681,0.48,0.017,0.245,0.353,0.535,2.598,0.238]),
 'III': np.array([1.43,0.11,0.71,0.77,2.63,1.49,3.46,2.46,0.59,0.74,1.23,0.94,4.36,0.4,1.74,4.73,2.23,0.45,0.7,1.06,1.46,0.3,1.82,2.37,0.63,1.23,1.24,1.97,1.86,1.17]),
}

FIXED = [
 dict(Dataset='I', Scheme='R1', n=60, m=40, T1=1.5, T2=4.5, Tstar=4.106, Rstar=8, Case='II', Seed=20266928,
      y=[0.014,0.034,0.061,0.069,0.08,0.123,0.142,0.165,0.21,0.381,0.464,0.479,0.556,0.574,0.839,0.917,0.969,1.088,1.091,1.174,1.27,1.355,1.397,1.477,1.702,2.001,2.161,2.292,2.326,2.628,2.785,2.811,2.886,2.993,3.248,3.715,3.79,3.912,4.1,4.106],
      r=[1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]),
 dict(Dataset='I', Scheme='R2', n=60, m=40, T1=1.5, T2=4.5, Tstar=4.5, Rstar=4, Case='III', Seed=20266929,
      y=[0.014,0.034,0.061,0.069,0.08,0.142,0.165,0.21,0.381,0.464,0.479,0.556,0.574,0.991,1.064,1.088,1.174,1.27,1.355,1.397,1.578,1.649,1.893,2.161,2.292,2.628,2.785,2.811,2.886,2.993,3.122,3.715,3.79,3.857,3.912,4.1],
      r=[2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0]),
 dict(Dataset='I', Scheme='R3', n=60, m=40, T1=1.5, T2=4.5, Tstar=2.785, Rstar=15, Case='II', Seed=20266930,
      y=[0.014,0.034,0.059,0.061,0.069,0.08,0.123,0.142,0.165,0.21,0.381,0.464,0.479,0.556,0.574,0.839,0.917,0.969,0.991,1.064,1.088,1.091,1.174,1.27,1.275,1.355,1.397,1.477,1.578,1.649,1.702,1.893,1.932,2.001,2.161,2.292,2.326,2.337,2.628,2.785],
      r=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]),
 dict(Dataset='I', Scheme='R4', n=60, m=40, T1=1.5, T2=4.5, Tstar=4.5, Rstar=6, Case='III', Seed=20266931,
      y=[0.014,0.034,0.059,0.061,0.069,0.08,0.123,0.142,0.165,0.21,0.464,0.479,0.556,0.839,0.917,0.969,0.991,1.064,1.088,1.091,1.174,1.27,1.355,1.397,1.477,1.649,1.702,2.001,2.292,2.811,2.886,3.122,3.715,3.79,3.857,3.912,4.116,4.315],
      r=[1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0]),
 dict(Dataset='I', Scheme='R5', n=60, m=40, T1=1.5, T2=4.5, Tstar=4.5, Rstar=4, Case='III', Seed=20266932,
      y=[0.014,0.034,0.059,0.061,0.069,0.123,0.142,0.165,0.21,0.381,0.464,0.556,0.574,0.839,0.969,1.064,1.088,1.091,1.174,1.397,1.477,1.702,1.932,2.001,2.161,2.292,2.326,2.337,2.811,3.122,3.248,3.715,3.912,4.1,4.106,4.315],
      r=[3, 5, 4, 1, 3, 0, 1, 0, 0, 2, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]),
 dict(Dataset='II', Scheme='R1', n=50, m=35, T1=1.0, T2=3.5, Tstar=2.598, Rstar=7, Case='II', Seed=20264628,
      y=[0.008,0.017,0.058,0.061,0.084,0.09,0.134,0.238,0.245,0.353,0.374,0.48,0.564,0.681,0.686,0.688,0.921,0.959,1.022,1.092,1.26,1.284,1.395,1.414,1.76,1.858,1.892,1.926,1.933,2.135,2.169,2.32,2.405,2.506,2.598],
      r=[0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1]),
 dict(Dataset='II', Scheme='R2', n=50, m=35, T1=1.0, T2=3.5, Tstar=3.5, Rstar=4, Case='III', Seed=20264629,
      y=[0.008,0.017,0.058,0.061,0.084,0.09,0.134,0.238,0.245,0.353,0.374,0.495,0.564,0.681,0.686,0.688,0.921,0.959,1.022,1.092,1.295,1.373,1.414,1.858,1.892,2.135,2.169,2.32,2.506,3.087,3.492],
      r=[2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0]),
 dict(Dataset='II', Scheme='R3', n=50, m=35, T1=1.0, T2=3.5, Tstar=2.135, Rstar=15, Case='II', Seed=20264630,
      y=[0.008,0.017,0.058,0.061,0.084,0.09,0.134,0.238,0.245,0.353,0.374,0.48,0.495,0.535,0.564,0.681,0.686,0.688,0.921,0.959,1.022,1.092,1.26,1.284,1.295,1.373,1.395,1.414,1.76,1.858,1.892,1.921,1.926,1.933,2.135],
      r=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
 dict(Dataset='II', Scheme='R4', n=50, m=35, T1=1.0, T2=3.5, Tstar=2.598, Rstar=6, Case='II', Seed=20264631,
      y=[0.008,0.017,0.058,0.061,0.084,0.134,0.238,0.245,0.353,0.374,0.48,0.495,0.535,0.564,0.681,0.686,0.688,0.921,0.959,1.022,1.092,1.295,1.395,1.414,1.76,1.892,1.921,1.926,1.933,2.169,2.301,2.32,2.405,2.506,2.598],
      r=[1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 2, 0, 0, 0, 0]),
 dict(Dataset='II', Scheme='R5', n=50, m=35, T1=1.0, T2=3.5, Tstar=3.5, Rstar=5, Case='III', Seed=20264632,
      y=[0.008,0.017,0.058,0.061,0.09,0.134,0.238,0.245,0.353,0.48,0.495,0.535,0.564,0.681,0.686,0.688,0.921,0.959,1.022,1.26,1.284,1.295,1.858,1.892,2.135,2.169,2.506,2.598,2.808,3.087],
      r=[3, 4, 1, 1, 2, 1, 2, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
 dict(Dataset='III', Scheme='R1', n=30, m=20, T1=0.75, T2=1.2, Tstar=1.2, Rstar=14, Case='III', Seed=20264128,
      y=[0.11,0.3,0.4,0.45,0.59,0.7,0.71,0.74,0.77,0.94,1.06,1.17],
      r=[1, 0, 1, 0, 1, 0, 1, 0]),
 dict(Dataset='III', Scheme='R2', n=30, m=20, T1=0.75, T2=1.2, Tstar=1.2, Rstar=10, Case='III', Seed=20264129,
      y=[0.11,0.3,0.4,0.45,0.59,0.63,0.7,0.71,0.74,1.17],
      r=[2, 2, 1, 1, 1, 1, 1, 1, 0]),
 dict(Dataset='III', Scheme='R3', n=30, m=20, T1=0.75, T2=1.2, Tstar=1.2, Rstar=17, Case='III', Seed=20264130,
      y=[0.11,0.3,0.4,0.45,0.59,0.63,0.7,0.71,0.74,0.77,0.94,1.06,1.17],
      r=[0, 0, 0, 0, 0, 0, 0, 0, 0]),
 dict(Dataset='III', Scheme='R4', n=30, m=20, T1=0.75, T2=1.2, Tstar=1.2, Rstar=17, Case='III', Seed=20264131,
      y=[0.11,0.3,0.4,0.45,0.59,0.63,0.71,0.74,0.77,0.94,1.06,1.17],
      r=[1, 0, 0, 0, 0, 0, 0, 0]),
 dict(Dataset='III', Scheme='R5', n=30, m=20, T1=0.75, T2=1.2, Tstar=1.2, Rstar=14, Case='III', Seed=20264132,
      y=[0.11,0.3,0.4,0.45,0.59,0.63,0.74,0.77,0.94,1.17],
      r=[1, 0, 0, 3, 0, 1, 1]),
 dict(Dataset='III', Scheme='R2+', n=30, m=20, T1=2.0, T2=2.5, Tstar=2.37, Rstar=0, Case='II', Seed=20264129,
      y=[0.11,0.3,0.4,0.45,0.59,0.63,0.7,0.71,0.74,1.17,1.23,1.24,1.43,1.46,1.49,1.74,1.82,1.86,2.23,2.37],
      r=[2, 2, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
 dict(Dataset='III', Scheme='R4+', n=30, m=20, T1=2.0, T2=2.5, Tstar=1.97, Rstar=6, Case='I', Seed=20264131,
      y=[0.11,0.3,0.4,0.45,0.59,0.63,0.71,0.74,0.77,0.94,1.06,1.17,1.23,1.24,1.43,1.49,1.74,1.82,1.86,1.97],
      r=[1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0]),
]

# ----------------------------------------------------------------- competing models (complete data)
def _ks(x, F):
    x = np.sort(x); n = len(x); u = np.clip(F(x), 0, 1); i = np.arange(1, n + 1)
    return max(np.max(i / n - u), np.max(u - (i - 1) / n))

def fit_model(x, name):
    """Returns (log-likelihood, number of parameters, CDF, quantile function)."""
    x = np.asarray(x, float); n = len(x); lx = np.log(x)
    if name == 'LFR':
        y = np.sort(x); s = (y, np.zeros(0, int), y[-1], 0, np.array([y.sum(), (y * y).sum() / 2]), 'I')
        p, _ = v.classical(s, 'MLE'); a, b = p
        ll = np.log(a + b * y).sum() - a * y.sum() - b * (y * y).sum() / 2
        return ll, 2, (lambda t: -np.expm1(-a * t - b * t * t / 2)), (lambda u: 2 * (-np.log1p(-u)) / (a + np.sqrt(a * a + 2 * b * (-np.log1p(-u)))))
    if name == 'Exponential':
        lam = n / x.sum(); return n * np.log(lam) - lam * x.sum(), 1, (lambda t: -np.expm1(-lam * t)), (lambda u: -np.log1p(-u) / lam)
    if name == 'Rayleigh':
        s2 = (x * x).sum() / (2 * n); return (lx - np.log(s2)).sum() - (x * x).sum() / (2 * s2), 1, (lambda t: -np.expm1(-t * t / (2 * s2))), (lambda u: np.sqrt(-2 * s2 * np.log1p(-u)))
    if name == 'Weibull':
        z = lx - lx.max()
        def score(k): w = np.exp(k * z); return 1 / k + lx.mean() - (w * lx).sum() / w.sum()
        hi = 1.
        while score(hi) > 0: hi *= 2
        k = brentq(score, 1e-8, hi, xtol=1e-14); lam = np.exp(lx.max() + np.log(np.mean(np.exp(k * z))) / k)
        ll = n * np.log(k / lam) + (k - 1) * (lx - np.log(lam)).sum() - ((x / lam) ** k).sum()
        return ll, 2, (lambda t: -np.expm1(-(t / lam) ** k)), (lambda u: lam * (-np.log1p(-u)) ** (1 / k))
    if name == 'Gamma':
        c = np.log(x.mean()) - lx.mean(); k = brentq(lambda k: np.log(k) - digamma(k) - c, 1e-8, 1e8, xtol=1e-14); r = k / x.mean()
        ll = n * (k * np.log(r) - gammaln(k)) + (k - 1) * lx.sum() - r * x.sum()
        return ll, 2, (lambda t: gammainc(k, r * t)), (lambda u: gammaincinv(k, u) / r)
    if name == 'Gompertz':      # hazard lam*exp(al*x), al >= 0 (exponential limit at al = 0)
        def prof(al):
            W = x.sum() if al == 0 else np.expm1(al * x).sum() / al; lam = n / W
            return n * np.log(lam) + al * x.sum() - n, lam
        if x.sum() - n * (x * x).sum() / (2 * x.sum()) <= 0: al = 0.
        else:
            hi = 1. / x.mean()
            while prof(2 * hi)[0] > prof(hi)[0]: hi *= 2
            al = minimize_scalar(lambda a: -prof(a)[0], bounds=(0, 2 * hi), method='bounded', options={'xatol': 1e-12}).x
            if prof(0.)[0] >= prof(al)[0]: al = 0.
        ll, lam = prof(al)
        H = (lambda t: lam * t) if al == 0 else (lambda t: lam * np.expm1(al * t) / al)
        Q = (lambda u: -np.log1p(-u) / lam) if al == 0 else (lambda u: np.log1p(-al * np.log1p(-u) / lam) / al)
        return ll, 2, (lambda t: -np.expm1(-H(t))), Q
    if name == 'Lognormal':
        mu = lx.mean(); sd = lx.std(); ll = norm.logpdf(lx, mu, sd).sum() - lx.sum()
        return ll, 2, (lambda t: norm.cdf((np.log(t) - mu) / sd)), (lambda u: np.exp(mu + sd * norm.ppf(u)))
    if name == 'Log-logistic':
        def nll(t):
            a, b = np.exp(t); z = b * (lx - np.log(a))
            return -(np.log(b) - lx + z - 2 * np.logaddexp(0, z)).sum()
        t0 = np.array([np.median(lx), np.log(np.pi / (np.sqrt(3) * lx.std()))])
        o = minimize(nll, t0, method='Nelder-Mead', options={'xatol': 1e-12, 'fatol': 1e-13, 'maxiter': 20000})
        o = minimize(nll, o.x, method='BFGS', options={'gtol': 1e-10}); a, b = np.exp(o.x)
        return -o.fun, 2, (lambda t: 1 / (1 + (t / a) ** (-b))), (lambda u: a * (u / (1 - u)) ** (1 / b))
    raise ValueError(name)

MODELS = ['LFR', 'Exponential', 'Rayleigh', 'Weibull', 'Gamma', 'Gompertz', 'Lognormal', 'Log-logistic']

def goodness_of_fit(nboot):
    rows = []
    for jd, (dn, x) in enumerate(DATA.items()):
        n = len(x)
        for jm, mname in enumerate(MODELS):
            ll, k, F, Q = fit_model(x, mname); ks = _ks(x, F); rng = np.random.default_rng([SEED_REAL, jd, jm]); hit = 0
            for _ in range(nboot):
                y = Q(rng.random(n)); hit += _ks(y, fit_model(y, mname)[2]) >= ks
            rows.append(dict(Data=dn, Model=mname, LogLik=ll, AIC=2 * k - 2 * ll, BIC=k * np.log(n) - 2 * ll, KS=ks, p_boot=(1 + hit) / (nboot + 1)))
            print(dn, mname, f'{rows[-1]["AIC"]:.4f}', f'{ks:.4f}', f'{rows[-1]["p_boot"]:.4f}', flush=True)
    return pd.DataFrame(rows)

# ----------------------------------------------------------------- censored samples
def record(d):
    y = np.array(d['y'], float); r = np.array(d['r'], int); ts, rs = d['Tstar'], d['Rstar']; A = len(r)
    w = np.ones(len(y)); w[:A] += r
    return (y, r, ts, rs, np.array([(w * y).sum() + rs * ts, ((w * y * y).sum() + rs * ts * ts) / 2]), d['Case'])

def censored(out):
    S = [record(d) for d in FIXED]; est = {}; rows = []
    for m in ('MLE', 'MPS'):
        P = [v.classical(s, m)[0] for s in S]; est[m] = [(v.quantities(p), v.profile_intervals(p, s, m)) for p, s in zip(P, S)]
        if m == 'MLE': inits = np.array([p if np.all(p > 0) else [1 / s[2], 1 / s[2] ** 2] for p, s in zip(P, S)])
    dr, acc = ra.mcmc_many(S, inits, v.RATE, [d['Seed'] + 30000000 for d in FIXED])
    Q = v.quantities(dr); lo, hi = ra.shortest_cols(Q); est['B_MCMC'] = [(Q[:, k].mean(0), np.column_stack((lo[k], hi[k]))) for k in range(len(S))]
    est['B_IS'] = []; ess = []
    for d, s, ini in zip(FIXED, S, inits):
        e, ci, es, _ = v.importance(s, ini, np.random.default_rng(d['Seed'] + 40000000), ra.IS_N, v.RATE); est['B_IS'].append((e, ci)); ess.append(es)
    ex = np.array([v.exact(s, v.RATE) for s in S])
    for k, d in enumerate(FIXED):
        for m in ('MLE', 'MPS', 'B_MCMC', 'B_IS'):
            e, ci = est[m][k]
            for j, q in enumerate(v.PARAMS):
                rows.append(dict(Data=d['Dataset'], Scheme=d['Scheme'], A=len(d['r']), B=len(d['y']), Tstar=d['Tstar'], Rstar=d['Rstar'], Case=d['Case'],
                                 Method=m, Quantity=q, Estimate=e[j], Lower=ci[j, 0], Upper=ci[j, 1], Exact=ex[k, j]))
    z = pd.DataFrame(rows); z.to_csv(out / 'Censored_estimates.csv', index=False)
    dmc = (z[z.Method == 'B_MCMC'].Estimate - z[z.Method == 'B_MCMC'].Exact).abs().max(); dis = (z[z.Method == 'B_IS'].Estimate - z[z.Method == 'B_IS'].Exact).abs().max()
    note = f'max|MCMC-exact|={dmc:.4f}; max|IS-exact|={dis:.4f}; IS ESS range {min(ess):.0f}-{max(ess):.0f} of {ra.IS_N}; MCMC acceptance {acc.mean(0).round(3)}'
    return z, S, note

def scale_prior(S, out):
    rows = []; rng = np.random.default_rng([SEED_REAL, 77])
    for d, s in zip(FIXED, S):
        sbar = DATA[d['Dataset']].mean()
        for kind, rate in (('Original', np.array([1.5, 1.5])), ('Scaled', np.array([1.5 * sbar, 1.5 * sbar ** 2]))):
            e = ra.exact_general([s], 1., rate)[0]; q = v.quantities(ra.exact_draws(s, 1., rate, 200000, rng)); lo, hi = ra.shortest_cols(q)
            for j, nm in enumerate(v.PARAMS): rows.append(dict(Data=d['Dataset'], Scheme=d['Scheme'], s=sbar, Prior=kind, Quantity=nm, Estimate=e[j], Lower=lo[j], Upper=hi[j]))
    z = pd.DataFrame(rows); z.to_csv(out / 'Scale_prior_sensitivity.csv', index=False)
    w = z.pivot_table(index=['Data', 'Scheme', 'Quantity'], columns='Prior', values=['Estimate', 'Upper'])
    ch = (w['Estimate']['Scaled'] - w['Estimate']['Original']).abs().groupby('Quantity').max()
    up = (w['Upper']['Original'] - w['Upper']['Scaled']).xs('beta', level='Quantity').max()
    return f"scale-aware prior: max |change| in posterior means {ch.round(4).to_dict()}; largest decrease of the beta upper limit {up:.4f}"

# ----------------------------------------------------------------- figure
def figure(out):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    blue, gray, brown, dark = '#216582', '#747d85', '#a76a37', '#25313b'
    fig, ax = plt.subplots(3, 3, figsize=(9, 9.5)); lims = [10.2, 9, 4.95]; ar = [(.6, .2), (1.0, .28), (1.0, .9)]
    for i, (dn, x) in enumerate(DATA.items()):
        x = np.sort(x); n = len(x); ll, _, F, Q = fit_model(x, 'LFR'); t = np.linspace(0, lims[i], 500)
        a0 = ax[i, 0]; a0.step(np.r_[0, x, lims[i]], np.r_[0, np.arange(1, n + 1) / n, 1], where='post', color=dark, lw=1); a0.plot(t, F(t), color=blue, lw=2)
        a0.set(xlim=(0, lims[i]), ylim=(0, 1), xlabel='Lifetime (recorded units)', ylabel='CDF', title=f'({"abcdefghi"[3 * i]}) Data {dn} ($n={n}$)')
        q = Q((np.arange(1, n + 1) - .5) / n); a1 = ax[i, 1]; a1.plot([0, lims[i]], [0, lims[i]], ls='--', color=gray, lw=1); a1.plot(q, x, 'o', ms=3, color=blue)
        a1.set(xlim=(0, lims[i]), ylim=(0, lims[i]), xlabel='Theoretical quantiles', ylabel='Observed quantiles', title=f'({"abcdefghi"[3 * i + 1]}) Data {dn} ($n={n}$)')
        A, Bb = np.meshgrid(np.linspace(1e-9, ar[i][0], 300), np.linspace(1e-9, ar[i][1], 300), indexing='ij')
        L = np.log(A[..., None] + Bb[..., None] * x).sum(-1) - A * x.sum() - Bb * (x * x).sum() / 2; LR = 2 * (ll - L)
        a2 = ax[i, 2]; a2.contourf(A, Bb, LR, levels=[-1, 2.30, 5.99, 9.21], colors=['#dcecf2', '#edf1f2', '#f7f2e9'])
        a2.contour(A, Bb, LR, levels=[2.30, 5.99, 9.21], colors=[blue, gray, brown], linestyles=['-', '--', '-.'], linewidths=1.5)
        p = v.classical((x, np.zeros(0, int), x[-1], 0, np.array([x.sum(), (x * x).sum() / 2]), 'I'), 'MLE')[0]; a2.plot(*p, '*', color=dark, ms=9)
        a2.set(xlim=(0, ar[i][0]), ylim=(0, ar[i][1]), xlabel=r'$\alpha$', ylabel=r'$\beta$', title=f'({"abcdefghi"[3 * i + 2]}) Data {dn} ($n={n}$)')
    for j, h in enumerate(['Empirical and fitted CDF', 'LFR Q-Q plot', 'Likelihood contours']): fig.text((2 * j + 1) / 6, .985, h, ha='center', weight='bold')
    hs = [Line2D([], [], color=dark, lw=1), Line2D([], [], color=blue, lw=2), Line2D([], [], color=blue, marker='o', ls=''), Line2D([], [], color=gray, ls='--'),
          Line2D([], [], color=blue), Line2D([], [], color=gray, ls='--'), Line2D([], [], color=brown, ls='-.'), Line2D([], [], color=dark, marker='*', ls='', ms=9)]
    fig.legend(hs, ['Empirical CDF', 'Fitted LFR', 'Observed quantiles', 'Identity line', 'LR = 2.30', 'LR = 5.99', 'LR = 9.21', 'MLE'], loc='lower center', ncol=4, frameon=False)
    fig.tight_layout(rect=(0, .06, 1, .97)); fig.savefig(out / 'Real_data_fit.pdf'); plt.close(fig)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='real_results'); ap.add_argument('--boot', type=int, default=3000)
    ap.add_argument('--skip-gof', action='store_true'); a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    z, S, note = censored(out); note2 = scale_prior(S, out); figure(out); (out / 'Notes.txt').write_text(note + '\n' + note2 + '\n'); print(note); print(note2)
    if not a.skip_gof: goodness_of_fit(a.boot).to_csv(out / 'Goodness_of_fit.csv', index=False)

if __name__ == '__main__':
    main()

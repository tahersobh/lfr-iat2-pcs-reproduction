# Revision analyses (Python)

Two files are added to the repository next to `LFR_IATII_V4.py` (the baseline code) and
`Scenario_design.csv`:

| File | Purpose | Output |
|---|---|---|
| `LFR_revision_analyses.py` | P2/P3 configurations, chi-square vs bootstrap profile intervals (incl. case-specific and S91 conditional results), prior sensitivity | `Revision_tables.tex` and CSV summaries |
| `LFR_real_data.py` | Goodness of fit of eight models with bootstrap KS p-values, the 17 censored samples (MLE, MPS, MCMC, IS, exact means), scale-aware prior, figure | `Goodness_of_fit.csv`, `Censored_estimates.csv`, `Scale_prior_sensitivity.csv`, `Real_data_fit.pdf`, `Notes.txt` |

Settings are those of the paper: MCMC 14,000 iterations (2,000 burn-in), IS 12,000 draws,
Gamma(1,1.5) priors, t0 = 0.5, base seed 20261113, 399 bootstrap samples, 3,000 KS
bootstrap samples. Requirements are those of the baseline study (numpy, scipy, pandas,
numba, matplotlib).

```
python LFR_revision_analyses.py --module validate
python LFR_revision_analyses.py --module additional --workers 4 --out revision_results
python LFR_revision_analyses.py --module priors     --workers 4 --out revision_results
python LFR_revision_analyses.py --module bootstrap  --workers 4 --out revision_results
python LFR_revision_analyses.py --module tables     --out revision_results
python LFR_real_data.py --out real_results
```

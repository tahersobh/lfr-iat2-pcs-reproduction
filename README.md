# LFR distribution under IAT-II PCS: reproducibility code (Python)

Python code for the paper "Classical and Bayesian Inference for the Linear Failure Rate
Distribution under Improved Adaptive Type-II Progressive Censoring".

## Files

| File | Paper |
|---|---|
| `LFR_IATII_V4.py` | Baseline simulation, P1 (alpha, beta) = (0.60, 0.40): 46 scenarios x 1,000 samples; Tables 2-5 and 17 |
| `LFR_prior_sensitivity.py` | Exact posterior means under the Gamma(1,1.5) and flat priors; Table 10 |
| `LFR_diagnostics_extended.py` | Four-chain diagnostics for S04 and S40; Table 12 |
| `LFR_revision_analyses.py` | P2/P3 configurations (Tables 6-8), bootstrap calibration and S91 (Table 9), prior sensitivity (Table 11) |
| `LFR_real_data.py` | Real-data analysis: Tables 13-16, Figure 4 and the scale-aware prior |
| `Scenario_design.csv` | Calibrated thresholds of the baseline study (S01-S46) |
| `requirements.txt` | Package versions |

Settings: t0 = 0.5, Gamma(1, 1.5) priors, MCMC 14,000 iterations (2,000 burn-in),
IS 12,000 draws, base seed 20261113.

## Running

```
pip install -r requirements.txt

# baseline study
python LFR_IATII_V4.py --reps 1000 --chunk 100 --workers 4 --out LFR_V4_full
python LFR_prior_sensitivity.py --design-csv Scenario_design.csv --out prior_sensitivity --reps 1000
python LFR_diagnostics_extended.py --out extended --design-csv Scenario_design.csv

# analyses added in the revision
python LFR_revision_analyses.py --module validate
python LFR_revision_analyses.py --module additional --workers 4 --out revision_results
python LFR_revision_analyses.py --module priors     --workers 4 --out revision_results
python LFR_revision_analyses.py --module bootstrap  --workers 4 --out revision_results
python LFR_revision_analyses.py --module tables     --out revision_results

# real data
python LFR_real_data.py --out real_results
```

`LFR_revision_analyses.py` and `LFR_real_data.py` import `LFR_IATII_V4.py` and must be
in the same folder. The baseline run takes about 23 minutes with four workers.

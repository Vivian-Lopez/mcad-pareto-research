# GP versus power law

**Input:** existing checked local measurements: GBM and flat LV (N=32), NumPy/no-AD and JAX/no-AD/forward/reverse, three fresh-process observations at each path count.

**Goal:** compare median accuracy, large errors and underprediction on identical cases.

**Process:** average process measurements at every probe count below each target (10k/20k/50k/100k); fit both models with their existing fixed settings; predict the held-out three-process target mean. Repeat after omitting training repetition 0, 1 or 2. No target fitting, hyperparameter tuning, new measurements or cloud charges.

GP is the existing constant-mean RBF with length=max probe M and noise SD=0.1 probe SD. Power law uses log least squares. These results compare these specifications, not all possible GPs.

| Metric | Model | Cases | Median error | p90 error | Worst error | Underpredict >10% |
|---|---|---:|---:|---:|---:|---:|
| Runtime | GP | 32 | 42.55% | 61.34% | 69.81% | 28 |
| Runtime | Power law | 32 | 14.16% | 36.36% | 50.89% | 17 |
| Memory | GP | 32 | 2.71% | 18.64% | 60.98% | 8 |
| Memory | Power law | 32 | 2.98% | 12.34% | 24.98% | 6 |

**Runtime:** Power law has the lowest median; Power law has the lowest observed worst error. GP is more accurate on 6/32 paired cases (0 numerical ties).
GP retains the lower median in 0/3 training-omission checks.
GP, omitting one training repetition: median error 42.09%–42.85%; worst error 69.17%–71.28%.
Power law, omitting one training repetition: median error 11.66%–14.30%; worst error 50.25%–51.68%.

**Memory:** GP has the lowest median; Power law has the lowest observed worst error. GP is more accurate on 12/32 paired cases (0 numerical ties).
GP retains the lower median in 1/3 training-omission checks.
GP, omitting one training repetition: median error 2.87%–4.12%; worst error 57.31%–63.72%.
Power law, omitting one training repetition: median error 2.67%–3.93%; worst error 24.02%–26.23%.

**Limits:** these are correlated targets from eight configurations on one machine, using the same data that motivated the question. The omissions are sensitivity checks, not new independent evidence or confidence intervals. Sampled absolute RSS includes process overhead and can miss transient peaks. Lower observed worst error does not guarantee safety or memory-capacity feasibility on new workloads. The 10% threshold is descriptive, not a safety bound.

**Returns:** `predictions.csv` has paired absolute/signed/relative errors; `summary.csv` contains the table and omission results; `comparison.png` shows the error distributions. Small errors move a curve to the left; the rightmost point is its observed worst case.

![Paired errors and sensitivity](comparison.png)

Reproduce from the repository root:

```bash
.venv/bin/python experiments/run_gp_vs_power_law.py
.venv/bin/python -m pytest -q tests/test_gp_vs_power_law.py
```

Input SHA-256: `59f19b6f55c5fdc4d925ef96ab4fe7cb06e637d4dc01791515667bdb893074e2`.

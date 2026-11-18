# Surrogate reliability experiments

Low-path-count probes support useful runtime estimates for many measured configurations, but the evidence **does not support reliable full-scale runtime–peak-memory–cost Pareto identification**. Affine runtime extrapolation is the strongest general baseline here. Poor memory measurements, changing rankings, model failures and uncalibrated uncertainty prevent a defensible elimination guarantee. No new selection algorithm or paid cloud resources were used.

## Audit and evidence

The tracked SQLite database contains 1,969 rows, including 1,966 completed rows. The earlier `run_runtime_surrogate.py` studies only JAX reverse AD, local volatility, `N=252`, `n2-standard-4`, probes 1k/10k/50k and target 100k. It fits before reading the target, so its target isolation is correct. Three probes saturate its three-parameter piecewise model; there is no residual validation. One target cannot establish error distributions, rankings or interval coverage. Its query excludes `profiler_selected` rows, which the original driver also uses to store actual full-grid evaluations.

This extension exports **924 historical observations**: 867 from `sha_cloud_profiler_v3/v4` and 57 from European/LV engine/LV AD scalability experiments. The cloud export removes **154 duplicate SHA decision records**; these are copies of measurements, not independent repetitions. Both full-grid storage labels are included. The historical database is unchanged by this work.

Cloud coverage comprises European GBM (`N=1`), non-flat local volatility and arithmetic Asian options (both `N=252`); NumPy, JAX, C++ and Rust; no AD, JAX forward and JAX reverse; six instance types: `e2-standard-4`, `e2-standard-8`, `n2-standard-4`, `n2d-standard-4`, `t2d-standard-4`, `c2d-standard-4`. Paths are 1k/5k/10k/25k/50k/100k, with 5k/25k available only for SHA survivors. The full grid has 576 measured cells across the two campaigns. Original local scalability data additionally reach 250k/500k. Campaigns, code revisions and fixed parameters are kept separate.

Historical rows store means and standard deviations, **not actual repetition counts or raw timings**. Driver defaults do not establish how many independent measurements were taken. The two cloud campaigns permit a same-configuration stability check, but were collected on the same day and are not independent hardware replications. The separate 120-row guarded-SHA CSV lacks the complete fixed-parameter/provenance fields used here and is audited rather than pooled. Earlier v1/v2 campaigns remain in the inventory; they are not mixed with v3/v4.

New free local measurements comprise **168 process-level observations**: two workloads × four engine/AD combinations × seven path counts × three fresh-process repetitions. Each contains five warm timings after one warmup: **840 timed executions**. Workloads are GBM and flat LV (`N=32`); engines are NumPy/no-AD and JAX/no-AD/forward/reverse; paths are 1k/2k/5k/10k/20k/50k/100k. Order is deterministically shuffled, seed and parameters fixed. All price checks and common-random-number finite-difference Greek checks passed; maximum scaled FD discrepancy was 7.33e-6. The price tolerance is `5*15/sqrt(M)` against Black–Scholes for these constant-volatility cases, not a general LV correctness certificate. Timing repetitions repeat the seed; they assess execution noise, not Monte Carlo pricing uncertainty. Median/p90/worst between-process timing CVs are **2.20/8.74/12.01%**. This is a shared ARM laptop, without exclusive CPU allocation.

Rust LV is excluded from fits and selection because the [dissertation evaluation](Final_Year_Project_Report/evaluation/evaluation.tex) identifies a pricing discrepancy. Historical GBM/LV results are conditional on the report's numerical validation; Asian diagnostics are explicitly exploratory because an independent correctness audit is absent. AD-required pools contain only configurations producing the same workload-specific Greek vector; price-only pools are separate.

## Protocol and models

For each configuration and target, only strictly smaller path counts enter the fit. All other parameters, including `N` and seed, remain fixed. Cloud targets are 10k/50k/100k; local targets are 10k/20k/50k/100k. Original scalability sweeps also evaluate larger available targets. Overlapping targets are correlated diagnostics, not independent trials.

Two declared protocols are evaluated: **available** uses all lower observations; **common** uses cloud counts 1k/10k/50k below the target, or local counts 1k/2k/5k. Available historical probes are selection-biased toward SHA survivors. `paired_summary.csv` compares all five models on exactly the same successful cases, avoiding a misleading comparison of different denominators.

Models are `b*M`, `a+b*M`, `a*M**b` (log least squares, no mean-bias correction), `a+b*M+d*max(M-k,0)` with fixed median-probe knot, and GP regression. The GP reproduces the earlier fixed RBF specification: length=max probe count, constant probe-mean prior, signal SD=probe SD, noise SD=0.1 signal SD. There is no optimisation. Minimum distinct observations are respectively **2/3/3/4/3**. Parametric fits require residual degrees of freedom; saturated fits are reported unavailable. Nonpositive predictions are failures, never clipped or silently removed from a selection pool.

There is no fitting, tuning or model choice using a held-out target. Models are fitted independently within each configuration. Campaign/workload breakdowns assess stability; they do **not** establish transfer to unseen configurations or workloads. No pooled hyperparameters are learned, so configuration-fold tuning is unnecessary here; such generalisation remains untested.

## Prediction results

Available-probe runtime errors; absolute errors are seconds. Counts are successful fits / attempted held-out cases. Failures and missing-probe cases remain in the denominator. These are descriptive quantiles, not confidence bounds.

| Dataset | Model | Cases | Median absolute | Relative median / p90 / worst |
|---|---|---:|---:|---:|
| Cloud v3/v4 | Origin | 421/540 | 0.00739 | 25.59 / 210.87 / 734.81% |
| Cloud v3/v4 | Affine | 241/540 | 0.00187 | 4.08 / 17.96 / 57.61% |
| Cloud v3/v4 | Power law | 241/540 | 0.01289 | 22.52 / 43.11 / 73.65% |
| Cloud v3/v4 | Piecewise | 99/540 | 0.00400 | 4.19 / 22.15 / 41.74% |
| Cloud v3/v4 | GP | 239/540 | 0.16379 | 45.46 / 64.31 / 91.25% |
| New local | Origin | 32/32 | 0.00104 | 14.61 / 134.18 / 139.51% |
| New local | Affine | 32/32 | 0.00021 | 3.59 / 10.40 / 14.36% |
| New local | Power law | 32/32 | 0.00081 | 14.16 / 36.36 / 50.89% |
| New local | Piecewise | 24/32 | 0.00037 | 3.37 / 12.28 / 14.87% |
| New local | GP | 32/32 | 0.00265 | 42.55 / 61.34 / 69.81% |

Excluding exploratory Asian cases, affine cloud runtime median/p90/worst errors are **5.15/23.22/57.61%** over 170 successful available-probe cases; the main conclusion persists.

On identical all-five cloud cases, affine versus piecewise median/p90 errors are **2.63/15.73 vs 3.60/19.86%** in v3 (47 cases), and **3.28/19.15 vs 4.52/21.68%** in v4 (52). The slight local piecewise median advantage does not improve its tail: on 24 matched runtime cases, affine is 3.58/10.48%, piecewise 3.37/12.28%. There is no convincing material advantage from the extra complexity.

With common probes at 100k, affine cloud median/p90/worst errors are **3.36/16.68/44.29%** on 180 cases. Median affine errors by workload (v3 → v4) are GBM 8.64 → 6.06%, LV 1.69 → 1.93%, Asian 2.95 → 1.86%. The best individual model among the four available models stays the same in only **60/89** paired configurations; affine wins 118 of their 178 campaign-specific comparisons. Aggregate performance is more stable than per-configuration model ranking.

Observed failure regimes include GBM fixed overhead (origin model), sublinear JAX scaling and native-engine ranking crossovers. Affine's worst cloud runtime case is JAX/no-AD GBM on n2 in v3 at 50k: prediction 2.630 ms versus 1.669 ms, 57.61% error. The fixed GP's constant prior causes extrapolations to flatten toward the probe mean; this is evidence against this GP specification, not against every possible GP. Scaling mechanisms such as caching, allocation and bandwidth are hypotheses here, not experimentally isolated causes.

### Memory and uncertainty

Historical `memory_peak_mb` samples RSS **after** executions and subtracts a post-warmup baseline. It misses transient allocation peaks, and zero can mean reuse or missing monitoring. Only **306/867 cloud observations are positive**. Positive historical deltas are evaluated as a labelled proxy, not as `S_c(M)` ground truth. Available cloud affine memory fits succeed on only 33/540 cases, with another 26 physically invalid predictions; median absolute error is 12.39 MiB and median relative error 78.50%. Tiny positive deltas create enormous relative errors. There is **no cloud all-five matched memory comparison**.

New local memory is absolute process RSS sampled every 1 ms during warm timing in fresh processes. This improves comparability, but includes the Python/JAX runtime and can miss brief peaks; it is not an exact allocator peak or a capacity guarantee. The sampling thread also adds measurement overhead.

| Local model | Cases | Median absolute MiB | Relative median / p90 / worst |
|---|---:|---:|---:|
| Origin | 32/32 | 469.54 | 172.43 / 250.16 / 260.52% |
| Affine | 32/32 | 11.57 | 3.67 / 12.10 / 62.97% |
| Power law | 32/32 | 7.32 | 2.98 / 12.34 / 24.98% |
| Piecewise | 24/32 | 22.83 | 6.60 / 19.74 / 62.22% |
| GP | 32/32 | 6.32 | 2.71 / 18.64 / 60.98% |

The memory intercept explains origin's poor performance. LV reverse RSS is non-monotone around 20k/50k and grows sharply at 100k; a low median does not resolve these failures. At the 50k local target, affine memory worst error is 62.97%.

Only the GP supplies an analytic conditional latent interval. Across successful available cloud runtime fits its nominal 95% coverage is **14/239 (5.86%)**; local runtime coverage is **2/32 (6.25%)**, local memory **11/32 (34.38%)**. Other local models use 100 fixed-seed bootstrap resamples of the three process means at each training count. Affine coverage is **14/32 runtime (43.75%)** and **17/32 memory (53.13%)**. These intervals omit target measurement noise and model discrepancy, and are evaluated against held-out measured means rather than known expectations. Three repetitions and correlated targets do not establish calibration. No unsupported historical confidence intervals are manufactured.

## Offline selection diagnostic

All objectives are minimised. Exact dominance requires no worse in every coordinate and strictly better in at least one; exact ties are retained. Cost is always `historical_hourly_rate * predicted_runtime_s / 3600`, never separately fitted. Runtime and memory predictions must exist for **every** candidate in the declared pool before frontier metrics are scored.

For common cloud probes at 100k, affine identifies the exact fastest configuration in **4/6 v3 and 5/6 v4** workload/task pools across instances. Power law achieves 5/6 in each despite larger typical errors. Affine preserves 1,201/1,224 (98.12%) separated pairwise ranks, yet its worst selected-runtime regret is 38.51%; all three wrong winners exceed the noise margin. Thus pointwise error ranking does not determine selection reliability. Important pairwise ranks are scored only when observed differences exceed both a 5% margin and twice the combined runtime SD; stored SD is not a standard error, so this is a conservative diagnostic, not a confidence test. Near-tie-aware fastest scores and pair denominators are in `selection.csv`.

Local available-probe runtime–memory frontier scores, macro-averaged over two workloads × two output contracts × four targets (two candidates per pool):

| Model | Scored cases | Precision | Recall | F1 | Missed observed Pareto points |
|---|---:|---:|---:|---:|---:|
| Origin | 16 | 0.875 | 0.938 | 0.896 | 1 |
| Affine | 16 | 0.906 | 0.938 | 0.917 | 1 |
| Power law | 16 | 0.875 | 0.938 | 0.896 | 1 |
| Piecewise | 12 | 0.917 | 0.875 | 0.889 | 2 |
| GP | 16 | 0.938 | 0.906 | 0.917 | 2 |

These small pools are an easy diagnostic, not evidence of safe elimination in a large configuration space. Affine gets the local exact fastest in 15/16 cases (all 16 within the noise margin), yet still misses one observed Pareto point. A separate ±5% objective-box sensitivity frontier is reported; it is not a calibrated memory confidence region.

Historical e2/c2d/n2d cost fields include synthetic proxies or zeros. Monetary diagnostics therefore use only n2/t2d rows consistent with the recorded **historical** rates $0.19410/$0.17008 per hour; these are not current or region-verified invoice prices. Even this two-instance runtime–RSS-delta–cost pool usually cannot be scored because memory or predictions are missing. Across the two campaigns, only eight available-probe model/pool cases can be scored: seven exploratory Asian cases and one LV case. In the latter (v3 AD-required 100k, origin), recall is **2/3**, with one false elimination. This is a proxy diagnostic; no validated cloud peak-memory frontier was recovered. Local runs have no monetary rate and are evaluated in two dimensions.

## Probe expenditure and implications

Costs are reported once per configuration/protocol/target in `probe_costs.csv`, not once per model. Do not sum overlapping protocols or target budgets as independent expenditures. Historical actual repetitions, warmup/JIT, provisioning and idle charges are unknown. At cloud target 100k, available probes across the evaluated configurations total **108.97 seconds** for one execution of each stored probe mean. The 212 rate-consistent probe cells account for **$0.001862** on that same one-execution basis; 427 other cells have unknown monetary cost. This is not the campaign's invoice or actual total spend. Median per-configuration probe/target runtime ratio is **0.971** on that basis.

The complete new local collection incurred **$0 cloud charges**, **24.66 seconds of timed execution** and **235.08 seconds of child-process wall time**, including compilation, numerical validation and startup. For the 100k diagnostic, acquiring the available probes costs 187.31 seconds of process wall time; the three-count common protocol costs 95.29 seconds. Affine runtime median/p90 error improves from **8.76/17.33%** (common) to **4.53/9.81%** (available), but this small study does not demonstrate net budget savings. Approximate fitting/prediction time over all attempted analyses is **0.15 seconds**, or **2.9 seconds including bootstrap intervals**; complete analysis/plot generation takes about 4–5 seconds on this machine. These are observed overheads, not portable benchmarks.

The evidence is broad enough to reject universal low-fidelity reliability and to motivate affine runtime baselines, but not to certify model choice, uncertainty, peak-memory feasibility or Pareto recall. Extrapolation fails around overhead-dominated, changing-slope and allocation-sensitive regimes. More probing sometimes helps, but its cost can rival direct evaluation. Before surrogate-assisted empirical-gap elimination, collect independently validated peak memory, known repetition/seed counts, complete unscreened probe grids, larger targets, repeated hardware sessions, non-flat LV Greek checks, independent Asian validation, and prediction intervals with workload/configuration holdouts. Near ties and the consequence of false Pareto eliminations need explicit treatment. GPU, other model parameters and cold-start/cloud billing behaviour remain untested.

## Reproduction and artefacts

From the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt matplotlib
# Optional: reproduce the read-only export from the unchanged tracked database.
.venv/bin/python experiments/export_surrogate_history.py
# Uses committed observations; no cloud deployment or new measurements.
.venv/bin/python experiments/evaluate_surrogate_reliability.py
.venv/bin/python -m pytest -q
# Optional fresh local campaign; use a new filename (about four minutes here).
.venv/bin/python experiments/collect_surrogate_local.py --out /tmp/new-surrogate-local.csv
.venv/bin/python experiments/evaluate_surrogate_reliability.py \
  --data results/surrogate_reliability/historical_observations.csv /tmp/new-surrogate-local.csv \
  --out /tmp/new-surrogate-analysis
```

The measured environment was Python 3.14.5, NumPy 2.5.5 and JAX 0.12.0.1 on macOS ARM64. Exact installed versions are in [environment.txt](results/surrogate_reliability/environment.txt); per-process metadata and raw timing arrays are retained in the local CSV. Fresh measurement results will vary. Numerical outputs from committed inputs are deterministic; fitting timings vary.

[Audit](results/surrogate_reliability/audit.json), [scope summary](results/surrogate_reliability/scope_summary.csv), [campaign summaries](results/surrogate_reliability/summary.csv), [matched cases](results/surrogate_reliability/paired_summary.csv), [target breakdowns](results/surrogate_reliability/by_target.csv), [configuration breakdowns](results/surrogate_reliability/by_configuration.csv), [selection](results/surrogate_reliability/selection.csv), [noise](results/surrogate_reliability/noise.csv), [costs](results/surrogate_reliability/probe_costs.csv), [worst cases](results/surrogate_reliability/worst_cases.csv). The complete 12,460-row `predictions.csv` is generated locally and excluded from Git; compact source observations and summaries are committed. `series.csv` maps compact IDs to exact fixed parameters. Summary CSVs include absolute/relative median, p90 and worst errors, invalid/unavailable counts and interval coverage.

![Error distributions](results/surrogate_reliability/error_distributions.png)
![Errors by target](results/surrogate_reliability/errors_by_target.png)
![Observed scaling regimes; shaded ranges are process-repeat minima/maxima](results/surrogate_reliability/scaling_regimes.png)

Verification: 77 tests pass, including holdout isolation, minimum observations, dominance/ties, incomplete-pool rejection, and read-only export/deduplication. API tests now use temporary databases and suppress the import-started worker so verification cannot consume pending research rows. Report values were checked against generated tables; the benchmark database matches its original Git version. The supplied prompt is preserved byte-for-byte in `SURROGATE_EXPERIMENT_PROMPT.md`, including its truncated final sentence.

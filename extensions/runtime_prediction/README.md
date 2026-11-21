# Uncertainty-aware runtime prediction

Put new prediction models, interval calibration, study drivers and tests here by default. Existing studies fit runtime and memory surrogates to smaller path counts and evaluate them on held-out measurements. Their prediction intervals undercovered their targets. [Findings and reproduction commands](../../SURROGATE_EXPERIMENT_RESULTS.md)

## Shared thesis components used by the studies

| Component | How the studies use it |
| --- | --- |
| [Workload configurations](../../benchmarking/core/config.py), [NumPy engine](../../benchmarking/workloads/mc_cpu.py), [JAX engine](../../benchmarking/workloads/mc_jax.py) and [benchmark runner](../../benchmarking/runner/runner.py) | The local collector constructs thesis workloads and reuses engine execution and warm timing. The collector owns its fresh-process sampling protocol. |
| [Cloud pricing](../../benchmarking/cloud/pricing.py) | The original surrogate comparison uses the framework’s rates and per-run cost calculation. |
| [SQLite schema](../../benchmarking/storage/database.py) and [historical benchmark archive](../../results/benchmarks.db) | Prediction studies read measurements produced by thesis campaigns. The history exporter opens SQLite read-only and applies study-specific selection and deduplication rules. |

## Existing prediction-specific components

These files belong to the prediction study at their current paths. In particular, the surrogate fitting module is used by the prediction evaluators and their tests. Its location under `benchmarking/analysis/` preserves an existing import path.

| Responsibility | Existing files |
| --- | --- |
| Model fitting and scoring | [Surrogate fits and Pareto indices](../../benchmarking/analysis/surrogates.py), [original comparison with its own fits](../../experiments/run_runtime_surrogate.py) |
| Study inputs | [Historical exporter](../../experiments/export_surrogate_history.py), [local repeated-measurement collector](../../experiments/collect_surrogate_local.py) |
| Held-out evaluation | [Reliability and interval evaluation](../../experiments/evaluate_surrogate_reliability.py), [paired Gaussian process and power-law comparison](../../experiments/run_gp_vs_power_law.py) |
| Regression tests | [Holdout isolation and export](../../tests/test_surrogate_reliability.py), [paired cases and recorded errors](../../tests/test_gp_vs_power_law.py) |
| Evidence | [Reliability observations and outputs](../../results/surrogate_reliability/), [paired comparison and analysis](../../results/gp_vs_power_law/), [original comparison plot](../../results/runtime_surrogate_comparison.png) |

When reusing observations, preserve their memory definitions. The historical series measures RSS growth above a baseline. The local collector samples absolute process RSS during timed calls. The study records these as distinct series. [Protocol and models](../../SURROGATE_EXPERIMENT_RESULTS.md#protocol-and-models)

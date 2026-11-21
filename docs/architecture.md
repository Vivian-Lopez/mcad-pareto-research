# Research architecture

## Shared thesis framework

The independently maintained original thesis repository is configured as the `upstream` Git remote in the inspected checkout. The research monorepo, `mcad-pareto-research`, is `origin`. They share Git history. The thesis framework lives directly in this tree, and all three extensions should reuse it. Future thesis improvements must be able to enter the shared implementation deliberately, with their impact on experiments and extension callers checked. The Git synchronization method is an open decision.

Today, a workload configuration selects an engine, the Python runner measures it, and experiment drivers or the Flask API persist results in SQLite. The API starts a local polling thread. Reading a pending row and marking it running are separate operations, so two processes can execute the same row. The native C++17/OpenMP component is a pricing engine called from Python. Existing GCP scripts orchestrate experiment campaigns. [Measurement protocol](design.md#benchmark-measurement-protocol) · [API lifecycle](design.md#api-and-job-lifecycle) · [Native build](../benchmarking/cpp/setup.py) · [Cloud profiler](cloud_profiler.md)

## Extension ownership

Put new extension-specific implementation, experiments, tests and build configuration under the corresponding extension directory by default. Extensions may call shared thesis code. The thesis framework must build, run and pass its own tests without importing, linking to or installing an extension. Keep study-specific dependencies with the study.

| Directory | Owns |
| --- | --- |
| [distributed_runner](../extensions/distributed_runner/README.md) | Distributed coordination and worker execution. The C++17 pricing backend remains part of the thesis framework. |
| [adaptive_benchmarking](../extensions/adaptive_benchmarking/README.md) | New selection policies and their evaluation against existing thesis baselines. |
| [runtime_prediction](../extensions/runtime_prediction/README.md) | Prediction models, uncertainty calibration and study-specific evaluation. Its ownership map covers earlier implementations in `benchmarking/analysis/` and `experiments/`. |

Existing commands and evidence retain their published paths so previous campaigns and analyses can be reproduced. [Directory decision](decisions/0001-extension-boundaries.md)

## C++20 distributed benchmarking runner — intended design

Workers pull independent benchmark jobs from a coordinator. The database is authoritative for queue state, attempt ownership and accepted results. A restarted coordinator must be able to resume from persisted state.

| Operation | Intended guarantee |
| --- | --- |
| Claim | Atomically assign an eligible job to one worker, persist a fresh attempt identifier and lease expiry, and return that attempt to its owner. Concurrent claims for the same job produce one active owner. |
| Recover | A lease bounds ownership and an execution deadline bounds how long an attempt may run. After expiry, the coordinator can recover the job and issue a new attempt. A previous worker may still be computing or have a result in flight. |
| Accept | Validate the current attempt and commit the result and terminal job state in one transaction. Accept at most one result per logical job. Replaying an accepted submission after a lost acknowledgement returns the recorded outcome. A superseded attempt cannot replace it. |
| Fail | Classify failures by cause. Infrastructure failures are eligible for retry under a bounded policy. Record deterministic job failures and their diagnostics so the same invalid input does not consume repeated attempts. |
| Measure | Record warmup policy, timed repetitions, seed, execution configuration, environment and source revision. Measure benchmark runtime separately from queue delay and end-to-end attempt duration. Account for failed and retried work when estimating total cost, and retain the units and source of the rate. |

**Open choices.** Queue database and transaction guarantees, worker transport, logical job identity, the interface to existing thesis workloads, lease renewal and clock authority, deadline enforcement, and retry limits. The thesis workload hash covers serialized workload parameters only. Engine, AD mode and thread settings can change an execution while leaving that hash identical. [Configuration implementation](../benchmarking/core/config.py)

## Other extensions

- **POMDP-based adaptive benchmarking — planned.** The intended capability is sequential benchmark selection under uncertainty. Existing successive-halving and guarded selection policies provide comparison points. [Selection design](design.md#selection-and-optimization-design)
- **Uncertainty-aware runtime prediction — research in progress.** Offline experiments compare surrogate models on held-out measurements and evaluate prediction intervals. The evaluated intervals undercovered their targets. Calibrating uncertainty for future benchmark selection remains open. [Surrogate findings](../SURROGATE_EXPERIMENT_RESULTS.md#memory-and-uncertainty) · [Paired GP and power-law experiment](../experiments/run_gp_vs_power_law.py)

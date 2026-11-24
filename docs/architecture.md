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

**MVP 1.** The CLI submits each configuration separately and prints the ID returned by the coordinator. The next increment will connect an in-memory queue and one fake-benchmark worker. [CLI integration](../extensions/distributed_runner/README.md#source-and-integration) · [Submission identity decision](decisions/0003-runner-submission-identity.md)

**Agreed v1 scope.** A CLI submits a benchmark job to one coordinator, which persists it as Pending in a durable database-backed queue. Independent workers pull jobs from the coordinator, execute the requested benchmark and submit results to the coordinator for persistence. The database is authoritative for job status, attempt ownership and accepted results. A restarted coordinator resumes from those records. Scheduling stays simple. Automatic scaling, profiler-based scheduling and coordinator failover are deferred.

### Job lifecycle and guarantees

| Job transition | What the coordinator must guarantee |
| --- | --- |
| Pending → Running | In one transaction, select an eligible pending job, mark it running and record its worker ID, fresh attempt ID, lease expiry and execution deadline. Return the claim after commit. Two workers contending for the same job can acquire at most one active claim. |
| Running → Pending | On a recoverable failure, expired lease or missed deadline, release the affected attempt and requeue the job if retries remain. Check the attempt and recovery condition atomically so a delayed failure or expiry check cannot undo a newer claim or renewal. |
| Running → Completed | In one transaction, check result eligibility, persist the result with its producing attempt ID, mark the job completed and clear active ownership. Accept at most one result per job. A replay after a lost acknowledgement returns the recorded outcome. Competing submissions cannot overwrite the winner. |
| Running → Failed | Record diagnostics and end the job on a terminal error or when the retry budget is exhausted. Persist retry accounting so repeated crashes, including coordinator restarts between retries, cannot reset the budget. |

A heartbeat renews only the current, unexpired attempt's lease. A separate execution deadline bounds the attempt even if heartbeats continue. Ownership can expire while a disconnected worker is still computing. The deadline therefore needs enforcement at the worker as well as a recovery decision at the coordinator. [Attempt identity decision](decisions/0002-runner-attempt-ownership.md)

**Measurement.** Use the thesis measurement protocol. Record warmup policy, timed repetitions, seed, execution configuration, environment and source revision for the producing attempt. Report benchmark runtime separately from queue delay and end-to-end attempt duration. Overlapping executions on shared hardware can distort timed samples even if just one result is accepted. Account for failed and retried work in total cost estimates, with the units and source of the rate. [Measurement protocol](design.md#benchmark-measurement-protocol)

### Open decisions

We favour the simplest correct v1. **First valid result wins** is a candidate, including a valid result from an earlier attempt that lost ownership. **Current-attempt-only acceptance** is the alternative. Both must preserve atomic completion, terminal job states and replay safety. One unresolved lifecycle case is a valid late result received while the job is Pending between attempts. Accepting it then would add Pending → Completed to the table above. [Acceptance trade-offs and failure scenarios](../extensions/distributed_runner/README.md#result-acceptance-under-review)

Storage engine and transaction primitives, worker transport and workload interface, heartbeat interval and lease duration, clock authority, deadline enforcement, and retry limits remain open. The thesis workload hash covers serialized workload parameters only. Changes to engine, AD mode or thread settings can leave it identical. [Configuration implementation](../benchmarking/core/config.py)

## Other extensions

- **POMDP-based adaptive benchmarking — planned.** The intended capability is sequential benchmark selection under uncertainty. Existing successive-halving and guarded selection policies provide comparison points. [Selection design](design.md#selection-and-optimization-design)
- **Uncertainty-aware runtime prediction — research in progress.** Offline experiments compare surrogate models on held-out measurements and evaluate prediction intervals. The evaluated intervals undercovered their targets. Calibrating uncertainty for future benchmark selection remains open. [Surrogate findings](../SURROGATE_EXPERIMENT_RESULTS.md#memory-and-uncertainty) · [Paired GP and power-law experiment](../experiments/run_gp_vs_power_law.py)

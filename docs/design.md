# Monte Carlo and Automatic Differentiation Framework Design and Technical Review

**Review date:** 20 November 2026  
**Source revision:** `d5648ea5f2082c646be26d13605f762d9cb112db`  
**Audience:** Engineers extending the framework, researchers interpreting its measurements, and reviewers assessing numerical and experimental validity.

The framework measures Monte Carlo option pricing across numerical backends, studies the cost of automatic differentiation, and evaluates whether inexpensive probes can identify good execution configurations. Its strongest architectural choices are a small engine interface, a shared timing runner, and a modular guarded successive halving implementation. These make numerical kernels and selection policies independently understandable.

The implementation supports useful research, but numerical eligibility, experimental identity, and result persistence need stronger contracts before its recommendations can be treated as reliable deployment decisions. In particular, a successful execution is currently sufficient to pass several “correctness” gates, and some analysis paths can compare measurements under different definitions or normalization. The critical review below identifies concrete failures and gives acceptance criteria for addressing them.

Sections describing current behavior refer to the source revision above. Proposed changes are confined to the improvement sections; they are not implemented by this documentation change.

Navigate to [architecture](#system-architecture), [numerical methods](#numerical-workload-design), [measurement](#benchmark-measurement-protocol), [storage](#persistence-and-data-lineage), [selection](#selection-and-optimization-design), [surrogates](#runtime-and-memory-surrogate-studies), [cloud](#cloud-execution-and-cost-accounting), [API](#api-and-job-lifecycle), [frontend](#frontend-and-publication-model), [critical findings](#critical-review-and-remediation-priorities), or [verification](#verification-and-practical-limits).

## Purpose and scope

The principal research questions are:

1. How do NumPy, JAX, C++ and Rust compare for pricing workloads of different sizes and structures?
2. How do forward and reverse differentiation affect execution time, memory use, and numerical accuracy?
3. How do hardware, thread settings, and estimated cloud rates change the runtime and cost frontier?
4. Can probe measurements, successive halving, or scaling surrogates reduce the number of expensive evaluations while retaining good choices?

There are three execution surfaces: Python experiment programs, a local Flask API with a browser client, and a static browser application that explores exported historical measurements. Cloud scripts provision machines and invoke the Python experiments. Surrogate studies analyze observations offline and do not currently drive an online deployment scheduler.

The system has no portfolio book, market data ingestion, calibration service, transactional trading path, multi-user authorization model, or distributed benchmark scheduler. The four-parameter local volatility surface is a controlled synthetic workload, rather than a fitted market surface.

### Quality criteria

| Criterion | Required interpretation |
| --- | --- |
| Numerical validity | Prices and requested sensitivities must satisfy an explicit validation policy before performance results become eligible recommendations. |
| Fair comparison | Candidates must implement the same output contract and share workload, precision, measurement protocol, and a declared execution context. |
| Reproducibility | Preserve configuration, code revision, dependencies, hardware, RNG policy, thread controls, timing samples, and invocation parameters. |
| Measurement clarity | Separate warm execution, compilation, probe acquisition, complete experiment duration, and billable machine duration. |
| Selection integrity | Evaluate against a finite observed reference and report regret and acquisition effort under the same objective definition. |
| Traceability | Retain links from displayed results and recommendations to source measurements and decision reasons. |

These are review criteria. The current implementation satisfies them to different degrees, described below.

## System architecture

```mermaid
flowchart TD
    CLI[Experiment programs] --> Config[Registered workload configuration]
    API[Flask API] --> DB[(SQLite runs)]
    DB --> Worker[Sequential background worker]
    Worker --> Config
    Config --> Runner[BenchmarkRunner]
    Runner --> Engines[NumPy JAX C++ Rust CUDA]
    Engines --> Result[BenchmarkResult]
    Result --> Persist[Experiment or API persistence adapter]
    Persist --> DB
    Cloud[GCP shell orchestration] --> CLI
    Pool[Guarded profiler observation collection] --> Runner
    Pool --> CSV[Observation CSV files]
    CSV --> Replay[Plain and guarded SHA replay]
    Replay --> Reports[Decisions recommendations and oracle comparison]
    DB --> Export[Allowlisted snapshot exporter]
    Export --> Snapshot[Static historical JSON]
    Snapshot --> Demo[React recorded demo]
    Live[React live interface] --> API
    DB --> History[Historical observation export]
    History --> Surrogates[Offline surrogate analysis]
    Local[Independent local process measurements] --> Surrogates
```

The diagram has two important storage boundaries. The normal benchmark pipeline uses SQLite, while guarded profiling uses its own observation and recommendation files. The static dashboard consumes a curated JSON export; it does not access SQLite or invoke Flask at runtime.

### Component ownership

| Component | Responsibility | Main source |
| --- | --- | --- |
| Workload definitions | Defaults, registry dispatch, serialization, configuration fingerprint | [config.py](../benchmarking/core/config.py) |
| Engine contract | Workload support, supported AD modes, price and sensitivity return value | [engine.py](../benchmarking/core/engine.py) |
| Result model | Timing samples, summary statistics, metadata, JSON conversion | [result.py](../benchmarking/core/result.py) |
| Measurement | Warmup, repeated timing, AD baseline, sampled RSS change | [runner.py](../benchmarking/runner/runner.py) |
| Numerical implementations | NumPy and JAX workloads, native wrappers, CUDA path | [workloads](../benchmarking/workloads/) |
| Persistence | Run lifecycle, completed records, migration, queries | [database.py](../benchmarking/storage/database.py) |
| Local service | Engine registration, job polling, HTTP responses, matrix aggregation | [server.py](../benchmarking/api/server.py) |
| Selection policies | Candidates, objectives, guards, replay, recommendations, reports | [guarded_sha](../benchmarking/profiling/guarded_sha/) |
| Analysis | Pareto dominance and fixed surrogate models | [analysis](../benchmarking/analysis/) |
| Cloud execution | Metadata and rate lookup; VM orchestration and result retrieval | [cloud](../benchmarking/cloud/), [scripts](../scripts/) |
| Dashboard | Live API client and recorded-data exploration | [frontend](../frontend/) |

The core runner does not persist results and does not contain workload-specific numerical checks. Experiment programs therefore own substantial policy: they choose grids, construct metadata, validate selected outputs, and map result fields into storage. This flexibility also creates inconsistent behavior across entry points.

### Architectural tradeoffs

| Existing choice | Benefit | Cost or constraint |
| --- | --- | --- |
| Python orchestration around a small numerical interface | Shared experiments and measurement across native and array backends. | End-to-end timings include wrapper/runtime effects; capability declarations need stronger semantics. |
| Warm execution as the primary timing target | Useful for repeatedly executing an already prepared workload. | Cannot answer cold-start or complete job-latency questions without separate measurements. |
| One wide SQLite table | Simple local queries and portable research archives. | Repeated metadata, weak typing, incomplete raw observations, and growing migration/persistence code. |
| Sequential API execution | Reduces interference between submitted benchmarks. | A blocked job stops the queue; multiple processes are not safely coordinated. |
| Complete observation pool before policy replay | Policies can be compared on identical measurements with an observed oracle. | Evaluation pays for the reference measurements and does not demonstrate realized acquisition savings. |
| Static published snapshot | Public exploration has no compute service or database dependency. | Results refresh through an explicit export/build and represent a selected historical subset. |

These tradeoffs support a small research system. Splitting it into network services or replacing SQLite would add operational complexity before resolving the more consequential correctness and provenance gaps.

## Domain model and contracts

### Workload configuration

The `@workload(name)` decorator converts a class into a dataclass, assigns its `workload_type`, and registers it in `WORKLOAD_REGISTRY`. `config_from_dict()` selects the class using that discriminator, defaulting to `european` when absent. Unknown workload names raise `ValueError`; unknown fields inside a known workload are silently discarded by `from_dict()`.

`to_dict()` includes dataclass fields and the discriminator. `config_hash()` hashes sorted JSON with SHA-256 and retains eight hexadecimal characters. This is a short workload fingerprint. It excludes engine, AD mode, repetition counts, thread settings, code revision, and hardware. It is neither a unique execution identity nor a safe global deduplication key.

All three workload classes currently inherit an empty `validate()`. Invalid sizes, non-finite inputs, negative time, unrecognized option types, and malformed parameter vectors are not systematically rejected. Local volatility computes its default intercept during `__post_init__`, so some invalid inputs can fail during construction instead of validation. Configuration instances remain mutable after creation.

### Engine interface

```python
supports(workload_type: str) -> bool
supported_ad_modes() -> tuple[str, ...]
run(config, ad_mode="none") -> tuple[float, dict[str, float] | None]
```

An engine owns random number generation, path evolution, payoff reduction, discounting, and any sensitivity computation. The runner measures the complete `run()` call. Returned host floats ensure that the current JAX implementations finish their work before the timer stops; CUDA copies its outputs to host before returning.

The interface does not encode required Greek names, numerical validation status, RNG implementation, precision, availability, or memory requirements. Support declarations are engine-wide, so a caller needs additional knowledge to distinguish CUDA's Delta-only forward path from JAX's wider sensitivity set. The generic runner calls `config.validate()` but does not independently enforce `supports()` or `supported_ad_modes()`.

### Result model

`BenchmarkResult` holds the configuration, the final timed execution's price and Greeks, individual timing samples in seconds, sample mean and standard deviation, minimum, maximum, metadata, and additional AD/resource fields. Timing variation measures execution variability; the model contains no general payoff variance, price standard error, or confidence interval.

Several fields require care:

| Field | Actual meaning or limitation |
| --- | --- |
| `runtimes` | Full engine wall times in seconds; SQLite converts summary values to milliseconds. |
| `ad_overhead_ratio` | Mean complete AD execution divided by a separately measured no-AD mean. |
| `gradient_time_ms`, `ad_accuracy_error` | Present in the model but not populated by the generic runner; zero defaults do not establish zero cost or zero error. |
| `memory_peak_mb` | Maximum post-call sampled RSS increase over a post-warmup baseline, using binary MiB conversion despite the field name. |
| `baseline_mean_ms`, `throughput_paths_per_sec` | Populated in memory by the runner but omitted from result JSON serialization and therefore lost on round-trip. |

## Numerical workload design

Let `M` be the number of paths, `N` the time steps, `S0` the initial spot, `K` the strike, `r` the continuous rate, and `T` the maturity in years. Prices discount the sample mean payoff by `exp(-r*T)`. Vega and Rho are derivatives per unit change in volatility and rate; no percentage-point rescaling is applied.

### European option under GBM

The terminal spot uses exact geometric Brownian motion evolution:

```text
Z ~ Normal(0, 1)
S_T = S0 * exp((r - sigma²/2)*T + sigma*sqrt(T)*Z)
call payoff = max(S_T - K, 0)
put payoff  = max(K - S_T, 0)
```

The workload defaults to `M=10_000`, `N=1`, and seed 42. The European kernels use a single terminal draw per path; changing the recorded `N` does not turn this into a multi-step simulation. Black-Scholes call/put prices and Greeks provide analytical references in [mc_cpu.py](../benchmarking/workloads/mc_cpu.py). The separate [ad_validation.py](../benchmarking/workloads/ad_validation.py) helpers describe calls and should not be treated as general put-reference helpers.

### European option under local volatility

The model evolves each path by a log-Euler step with a positive volatility surface:

```text
dt = T / N
x_n = log(S_n / S0)
raw_n = a0 + a1*x_n + a2*x_n² + b1*t_n
softplus(z) = max(z, 0) + log1p(exp(-abs(z)))
sigma_n = sigma_min + softplus(raw_n)
S_(n+1) = S_n * exp((r - sigma_n²/2)*dt + sigma_n*sqrt(dt)*Z_n)
```

Defaults are `M=100_000`, `N=252`, `sigma_min=0.01`, and `theta=[a0,-0.10,0.20,0]`, where `a0=log(expm1(0.20-sigma_min))`. This sets the initial volatility to 20%; the default surface is spatially nonconstant. Setting the other three coefficients to zero gives constant volatility and a Black-Scholes validation case.

JAX differentiates the discretized estimator with respect to `S0`, `a0`, `a1`, `a2`, `b1`, and `sigma_min`. The returned keys are `delta`, `d_a0`, `d_a1`, `d_a2`, `d_b1`, and `d_sigma_min`. Delta differentiates `S0` both as the initial state and as the denominator in `log(S/S0)`. This convention moves the surface reference with spot; users requiring a fixed surface anchor need a separately represented anchor parameter.

General local volatility introduces discretization error as well as Monte Carlo sampling error. Agreement at one `N` does not establish convergence as time steps change. The generic benchmark pipeline does not run either convergence analysis or a numerical acceptance policy automatically.

### Arithmetic average Asian option

NumPy and JAX simulate GBM over `N` steps, average the `N` post-step prices on each path, and price a call/put on that average. The initial spot is excluded from the arithmetic average. Defaults are `M=100_000` and `N=252`. JAX exposes Delta, Vega, and Rho. The framework has no analytical reference for this arithmetic-average product.

## Backend implementation and execution behavior

| Backend key | Workloads | Supported modes | Implementation and availability |
| --- | --- | --- | --- |
| `cpu` | European, local volatility, Asian | `none` | NumPy vectorization; instantiated directly. |
| `jax` | All three | `none`, `forward`, `reverse` | JAX/XLA, 64-bit mode enabled at module import; required by the normal API import path. |
| `cpp` | European, local volatility | `none` | Optional `cpp_mc` extension, pybind11, C++17/OpenMP. Wrapper import does not test extension availability. |
| `rust` | European, local volatility | `none` | Optional `rust_mc` extension, PyO3/Rayon. Used by experiment drivers; absent from the API registry. |
| `cuda` | European | `none`, `forward` | Experimental PyCUDA/cuRAND kernel; forward returns Delta only. API startup executes a small usability probe. |

### NumPy and JAX

NumPy uses `default_rng(seed)`. Local volatility allocates a `(N,M)` normal array and carries a length-`M` state vector through time. Asian pricing retains several arrays with `(N,M)` shape. European pricing is `O(M)` work; multi-step workloads are `O(N*M)` work.

JAX recreates a seeded PRNG key and normals on every engine call. European and local volatility pricing use module-level JIT functions. Local volatility uses `lax.scan` with only the current spot vector as its explicit carry; reverse differentiation can still require substantial intermediate storage. Asian pricing defines its pricing function inside each call and returns a path array from `lax.scan`; it does not have the same module-level JIT wrapper as the other two workloads.

JAX forward mode performs one `jax.jvp` per differentiated input: three for European/Asian, six for local volatility. Reverse mode uses one `jax.grad` invocation over all target arguments. The engine computes the price separately before computing the Greeks, so the AD measurement includes that price evaluation and subsequent sensitivity work. These are derivatives of a seeded Monte Carlo estimator, not derivatives obtained by differentiating the PRNG seed or drawing new shocks for each perturbation.

At `M=100_000`, `N=252`, one float64 normal array alone occupies 201.6 MB, approximately 192 MiB. Temporary arrays, compilation, allocator pools, and differentiation state add to this. The framework has no general preflight memory estimator or admission budget.

### C++ and Rust

C++ uses an OpenMP parallel region, static path scheduling, `mt19937_64` seeded by `seed + thread_id`, and a reduction over payoffs. It streams random draws during each path instead of storing an entire shock matrix. Thread count changes alter the streams assigned to paths. Different generators prevent pathwise equality with NumPy even at one thread; floating-point reduction ordering also limits bitwise guarantees.

The C++ build uses `-O3`, `-march=native`, `-fopenmp`, and C++17. Artifacts built with native instruction selection should be rebuilt for the target hardware. The bindings do not explicitly release Python's GIL around the native call; OpenMP parallelism inside the call remains available.

Rust streams scalar path evolution through Rayon using `SmallRng` and `StandardNormal`. Its `map_init` initializer seeds by `seed ^ current_thread_index`. An initializer can run for multiple Rayon jobs on the same thread, potentially recreating an identical stream. This is a concrete audit concern, rather than an established diagnosis of the historical pricing discrepancy. Fixed worker count alone is insufficient evidence for the source comments' determinism claim. PyO3 bindings likewise do not explicitly detach from Python during computation.

The report records local-volatility Rust prices outside an independently estimated sampling agreement range. Treat its timing rows as performance observations, and exclude its local-volatility results from trusted pricing recommendations until the RNG and estimator are validated. See the [evaluation discussion](../Final_Year_Project_Report/evaluation/evaluation.tex).

### CUDA

The kernel creates a cuRAND state per path, generates a double-precision normal, and writes payoff and optionally pathwise Delta. Allocation, kernel launch, device-to-host copies, and host reduction occur within `run()`. Module compilation is cached on the engine instance. The path is experimental, requires optional dependencies and NVIDIA hardware, and was outside the final CPU/cloud comparison. Its manual pathwise Delta is not a complete substitute for the JAX AD contract.

## Benchmark measurement protocol

For `BenchmarkRunner.run(config, num_warmup, num_runs, ad_mode)`:

1. Call `config.validate()`.
2. Execute warmup engine calls in the requested mode and discard their outputs.
3. Snapshot process RSS if `psutil` is available.
4. Time `num_runs` complete engine calls with `perf_counter()`, collecting RSS after each call.
5. For an AD run, separately repeat warmup and timing in mode `none`.
6. Capture the environment and construct a result from timing samples and the last execution's numerical output.

Defaults are one warmup and five timings. Driver-specific settings can override them. There is no runner check that the repetition count is positive or the warmup count nonnegative; invalid counts can produce an empty timing list and arithmetic errors.

```text
mean_runtime_ms = 1000 * mean(runtimes_seconds)
throughput_paths_per_sec = M / mean(runtimes_seconds)
ad_overhead_ratio = mean(AD runtimes) / mean(no-AD runtimes)
```

The protocol measures RNG, allocation, numerical computation, reduction, and wrapper overhead together. Warmup generally moves JIT compilation outside timed European/local-volatility execution. It does not prove that every shape, AD transform, or internally recreated function avoids compilation. The measurements do not describe cold process startup or complete job latency.

Repetitions recreate the same seeded workload. They estimate timing variability on repeated inputs, not independent Monte Carlo price uncertainty. CPU scheduling, thermal state, compilation caches, and allocator reuse can correlate timings. AD is always measured before its baseline, so the ratio can include order effects; a separately displayed no-AD row need not equal the denominator of an AD row.

RSS sampling misses allocations freed before a call returns, and warmed allocator pools can yield a zero increase for a memory-intensive computation. A zero value does not demonstrate zero memory use. The more recent local surrogate collector uses a distinct measure: absolute RSS sampled every millisecond during timed calls in independent processes. Historical RSS deltas and these absolute RSS values must stay separate.

Environment capture includes Python, NumPy and JAX versions, platform/architecture, logical CPU count, total memory, and a timestamp. CPU model resolution can yield `unknown`. Compiler identity, source revision, requested thread settings, and cloud metadata are not universally populated by the runner; individual drivers supply some of them. Runner timestamps use local naive time, while database lifecycle timestamps use UTC.

## Persistence and data lineage

### SQLite design

The default database is `results/benchmarks.db`. The single wide `runs` table combines configuration JSON with queryable workload, timing, AD, numerical-reference, hardware, cloud, and profiler columns. IDs are UUID strings. Indexes cover status, workload, engine, and experiment ID.

`BenchmarkDB` opens a new SQLite connection for each operation, enables WAL, commits or rolls back, then closes it. Its `threading.Lock` serializes writes through that particular wrapper instance. Despite the class docstring, connections are not retained per thread, and the lock provides no coordination across separate processes or wrapper instances. SQLite supplies the file-level transactional behavior.

Startup creates the table and adds missing columns with `ALTER TABLE`. This supports older result archives without a separate migration command. It does not track schema versions, validate historical values, or perform semantic backfills. Migration code catches `OperationalError` broadly, which can conceal errors other than an already-added column.

### Two write paths

| Path | Persisted behavior | Consequence |
| --- | --- | --- |
| API lifecycle | `create_run` inserts configuration and pending status; `mark_running` updates status/time; `mark_completed` stores price, mean/std, AD ratio, and Greek JSON. | Configuration hash, extracted `M/N/seed`, raw samples, baseline mean, resource readings, and runner environment are not populated through this path. API throughput is reconstructed from JSON. |
| Experiment programs | `store_run_full` inserts a completed row in one transaction using explicitly supplied fields. | Richer provenance is possible, but callers must provide it. The database takes `config_hash` from the supplied dictionary rather than computing it. |

`store_run_full` only accepts Delta/Vega/Rho for Greek persistence, while local-volatility AD has five additional sensitivity keys. The API's arbitrary Greek JSON can preserve them, but the richer experiment storage method cannot represent that whole dictionary through its current signature. Raw repetition timings and the actual warmup/repetition counts have no dedicated normal-run SQLite representation.

The schema does not constrain status values or enforce legal transitions. `mark_running`, `mark_completed`, and `mark_failed` update by ID without checking the prior state. A completed row means execution completed; it is not a numerical certification.

### Exports and merging

[merge_sqlite_results.py](../scripts/merge_sqlite_results.py) reads completed source rows using read-only connections and merges compatible columns into the destination. Deduplication uses experiment, engine, workload, AD, `M`, phase, SHA round, instance, and creation timestamp. It is an archive merge heuristic, not full workload identity: parameters such as `N`, seed, and surface coefficients are absent from that tuple. The merge CLI's dry run still initializes or migrates its target database before simulating row insertion.

Legacy SHA records an eliminated observation a second time with new decision metadata and a new row ID. Analysis must avoid counting those as independent measurements. [export_surrogate_history.py](../experiments/export_surrogate_history.py) explicitly deduplicates such rows, retains source IDs and revision/context fields, and labels incompatible memory definitions and numerical eligibility.

Guarded-profiler CSVs contain observations, decisions and recommendations, but their identity omits much of the fixed workload and measurement protocol. Candidate ID is `task|workload|engine|ad_mode|instance_type`; it omits region, zone, seed, surface parameters, revision, thread settings, and rate provenance. Replay indexes observations by `(candidate_id,budget_M)`, retaining the last duplicate. Combining different campaigns without additional identity checks can silently replace observations.

## Selection and optimization design

### Pareto frontier

[pareto.py](../benchmarking/analysis/pareto.py) minimizes runtime and cost. A point dominates another when it is no worse on either axis and strictly better on at least one. Identical points remain on the frontier. Missing, non-finite or negative values are excluded, but zero values are accepted. The implementation compares each pair, giving `O(n²)` work; that is reasonable for the existing small grids.

On a single instance with a fixed hourly rate, estimated cost is a positive constant times runtime. Those two objectives then produce the same ordering. Genuine runtime/cost tradeoffs require different rates or another independent cost model. Workload sizes and AD output contracts also need separate comparison pools; a faster answer to a different task is not an interchangeable candidate.

### Legacy profiler versus full grid

[run_profiler_vs_grid.py](../experiments/run_profiler_vs_grid.py) combines a one-probe heuristic, successive halving, a full reference grid, persistence, scaling fits, and reporting in one large driver. Its SHA pools are separated by `(workload,ad_mode)`. It uses an approximate `mean ± 1.96*std/sqrt(n)` overlap filter, JIT timing adjustments, and a hard `ceil(n/eta)` survivor cap. The final probe round does not prune further.

The source subtracts historical warmup estimates from already warmed runtimes when scoring JAX, including a floor at 10% of the measured runtime. This correction is a heuristic, not a measurement of compilation inside that timed sample. CI overlap is likewise a screening rule, not a guarantee of correct elimination under repeated adaptive comparisons.

There is also a verified ordering defect: after obtaining survivors sorted by corrected runtime, the driver maps them back into original input order before applying the cap. When multiple confidence intervals overlap, input order can determine the retained backend. This is distinct from the modular guarded profiler.

### Guarded successive halving

The newer [guarded_sha](../benchmarking/profiling/guarded_sha/) package separates configuration, candidate generation, measurement, objective scoring, guards, selection replay, and reporting.

Candidate generation intersects declared workload/AD support with requested engines and instances. Price-only and AD-required tasks run in separate pools. Price-only includes `none`; AD-required includes forward and reverse. Defaults produce six configurations per instance: NumPy, JAX, C++, and Rust price-only, plus two JAX AD modes. Five default instances therefore produce 30 candidates, assuming all wrappers are registered.

For a set of eligible observations and weights `w_t,w_c`, lower scores are better:

```text
score_i = w_t * runtime_i / min(runtime)
        + w_c * cost_i / min(cost)
```

Defaults are speed-sensitive `(0.8,0.2)`, balanced `(0.5,0.5)`, and cost-sensitive `(0.2,0.8)`. Eligibility requires true valid/correctness/capacity flags, finite positive runtime, and finite nonnegative cost. Costs are numerically floored in normalization. Weight nonnegativity, normalization, and increasing probe budgets are not validated by the configuration dataclasses.

Each probe round starts with the best `ceil(n/eta)` candidates per objective, with `eta=2`. Guarded mode adds:

- Candidates within 15% of the cutoff score.
- The best surviving candidate per engine for the first two rounds.
- The best candidate per broad instance family for the first two rounds. The groups are compute-optimized and general-purpose for the known machines, rather than every individual machine family.
- Candidates whose ordinal rank improved since the previous budget, while the scaling guard remains active.

The policy takes the union across objectives, so the survivor count can exceed the nominal halving budget. Engine diversity and rank improvement cannot recover a candidate eliminated in an earlier round. Decisions record promotion and reason strings, but store `objective="union"`; the single rank/score can be overwritten by the last objective, rather than representing all objective-specific decisions.

### Observation collection and replay

Default budgets are `1_000`, `5_000`, and `25_000` paths, followed by a full budget of `100_000`. `run_observation_pool()` measures every candidate at every budget before policy replay. With the default 30 candidates this creates 120 observations. Plain and guarded SHA then simulate which full-budget candidates would have survived.

The candidate runner executes on the current process's host. Merely supplying several instance labels does not execute on several machines. The GCP orchestration script makes the labels meaningful by collecting each pool on its matching VM and merging the CSVs locally. A non-dry local invocation with multiple instance labels would repeat local work under those labels and rates.

`full_runs_saved` counts candidate full-budget cells omitted by the simulated policy relative to the configured candidate count. It excludes probe work, timing repetitions, AD baselines, compilation, failures, and VM startup/idle duration. Counts are global across tasks and are repeated on recommendation rows. They must not be summed across objectives or presented as measured cloud expenditure avoided.

The oracle is the best observed valid full-budget candidate under a weighted objective. It is restricted to the measured configurations and numerical-eligibility flags. It is not proof of a global optimum.

### Numerical and capacity gates

`CandidateRunner` rejects missing hourly rates, engine failures, non-finite prices, and an empty Greek dictionary for AD-required work. It does not compare prices to a reference, check Greek names and finiteness, or validate the full output contract. Observation correctness and capacity flags default to true; successful execution therefore passes without a separate accuracy or memory-limit test.

This explains why the committed guarded report can recommend Rust for price-only local volatility while the broader evaluation identifies its pricing discrepancy. The report is evidence of observed timing-based selection, not validation of the selected estimator.

### Scoring consistency defect

`make_recommendations()` selects a survivor using minima computed from the surviving subset, then recomputes only that selected candidate's score against the full reference pool for regret reporting. Removing a candidate changes the relative scaling of the two objectives and can change the winner even among unchanged survivors.

A balanced-weight example, in consistent arbitrary runtime and cost units:

| Candidate | Runtime | Cost | Full-pool score | Survivor-pool score after C is removed |
| --- | ---: | ---: | ---: | ---: |
| A | 1 | 10 | 10 | 5.5 |
| B | 2 | 1 | 10.5 | 1.5 |
| C | 0.1 | 100 | 50.5 | Excluded |

The current survivor selector chooses B, although A has the better full-reference score. Both remain available. This was reproduced with the actual scoring functions. The reported regret can therefore include an objective-definition change as well as the effect of eliminating candidates.

An online policy needs a declared normalization reference available without unseen full-budget measurements. An offline evaluation needs one shared objective definition for survivor selection and oracle comparison. Choosing and recording that reference is part of the algorithm, not a reporting detail.

## Runtime and memory surrogate studies

Surrogates are currently offline research tools. They predict larger path-count measurements from smaller ones and evaluate prediction or selection errors; they do not replace benchmark execution inside the API or guarded profiler.

[surrogates.py](../benchmarking/analysis/surrogates.py) implements five fixed specifications:

| Model | Definition | Minimum distinct probes |
| --- | --- | ---: |
| Origin | Least squares through zero | 2 |
| Affine | Intercept plus linear slope | 3 |
| Power law | Linear least squares in log response and log path count | 3 |
| Piecewise | Intercept, slope, and hinge at median normalized path count | 4 |
| GP | Constant mean and RBF kernel; length scale equals maximum probe count, signal scale from probe responses, noise SD 10% of that scale; no optimization | 3 |

Inputs must be distinct finite positive path counts and responses. Parametric fits require residual degrees of freedom or a full-rank design. GP fitting uses a Cholesky factorization, with `O(p³)` fit cost for `p` probes; probe sets are small. Linear-model extrapolations can still become negative; evaluators label nonphysical predictions instead of treating them as useful recommendations.

[collect_surrogate_local.py](../experiments/collect_surrogate_local.py) measures GBM and flat local volatility at `N=32`, with NumPy/no-AD and JAX/no-AD/forward/reverse. Its default grid uses seven path counts and three independent process repetitions, totaling 168 process cells. Each process warms once and times five calls. Collection randomizes cell order deterministically, samples absolute RSS, records timings and process duration, and validates prices plus common-random-number finite differences after measurement. These checks apply to that collector's controlled workloads, not automatically to historical or guarded-profiler observations.

[evaluate_surrogate_reliability.py](../experiments/evaluate_surrogate_reliability.py) evaluates available-probe and common-probe protocols, excludes targets from training, reports error quantiles and selection diagnostics, and distinguishes historical RSS deltas from local absolute RSS. GP bands describe conditional latent uncertainty under the fixed model. Local parametric bands bootstrap training process means; neither interval type certifies capacity on an unseen machine.

[run_gp_vs_power_law.py](../experiments/run_gp_vs_power_law.py) enforces paired measurements and exactly three repetitions per cell. It holds out each target and compares both models using identical lower-path probes, then repeats after omitting each training repetition. Those omissions test sensitivity and are not independent datasets. Tests enforce target isolation and pairing.

The earlier [run_runtime_surrogate.py](../experiments/run_runtime_surrogate.py) contains another set of fitting implementations. Consolidating these with the shared model module would reduce specification drift. Plot-producing scripts import Matplotlib, which is not included in the root `requirements.txt`; the dependency manifest does not currently cover every experiment.

## Cloud execution and cost accounting

[metadata.py](../benchmarking/cloud/metadata.py) queries GCP metadata for machine type and zone, returning unavailable values off-cloud. [pricing.py](../benchmarking/cloud/pricing.py) optionally tries the billing API and otherwise uses historical static rates keyed by machine type or a scaled sibling. The static table is labeled as US-central pricing and does not vary by requested region. The guarded CLI has an additional fallback table and explicit JSON rate overrides.

```text
estimated_cost_per_run_usd = mean_runtime_ms / 3_600_000 * hourly_rate_usd
paths_per_dollar = M / estimated_cost_per_run_usd
```

The first expression estimates one warm engine execution's cost. It excludes warmup, repeated benchmark calls, AD baselines, provisioning, idle time, disk and network charges, and other billing components. Local synthetic cost proxies in older experiments are a different quantity and must never be mixed with priced observations. The legacy profiler also stores `throughput/hourly_rate` as `paths_per_dollar`; because throughput is per second, that expression is smaller than `M/cost_per_run` by a factor of 3600.

[run_cloud_profiler.sh](../scripts/run_cloud_profiler.sh) provisions configured machines in waves, performs remote setup and experiments, retrieves SQLite results, and merges/exports them. [run_guarded_sha_gcp.sh](../scripts/run_guarded_sha_gcp.sh) does the equivalent for per-instance CSV pools and combined policy analysis. Its defaults include a 12-vCPU wave budget, five instance types, and a historical repository branch. These are operational defaults, not evidence that the current checkout was measured on those machines.

Reproduction requires the exact remote revision, native builds, dependencies, rates, thread settings, and invocation parameters. A branch name can move. VM cleanup is present in normal wave handling, but there is no complete signal-safe lifecycle controller covering every possible interruption; operators need to verify owned instances after an interrupted cloud run.

## API and job lifecycle

The service imports and constructs its database and starts a daemon worker at module import. The worker polls once per second, fetches pending rows in creation order, and executes them sequentially. Every API job uses one warmup and five timed calls; clients cannot change that protocol.

```mermaid
sequenceDiagram
    participant Browser
    participant API as Flask API
    participant DB as SQLite
    participant Worker
    participant Runner
    Browser->>API: POST /api/runs
    API->>API: Construct config and check engine AD mode
    API->>DB: Insert pending UUID
    API-->>Browser: 201 with id and pending status
    Worker->>DB: Fetch pending rows
    Worker->>DB: Mark running
    Worker->>Runner: Execute warmup and timings
    alt Execution returns
        Runner-->>Worker: BenchmarkResult
        Worker->>DB: Mark completed and store selected fields
    else Execution raises
        Worker->>DB: Mark failed with truncated error text
    end
    Browser->>API: GET /api/runs/id
    API->>DB: Read row
    API-->>Browser: Current status and available results
```

### HTTP surface

| Endpoint | Behavior and relevant limitation |
| --- | --- |
| `GET /api/workloads` | Registered names and labels; omits the field schema expected by the frontend. |
| `GET /api/engines` | Registered engines and declared workload/AD support. |
| `GET /api/capabilities` | Boolean availability view; C++ wrapper import can report true without a compiled extension. Rust is absent. |
| `POST /api/runs` | JSON workload/engine/AD/config; inserts a pending UUID and returns 201. Checks known engine and supported AD mode; workload support is checked during execution. |
| `GET /api/runs` | Optional workload, engine, status and limit filters; newest first. Normal positive limits cap at 1000. Negative values are not rejected, and malformed integer input raises instead of returning a deliberate validation error. |
| `GET /api/runs/<id>` | Run status, configuration, displayed metrics and error; 404 for an unknown ID. |
| `GET /api/summary` | Counts and fastest completed runtime across the archive. The fastest value spans different workloads and sizes, so it is not an engine ranking. |
| `GET /api/compare_matrix` | Completed rows for one workload, grouped by engine/AD/configuration, with a 5000-row fetch cap. |

The matrix excludes seed from its column key and has no experiment, instance, revision, or environment partition. It can aggregate observations from incompatible experiments. Its cell standard deviation is calculated across row means, rather than pooling the underlying timing samples or preserving each run's within-run spread. AD mode appears in both the row and column identity, leaving separate sparse columns across modes. The static demo uses a different matrix convention.

### Failure and concurrency behavior

A failed Python exception becomes a failed row, but there is no timeout or cancellation for an API engine call. A hung call blocks all following jobs. Fatal native faults or process-level OOM can terminate the process before it stores failure. Jobs left `running` are not recovered on startup; pending jobs remain queryable and are picked up again.

Fetching pending work and marking it running are separate transactions. Multiple API processes each start their own worker and can execute the same job. The per-wrapper lock does not supply a distributed claim. A conventional multi-worker WSGI deployment would therefore require changes to job ownership before it is safe.

The API enables unrestricted Flask CORS, has no authentication, rate limiting, or workload resource caps, and defaults its CLI listener to `0.0.0.0`. It is suitable for a trusted research environment under access control. Exposing it as a general public compute endpoint would permit unbounded expensive requests.

## Frontend and publication model

The client uses React 18, TypeScript, Vite, Material UI, Recharts and Axios. Navigation uses hash routes with pathname fallback; the build contains a static-host redirect file. `App.tsx` lazy-loads either the recorded demo or the live page module.

### Live mode

Local development defaults to live mode, with Vite forwarding `/api` to Flask on port 5050. [client.ts](../frontend/src/api/client.ts) defines the TypeScript request/response interfaces and a 120-second HTTP timeout. Run submission returns immediately and pages poll the job status.

The simulation form derives controls and defaults from `WorkloadInfo.schema`. The API currently omits that field, so the form falls back to an empty schema and loses configurable controls. Its configuration type also allows only scalar number/string values, whereas local-volatility `theta` is an array. Restoring the backend schema alone is insufficient for full local-volatility editing.

### Recorded demo mode

A production build defaults to recorded mode unless `VITE_DEMO_MODE=false`; `npm run dev:demo` selects it in development. These are build-time public values. The static app fetches `demo/benchmarks.json`, caches the fetch promise, checks basic schema/version shape, and clears the cache on failure so retry works. `submitRun()` throws in demo mode.

[export_demo_results.py](../scripts/export_demo_results.py) opens SQLite read-only, selects completed measurements from curated experiment groups, retains source IDs, and allowlists public fields. It excludes Rust and CUDA, strips invalid or unverified cost proxies, and stores a digest of the selected records. The digest supports export auditing; the browser does not recompute it as an integrity check.

Recorded comparisons partition model settings including seed, experiment and environment before varying `M`. They therefore avoid several grouping problems in the live matrix. Published cost estimates are restricted to internally consistent historical N2/T2D measurements. Missing values remain unavailable rather than being filled with synthetic measurements.

Only `frontend/dist` is intended for static publication. Flask, Python, SQLite and cloud credentials are unnecessary at runtime. See [DEPLOYMENT.md](../DEPLOYMENT.md) for the repository's deployment procedure. A static demo build and a live compute service have different operational and security requirements.

## Critical review and remediation priorities

P1 means that a defect can invalidate a scientific conclusion, recommendation, or live execution contract. P2 covers material reproducibility, maintainability, and service reliability gaps. A P1 item does not imply that every historical result is affected; the affected path and evidence are stated explicitly.

| Priority | Finding and evidence | Impact | Acceptance criterion |
| --- | --- | --- | --- |
| P1 | `WorkloadConfig.validate()` is empty and unknown fields are dropped. An invalid negative `M` and unrecognized option type pass validation. | Invalid jobs reach kernels; misspelled parameters silently benchmark defaults. | Reject unknown fields, invalid types/ranges/non-finite inputs, wrong theta length, and invalid run counts before allocating arrays or queuing work. |
| P1 | Guarded final selection and regret reporting use different normalization pools. The A/B/C example above reproduces a different winner among unchanged survivors. | Recommendation and oracle comparison do not use one stable objective. | Declare normalization in configuration, apply it to every candidate before ranking, persist it, and prove winner consistency in a regression test. |
| P1 | Legacy SHA restores input order before its hard survivor cap. Two overlapping observations with means 2 and 1 retain the slower first input at cap 1. | A backend can survive because of registry order. | Preserve score order through the cap and verify that permutation of candidate inputs does not change untied selection. |
| P1 | Guarded “correctness” accepts finite prices and any nonempty Greek dictionary; flags default true. Rust local-volatility discrepancy is documented separately. | A numerically wrong or incomplete estimator can win an optimization study. | Require workload-specific validation evidence and exact finite Greek coverage before eligibility; quarantine unvalidated backends. |
| P1 | Live `/api/compare_matrix` ignores experiment and environment and excludes seed. | Mixed execution contexts can produce misleading averages and speedups. | Define and enforce a comparison key; return separate groups or reject mixed queries; identify the variance being displayed. |
| P1 for live service | Workload discovery omits frontend schema; form typing cannot express theta arrays. | User controls cannot represent the implemented workload parameters. | Share a validated parameter schema, support theta editing, and exercise a nondefault local-volatility request end to end. |
| P2 | API persistence drops runner metadata and most extended metrics; result JSON drops baseline and throughput; full experiment storage cannot retain arbitrary Greeks. | Reproduction and round-trip fidelity depend on which entry point produced a run. | Persist a versioned complete result through one adapter and verify equality of all scientifically relevant fields. |
| P2 | Guarded candidate identity omits workload/context; duplicate budget records overwrite by last occurrence. | Combined campaigns or regions can silently alter replay inputs. | Introduce measurement and campaign IDs with full context; explicitly reject or aggregate duplicates. |
| P2 | SQLite worker has no atomic claim, lease, recovery or execution timeout; imports start it. | Duplicate jobs with multiple processes, stranded jobs after crashes, head-of-line blocking, and fragile test isolation. | Add an application factory and explicit worker lifecycle; atomically claim jobs, record attempts, recover leases, and isolate timed execution in child processes. |
| P2 | Rate fallbacks are region-independent historical constants; cost provenance is not a first-class record. Legacy `paths_per_dollar` has a seconds/hour conversion error. | Cost comparisons can look more current or comparable than their inputs permit. | Persist rate currency/region/date/source, distinguish proxy/estimated/billed cost, and verify `paths_per_dollar=M/cost_per_run`. |
| P2 | Raw timing samples, repetition counts and build provenance are incompletely retained; Python dependencies are only lower-bounded and Cargo.lock is ignored. | Historical measurements cannot be fully recreated from a stored row. | Archive a run manifest, timings and dependency/toolchain resolution alongside each campaign. |
| P2 | Multiple engine registries, fitting implementations and experiment-specific persistence code duplicate policy. | Capability and model definitions drift between paths. | Centralize backend descriptors, result persistence and shared model specifications, keeping experiment policy explicit. |

The Rust RNG issue remains an investigation item. Its code permits repeated initialization from thread-derived seeds, and the report supplies numerical-discrepancy evidence; those facts do not by themselves prove a specific causal explanation. Validation should cover European as well as local-volatility Rust streams because both use this pattern.

## Proposed design improvements

Implement the changes in dependency order: numerical/schema validation and the two selection fixes first; complete result identity and persistence next; consistent comparison and frontend contracts after that; then worker recovery, cloud manifests and online acquisition experiments. Each stage should close the corresponding acceptance criteria above before broader optimization or service scaling.

### A complete execution identity and result record

Retain the existing engine interface as the numerical boundary, but introduce explicit records around it:

| Record | Required contents |
| --- | --- |
| Workload specification | Validated parameters, workload/schema version, surface anchor convention and precision. |
| Execution specification | Backend/version, required outputs, RNG algorithm and stream policy, seed, thread controls and device. |
| Measurement protocol | Warmup/repetition counts, warm/cold measurement target, synchronization policy and memory definition. |
| Environment manifest | Source commit plus dirty-state indicator, resolved packages, compiler flags, CPU/device identity, region/zone and operating system. |
| Measurement record | Unique ID, all timing samples, numerical output, memory value with definition, validation status/reference/tolerance and failures. |
| Analysis record | Input measurement IDs, objective and normalization reference, policy version, decision trace and oracle scope. |

Use a full canonical digest for exact identity and retain short hashes only for display. Separate execution success from numerical eligibility with states such as `unvalidated`, `validated`, and `failed_validation`. Preserve arbitrary Greek dictionaries alongside optional indexed columns.

SQLite can remain the primary local store. A child timing table and a versioned result/manifest JSON field would improve fidelity without introducing a distributed database. Add explicit numbered migrations before attempting semantic schema changes.

### Numerical eligibility before optimization

Validate European calls and puts against Black-Scholes across representative moneyness, rates, maturities and seeds. Validate flat local volatility against constant-volatility references, and general surfaces with time-step convergence plus independent-engine comparisons that account for sampling variation. Check each requested Greek with common-random-number finite differences and declared absolute/relative tolerances.

For parallel RNGs, prefer streams derived from stable path or chunk identities rather than opportunistic worker/job initialization. Test repeatability under fixed execution settings and test statistical behavior across thread counts and seeds. Keep streams and reduction policy explicit; do not promise bitwise equality across backends.

Eligibility should evaluate every returned value for finiteness and the exact required output set. Capacity eligibility should represent an explicit resource budget or measured process outcome, rather than defaulting to true. Re-run selection over an independently validated candidate subset when reporting trusted recommendations.

### Reliable selection and experimental accounting

Fix the two reproduced selection defects before extending policies. Store objective-specific ranks and reasons, then derive union promotion as a separate field. Record every eligible candidate, rejected candidate, and missing observation rather than silently selecting from the observations that remain.

Keep offline replay for controlled policy comparisons. To evaluate actual acquisition savings, add an online executor that requests only surviving candidates at the next budget. Report selected full-budget cells, total probe and full executions, warmups/repetitions, wall time, and priced machine duration separately. Repeated independent campaigns are needed to characterize regret under noisy measurements.

### Local service lifecycle and contracts

Keep one worker for resource-heavy research jobs; adding threads alone would introduce benchmark interference. Extract an application factory and explicit worker start/stop so importing the API has no compute side effects. Validate requests and schemas consistently, claim jobs transactionally, and execute them in managed child processes with deadlines and failure classification.

Add restart recovery and a deliberate cancellation contract before allowing multiple service processes. If a shared service becomes a requirement, add authentication, queue/resource limits, and origin restrictions at that point. The existing static publication architecture can continue independently.

### Reproducible research environments

Define separate dependency groups for core execution, analysis/plotting, native builds and optional CUDA. Preserve a tested resolved environment and native toolchain per campaign. Record complete command arguments, actual source revision and rate provenance on cloud VMs. Extend existing tests into a CI workflow covering Python, frontend contracts, and small numerical cases; reserve hardware-dependent validation for explicitly provisioned jobs.

## Extension guide

### Adding a workload

Register a validated dataclass, define the payoff and discretization precisely, and state the required price/Greek outputs. Implement backend dispatch and capability declarations. Provide analytical, finite-difference, or independent-reference checks with stated tolerances. Update frontend schemas and the API contract if the workload is exposed there. Add experiment cases that distinguish sampling error, discretization error and execution variability.

### Adding a backend

Implement `MonteCarloEngine`, make support and availability independently testable, and register it in every intended entry point. State precision, RNG assignment, threading/device controls, synchronization, and whether native code releases Python. Verify numerical eligibility before comparing performance. Record compiler/runtime dependencies and exercise missing-extension behavior as well as successful execution.

### Adding a selection policy

Consume measurement IDs under a validated task/context key. Specify objective normalization, acquisition budgets, treatment of uncertainty and failures, tie behavior, and the exact oracle scope. Produce a trace per candidate/objective/round. Evaluate both recommendation quality and complete acquisition effort; never infer invoice savings directly from a count of surviving cells.

## Verification and practical limits

The following checks were performed for this review:

| Check | Result |
| --- | --- |
| Python suite | **81 passed** across seven test modules in an isolated source copy, using the existing Python 3.14.5 environment, NumPy 2.5.5, JAX 0.12.0.1 and pytest 9.2.0. |
| Frontend type checking | `npm run typecheck` passed. |
| Frontend lint | `npm run lint` passed. |
| Production build | `npm run build` passed. Vite reported a demo chunk above its 500 kB advisory threshold. |
| Browser suite | Attempted; its preview server required sandbox escalation, then all 11 cases failed to launch because the Playwright Chromium executable was absent. No browser assertion result is established by this attempt. |
| Focused review checks | Reproduced empty validation acceptance, loss of baseline/throughput on result JSON round-trip, survivor-pool objective inconsistency, and legacy SHA input-order truncation. |

The isolated Python copy contained application sources, experiments, scripts, tests and the committed local observation CSV required by the tests. Native extensions were excluded. This avoided the API module's import-time database/worker touching the working archive. The tests establish current core behavior; they do not validate native engines, CUDA, cloud orchestration, all local-volatility sensitivities, or recovery from fatal resource failures.

Coverage is strongest for configuration serialization, European NumPy/JAX behavior, JAX AD, runner statistics, database/API basics, guarded policy helpers, and surrogate holdout/pairing invariants. The passing suite does not currently detect all defects listed in this review. No CI workflow is present in the reviewed tree. Historical README test counts and the older architecture diagram predate parts of the current implementation.

For routine verification from the repository root:

```bash
python -m pytest -q
cd frontend
npm ci
npm run typecheck
npm run lint
npm run build
npm run test:demo
```

The browser command requires an installed Playwright Chromium or a configured `PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH`. Running the Python suite in the working checkout imports the API and starts its worker; isolate it from valuable or active benchmark databases until that lifecycle is refactored. Optional native and GPU checks need their own hardware/toolchain validation. Cloud reproduction should use explicit reviewed commands and a frozen manifest rather than relying on historical shell defaults.

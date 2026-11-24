# Distributed C++ runner

The C++20 CLI accepts benchmark configurations and looks up completed results. MVP 1 will connect it to a coordinator, an in-memory queue and one worker running a fake benchmark. The longer-term design adds durable claims and recovery.

## Build and try the CLI

From the repository root, with CMake 3.20+ and a C++20 compiler, run

```sh
cmake -S extensions/distributed_runner -B build/runner
cmake --build build/runner
ctest --test-dir build/runner --output-on-failure
build/runner/distributed_runner --help
build/runner/distributed_runner submit european M=10000 seed=42 european M=10000 seed=42
build/runner/distributed_runner result job-17
```

Each workload name begins one configuration. The MVP accepts `european`, `asian` and `european_local_vol`. The optional fields are `M` (paths), `N` (time steps) and `seed`, in any order. Counts are positive decimal integers representable by C++ `int`. Seeds range from 0 to 4294967295. Each field may appear once per configuration. Omitted fields use the workload defaults when the executor constructs the full configuration. Other thesis parameters use their defaults too. The CLI exposes just this shared subset for the fake benchmark. [Thesis workload definitions](../../benchmarking/core/config.py)

Parsing finishes before submission starts. With a connected coordinator, each configuration produces a separate submit call in input order and each acknowledged job ID goes to stdout on its own line. A coordinator error stops the batch and earlier acknowledgements remain visible. Resubmitting an acknowledged configuration creates another job. A result lookup prints the returned scalar and mean timed runtime in seconds. Use `result -- JOB_ID` for an ID that resembles a help option.

Help and successful commands exit with 0. Usage errors exit with 2. Coordinator errors exit with 1 and write the diagnostic to stderr. In this increment valid submit and result commands report `no coordinator connected`.

## Source and integration

| File | Role |
| --- | --- |
| `include/coordinator_client.hpp` | Configuration overrides, result summary and the two operations the coordinator supplies. |
| `include/cli.hpp`, `src/cli.cpp` | Parse a command, call the borrowed client and render its reply to the supplied streams. |
| `src/main.cpp` | Connect process arguments and standard streams. Construct the future coordinator adapter here and pass its address to `run_cli`. |
| `tests/test_cli.cpp` | Exercise the public CLI entry point with a recording client and captured output. |

Implement `submit(config)` to create and enqueue one new job and return its assigned ID. Implement `result(id)` to return the stored summary, or throw `std::runtime_error` with a diagnostic for an unknown, unfinished or failed job. Scheduling, state transitions and result storage belong to the coordinator. Separate CLI processes need access to the same coordinator to look up previously submitted jobs. The shared Python runner defines warmup and timed repetitions. Queue delay and attempt duration are separate measurements. The existing C++17/OpenMP library implements pricing kernels called from Python. [Measurement protocol](../../docs/design.md#benchmark-measurement-protocol) · [Native pricing backend](../../benchmarking/cpp/)

## Ownership across retries

The **job ID** identifies one submitted benchmark across its retries. The **worker ID** identifies the executor and may recur across claims. The **attempt ID** identifies one execution of that job and changes on every successful claim. A worker includes all three in heartbeats, failures and result submissions. [Job lifecycle and guarantees](../../docs/architecture.md#job-lifecycle-and-guarantees)

Suppose worker W claims job J as attempt A, loses connectivity and its lease expires. The coordinator requeues J, then grants attempt B. Two cases illustrate why the lease belongs to the attempt.

- **Delayed heartbeat.** If another worker owns B, a late heartbeat for A must leave B's lease untouched. Even before B is claimed, a late heartbeat cannot revive expired A.
- **Same-worker reclaim.** W may reconnect and claim J again as B. A delayed heartbeat or failure from A now carries the correct job ID *and* worker ID for B. Checking the attempt ID prevents that message from extending B's lease or requeuing its job.

## Result acceptance under review

Consider the same two attempts. A finishes within its execution deadline, but its result arrives after B has claimed the job. Both policies below require a result traceable to an issued attempt for J and consistent with J's requested workload, execution settings and measurement protocol. The precise validity checks remain open.

| Candidate v1 rule | What happens if A submits first | Trade-off |
| --- | --- | --- |
| First valid result wins | The coordinator may accept A despite its expired lease, record A as the producer, complete J and retire B's claim in the same transaction. | Can salvage completed work after a network interruption. Arrival order can favour faster attempts or network paths. B may already have consumed resources or interfered with A's timing. |
| Current-attempt-only | The coordinator rejects A's result. Only B can complete J while B's ownership is valid. | Eligibility follows the same ownership check as renewal. A lost connection can discard a sound measurement and require another execution. |

First valid result wins is the v1 simplification under consideration. Either rule must leave a completed or failed job terminal. Replaying the winning submission after a lost reply must return its recorded outcome, including after a coordinator restart. A losing submission must leave the winning result and its provenance intact. Decide whether late results are eligible during the Pending interval, how to establish that execution finished by the deadline, and how to flag or exclude timings affected by overlapping attempts.

## First verification cases

Start with two workers pulling one pending job concurrently. Exactly one claim should commit. The thesis Flask worker's separate read and update demonstrate the race this test must catch. [Worker loop](../../benchmarking/api/server.py)

Then exercise the boundaries where messages can be lost or delayed. Restart the coordinator after claim commit but before the worker sees the reply, and after completion commit but before acknowledgement. The first job should become recoverable at expiry. The second should return its recorded result on replay. Deliver A's stale heartbeat and failure after W reclaims J as B. Keep a stuck attempt heartbeating past its execution deadline, and crash successive attempts until retries are exhausted. Check the persisted owner, terminal state and accepted result after each case. These are proposed checks for the future implementation.

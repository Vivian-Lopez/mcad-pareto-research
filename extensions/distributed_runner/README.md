# Distributed C++ runner

The C++20 runner is at the design stage. Add coordinator and worker code, build files and runner-specific tests here. The shared Python runner defines warmup and timed repetitions. Queue delay and attempt duration are separate measurements. The existing C++17/OpenMP library implements pricing kernels called from Python. [Measurement protocol](../../docs/design.md#benchmark-measurement-protocol) · [Native pricing backend](../../benchmarking/cpp/)

The first design question is how to claim a job atomically. The current Flask worker reads a pending row and marks it running in separate operations. The first concurrency test should exercise two independent claimants contending for one logical job and observe exactly one active owner. Storage, transport and the worker interface to thesis workloads remain open. [Worker loop](../../benchmarking/api/server.py) · [Runner design](../../docs/architecture.md#c20-distributed-benchmarking-runner--intended-design)

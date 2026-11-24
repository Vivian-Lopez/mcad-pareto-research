# Project handover

**Inspected runner baseline.** The CLI worktree is based on `feature/distributed-benchmark-runner` at `4d29353`, inspected 24 November 2026. Check `git status --short --branch`, `git log -1 --oneline` and the relevant code in the current worktree before acting on this snapshot.

- **Implemented.** The thesis benchmark pipeline, SQLite persistence, Flask worker and cloud experiment drivers are present. Offline surrogate studies include held-out GP and power-law comparisons. [Technical review](design.md) · [Surrogate results](../SURROGATE_EXPERIMENT_RESULTS.md)
- **Active priority.** The distributed runner feature branch has a C++20 CLI with tested submission and result-lookup commands. The standalone executable awaits a coordinator adapter. POMDP selection is planned. [Build and CLI contract](../extensions/distributed_runner/README.md) · [Extension designs](architecture.md)
- **Known issue.** The Flask worker reads pending rows before marking them running. Multiple pollers can pick the same row. [Worker loop](../benchmarking/api/server.py)
- **Next step.** Implement the MVP 1 coordinator behind the CLI interface, then connect the in-memory queue and one fake-benchmark worker. The subsequent durable-queue milestone calls for a storage decision and a contention test for atomic claiming. [Decision record format](decisions/README.md)
- **Historical verification.** The technical review records 81 Python tests passed in isolation, plus successful frontend typecheck, lint and build. Browser assertions could not run because Chromium was missing. [Verification details](design.md#verification-and-practical-limits)
- **Repository layout.** Each extension now has a home for new implementation. The prediction guide maps the historical research study code already present at historical paths. [Extension ownership](architecture.md#extension-ownership)

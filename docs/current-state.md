# Project handover

**Inspected baseline (uses last meanignful commit):** `main` at `81f2d9f`, 21 November 2026. Check `git status --short --branch`, `git log -1 --oneline` and the relevant code in the current worktree before acting on this snapshot.

- **Implemented.** The thesis benchmark pipeline, SQLite persistence, Flask worker and cloud experiment drivers are present. Offline surrogate studies include held-out GP and power-law comparisons. [Technical review](design.md) · [Surrogate results](../SURROGATE_EXPERIMENT_RESULTS.md)
- **Active priority.** The C++20 distributed runner is at the design stage. Its first implementation increment is open. POMDP selection is planned. [Extension designs](architecture.md)
- **Known issue.** The Flask worker reads pending rows before marking them running. Multiple pollers can pick the same row. [Worker loop](../benchmarking/api/server.py)
- **Next step.** Compare storage options for atomic claiming, record the chosen transaction semantics, and test two independent claimants contending for one logical job. Exactly one should acquire the active attempt. [Decision record format](decisions/README.md)
- **Historical verification.** The technical review records 81 Python tests passed in isolation, plus successful frontend typecheck, lint and build. Browser assertions could not run because Chromium was missing. [Verification details](design.md#verification-and-practical-limits)
- **Repository layout.** Each extension now has a home for new implementation. The prediction guide maps the historical research study code already present at historical paths. [Extension ownership](architecture.md#extension-ownership)

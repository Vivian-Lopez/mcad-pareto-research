# 0002 — Scope runner ownership to an execution attempt

**Accepted for the runner design, 22 November 2026.** The coordinator grants each successful claim a fresh attempt ID and persists it with the job and worker in the claim transaction. Lease renewal, failure and recovery must check which attempt owns the job.

A worker can reclaim the same job after a disconnection. Using just the job and worker IDs would let a delayed heartbeat from the earlier execution extend the newer execution's lease. Persisting the attempt ID lets a restarted coordinator distinguish those executions too.

Ownership governs changes to a running lease. Whether a valid result can still be accepted after its producer loses ownership remains open. [Result acceptance under review](../../extensions/distributed_runner/README.md#result-acceptance-under-review)

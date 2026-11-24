# 0003 — Assign a job ID per submission

**Accepted for the runner CLI.** Every accepted configuration creates a distinct job. The coordinator assigns the ID and the CLI treats it as opaque. The ID stays with the job across execution attempts.

A researcher may deliberately repeat an identical benchmark. Deduplicating by configuration hash would collapse those observations. Having the coordinator assign identity also gives it ownership of the point at which the job is created.

The CLI validates a batch before submitting its entries individually. If a later call fails, earlier jobs keep their IDs. An acknowledgement lost in transit leaves that submission's outcome uncertain. Automatic retries would need an explicit replay contract.

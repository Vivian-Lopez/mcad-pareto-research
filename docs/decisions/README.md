# Architecture decisions

Record consequential architectural decisions so their rationale and trade-offs remain clear.

## Decisions

- [0001 — Extension boundaries and historical paths](0001-extension-boundaries.md) — Accepted
- [0002 — Scope runner ownership to an execution attempt](0002-runner-attempt-ownership.md) — Accepted for the runner design
- [0003 — Assign a job ID per submission](0003-runner-submission-identity.md) — Accepted for the runner CLI

## When to add a record

Create an ADR when a decision significantly affects architecture, correctness, or future development.

Use `NNNN-short-title.md` and include:
- **Decision:** What was chosen and its status.
- **Context:** The problem and constraints.
- **Alternatives:** Other options considered.
- **Rationale:** Why this option was chosen.
- **Consequences:** Trade-offs, risks, and reasons to revisit.

Keep unresolved questions in [architecture.md](../architecture.md). Link accepted decisions from the relevant architecture section.

# Working in mcad-pareto-research

Research monorepo extending the MEng Monte Carlo + automatic differentiation benchmarking framework. Current priority: C++20 distributed runner.

## Context
- Read relevant code, tests, and documentation before acting.
- Start with [architecture](docs/architecture.md), [current state](docs/current-state.md), and applicable [decisions](docs/decisions/README.md).
- Consult [technical review](docs/design.md) for thesis framework contracts and verification constraints.
- Check `git status --short --branch` and `git log -1 --oneline`. Never assume the handover reflects the current worktree.
- Follow the requested mode (investigate, design, implement, review). Respect approval boundaries.

## Engineering
- Reuse the thesis framework; preserve compatibility, numerical correctness, historical results, measurement semantics, and future upstream integration.
- Keep changes focused, interfaces simple, and tests reproducible.
- For significant design choices, explain , correctness invariants, and how to test them.
- For significant implementation work, explain the key design decisions and offer opportunities for me to implement critical components myself.
- Run relevant verification. Follow [verification notes](docs/design.md#verification-and-practical-limits) to avoid modifying tracked research data.
- Frontend setup is documented in [DEPLOYMENT.md](DEPLOYMENT.md).

## Git and review
- Use focused commits with imperative Conventional Commit messages.
- Use feature branches and small, reviewable PRs for nontrivial changes.
- **Never commit, push, merge, or rewrite history without explicit approval unless given specific instruction to do so**.
- Before review, inspect the diff, run relevant tests, and report correctness risks, important decisions, and limitations.
- Do not equate passing tests with proven correctness. Leave final review and merge approval to me.

## Handover
- Summarize changes, verification outcomes, unresolved issues, and the next step. Update architecture and decisions when consequential choices change. Update `docs/current-state.md` only when meaningful project state changes.Update architecture and decisions when consequential choices change. Update `docs/current-state.md` only when meaningful project state changes.
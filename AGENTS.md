# Working in mcad-pareto-research

This repository extends the MEng Monte Carlo and automatic differentiation benchmarking framework. The current extension priority is the C++20 distributed runner. Start with the [README](README.md) for a human introduction or the [architecture map](docs/architecture.md) for extension boundaries and the relationship to the thesis upstream.

## Start a session

1. Read the applicable repository instructions. Run `git status --short --branch` and `git log -1 --oneline` in the intended worktree. Check local changes before relying on the [handover](docs/current-state.md).
2. Inspect the code and tests for the task. Use the [thesis technical review](docs/design.md) for existing measurement, storage and API contracts. For extension work, read the relevant architecture section and any applicable [decision records](docs/decisions/README.md).
3. Identify one concrete change and how to verify it. Each worktree has the context present on its own branch. Recheck the files and Git state when resuming in a different checkout or chat.

## Implement and verify

- Reuse the shared thesis implementation. Preserve existing callers, numerical checks, historical results and the ability to integrate future thesis improvements. Keep unrelated refactoring out of the change.
- Preserve the meaning of a measurement across entry points. Record the seed, engine and AD mode, thread settings, warmups and timed repetitions, relevant environment and source revision when comparing runs.
- Prefer small interfaces and reproducible tests. For a consequential design choice, explain the trade-off, the invariant it protects and a test that would catch a violation.
- Choose checks that exercise the change. For Python, run `python -m pytest -q` from the root of an isolated source copy with the test fixtures, including `results/surrogate_reliability/local_observations.csv`, and a disposable results directory. Importing the API starts a worker that can write to the default SQLite database. See the [verification notes](docs/design.md#verification-and-practical-limits).
- For frontend changes, run commands in `frontend/` using Node 22. Install from the lockfile with `npm ci` when needed. Use `npm run typecheck`, `npm run lint` and `npm run build`. The browser check, `npm run test:demo`, uses the production build and requires Chromium. See the [frontend guide](DEPLOYMENT.md#local-development-and-verification). Optional native-engine builds are in the [README quick start](README.md#quick-start).

## Git workflow and code review

- Use Conventional Commits with imperative descriptions, e.g. `feat: add atomic job claiming`.
- Keep commits focused on one logical change.
- Use descriptive feature branches for nontrivial implementation work.
- Never commit, push, merge, or modify Git history without explicit approval.
- For nontrivial changes, prepare a pull request with a concise description, tests performed, known limitations, and relevant architectural decisions.
- Before requesting review, inspect the diff and run relevant tests.
- Do not treat passing tests as sufficient evidence of correctness.
- When presenting changes for review, explain the important invariants, potential failure modes, and non-obvious implementation choices.
- Do not merge a pull request until I have reviewed and approved it.
- Prefer small, independently reviewable changes over large implementations.

## Finish a session

Report what changed, the checks actually run and their outcomes, any unresolved issue, and the next actionable step. Update the architecture page when a boundary or contract changes. Record consequential choices once made. Update the handover only when a milestone, blocker, verification result or next step materially changes what the next session should do.

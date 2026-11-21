# 0001 — Extension boundaries and historical paths

**Accepted, 21 November 2026.** Put new work specific to a research extension under its directory in `extensions/` by default. Shared thesis code stays at its established paths and must work independently of every extension.

We considered moving the thesis tree into `thesis/`. Experiment drivers locate files relative to their source, cloud scripts invoke literal repository paths, and the thesis and research repositories share Git history. Keeping those paths preserves existing commands and makes upstream changes easier to compare.

We considered moving the existing prediction scripts into the runtime extension folder. However, some tests import these scripts directly, so moving would require updating imports and could break existing reproduction commands.

We can revisit if there's a practical maintenance reason to reorganize. For now, the [runtime prediction ownership guide](../../extensions/runtime_prediction/README.md) identifies which existing files belong to this research direction.

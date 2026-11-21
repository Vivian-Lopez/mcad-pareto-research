# Adaptive benchmarking

This extension is planned. Put new sequential selection policies, their experiments and tests here. The proposed partially observable Markov decision process (POMDP) would choose which benchmark to acquire next when measurements are uncertain and the acquisition budget is limited.

The thesis provides plain and guarded successive halving as comparison policies. Their existing drivers and recorded observation pools support offline replay. Evaluate a new policy on the same observations and objective as its comparator, and report the cost of acquiring probes separately from the number of full-budget candidates selected. [Profiler versus grid](../../experiments/run_profiler_vs_grid.py) · [Guarded profiler](../../benchmarking/profiling/guarded_sha/) · [Guarded campaign results](../../results/guarded_sha_local_vol_gcp/) · [Selection design](../../docs/design.md#selection-and-optimization-design)

"""Affine runtime baseline for one historical local-volatility MC+AD cell.

Dissertation Section 6.13, Figure 6.2 (fig:pareto-runtime-cost), experiment
sha_cloud_profiler_v4, commit 13789b8. Reuses the tracked results/benchmarks.db,
EuropeanLocalVolConfig, and the dissertation's historical continuous cost model.
No benchmarks are launched and the database is opened read-only.

Run from any directory (Python 3.10+, no third-party dependencies required):
    python3 experiments/run_runtime_surrogate.py
    python3 experiments/run_runtime_surrogate.py --probes 1000 10000 --target 50000

The 1k observation is a SHA probe; 10k/50k are lower-fidelity reference-grid
cells. Stored means follow BenchmarkRunner/BenchmarkResult arithmetic-mean
aggregation after warmup. Repetition counts are not stored in this database.
Identical SHA observation/elimination records are counted only once.
"""

import argparse
import json
import math
from pathlib import Path
import sqlite3
from statistics import fmean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarking.cloud.pricing import KNOWN_RATES, compute_cost_per_run
from benchmarking.core.config import EuropeanLocalVolConfig

PROBES = (1_000, 10_000, 50_000)
TARGET = 100_000
INSTANCE = "n2-standard-4"
HOURLY_RATE = KNOWN_RATES[INSTANCE]  # Historical $0.19410/hour; no live lookup.


def measurement(conn, paths):
    """Read one exact cell, rejecting conflicting records or workload changes."""
    rows = conn.execute(
        """SELECT DISTINCT mean_runtime_ms, std_runtime_ms, cost_per_run,
                           config_json, experiment_type
           FROM runs
           WHERE experiment_id = 'sha_cloud_profiler_v4'
             AND git_commit_hash = '13789b8' AND status = 'completed'
             AND workload_type = 'european_local_vol'
             AND engine = 'jax' AND ad_mode = 'reverse'
             AND instance_type = ? AND region = 'europe-west1'
             AND zone = 'europe-west1-b' AND M = ? AND N = 252
             AND experiment_type IN ('sha_probe', 'grid_search_full')""",
        (INSTANCE, paths),
    ).fetchall()
    if not rows:
        return None
    if len(rows) != 1:
        raise ValueError(f"Ambiguous measurements at M={paths:,}; refusing to mix runs.")
    row = rows[0]
    config = json.loads(row["config_json"])
    config.pop("config_hash", None)
    if config != EuropeanLocalVolConfig(M=paths).to_dict():
        raise ValueError(f"Workload parameters differ from the selected experiment at M={paths:,}.")
    runtime = row["mean_runtime_ms"]
    cost = row["cost_per_run"]
    if runtime is None or not math.isfinite(runtime) or runtime <= 0:
        raise ValueError(f"Invalid runtime at M={paths:,}.")
    if cost is None or not math.isclose(
        cost, compute_cost_per_run(runtime, HOURLY_RATE), rel_tol=1e-9, abs_tol=1e-15
    ):
        raise ValueError(f"Stored cost disagrees with the historical hourly rate at M={paths:,}.")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probes", nargs="+", type=int, default=PROBES)
    parser.add_argument("--target", type=int, default=TARGET)
    parser.add_argument("--db", type=Path, default=ROOT / "results/benchmarks.db")
    args = parser.parse_args()
    probes = sorted(set(args.probes))
    if args.target <= 0 or any(m <= 0 or m >= args.target for m in probes):
        parser.error("Every probe must satisfy 0 < M_i < target; target must be positive.")
    if len(probes) < 2:
        parser.error("Insufficient probe path counts: affine fitting needs at least two distinct M_i.")

    print("Dissertation: Section 6.13, Figure 6.2 (fig:pareto-runtime-cost)")
    print("Experiment: sha_cloud_profiler_v4, commit 13789b8")
    print("Configuration: JAX/XLA CPU, float64, reverse AD; n2-standard-4, europe-west1-b")
    print("Workload: European local-volatility call; log-Euler, sigma = sigma_min + softplus(a0+a1*x+a2*x^2+b1*t), x=log(S/S0)")
    print("Required outputs: price, Delta, d_a0, d_a1, d_a2, d_b1, d_sigma_min")
    print("Parameters:", json.dumps(EuropeanLocalVolConfig(M=args.target).to_dict(), sort_keys=True))
    print(f"Historical hourly rate: ${HOURLY_RATE:.5f}/hour (benchmarking/cloud/pricing.py)")
    print(f"Data: {args.db.resolve()}; warm arithmetic-mean runtimes (stored ms converted to s)")

    # Read-only mode also prevents silently creating a database when it is missing.
    conn = sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        times = []
        missing = []
        for m in probes:
            row = measurement(conn, m)
            if row is None:
                missing.append(m)
                print(f"Probe M={m:,}: no measurement")
                continue
            seconds = row["mean_runtime_ms"] / 1000.0
            times.append(seconds)
            print(f"Probe M={m:,}: {seconds:.9f} s ({row['experiment_type']})")
        if missing:
            raise ValueError(f"Insufficient measurements for the requested probes; missing M={missing}. No fit performed.")

        # Ordinary least squares with an intercept, equal weight per stored mean:
        # beta = sum((M-Mbar)*(T-Tbar)) / sum((M-Mbar)^2); alpha = Tbar-beta*Mbar.
        m_bar, t_bar = fmean(probes), fmean(times)
        beta = sum((m - m_bar) * (t - t_bar) for m, t in zip(probes, times)) / sum(
            (m - m_bar) ** 2 for m in probes
        )
        alpha = t_bar - beta * m_bar
        predicted = alpha + beta * args.target
        print(f"alpha_c = {alpha:.12g} s; beta_c = {beta:.12g} s/path")
        print(f"Target M* = {args.target:,} (excluded from fitting)")
        if not math.isfinite(predicted) or predicted <= 0:
            raise ValueError("Affine extrapolation is nonpositive or nonfinite; no physical cost prediction.")
        predicted_cost = compute_cost_per_run(predicted * 1000.0, HOURLY_RATE)
        print(f"Predicted runtime: {predicted:.9f} s")
        print(f"Predicted execution cost: ${predicted_cost:.12g}")
        print("Execution charge = p_c*T/3600; excludes total benchmarking expenditure and overheads.")

        # Only now read the held-out full-scale measurement.
        observed = measurement(conn, args.target)
        if observed is None:
            print("No observed target measurement; validation unavailable.")
            return
        observed_time = observed["mean_runtime_ms"] / 1000.0
        observed_cost = observed["cost_per_run"]
        print(f"Observed runtime: {observed_time:.9f} s; observed execution cost: ${observed_cost:.12g}")
        print(f"Absolute runtime error: {abs(predicted - observed_time):.9f} s")
        print(f"Relative runtime error: {abs(predicted - observed_time) / observed_time:.6%}")
        print(f"Absolute cost error: ${abs(predicted_cost - observed_cost):.12g}")
        print(f"Relative cost error: {abs(predicted_cost - observed_cost) / observed_cost:.6%}")
    finally:
        conn.close()


if __name__ == "__main__":
    try:
        main()
    except (OSError, sqlite3.Error, ValueError) as exc:
        sys.exit(f"Runtime surrogate: {exc}")

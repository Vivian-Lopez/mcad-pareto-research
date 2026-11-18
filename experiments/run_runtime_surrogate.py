"""Compare five runtime/memory surrogates for one historical MC+AD cell.

Dissertation Section 6.13, Figure 6.2 (fig:pareto-runtime-cost), experiment
sha_cloud_profiler_v4, commit 13789b8. Reuses the tracked results/benchmarks.db,
EuropeanLocalVolConfig, and the dissertation's historical continuous cost model.
No benchmarks are launched and the database is opened read-only.

Requires NumPy and Matplotlib: python3 -m pip install numpy matplotlib
Run from the repository root:
    python3 experiments/run_runtime_surrogate.py
    python3 experiments/run_runtime_surrogate.py --probes 1000 10000 --target 50000

The 1k observation is a SHA probe; 10k/50k are lower-fidelity reference-grid
cells. Stored means follow BenchmarkRunner/BenchmarkResult arithmetic-mean
aggregation after warmup. Repetition counts are not stored in this database.
Identical SHA observation/elimination records are counted only once.

All settings below are declared without target measurements. Piecewise uses a
fixed median-probe knot (three points give a saturated, unreliable fit). Power
law minimises squared log errors, without a lognormal mean correction. The GP
uses the probe mean/std for output normalisation, max probe M for input scaling,
and a fixed unit-amplitude RBF kernel with length scale 1 and noise SD 0.1 in
normalised output units. No hyperparameters are optimised. Its mean +/- 1.96 SD
is a conditional latent-function interval, not calibrated extrapolation coverage.
GP equations: https://gaussianprocess.org/gpml/chapters/RW2.pdf, Algorithm 2.1.
Models: b*M; a+b*M; a*M**b; a+b*M+d*max(M-k, 0); Gaussian process.

memory_peak_mb is sampled RSS growth above the post-warmup baseline, not total
process peak memory. Zero also denotes unavailable monitoring in BenchmarkRunner;
exclude nonpositive/missing memory readings rather than inventing replacements.
"""

import argparse
import json
import math
from pathlib import Path
import sqlite3
import sys
from line_profiler import profile

try:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as exc:
    sys.exit(f"{exc}. Install dependencies: python3 -m pip install numpy matplotlib")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarking.cloud.pricing import KNOWN_RATES, compute_cost_per_run
from benchmarking.core.config import EuropeanLocalVolConfig

PROBES = (1_000, 10_000, 50_000)
TARGET = 100_000
INSTANCE = "n2-standard-4"
HOURLY_RATE = KNOWN_RATES[INSTANCE]  # Historical $0.19410/hour; no live lookup.
MODELS = ("Origin", "Affine", "Power law", "Piecewise", "GP")


def measurement(conn, paths):
    """Read one exact cell, rejecting conflicting records or workload changes."""
    rows = conn.execute(
        """SELECT DISTINCT mean_runtime_ms, std_runtime_ms, cost_per_run,
                           config_json, experiment_type, memory_peak_mb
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

@profile
def fit_model(name, paths, values):
    """Return predict(M) -> (mean, optional SD), plus fit details; probes only."""
    if len(paths) < 2:
        raise ValueError("needs at least two usable probe counts")
    scale = float(max(paths))
    x, y = np.asarray(paths, dtype=float) / scale, np.asarray(values, dtype=float)
    if name == "Power law":
        if np.any(y <= 0):
            raise ValueError("log-space fitting needs positive observations")
        log_a, b = np.linalg.lstsq(
            np.column_stack((np.ones(len(x)), np.log(x))), np.log(y), rcond=None
        )[0]
        a = np.exp(log_a) / scale**b
        detail = f"a={a:.9g}, b={b:.9g}; log-space least squares"
        if len(x) == 2:
            detail += "; SATURATED: no residual degrees of freedom, exploratory only"
        return lambda m: (a * np.asarray(m, dtype=float)**b, None), detail
    if name == "GP":
        center = float(y.mean())
        spread = float(y.std()) or max(abs(center) * 0.1, 1e-12)
        kernel = lambda u, v: np.exp(-0.5 * (u[:, None] - v[None, :])**2)
        chol = np.linalg.cholesky(kernel(x, x) + (0.1**2 + 1e-10) * np.eye(len(x)))
        weights = np.linalg.solve(chol.T, np.linalg.solve(chol, (y - center) / spread))

        def predict(m):
            cross = kernel(np.asarray(m, dtype=float) / scale, x)
            projected = np.linalg.solve(chol, cross.T)
            mean = center + spread * (cross @ weights)
            sd = spread * np.sqrt(np.maximum(1 - np.sum(projected**2, axis=0), 0))
            return mean, sd

        return predict, f"fixed RBF: length={scale:g} paths, signal SD={spread:.9g}, noise SD={0.1*spread:.9g}; uncertainty weak with {len(x)} probes"
    if name == "Origin":
        design = lambda z: z[:, None]
    elif name == "Affine":
        design = lambda z: np.column_stack((np.ones(len(z)), z))
    else:
        if len(x) < 3:
            raise ValueError("needs at least three usable probes for a fixed-knot fit")
        knot = float(np.median(x))
        design = lambda z: np.column_stack((np.ones(len(z)), z, np.maximum(z - knot, 0)))
    matrix = design(x)
    coefficients, _, rank, _ = np.linalg.lstsq(matrix, y, rcond=None)
    if rank < matrix.shape[1]:
        raise ValueError("probe design is rank deficient")
    physical = coefficients.copy()
    if name == "Origin":
        physical /= scale
    else:
        physical[1:] /= scale
    parameter_names = {"Origin": "b", "Affine": "a,b", "Piecewise": "a,b,d"}
    detail = f"{parameter_names[name]}={physical.tolist()}"
    if name == "Piecewise":
        detail += f"; fixed k={knot*scale:g} paths"
    if len(x) == matrix.shape[1]:
        detail += "; SATURATED: no residual degrees of freedom, exploratory only"
    return lambda m: (design(np.asarray(m, dtype=float) / scale) @ coefficients, None), detail


def usable(value):
    return value is not None and math.isfinite(value) and value > 0


def report(name, predicted, observed, sd=None):
    error = "n/a" if not usable(observed) else f"{abs(predicted-observed):.9g} / {abs(predicted-observed)/observed:.4%}"
    interval = "" if sd is None else f"; GP conditional 95% [{predicted-1.96*sd:.9g}, {predicted+1.96*sd:.9g}]"
    validity = "" if usable(predicted) else "; INVALID physical prediction"
    print(f"  {name:<10} predicted={predicted:.9g}; abs/relative error={error}{interval}{validity}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probes", nargs="+", type=int, default=PROBES)
    parser.add_argument("--target", type=int, default=TARGET)
    parser.add_argument("--db", type=Path, default=ROOT / "results/benchmarks.db")
    parser.add_argument("--plot", type=Path, default=ROOT / "results/runtime_surrogate_comparison.png")
    args = parser.parse_args()
    probes = sorted(set(args.probes))
    if args.target <= 0 or any(m <= 0 or m >= args.target for m in probes):
        parser.error("Every probe must satisfy 0 < M_i < target; target must be positive.")
    if len(probes) < 2:
        parser.error("Insufficient probe path counts: need at least two distinct M_i.")

    print("Dissertation: Section 6.13, Figure 6.2 (fig:pareto-runtime-cost)")
    print("Experiment: sha_cloud_profiler_v4, commit 13789b8")
    print("Configuration: JAX/XLA CPU, float64, reverse AD; n2-standard-4, europe-west1-b")
    print("Workload: European local-volatility call; log-Euler, sigma = sigma_min + softplus(a0+a1*x+a2*x^2+b1*t), x=log(S/S0)")
    print("Required outputs: price, Delta, d_a0, d_a1, d_a2, d_b1, d_sigma_min")
    print("Parameters:", json.dumps(EuropeanLocalVolConfig(M=args.target).to_dict(), sort_keys=True))
    print(f"Historical hourly rate: ${HOURLY_RATE:.5f}/hour (benchmarking/cloud/pricing.py)")
    print(f"Data: {args.db.resolve()}; warm arithmetic-mean runtimes (stored ms converted to s)")
    print(f"Target M*={args.target:,}; models/settings use only probes M < M*.")
    print("Memory metric: sampled RSS growth in MiB, not total peak; ambiguous zeros excluded.")
    print("GP: fixed RBF, length=max(probe M), signal SD=probe SD, noise SD=0.1*signal SD; no optimisation.")
    print("GP intervals condition on these assumptions; sparse probes cannot establish reliable coverage.")

    # Read-only mode also prevents silently creating a database when it is missing.
    conn = sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = []
        for m in probes:
            row = measurement(conn, m)
            if row is None:
                raise ValueError(f"Insufficient measurements: requested probe M={m:,} is missing. No fit performed.")
            rows.append(row)
            print(f"Probe M={m:,}: {row['mean_runtime_ms']/1000:.9f} s; RSS growth={row['memory_peak_mb']} MiB ({row['experiment_type']})")

        # Fit EVERY model before retrieving any target-scale observation.
        fitted = {}
        for metric, field, factor in (("Runtime", "mean_runtime_ms", 0.001), ("Memory", "memory_peak_mb", 1)):
            selected = [(m, row[field]*factor) for m, row in zip(probes, rows) if usable(row[field])]
            m = np.array([p[0] for p in selected], dtype=float)
            y = np.array([p[1] for p in selected], dtype=float)
            models = {}
            print(f"\n{metric}: {len(y)} usable probe means (equal weights); {len(rows)-len(y)} excluded")
            for name in MODELS:
                try:
                    predictor, detail = fit_model(name, m, y)
                    models[name] = predictor
                    print(f"  {name}: {detail}")
                except (ValueError, np.linalg.LinAlgError) as exc:
                    print(f"  {name}: UNAVAILABLE: {exc}")
            if len(y) <= 3:
                print("  Sparse probes: extrapolation reliability cannot be established from this fit.")
            fitted[metric] = (m, y, models)

        # Held-out values are used only for reporting errors and plotting markers.
        observed = measurement(conn, args.target)
    finally:
        conn.close()

    time_observed = observed["mean_runtime_ms"]/1000 if observed else None
    cost_observed = observed["cost_per_run"] if observed else None
    memory_observed = observed["memory_peak_mb"] if observed and usable(observed["memory_peak_mb"]) else None
    print("\nExecution cost = hourly rate * runtime / 3600; no separate cost fit; excludes benchmarking overheads.")
    grid = np.unique(np.r_[np.linspace(min(probes), args.target, 400), probes, args.target])
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), layout="constrained")
    panels = (("Runtime", "Runtime (s)", 1, time_observed),
              ("Runtime", "Execution cost (USD)", HOURLY_RATE/3600, cost_observed),
              ("Memory", "Sampled RSS growth (MiB)", 1, memory_observed))
    for ax, (metric, label, factor, actual) in zip(axes, panels):
        m, y, models = fitted[metric]
        print(f"\n{label}: held-out observed={actual if actual is not None else 'unavailable'}")
        ax.scatter(m, y*factor, color="black", s=35, zorder=5, label="Training probes")
        if actual is not None:
            ax.scatter([args.target], [actual], marker="*", color="red", s=150, zorder=6, label="Held-out target")
        for index, name in enumerate(MODELS):
            if name not in models:
                continue
            mean, sd = models[name](grid)
            target_mean, target_sd = models[name](np.array([args.target], dtype=float))
            pred = float(target_mean[0]) * factor
            uncertainty = None if target_sd is None else float(target_sd[0]) * factor
            if metric == "Runtime" and factor != 1 and not usable(pred):
                print(f"  {name}: cost unavailable because runtime prediction is invalid")
            else:
                report(name, pred, actual, uncertainty)
            curve_label = name + (" (exploratory)" if name == "Piecewise" and len(m) == 3 else "")
            ax.plot(grid, mean*factor, color=f"C{index}", label=curve_label)
            ax.scatter([args.target], [pred], color=f"C{index}", marker="x", zorder=5)
            if sd is not None:
                ax.fill_between(grid, (mean-1.96*sd)*factor, (mean+1.96*sd)*factor,
                                color=f"C{index}", alpha=0.15, label="GP conditional 95%")
        ax.axvline(max(probes), color="gray", linestyle=":", label="Largest requested probe")
        ax.set(xlabel="Monte Carlo paths M", ylabel=label)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
    fig.suptitle(f"Local-volatility MC + reverse AD | JAX / {INSTANCE} | N=252 | target M={args.target:,}\n"
                 "Fixed probe-only settings; memory is sampled RSS growth; GP bands are assumption-dependent")
    args.plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.plot, dpi=170)
    plt.close(fig)
    print(f"\nPlot: {args.plot.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, sqlite3.Error, ValueError) as exc:
        sys.exit(f"Runtime surrogate: {exc}")

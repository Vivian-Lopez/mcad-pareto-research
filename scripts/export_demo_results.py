"""Export an allowlisted, reproducible portfolio snapshot; Python stdlib only.

Reads SQLite in read-only mode. Never imports the benchmark engines or API.
Run from any directory. --check verifies the committed snapshot against the DB.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = {
    "european_scalability": ("European engine scaling", "NumPy, C++ and JAX, without AD, on the same recorded local environment."),
    "european_ad_analysis": ("European automatic differentiation", "JAX no-AD, forward and reverse modes across path counts."),
    "lv_engine_scalability": ("Local volatility engine scaling", "252 time steps; NumPy, C++ and JAX. Rust local-volatility rows are excluded pending price validation."),
    "lv_ad_m_scaling": ("Local volatility: AD vs paths", "Scalar option price differentiated through 252 time steps. Recorded overhead uses each run's independently timed no-AD baseline."),
    "lv_ad_n_scaling": ("Local volatility: AD vs time steps", "JAX differentiation as the number of time steps changes, at a fixed recorded path count."),
    "cloud_grid": ("Cloud runtime and cost", "sha_cloud_profiler_v4 full-grid reference: JAX forward/reverse AD on six GCP machines. Stored cost is an estimate from historical rates and measured runtime, not a bill or current quote."),
}
CONFIG_KEYS = {"S0", "K", "r", "sigma", "T", "M", "N", "sigma_min", "theta", "option_type", "seed", "workload_type"}
# The report's priced subset; rates are the project's recorded May 2026
# fallbacks in benchmarking/cloud/pricing.py. Other machines contain proxies.
HISTORICAL_RATES = {"n2-standard-4": 0.19410, "t2d-standard-4": 0.17008}
FIELDS = """id workload_type engine ad_mode status result_value mean_runtime_ms
std_runtime_ms throughput_paths_per_sec ad_overhead_ratio created_at started_at
completed_at experiment_id experiment_type instance_type num_threads cpu_model
cpu_architecture cpu_count memory_gb python_version numpy_version jax_version
cloud_provider region cost_per_run analytical_price analytical_delta
analytical_vega analytical_rho baseline_mean_ms""".split()


def snapshot(db: Path) -> dict:
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM runs ORDER BY created_at DESC, id").fetchall()
    runs = []
    for row in rows:
        group = row["experiment_type"]
        if row["experiment_id"] == "sha_cloud_profiler_v4" and group == "grid_search_full":
            group = "cloud_grid"
        if group not in EXPERIMENTS or row["status"] != "completed":
            continue
        if row["engine"] not in {"cpu", "cpp", "jax"}:
            continue
        if row["mean_runtime_ms"] is None or not math.isfinite(row["mean_runtime_ms"]) or row["mean_runtime_ms"] <= 0:
            continue
        run = {key: row[key] for key in FIELDS}
        rate = HISTORICAL_RATES.get(row["instance_type"]) if group == "cloud_grid" else None
        priced = rate is not None and row["cost_per_run"] is not None and math.isclose(
            row["cost_per_run"], row["mean_runtime_ms"] / 3_600_000 * rate, rel_tol=1e-8
        )
        run["historical_hourly_rate_usd"] = rate if priced else None
        run["cost_basis"] = "historical_rate" if priced else "unverified_pricing_omitted" if row["cost_per_run"] is not None else "not_recorded"
        if not priced:
            run["cost_per_run"] = None
        run["config"] = {k: v for k, v in json.loads(row["config_json"]).items() if k in CONFIG_KEYS}
        greeks = json.loads(row["greeks_json"]) if row["greeks_json"] else {}
        for name in ("delta", "vega", "rho"):
            if row[f"greek_{name}"] is not None:
                greeks[name] = row[f"greek_{name}"]
        run["greeks"] = greeks or None
        run["error_message"] = None
        run["demo_experiment"] = group
        runs.append(run)
    if not runs or any(not any(r["demo_experiment"] == key for r in runs) for key in EXPERIMENTS):
        raise ValueError("The source database is missing a selected experiment")
    digest = hashlib.sha256(json.dumps(runs, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return {
        "schema_version": 1,
        "source": "results/benchmarks.db",
        "selection_sha256": digest,
        "date_range": [min(r["created_at"] for r in runs), max(r["created_at"] for r in runs)],
        "notes": [
            "Historical measurements only. No benchmark executes in this demo.",
            "Each row retains its SQLite run ID and original measurements. Null means unavailable.",
            "Only selected completed experiments and explicitly allowlisted fields are published.",
            "No CUDA or validated Rust measurements are included in this snapshot.",
            "Cloud cost estimates exclude startup, idle time, probes and orchestration.",
            "Cost values are published only for n2-standard-4 and t2d-standard-4, matching the report's priced subset and historical rates in benchmarking/cloud/pricing.py. Unverified proxy costs for other machines are omitted; runtime measurements are retained.",
        ],
        "experiments": {key: {"label": label, "description": desc} for key, (label, desc) in EXPERIMENTS.items()},
        "runs": runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=ROOT / "results/benchmarks.db")
    parser.add_argument("--output", type=Path, default=ROOT / "frontend/public/demo/benchmarks.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = snapshot(args.db)
    encoded = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if args.check:
        if args.output.read_text() != encoded:
            raise SystemExit("Snapshot differs from source. Run scripts/export_demo_results.py to refresh.")
        print(f"Verified {len(data['runs'])} original SQLite rows, selection and allowlisted fields.")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
        print(f"Exported {len(data['runs'])} measured runs ({len(encoded):,} bytes) to {args.output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

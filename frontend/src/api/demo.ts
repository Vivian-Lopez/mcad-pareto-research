import type { RunStatus, BenchmarkMatrix } from "./client";

export interface DemoRun extends RunStatus {
    demo_experiment: string;
    experiment_id: string;
    experiment_type: string;
    instance_type: string | null;
    num_threads: number | null;
    cpu_model: string | null;
    cpu_architecture: string | null;
    cpu_count: number | null;
    memory_gb: number | null;
    python_version: string | null;
    numpy_version: string | null;
    jax_version: string | null;
    region: string | null;
    cost_per_run: number | null;
    cost_basis: "historical_rate" | "unverified_pricing_omitted" | "not_recorded";
    historical_hourly_rate_usd: number | null;
    analytical_price: number | null;
    baseline_mean_ms: number | null;
}

export interface DemoDataset {
    schema_version: number;
    source: string;
    selection_sha256: string;
    date_range: string[];
    notes: string[];
    experiments: Record<string, { label: string; description: string }>;
    runs: DemoRun[];
}

let pending: Promise<DemoDataset> | undefined;
export function fetchDemoDataset(): Promise<DemoDataset> {
    if (!pending) {
        pending = fetch(`${import.meta.env.BASE_URL}demo/benchmarks.json`)
            .then(async (response) => {
                if (!response.ok) throw new Error("Could not load recorded experiments. Please retry.");
                const data: DemoDataset = await response.json();
                if (data.schema_version !== 1 || !Array.isArray(data.runs) || !data.runs.length)
                    throw new Error("The recorded experiment snapshot is unavailable.");
                return data;
            }).catch((error) => { pending = undefined; throw error; });
    }
    return pending;
}

// Full model settings, seed, experiment and environment stay separate. Only M varies.
export function settingsKey(run: DemoRun): string {
    return JSON.stringify(Object.entries(run.config).filter(([key]) => key !== "M").sort(([a], [b]) => a.localeCompare(b)));
}
export function environmentKey(run: DemoRun): string {
    return JSON.stringify([run.instance_type, run.cpu_model, run.cpu_architecture, run.cpu_count,
        run.memory_gb, run.num_threads, run.python_version, run.numpy_version, run.jax_version, run.region]);
}
export function environmentLabel(run: DemoRun): string {
    return run.instance_type ?? `Local CPU · ${run.cpu_count ?? "unknown"} logical CPUs`;
}

export function buildDemoMatrix(runs: DemoRun[], baseline: string): BenchmarkMatrix {
    const paths = [...new Set(runs.map(r => Number(r.config.M)))].sort((a, b) => a - b);
    const rowKeys = [...new Set(runs.map(r => `${r.engine}/${r.ad_mode}`))];
    return {
        workload: runs[0]?.workload_type ?? "",
        baseline,
        columns: paths.map(M => ({ col_key: String(M), ad_mode: "all", config: { M } })),
        rows: rowKeys.map(key => {
            const [engine, ad_mode] = key.split("/");
            return { engine, ad_mode, cells: paths.map(M => {
                const matches = runs.filter(r => r.engine === engine && r.ad_mode === ad_mode && Number(r.config.M) === M);
                if (!matches.length) return null;
                const mean = (field: keyof DemoRun) => {
                    const values = matches.map(r => r[field]).filter((v): v is number => typeof v === "number");
                    return values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;
                };
                return { mean_runtime_ms: mean("mean_runtime_ms"), std_runtime_ms: mean("std_runtime_ms"),
                    variance_runtime_ms: null, throughput_paths_per_sec: mean("throughput_paths_per_sec"),
                    result_value: mean("result_value"), ad_overhead_ratio: mean("ad_overhead_ratio"),
                    memory_mb: null, run_count: matches.length };
            }) };
        }),
    };
}

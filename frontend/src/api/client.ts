import axios from "axios";
import { IS_DEMO } from "../config";
import { fetchDemoDataset, buildDemoMatrix, settingsKey, environmentKey } from "./demo";

const client = /* @__PURE__ */ axios.create({
    baseURL: "/api",
    headers: { "Content-Type": "application/json" },
    timeout: 120_000, // runs can take a while
});

export interface SimulationRequest {
    workload_type: string;
    engine: string;
    ad_mode: string;
    config: Record<string, number | string>;
}

export interface RunStatus {
    id: string;
    status: "pending" | "running" | "completed" | "failed";
    workload_type: string;
    engine: string;
    ad_mode: string;
    config: Record<string, unknown>;
    result_value: number | null;
    mean_runtime_ms: number | null;
    std_runtime_ms: number | null;
    throughput_paths_per_sec: number | null;
    ad_overhead_ratio: number | null;
    greeks: Record<string, number> | null;
    error_message: string | null;
    created_at: string;
    started_at: string | null;
    completed_at: string | null;
}

export interface WorkloadInfo {
    label: string;
    workload_type: string;
    schema: SchemaField[];
}

export interface SchemaField {
    key: string;
    label: string;
    type: "number" | "integer" | "select";
    default: number | string;
    min?: number;
    max?: number;
    options?: string[];
}

export interface EngineInfo {
    name: string;
    supported_workloads: string[];
    supported_ad_modes: string[];
}

export async function fetchWorkloads(): Promise<Record<string, WorkloadInfo>> {
    if (IS_DEMO) {
        const { runs } = await fetchDemoDataset();
        return Object.fromEntries([...new Set(runs.map(r => r.workload_type))].map(workload_type =>
            [workload_type, { label: workload_type.replace(/_/g, " "), workload_type, schema: [] }]));
    }
    const res = await client.get<Record<string, WorkloadInfo>>("/workloads");
    return res.data;
}

export async function fetchEngines(): Promise<Record<string, EngineInfo>> {
    if (IS_DEMO) {
        const { runs } = await fetchDemoDataset();
        return Object.fromEntries([...new Set(runs.map(r => r.engine))].map(name => [name, {
            name, supported_workloads: [...new Set(runs.filter(r => r.engine === name).map(r => r.workload_type))],
            supported_ad_modes: [...new Set(runs.filter(r => r.engine === name).map(r => r.ad_mode))],
        }]));
    }
    const res = await client.get<Record<string, EngineInfo>>("/engines");
    return res.data;
}

export async function submitRun(
    payload: SimulationRequest
): Promise<{ id: string; status: string }> {
    if (IS_DEMO) throw new Error("This demo explores historical measurements. Live execution is available in local API mode.");
    const res = await client.post<{ id: string; status: string }>("/runs", payload);
    return res.data;
}

export async function pollRun(runId: string): Promise<RunStatus> {
    if (IS_DEMO) {
        const run = (await fetchDemoDataset()).runs.find(r => r.id === runId);
        if (!run) throw new Error("Recorded run not found.");
        return run;
    }
    const res = await client.get<RunStatus>(`/runs/${runId}`);
    return res.data;
}

export async function fetchRuns(
    limit = 50,
    filters?: { workload_type?: string; engine?: string; status?: string }
): Promise<RunStatus[]> {
    if (IS_DEMO) return (await fetchDemoDataset()).runs.filter(r =>
        (!filters?.workload_type || r.workload_type === filters.workload_type) &&
        (!filters?.engine || r.engine === filters.engine) &&
        (!filters?.status || r.status === filters.status)).slice(0, limit);
    const params = new URLSearchParams({ limit: String(limit) });
    if (filters?.workload_type) params.set("workload", filters.workload_type);
    if (filters?.engine) params.set("engine", filters.engine);
    if (filters?.status) params.set("status", filters.status);
    const res = await client.get<RunStatus[]>(`/runs?${params}`);
    return res.data;
}

export interface SummaryResponse {
    total: number;
    completed: number;
    pending: number;
    failed: number;
    fastest_ms: number | null;
    by_workload: Record<string, number>;
    by_engine: Record<string, number>;
}

export async function fetchSummary(): Promise<SummaryResponse> {
    if (IS_DEMO) {
        const { runs } = await fetchDemoDataset();
        const countBy = (key: "engine" | "workload_type") => runs.reduce<Record<string, number>>((counts, run) => {
            counts[run[key]] = (counts[run[key]] ?? 0) + 1;
            return counts;
        }, {});
        return { total: runs.length, completed: runs.length, pending: 0, failed: 0,
            fastest_ms: Math.min(...runs.map(r => r.mean_runtime_ms!)),
            by_engine: countBy("engine"), by_workload: countBy("workload_type") };
    }
    const res = await client.get<SummaryResponse>("/summary");
    return res.data;
}

export interface Capabilities {
    cpu: boolean;
    jax: boolean;
    cpp: boolean;
    cuda: boolean;
}

export async function fetchCapabilities(): Promise<Capabilities> {
    if (IS_DEMO) {
        const { runs } = await fetchDemoDataset();
        return { cpu: runs.some(r => r.engine === "cpu"), jax: runs.some(r => r.engine === "jax"),
            cpp: runs.some(r => r.engine === "cpp"), cuda: false };
    }
    const res = await client.get<Capabilities>("/capabilities");
    return res.data;
}

/**
 * Submit one run per engine for the same workload+config+ad_mode.
 * Returns a map of engine → run id.
 */
export async function submitRunsForEngines(
    engines: string[],
    base: Omit<SimulationRequest, "engine">
): Promise<Record<string, string>> {
    const results = await Promise.all(
        engines.map(async (engine) => {
            const res = await submitRun({ ...base, engine });
            return [engine, res.id] as const;
        })
    );
    return Object.fromEntries(results);
}

// ── Benchmark matrix ──────────────────────────────────────────────────────

export interface MatrixCell {
    mean_runtime_ms: number | null;
    std_runtime_ms: number | null;
    variance_runtime_ms: number | null;
    throughput_paths_per_sec: number | null;
    result_value: number | null;
    ad_overhead_ratio: number | null;
    memory_mb: null;
    run_count: number;
}

export interface MatrixColumn {
    col_key: string;
    ad_mode: string;
    config: Record<string, number | string>;
}

export interface MatrixRow {
    engine: string;
    ad_mode: string;
    cells: (MatrixCell | null)[];
}

export interface BenchmarkMatrix {
    workload: string;
    baseline: string;
    columns: MatrixColumn[];
    rows: MatrixRow[];
}

export async function fetchCompareMatrix(params: {
    workload: string;
    engines?: string[];
    baseline?: string;
}): Promise<BenchmarkMatrix> {
    if (IS_DEMO) {
        const matches = (await fetchDemoDataset()).runs.filter(r => r.workload_type === params.workload);
        const first = matches[0];
        const runs = first ? matches.filter(r => r.demo_experiment === first.demo_experiment &&
            settingsKey(r) === settingsKey(first) && environmentKey(r) === environmentKey(first) &&
            (!params.engines?.length || params.engines.includes(r.engine))) : [];
        return buildDemoMatrix(runs, params.baseline ?? "cpu/none");
    }
    const query = new URLSearchParams({ workload: params.workload });
    if (params.engines?.length) query.set("engines", params.engines.join(","));
    if (params.baseline) query.set("baseline", params.baseline);
    const res = await client.get<BenchmarkMatrix>(`/compare_matrix?${query}`);
    return res.data;
}

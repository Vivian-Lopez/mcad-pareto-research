import { useEffect, useState } from "react";
import {
    Alert, Box, Button, Card, CardContent, CircularProgress, Divider, Link,
    MenuItem, Stack, Tab, Table, TableBody, TableCell, TableHead, TablePagination,
    TableRow, Tabs, TextField, Typography,
} from "@mui/material";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { fetchDemoDataset, buildDemoMatrix, settingsKey, environmentKey, environmentLabel,
    type DemoDataset, type DemoRun } from "../api/demo";
import RunTable, { RunDetailDrawer } from "../components/RunTable";
import { MatrixTable } from "../components/MatrixTab";
import { fmtEngine, fmtMs, fmtOverhead, fmtPrice, fmtWorkload } from "../utils/format";
import { REPOSITORY_URL, REPORT_URL } from "../config";

const unique = <T,>(values: T[]) => [...new Set(values)];
const choice = (values: string[], selected: string) => values.includes(selected) ? selected : values[0] ?? "";
const usd = (value: number | null) => value == null ? "—" : `$${value.toExponential(3)}`;
const throughput = (value: number | null) => value == null ? "—" : value.toLocaleString(undefined, { maximumFractionDigits: 0 });

function SelectField({ label, value, options, onChange }: {
    label: string; value: string; options: [string, string][]; onChange: (value: string) => void;
}) {
    return <TextField select id={`demo-${label.toLowerCase().replace(/\W/g, "-")}`} label={label}
        InputLabelProps={{ shrink: true }}
        SelectProps={{ displayEmpty: true, SelectDisplayProps: { "aria-label": label, "aria-labelledby": undefined } }}
        value={value} onChange={e => onChange(e.target.value)} size="small" sx={{ minWidth: 160, flex: "1 1 180px" }}>
        {options.map(([key, text]) => <MenuItem key={key} value={key}>{text}</MenuItem>)}
    </TextField>;
}

function Overview({ data }: { data: DemoDataset }) {
    const ad = data.runs.filter(r => r.demo_experiment === "lv_ad_m_scaling" && r.config.M === 100000);
    const forward = ad.find(r => r.ad_mode === "forward");
    const reverse = ad.find(r => r.ad_mode === "reverse");
    return <Stack spacing={3}>
        <Card variant="outlined" sx={{ borderTop: 4, borderTopColor: "primary.main" }}>
            <CardContent sx={{ p: { xs: 2, md: 4 }, "&:last-child": { pb: { xs: 2, md: 4 } } }}>
                <Typography color="primary" variant="overline">MEng research · Interactive portfolio</Typography>
                <Typography component="h1" variant="h4" fontWeight={700} gutterBottom sx={{ maxWidth: 800 }}>
                    Monte Carlo pricing. Measured across engines, gradients and cloud machines.
                </Typography>
                <Typography sx={{ maxWidth: 850, mb: 2 }} color="text.secondary">
                    Pricing derivatives and computing their sensitivities can require millions of simulated paths.
                    This framework measures how execution engines, automatic differentiation (AD), and workload size
                    affect runtime and estimated compute cost, with repeatable experiments and numerical validation.
                </Typography>
                <Stack direction="row" gap={1.5} flexWrap="wrap">
                    <Button variant="contained" href="#compare">Compare execution engines</Button>
                    <Button variant="outlined" href="#analysis">Explore AD overhead</Button>
                    <Button href={REPOSITORY_URL} target="_blank" rel="noopener noreferrer">GitHub repository</Button>
                    <Button href={REPORT_URL} target="_blank" rel="noopener noreferrer">Read the thesis</Button>
                </Stack>
            </CardContent>
        </Card>
        <Box sx={{ display: "grid", gridTemplateColumns: { xs: "repeat(2, 1fr)", md: "repeat(4, 1fr)" }, gap: 2 }}>
            {[[data.runs.length, "recorded benchmark rows"], [Object.keys(data.experiments).length, "selected experiments"],
                [unique(data.runs.map(r => r.engine)).length, "CPU execution engines"],
                [unique(data.runs.map(r => r.instance_type).filter(Boolean)).length, "GCP machine types"]].map(([value, label]) =>
                <Card key={label} variant="outlined"><CardContent>
                    <Typography variant="h4" fontWeight={700}>{value}</Typography>
                    <Typography variant="body2" color="text.secondary">{label}</Typography>
                </CardContent></Card>)}
        </Box>
        <Card variant="outlined"><CardContent>
            <Typography component="h2" variant="h6" fontWeight={600} gutterBottom>Start with a research question: what does differentiation cost?</Typography>
            <Typography color="text.secondary" mb={2}>
                For this recorded local-volatility experiment at 100,000 paths and 252 time steps,
                JAX forward-mode overhead is {forward?.ad_overhead_ratio?.toFixed(2)}× and reverse-mode overhead
                is {reverse?.ad_overhead_ratio?.toFixed(2)}× against their independently timed no-AD baselines.
                These are measurements for this workload and environment.
            </Typography>
            <RuntimeChart runs={ad} metric="mean_runtime_ms" />
            <Box sx={{ overflowX: "auto" }}><RunTable runs={ad} variant="compact" /></Box>
            <Button href="#analysis">Explore path counts and differentiation modes</Button>
        </CardContent></Card>
        <Card variant="outlined"><CardContent>
            <Typography component="h2" variant="h6" fontWeight={600} gutterBottom>Engineering behind the measurements</Typography>
            <Typography color="text.secondary" mb={2}>
                A shared runner coordinates warmup, repeated timings, configuration fingerprints and environment metadata.
                NumPy, JAX/XLA and native C++/OpenMP implementations share option-pricing workloads. The wider research
                includes Rust/Rayon, Black–Scholes validation, runtime/cost Pareto analysis and guarded successive halving
                for configuration selection. The thesis describes the methodology and its limits.
            </Typography>
            <Stack direction="row" gap={1} flexWrap="wrap">
                <Button href="#simulate" variant="outlined">Explore recorded experiments</Button>
                <Button href="#history">Inspect individual measurements</Button>
            </Stack>
        </CardContent></Card>
        <Provenance data={data} />
    </Stack>;
}

type Metric = "mean_runtime_ms" | "throughput_paths_per_sec" | "cost_per_run";
const METRICS: Record<Metric, string> = {
    mean_runtime_ms: "Runtime (ms)", throughput_paths_per_sec: "Throughput (paths/s)", cost_per_run: "Estimated cost (USD/run)",
};
function RuntimeChart({ runs, metric }: { runs: DemoRun[]; metric: Metric }) {
    const machines = unique(runs.map(environmentKey)).length > 1;
    const points = runs.filter(r => r[metric] != null).map(r => ({
        label: `${machines ? `${r.instance_type} · ` : ""}${fmtEngine(r.engine)} / ${r.ad_mode}`,
        value: r[metric],
    }));
    if (!points.length) return <Alert severity="info">No recorded values for this metric.</Alert>;
    const height = Math.max(210, points.length * 38 + 35);
    return <Box role="img" aria-label={`${METRICS[metric]} comparison. Exact values are in the results table.`} sx={{ width: "100%", minWidth: 0 }}>
        <ResponsiveContainer width="100%" height={height}>
            <BarChart data={points} layout="vertical" margin={{ top: 8, right: 24, left: 8, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" horizontal={false} />
                <XAxis type="number" tick={{ fontSize: 12 }} tickFormatter={v => metric === "cost_per_run" ? Number(v).toExponential(1) : Number(v).toLocaleString()} />
                <YAxis type="category" dataKey="label" width={machines ? 210 : 118} tick={{ fontSize: 12 }} />
                <Tooltip formatter={v => [metric === "cost_per_run" ? usd(Number(v)) : Number(v).toLocaleString(), METRICS[metric]]} />
                <Bar dataKey="value" name={METRICS[metric]} fill="#1565c0" radius={[0, 3, 3, 0]} isAnimationActive={false} />
            </BarChart>
        </ResponsiveContainer>
    </Box>;
}

function ExperimentExplorer({ data, initialExperiment = "european_scalability", cloud = false }: {
    data: DemoDataset; initialExperiment?: string; cloud?: boolean;
}) {
    const [experimentState, setExperiment] = useState(initialExperiment);
    const experiment = cloud ? "cloud_grid" : experimentState;
    const [workloadState, setWorkload] = useState("");
    const [settingsState, setSettings] = useState("");
    const [environmentState, setEnvironment] = useState("");
    const [pathsState, setPaths] = useState("100000");
    const [engine, setEngine] = useState("");
    const [mode, setMode] = useState("");
    const [metric, setMetric] = useState<Metric>("mean_runtime_ms");
    const [tab, setTab] = useState(0);
    const [view, setView] = useState<"raw" | "speedup">("raw");
    const [baselineState, setBaseline] = useState("cpu/none");
    const [selected, setSelected] = useState<DemoRun | null>(null);
    const [column, setColumn] = useState(0);
    const experimentRuns = data.runs.filter(r => r.demo_experiment === experiment);
    const workloads = unique(experimentRuns.map(r => r.workload_type));
    const workload = choice(workloads, workloadState);
    const workloadRuns = experimentRuns.filter(r => r.workload_type === workload);
    const settings = unique(workloadRuns.map(settingsKey));
    const setting = choice(settings, settingsState);
    const configured = workloadRuns.filter(r => settingsKey(r) === setting);
    const environments = unique(configured.map(environmentKey));
    const environment = cloud ? "all" : choice(environments, environmentState);
    const environmentRuns = configured.filter(r => environment === "all" || environmentKey(r) === environment);
    const paths = unique(environmentRuns.map(r => String(r.config.M))).sort((a, b) => +a - +b);
    const path = choice(paths, pathsState);
    const engines = unique(environmentRuns.map(r => r.engine));
    const modes = unique(environmentRuns.map(r => r.ad_mode));
    const effectiveEngine = engines.includes(engine) ? engine : "";
    const effectiveMode = modes.includes(mode) ? mode : "";
    const filtered = environmentRuns.filter(r => (!effectiveEngine || r.engine === effectiveEngine) && (!effectiveMode || r.ad_mode === effectiveMode));
    const current = filtered.filter(r => String(r.config.M) === path && (metric !== "cost_per_run" || r.cost_per_run != null)).sort((a, b) => {
        const av = a[metric], bv = b[metric];
        if (av == null) return 1;
        if (bv == null) return -1;
        return metric === "throughput_paths_per_sec" ? bv - av : av - bv;
    });
    const baselines = unique(filtered.map(r => `${r.engine}/${r.ad_mode}`));
    const baseline = choice(baselines, baselineState);
    const matrix = buildDemoMatrix(filtered, baseline);
    const activeColumn = Math.min(column, Math.max(0, matrix.columns.length - 1));
    const sample = configured[0];

    return <Stack spacing={2}>
        <Typography color="text.secondary">{data.experiments[experiment].description}</Typography>
        {experiment === "cloud_grid" && <Alert severity="info">Runtime measurements cover six machines. Cost estimates are available for N2 and T2D only, using the report’s historical priced subset. Unverified proxy costs for the other four machines are omitted.</Alert>}
        <Card variant="outlined"><CardContent>
            <Box display="flex" gap={2} flexWrap="wrap">
                {!cloud && <SelectField label="Experiment" value={experiment} onChange={value => { setExperiment(value); setMetric("mean_runtime_ms"); }}
                    options={Object.entries(data.experiments).map(([key, info]) => [key, info.label])} />}
                <SelectField label="Workload" value={workload} onChange={setWorkload} options={workloads.map(w => [w, fmtWorkload(w)])} />
                <SelectField label="Time steps / model" value={setting} onChange={setSettings} options={settings.map((key, index) => {
                    const r = workloadRuns.find(r => settingsKey(r) === key)!;
                    return [key, `N = ${r.config.N ?? 1}${settings.length > 1 ? ` · setting ${index + 1}` : ""}`];
                })} />
                {!cloud && <SelectField label="Recorded environment" value={environment} onChange={value => { setEnvironment(value); setMetric("mean_runtime_ms"); }}
                    options={environments.map(key => [key, environmentLabel(configured.find(r => environmentKey(r) === key)!)])} />}
            </Box>
            {sample && <Box component="details" mt={2} sx={{ overflowWrap: "anywhere" }}>
                <Typography component="summary" variant="body2" sx={{ cursor: "pointer" }}>Inspect fixed configuration and provenance</Typography>
                <Typography variant="body2" mt={1} fontFamily="monospace">
                    {Object.entries(sample.config).filter(([key]) => key !== "M" && key !== "workload_type")
                        .map(([key, value]) => `${key}=${JSON.stringify(value)}`).join(" · ")}
                </Typography>
                <Typography variant="body2" mt={1}>Experiment ID: {sample.experiment_id}. SQLite row IDs and environment metadata are available in each result’s details.</Typography>
            </Box>}
        </CardContent></Card>
        <Box display="flex" flexWrap="wrap" gap={2}>
            <SelectField label="Engine" value={effectiveEngine} onChange={setEngine} options={[["", "All recorded engines"], ...engines.map(e => [e, fmtEngine(e)] as [string, string])]} />
            <SelectField label="Differentiation mode" value={effectiveMode} onChange={setMode} options={[["", "All recorded modes"], ...modes.map(m => [m, m] as [string, string])]} />
            <SelectField label="Metric / ranking" value={metric} onChange={value => setMetric(value as Metric)} options={Object.entries(METRICS).filter(([key]) => key !== "cost_per_run" || environmentRuns.some(r => r.cost_per_run != null))} />
        </Box>
        {!cloud && <Tabs value={tab} onChange={(_, value) => setTab(value)} aria-label="Comparison view">
            <Tab label="Matched comparison" /><Tab label="Benchmark matrix" />
        </Tabs>}
        {tab === 0 || cloud ? <>
            <Box display="flex"><SelectField label="Simulated paths (M)" value={path} onChange={setPaths} options={paths.map(p => [p, Number(p).toLocaleString()])} /></Box>
            <Card variant="outlined"><CardContent>
                <Typography component="h2" variant="h6" gutterBottom>{METRICS[metric]} · {Number(path).toLocaleString()} paths</Typography>
                <Typography variant="body2" color="text.secondary" mb={1}>
                    {metric === "throughput_paths_per_sec" ? "Higher is better." : "Lower is better."} Same experiment, model, seed and path count.
                    {cloud ? " Machines are compared explicitly; the snapshot contains JAX forward/reverse measurements." : " One recorded environment; engines and AD modes are shown separately."}
                </Typography>
                <RuntimeChart runs={current} metric={metric} />
                <Box sx={{ overflowX: "auto" }}><Table size="small" aria-label="Matched recorded results">
                    <TableHead><TableRow>{["Engine / AD", "Environment", "Runtime ± std (ms)", "Paths/s", "AD overhead", "Est. USD/run", "Price", "Details"].map(h => <TableCell key={h}>{h}</TableCell>)}</TableRow></TableHead>
                    <TableBody>{current.map(r => <TableRow key={r.id} hover>
                        <TableCell sx={{ whiteSpace: "nowrap" }}>{fmtEngine(r.engine)} / {r.ad_mode}</TableCell>
                        <TableCell>{environmentLabel(r)}</TableCell>
                        <TableCell>{fmtMs(r.mean_runtime_ms)} ± {fmtMs(r.std_runtime_ms)}</TableCell>
                        <TableCell>{throughput(r.throughput_paths_per_sec)}</TableCell>
                        <TableCell>{fmtOverhead(r.ad_overhead_ratio, r.ad_mode)}</TableCell>
                        <TableCell>{usd(r.cost_per_run)}</TableCell><TableCell>{fmtPrice(r.result_value)}</TableCell>
                        <TableCell><Button size="small" onClick={() => setSelected(r)} aria-label={`Details for ${fmtEngine(r.engine)} ${r.ad_mode} ${r.instance_type ?? "local"}`}>Details</Button></TableCell>
                    </TableRow>)}</TableBody>
                </Table></Box>
                {!current.length && <Alert severity="info">No recorded results for this combination. Choose another engine or differentiation mode.</Alert>}
            </CardContent></Card>
        </> : <Card variant="outlined"><CardContent>
            <Typography component="h2" variant="h6" gutterBottom>Benchmark matrix · paths vs engine / AD</Typography>
            <Typography variant="body2" color="text.secondary" mb={2}>Fixed model and environment. Click a column to inspect its measurements. Std is the recorded within-run timing standard deviation.</Typography>
            <Box display="flex" gap={2} flexWrap="wrap" mb={2}>
                <SelectField label="Matrix values" value={view} onChange={v => setView(v as "raw" | "speedup")} options={[["raw", "Runtime and throughput"], ["speedup", "Throughput improvement vs baseline (%)"]]} />
                {baselines.length > 0 && <SelectField label="Baseline" value={baseline} onChange={setBaseline} options={baselines.map(b => [b, b])} />}
            </Box>
            <MatrixTable matrix={matrix} view={view} sortMode={metric === "throughput_paths_per_sec" ? "throughput" : "runtime"} selectedColIdx={activeColumn} onSelectCol={setColumn} />
            <RuntimeChart runs={filtered.filter(r => Number(r.config.M) === Number(matrix.columns[activeColumn]?.config.M))} metric={metric} />
        </CardContent></Card>}
        <Typography variant="body2" color="text.secondary">AD overhead is the stored ratio against each run’s independently timed baseline. — means unavailable. Cloud costs are historical estimates from runtime and recorded rates; they exclude idle time and orchestration.</Typography>
        {selected && <RunDetailDrawer run={selected} onClose={() => setSelected(null)} />}
    </Stack>;
}

function RecordedHistory({ data }: { data: DemoDataset }) {
    const [experiment, setExperiment] = useState("");
    const [workload, setWorkload] = useState("");
    const [engine, setEngine] = useState("");
    const [sort, setSort] = useState("date");
    const [page, setPage] = useState(0);
    const filtered = data.runs.filter(r => (!experiment || r.demo_experiment === experiment) &&
        (!workload || r.workload_type === workload) && (!engine || r.engine === engine))
        .sort((a, b) => sort === "runtime" ? a.mean_runtime_ms! - b.mean_runtime_ms! : b.created_at.localeCompare(a.created_at));
    const effectivePage = Math.min(page, Math.max(0, Math.ceil(filtered.length / 15) - 1));
    return <Stack spacing={2}>
        <Typography color="text.secondary">All {data.runs.length} included rows are historical completed benchmarks. Select a row to inspect its configuration, metadata and original SQLite ID.</Typography>
        <Box display="flex" gap={2} flexWrap="wrap">
            <SelectField label="Experiment" value={experiment} onChange={v => { setExperiment(v); setPage(0); }} options={[["", "All experiments"], ...Object.entries(data.experiments).map(([key, info]) => [key, info.label] as [string, string])]} />
            <SelectField label="Workload" value={workload} onChange={v => { setWorkload(v); setPage(0); }} options={[["", "All workloads"], ...unique(data.runs.map(r => r.workload_type)).map(w => [w, fmtWorkload(w)] as [string, string])]} />
            <SelectField label="Engine" value={engine} onChange={v => { setEngine(v); setPage(0); }} options={[["", "All engines"], ...unique(data.runs.map(r => r.engine)).map(e => [e, fmtEngine(e)] as [string, string])]} />
            <SelectField label="Sort" value={sort} onChange={setSort} options={[["date", "Newest first"], ["runtime", "Runtime: low to high"]]} />
        </Box>
        <Card variant="outlined"><Box sx={{ overflowX: "auto" }}><RunTable runs={filtered.slice(effectivePage * 15, effectivePage * 15 + 15)} /></Box>
            {!filtered.length && <Alert severity="info">No recorded runs match these filters.</Alert>}
            <TablePagination component="div" count={filtered.length} page={effectivePage} rowsPerPage={15} rowsPerPageOptions={[15]} onPageChange={(_, value) => setPage(value)} />
        </Card>
    </Stack>;
}

function Provenance({ data }: { data: DemoDataset }) {
    return <Box component="footer" sx={{ color: "text.secondary", overflowWrap: "anywhere" }}>
        <Divider sx={{ mb: 2 }} />
        <Typography variant="body2" mb={1}>Recorded {new Date(data.date_range[0]).toLocaleDateString("en-GB")}–{new Date(data.date_range[1]).toLocaleDateString("en-GB")}.
            {" "}Curated from {data.source}; no live benchmarks run on this site.</Typography>
        <Typography variant="body2" mb={1}>The snapshot excludes CUDA and Rust results, probes, unfinished runs and unvalidated local-volatility prices. Costs are available for two GCP machines; unverified proxy costs and local cloud costs are unavailable.</Typography>
        <Stack direction="row" gap={2} flexWrap="wrap">
            <Link href={`${import.meta.env.BASE_URL}demo/benchmarks.json`} download>Download measured data (JSON)</Link>
            <Link href={`${REPOSITORY_URL}/blob/main/benchmarking/storage/database.py`} target="_blank" rel="noopener noreferrer">SQLite result schema</Link>
            <Link href={REPORT_URL} target="_blank" rel="noopener noreferrer">Thesis and limitations</Link>
        </Stack>
        <Box component="details" mt={2}>
            <Typography component="summary" variant="body2" sx={{ cursor: "pointer" }}>Data provenance and selection</Typography>
            {data.notes.map(note => <Typography key={note} variant="body2" mt={1}>{note}</Typography>)}
            <Typography variant="body2" mt={1}>Read-only exporter: scripts/export_demo_results.py. Each measurement retains its source row ID. Selection SHA-256: {data.selection_sha256}</Typography>
        </Box>
    </Box>;
}

export default function DemoPage({ page }: { page: string }) {
    const [data, setData] = useState<DemoDataset | null>(null);
    const [error, setError] = useState("");
    const [attempt, setAttempt] = useState(0);
    const [analysisTab, setAnalysisTab] = useState(0);
    useEffect(() => {
        let active = true;
        fetchDemoDataset().then(result => { if (active) setData(result); })
            .catch(e => { if (active) setError(e instanceof Error ? e.message : "Could not load recorded experiments."); });
        return () => { active = false; };
    }, [attempt]);
    if (error) return <Alert severity="error" action={<Button onClick={() => { setError(""); setAttempt(a => a + 1); }}>Retry</Button>}>{error}</Alert>;
    if (!data) return <Box py={8} textAlign="center"><CircularProgress aria-label="Loading recorded measurements" /></Box>;
    if (page === "summary") return <Overview data={data} />;
    return <Stack spacing={3}>
        <Typography component="h1" variant="h5" fontWeight={600}>
            {{ simulate: "Explore recorded experiments", compare: "Engine comparison", history: "Recorded run history", analysis: "Differentiation and cloud analysis" }[page]}
        </Typography>
        {page === "history" ? <RecordedHistory data={data} /> : page === "analysis" ? <>
            <Tabs value={analysisTab} onChange={(_, value) => setAnalysisTab(value)} variant="scrollable" allowScrollButtonsMobile aria-label="Analysis topic">
                <Tab label="AD overhead" /><Tab label="Cloud cost / runtime" /><Tab label="GPU availability" />
            </Tabs>
            {analysisTab === 2 ? <Alert severity="info">No measured CUDA results are included in this snapshot. GPU comparisons are unavailable. Explore the recorded CPU and JAX experiments in the other tabs.</Alert> :
                <ExperimentExplorer key={`analysis-${analysisTab}`} data={data} initialExperiment="lv_ad_m_scaling" cloud={analysisTab === 1} />}
        </> : <ExperimentExplorer key={page} data={data} initialExperiment={page === "simulate" ? "lv_engine_scalability" : "european_scalability"} />}
        <Provenance data={data} />
    </Stack>;
}

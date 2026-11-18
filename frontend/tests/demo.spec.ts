import { test as base, expect, type Page } from "@playwright/test";
import { readFileSync, readdirSync } from "node:fs";

const data = JSON.parse(readFileSync(new URL("../public/demo/benchmarks.json", import.meta.url), "utf8"));
const test = base.extend<{ networkAudit: void }>({
    networkAudit: [async ({ page }, use) => {
        const unexpected: string[] = [];
        const errors: string[] = [];
        page.on("request", request => {
            const url = new URL(request.url());
            if (url.pathname.startsWith("/api") || !["127.0.0.1", ""].includes(url.hostname)) unexpected.push(request.url());
        });
        page.on("pageerror", error => errors.push(error.message));
        await use();
        expect(unexpected, "Only static same-origin assets may be requested").toEqual([]);
        expect(errors, "No uncaught browser exceptions").toEqual([]);
    }, { auto: true }],
});

async function select(page: Page, name: string, option: string) {
    await page.getByRole("combobox", { name, exact: true }).click();
    await page.getByRole("option", { name: option, exact: true }).click();
    await expect(page.getByRole("listbox")).toHaveCount(0);
    await expect(page.locator(".MuiPopover-root")).toHaveCount(0);
}

test("overview presents measured results, source links and entry points", async ({ page }) => {
    await page.goto("/");
    await expect(page.getByRole("heading", { name: /Monte Carlo pricing/ })).toBeVisible();
    await expect(page.getByText("189", { exact: true })).toBeVisible();
    await expect(page.getByText(/forward-mode overhead is 4.86×/)).toBeVisible();
    await expect(page.getByRole("link", { name: "GitHub repository", exact: true })).toHaveAttribute("href", /Vivian-Lopez\/Monte-Carlo-and-Automatic-Differentiation-Systematic-Benchmarking-Framework$/);
    await expect(page.getByRole("link", { name: "Read the thesis", exact: true })).toHaveAttribute("href", /main\.pdf$/);
    await page.screenshot({ path: "test-results/overview-desktop.png", fullPage: true, animations: "disabled" });
    await page.getByRole("link", { name: "Compare execution engines", exact: true }).click();
    await expect(page.getByRole("table", { name: "Matched recorded results" })).toBeVisible();
    await page.goBack();
    await expect(page.getByRole("heading", { name: /Monte Carlo pricing/ })).toBeVisible();
});

test("direct links, page refresh, all main pages and navigation work", async ({ page }) => {
    for (const [route, title] of [["compare", "Engine comparison"], ["simulate", "Explore recorded experiments"],
        ["history", "Recorded run history"], ["analysis", "Differentiation and cloud analysis"]]) {
        await page.goto(`/${route}`);
        await expect(page.getByRole("heading", { name: title, exact: true })).toBeVisible();
        await page.reload();
        await expect(page.getByRole("heading", { name: title, exact: true })).toBeVisible();
    }
    await page.getByRole("navigation").getByRole("link", { name: "Project overview" }).click();
    await expect(page.getByRole("heading", { name: /Monte Carlo pricing/ })).toBeVisible();
});

test("comparisons use exact recorded rows, filters and an accessible detail drawer", async ({ page }) => {
    await page.goto("/#compare");
    const table = page.getByRole("table", { name: "Matched recorded results" });
    await expect(table.getByRole("row")).toHaveCount(4);
    const row = data.runs.find((r: { demo_experiment: string; engine: string; config: { M: number } }) =>
        r.demo_experiment === "european_scalability" && r.engine === "cpu" && r.config.M === 100000);
    await expect(table).toContainText(row.mean_runtime_ms.toFixed(2));
    await select(page, "Engine", "JAX");
    await expect(table.getByRole("row")).toHaveCount(2);
    await select(page, "Simulated paths (M)", "10,000");
    await select(page, "Metric / ranking", "Throughput (paths/s)");
    await table.getByRole("button", { name: /Details/ }).click();
    await expect(page.getByRole("dialog", { name: "Run detail" })).toContainText("Historical measurement");
    await expect(page.getByRole("dialog")).toContainText("results/benchmarks.db");
    await page.getByRole("button", { name: "Close run detail" }).click();
    await expect(page.getByRole("dialog")).toHaveCount(0);
});

test("every curated experiment and available workload has populated comparisons", async ({ page }) => {
    await page.goto("/#simulate");
    for (const [key, info] of Object.entries(data.experiments) as [string, { label: string }][]) {
        await select(page, "Experiment", info.label);
        const workloads = [...new Set<string>(data.runs.filter((r: { demo_experiment: string }) => r.demo_experiment === key).map((r: { workload_type: string }) => r.workload_type))];
        for (const workload of workloads) {
            const label = { european: "European", european_local_vol: "Local volatility", asian: "Asian" }[workload]!;
            await select(page, "Workload", label);
            await expect(page.getByRole("table", { name: "Matched recorded results" }).getByRole("row")).not.toHaveCount(1);
        }
    }
});

test("matrix switches baseline and values and selects a path-count column", async ({ page }) => {
    await page.goto("/#compare");
    await page.getByRole("tab", { name: "Benchmark matrix", exact: true }).click();
    await expect(page.getByRole("heading", { name: /Benchmark matrix · paths/ })).toBeVisible();
    await select(page, "Matrix values", "Throughput improvement vs baseline (%)");
    await select(page, "Baseline", "jax/none");
    await expect(page.getByRole("table")).toContainText("baseline");
    await page.getByRole("columnheader", { name: "10k", exact: true }).click();
    await select(page, "Matrix values", "Runtime and throughput");
    await expect(page.getByRole("table")).toContainText("JAX");
});

test("time-step settings and recorded environments select distinct measurements", async ({ page }) => {
    await page.goto("/#simulate");
    await select(page, "Experiment", "Local volatility: AD vs time steps");
    await page.getByRole("combobox", { name: "Time steps / model", exact: true }).click();
    await page.getByRole("option").last().click();
    await expect(page.getByRole("listbox")).toHaveCount(0);
    await expect(page.getByRole("table", { name: "Matched recorded results" }).getByRole("row")).toHaveCount(4);
    await select(page, "Experiment", "Cloud runtime and cost");
    await select(page, "Recorded environment", "n2-standard-4");
    await select(page, "Metric / ranking", "Estimated cost (USD/run)");
    await expect(page.getByRole("table", { name: "Matched recorded results" }).getByRole("row")).toHaveCount(3);
    await expect(page.getByRole("table", { name: "Matched recorded results" })).toContainText("n2-standard-4");
    await select(page, "Recorded environment", "e2-standard-4");
    await expect(page.getByRole("combobox", { name: "Metric / ranking", exact: true })).toHaveText("Runtime (ms)");
});

test("AD analysis, cloud estimates and unavailable GPU data are honest and interactive", async ({ page }) => {
    await page.goto("/#analysis");
    await select(page, "Differentiation mode", "reverse");
    await expect(page.getByRole("table", { name: "Matched recorded results" }).getByRole("row")).toHaveCount(2);
    await page.getByRole("tab", { name: "Cloud cost / runtime" }).click();
    await select(page, "Workload", "Local volatility");
    await select(page, "Differentiation mode", "reverse");
    await select(page, "Metric / ranking", "Estimated cost (USD/run)");
    const rows = page.getByRole("table", { name: "Matched recorded results" }).getByRole("row");
    await expect(rows).toHaveCount(3);
    const costs = data.runs.filter((r: { demo_experiment: string; workload_type: string; ad_mode: string; cost_per_run: number | null; config: { M: number } }) =>
        r.demo_experiment === "cloud_grid" && r.workload_type === "european_local_vol" && r.ad_mode === "reverse" && r.config.M === 100000 && r.cost_per_run != null)
        .map((r: { cost_per_run: number }) => r.cost_per_run).sort((a: number, b: number) => a - b);
    await expect(rows.nth(1)).toContainText(`$${costs[0].toExponential(3)}`);
    await page.screenshot({ path: "test-results/cloud-desktop.png", fullPage: true, animations: "disabled" });
    await page.getByRole("tab", { name: "GPU availability" }).click();
    await expect(page.getByText(/No measured CUDA results/)).toBeVisible();
});

test("history filters, sorts, paginates and opens original measurements by keyboard", async ({ page }) => {
    await page.goto("/#history");
    await expect(page.getByText("1–15 of 189")).toBeVisible();
    await page.getByRole("button", { name: "Go to next page" }).click();
    await expect(page.getByText("16–30 of 189")).toBeVisible();
    await select(page, "Experiment", "European engine scaling");
    await select(page, "Engine", "CPU");
    await select(page, "Sort", "Runtime: low to high");
    await expect(page.getByText("1–5 of 5")).toBeVisible();
    const first = page.getByRole("row", { name: /Inspect run/ }).first();
    await first.focus();
    await page.keyboard.press("Enter");
    await expect(page.getByRole("dialog", { name: "Run detail" })).toBeVisible();
    await page.keyboard.press("Escape");
    await select(page, "Workload", "Asian");
    await expect(page.getByText("No recorded runs match these filters.")).toBeVisible();
});

test("mobile navigation, charts, tables and drawer fit the viewport", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto("/");
    await expect(page.getByRole("heading", { name: /Monte Carlo pricing/ })).toBeVisible();
    await page.getByRole("button", { name: "Open navigation" }).click();
    await page.getByRole("navigation").getByRole("link", { name: "Compare", exact: true }).click();
    await expect(page.getByRole("navigation")).toHaveCount(0);
    await expect(page.locator(".MuiModal-root")).toHaveCount(0);
    await expect(page.getByRole("table", { name: "Matched recorded results" })).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
    await page.screenshot({ path: "test-results/compare-mobile.png", fullPage: true, animations: "disabled" });
    await page.getByRole("button", { name: /Details for CPU/ }).click();
    await expect(page.getByRole("dialog")).toBeVisible();
    expect(await page.getByRole("dialog").evaluate(el => el.getBoundingClientRect().width)).toBeLessThanOrEqual(390);
});

test("snapshot fetch errors have a working retry", async ({ page }) => {
    let failed = false;
    await page.route("**/demo/benchmarks.json", async route => {
        if (!failed) { failed = true; await route.fulfill({ status: 503, body: "Unavailable" }); }
        else await route.continue();
    });
    await page.goto("/");
    await expect(page.getByText("Could not load recorded experiments. Please retry.")).toBeVisible();
    await page.getByRole("button", { name: "Retry", exact: true }).click();
    await expect(page.getByRole("heading", { name: /Monte Carlo pricing/ })).toBeVisible();
});

test("publish directory contains only static app assets and the curated snapshot", async () => {
    expect(readdirSync("dist").sort()).toEqual(["_redirects", "assets", "demo", "index.html"]);
    expect(readdirSync("dist/demo")).toEqual(["benchmarks.json"]);
    const bundles = readdirSync("dist/assets").filter(name => name.endsWith(".js"))
        .map(name => readFileSync(`dist/assets/${name}`, "utf8")).join("\n");
    expect(bundles).not.toMatch(/localhost:5050|\/api\/runs|axios|LivePage/);
    const built = readFileSync("dist/demo/benchmarks.json", "utf8");
    expect(JSON.parse(built)).toEqual(data);
    expect(built).not.toMatch(/PRIVATE KEY|AKIA[0-9A-Z]{16}|\/Users\/|\/home\/|api_key|access_token|password|credential/i);
    expect(data.runs.every((r: { status: string; mean_runtime_ms: number }) => r.status === "completed" && r.mean_runtime_ms > 0)).toBeTruthy();
    for (const run of data.runs) {
        if (run.cost_per_run != null) {
            expect(["n2-standard-4", "t2d-standard-4"]).toContain(run.instance_type);
            expect(run.cost_per_run).toBeCloseTo(run.mean_runtime_ms / 3600000 * run.historical_hourly_rate_usd, 12);
        }
    }
});

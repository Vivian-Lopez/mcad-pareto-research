# Frontend portfolio on Cloudflare Pages

The existing React/TypeScript/Vite application builds to static files. Cloudflare
Pages fits it directly and provides GitHub deployments; no hosting migration or
backend service is needed. Publish **only `frontend/dist`**.

The deployment repository is private; it can stay private with Cloudflare's
GitHub integration. Recruiter-facing source and thesis links use the existing
public `Vivian-Lopez/Monte-Carlo-and-Automatic-Differentiation-Systematic-Benchmarking-Framework`
upstream. Its thesis PDF was verified to have the same Git blob hash as this
checkout. The snapshot's export/selection notes are also readable within the site.

## Get a public URL

1. Push the frontend changes, lockfile and generated snapshot to
   `Vivian-Lopez/mcad-pareto-research` on GitHub (`main`). The SQLite database is
   deliberately ignored; it is not required by the build.
2. Sign in to Cloudflare's free account. Open **Workers & Pages → Create
   application → Pages → Import an existing Git repository**. Connect GitHub and
   grant the Cloudflare GitHub app access to this repository.
3. Choose the repository and a project name, then use these exact settings:

   | Setting | Value |
   | --- | --- |
   | Production branch | `main` |
   | Framework preset | `React (Vite)` (or `None` with the settings below) |
   | Root directory | `frontend` |
   | Build command | `npm run build` |
   | Build output directory | `dist` (relative to `frontend`) |
   | Environment variable | `NODE_VERSION=22` |
   | Environment variable | `VITE_DEMO_MODE=true` (production **and preview**) |

   Cloudflare installs npm dependencies from the committed lockfile. No Python,
   SQLite export, Flask command, secrets or API URL belongs in the build settings.
4. Select **Save and Deploy**. Cloudflare returns
   `https://<your-project-name>.pages.dev`. Keep automatic production deployments
   enabled for pushes to `main`; other branches can get preview URLs.
5. Open that URL, try Compare, Analysis and Run History, and refresh a direct link
   such as `/#analysis` or `/compare`. The tracked `public/_redirects` provides
   the SPA fallback; navigation also uses shareable hash links.

Expected recurring cost: **$0 on the Pages Free plan**, using the included
`pages.dev` address. The free plan currently allows 500 builds/month. No Functions,
Workers, database, authentication, Python server or paid services are configured.
A custom domain is optional and its registration is outside this setup.

Official references: [React on Pages](https://developers.cloudflare.com/pages/framework-guides/deploy-a-react-site/),
[GitHub integration](https://developers.cloudflare.com/pages/configuration/git-integration/github-integration/),
[Free plan limits](https://developers.cloudflare.com/pages/platform/limits/).

## Local development and verification

Use Node 22 (`frontend/.nvmrc`) and npm:

```sh
cd frontend
npm ci
npm run typecheck
npm run lint
npm run build
npm run preview -- --host 127.0.0.1
```

The production build defaults to recorded demo mode even without environment
variables. `npm run dev:demo` previews demo mode during development.
`npm run dev` defaults to the original live Flask API via Vite's `/api` proxy to
port 5050. Set `VITE_DEMO_MODE=false` to explicitly select live mode, including
for a local production build. An optional `.env.local` can follow `.env.example`;
all `VITE_*` values are public build-time configuration, never secrets.

Browser checks run against the **built production app**, start their own preview
server on port 4173, and verify all pages, filters, matrix, cloud estimates,
details, mobile layout, deep links, failed-data retry and absence of API requests:

```sh
npx playwright install chromium
npm run test:demo
```

To use an already-installed Chromium/Chrome instead of downloading a browser:

```sh
PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH="/path/to/chrome" npm run test:demo
```

## Refreshing the measured snapshot (optional, local only)

From the repository root, with the original SQLite artefact available:

```sh
python3 scripts/export_demo_results.py
python3 scripts/export_demo_results.py --check
```

Commit `frontend/public/demo/benchmarks.json` after reviewing the export. The
script uses only Python's standard library and opens SQLite read-only. It exports
189 completed rows in the current archive: five local scaling/AD experiments and
the `sha_cloud_profiler_v4` cloud full-grid reference. It preserves row IDs, source
experiment IDs, dates and measurements, and records a SHA-256 selection digest.
`--check` compares every exported field and the full selection with the database.
The one intentional omission from selected rows is unverified cost data: four
cloud machines contain proxy values implying $36–$360/hour. Only N2 and T2D costs
matching the report's priced subset and the historical rates in
`benchmarking/cloud/pricing.py` are published. Other costs become null, with an
explicit `cost_basis` reason. No cost measurements are invented or repriced.

The exporter allowlists model parameters and measurement/environment fields. It
excludes errors, environment variables, filesystem paths, credentials, unfinished
runs, probes, and all Rust/CUDA rows. The build publishes only app assets, this
JSON and the routing file; it never copies the repository, database or datasets.
The thesis is linked to its existing GitHub file rather than copied into assets.

## Demo behavior and limits

- Overview introduces the research and preloads a measured AD comparison.
- Compare and Explore provide experiment, workload, model/time-step, environment,
  engine, AD, path-count and metric filters; results are ranked by the selected
  metric. A matrix compares path counts at a fixed model, seed and environment,
  with baseline selection and per-column charts. No cross-configuration averages
  or fabricated measurements are used.
- Analysis compares AD modes and runtime on six recorded GCP machines, with cost
  comparisons limited to the two priced machines (N2 and T2D). This cloud snapshot
  contains JAX forward/reverse AD only. Published cost is a historical estimate from
  measured runtime and recorded hourly rates, excluding idle time, probes,
  startup and orchestration; it is neither a current quote nor a billing total.
- History filters, sorts and paginates all included rows. Details preserve source
  IDs, configuration, runtime variation, environment and available Greeks.
- No live runs are submitted; API submission is guarded in demo mode. Missing
  values remain unavailable. AD overhead uses each run's independently timed
  baseline, which can differ from the separately displayed no-AD row.
- GPU comparisons are explicitly unavailable. Rust local-volatility correctness
  needs further validation; this small snapshot excludes Rust entirely.
- GitHub repository/report links require internet access and the public upstream to
  remain publicly readable. Hosting has no dependency on GitHub at runtime.

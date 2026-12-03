# Deploying the API (R5, optional)

These are **templates**. Nothing here is deployed by this repository and CI never runs them.
CI only publishes the image (`.github/workflows/image.yml` -> `ghcr.io/<owner>/driftrev:latest` and `:sha-<short>`).
After the first publish, make the GHCR package public (or give the platform a pull token).

| Target | File | Storage for /data | Daily pipeline |
|---|---|---|---|
| Google Cloud Run | `cloudrun/service.yaml`, `cloudrun/deploy.sh` | GCS bucket via GCS FUSE volume | Cloud Run Job + Cloud Scheduler (22:30 ET Mon-Fri) |
| Fly.io | `fly/fly.toml` | Fly volume `driftrev_data` | `driftrev.scheduler` beside the API |
| Render (free, read-only, R5.1) | `render/render.yaml` | none: the container re-syncs the newest Run Artifacts at startup and every 6 h | none on Render: GitHub Actions computes daily |

## Render free plan: read-only web app + API (R5.1)
1. Create a **fine-grained personal access token**: repository access *only this repository*, permission
   **Actions: read** (nothing else). It lets the service download the daily Run Artifacts, which stay private.
2. Render → New → **Blueprint** → this repository, Blueprint path `project/deploy/render/render.yaml`.
3. Set the two secrets it asks for: `DRIFTREV_GITHUB_TOKEN` (the token above) and `DRIFTREV_API_TOKEN`
   (a long random string; the public site does not need it).
   Render starts `dockerCommand` without a shell: keep it free of quotes and `${VAR}` (the port is fixed at
   10000 with `PORT=10000`). A Blueprint created before a manifest change may keep the old command; set
   **Settings → Docker Command** to `uvicorn driftrev.api:asgi --host 0.0.0.0 --port 10000` if it does.
4. Open the service URL. The first request after an idle period wakes the instance (about a minute); the
   newest artifacts are then synced in the background (`/v1/markets` shows `status: ok` per market).

After an idle period the instance wakes with an empty store: startup waits (up to 45 s) for the first sync before
the port opens, and a data route that still finds an empty store answers **503 with `Retry-After`** (`/health` and
`/v1/markets` show `syncing`), never an empty 200 that reads like a day without events. Each request is logged with
its User-Agent (`render logs -r <service id> --text access`), without IP addresses, so you can see which agent
(ChatGPT-User, Grok, a browser) reached the service. Personal agents should read the static brief on GitHub Pages
(`brief.md`), which never sleeps.

What is public there: the web app and the GET read routes (signals, events, ticker detail with ~60 daily bars,
backtests, model, research, regime, run log). Pipeline runs, orders and the portfolio answer 403.

## Streamlit Community Cloud: dashboard mirror (R5.1)
A second public URL that does not depend on Render.
1. <https://share.streamlit.io> → **Create app** → *Deploy a public app from GitHub*: repository
   `witold-andelie/stock_analysis_wentao`, branch `main`, main file path `project/dashboard/app.py`,
   App URL `driftrev` (→ https://driftrev.streamlit.app).
2. **Advanced settings**: Python **3.12**; Secrets:
   ```toml
   DRIFTREV_GITHUB_TOKEN = "github_pat_..."   # the same kind of token as for Render: this repo, Actions: read
   ```
3. Deploy. Streamlit installs `project/dashboard/requirements.txt` (next to the main file). The first visit
   downloads the newest Run Artifact of each market into a temp dir (a few seconds); the sidebar shows the sync
   state and switches between the US and Germany. Idle apps sleep; a visit wakes them.

## Required configuration
- `DRIFTREV_API_TOKEN` (required, long random string; without it the API answers 503)
- `SEC_USER_AGENT` (required for the pipeline, `"Your Name you@example.com"`)
- optional: `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `DRIFTREV_WEBHOOK_URL`, `NOTIFY_MIN_TIER`
- optional broker (paper only): `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, `ALPACA_PAPER=true`; keep `DRIFTREV_ALLOW_ORDERS=false`
- `DRIFTREV_DATA_DIR=/data`. Put every secret in the platform's secret store, never in the manifest.

## Persistent storage
The DuckDB warehouse and artifacts (models, signals, metrics) live under `/data` and must be on a volume,
otherwise each restart starts with no data (`/health` then reports `no_data`). DuckDB is single-writer:
run exactly one instance (`maxScale 1`, `numInstances: 1`, one Fly machine). Object-store FUSE mounts (Cloud Run)
are slower than a local disk: acceptable for the API, and for a nightly job.
A first run needs a bootstrap: either run `python -m driftrev.pipeline --mode update` once inside the instance
(~45 min for the full S&P 1500), or point `DRIFTREV_SNAPSHOT_URL` at the weekly snapshot and run `--mode file`.

## Health check
`GET /health` is public and returns `status` (`ok` or `no_data`), `data_through`, `last_run_status`. All manifests use it.
`no_data` still returns HTTP 200 so the platform keeps the instance up while you bootstrap.

## Pointing a 24/7 Grok bot (or any agent) at it
- OpenAPI: import `https://<host>/openapi.json`, header `Authorization: Bearer <DRIFTREV_API_TOKEN>`.
- Function calling: `DRIFTREV_API_URL=https://<host> DRIFTREV_API_TOKEN=... XAI_API_KEY=... python agent/grok_agent_example.py "today's signals"`.
- MCP over HTTP needs the second port (8001) as a separate service: run the same image with
  `python -m driftrev.mcp_server --transport streamable-http --host 0.0.0.0 --port 8001`; the single-service templates above expose the REST API only.
- Poll shortly after 22:30 ET and check `data_through` in `/health` is today before reporting.

## Image size
`requirements-runtime.txt` drops jupyter/nbconvert/ipykernel/pytest/matplotlib/seaborn from the image
(1.79 GB -> about 1.37 GB on arm64). Add a `.env` only locally; it is excluded by `.dockerignore`.

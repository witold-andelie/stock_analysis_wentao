"""FastAPI app exposing the pipeline artifacts to agents and dashboards.

Run: uvicorn driftrev.api:app --port 8000
Every route has a stable operation_id so OpenAPI importers (agents) get clean tool names.
Logic lives in `driftrev.service`; this module only does HTTP concerns.

R5.1 read-only hosting (one process, both markets):
* `/us/...` and `/de/...` select that market's Artifact Store (`artifacts.use_market`); unprefixed paths use the
  process default. `GET /v1/markets` (public) lists both markets with their data date.
* `DRIFTREV_PUBLIC_READ=true`: the GET read routes skip the bearer check (portfolio and jobs keep it).
* `DRIFTREV_READ_ONLY=true`: pipeline runs, order preview/submit and portfolio answer 403.
* `DRIFTREV_WEB_DIR=<vite dist>`: `uvicorn driftrev.api:asgi` also serves the web app (SPA fallback to index.html).
* `DRIFTREV_BUNDLE_SYNC=true`: on startup, a background thread syncs the newest Run Artifacts (`driftrev.bundle`).
  Startup waits for the first sync (bounded) before the port opens, data routes answer 503 + Retry-After while a
  market's store is still empty (never a 200 placeholder), and each request is logged with its User-Agent
  (`DRIFTREV_ACCESS_LOG=true` enables that log without bundle sync).
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field
from starlette.responses import FileResponse, PlainTextResponse

from . import artifacts, config, security, service
from .service import ServiceError

log = logging.getLogger("uvicorn.error")  # uvicorn's configured logger: lines reach the host's log stream
MARKET_PREFIXES = (("/us", "us"), ("/de", "de"))
API_PATHS = ("/v1", "/health", "/docs", "/redoc", "/openapi.json")


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() == "true"


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    if _flag("DRIFTREV_BUNDLE_SYNC"):
        from . import bundle

        bundle.start_background_sync()
        # the port opens after the lifespan startup: hold it until the first sync has filled the stores
        # (bounded), so a request that woke the instance gets real data, not an empty store
        wait = config.SETTINGS.serving.initial_sync_wait_s
        if not await asyncio.to_thread(bundle.wait_for_initial_sync, wait):
            log.warning("bundle sync still running after %.0f s; serving 503 until it finishes", wait)
    yield


def split_market(path: str) -> tuple[str | None, str]:
    """('de', '/v1/model') for '/de/v1/model'; (None, path) when the path has no market prefix."""
    for prefix, code in MARKET_PREFIXES:
        if path == prefix or path.startswith(prefix + "/"):
            return code, path[len(prefix):] or "/"
    return None, path


class MarketPrefixMiddleware:
    """Pure ASGI: strip /us or /de and serve the request from that market's Artifact Store."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        code, path = split_market(scope.get("path", "")) if scope["type"] == "http" else (None, "")
        if code is None:
            await self.app(scope, receive, send)
            return
        scope = dict(scope, path=path, raw_path=path.encode())
        with artifacts.use_market(code):
            await self.app(scope, receive, send)


app = FastAPI(
    lifespan=_lifespan,
    title="Drift-or-Reversal Signals API",
    version="1.0.0",
    description=(
        "Event-driven ML signals for US stocks (S&P 1500): post-earnings drift and crash-day "
        "reversal. Each signal is the model probability that the stock gains >=2% from next "
        "open to the close 10 sessions later. Research output, not investment advice. "
        "Auth: `Authorization: Bearer <DRIFTREV_API_TOKEN>`."
    ),
)


def require_auth(authorization: str | None = Header(default=None)) -> None:
    status, msg = security.check_bearer(authorization)
    if status != 200:
        raise HTTPException(status, msg, headers={"WWW-Authenticate": "Bearer"} if status == 401 else None)


def _run(fn, *args, **kwargs):
    """Translate ServiceError into HTTP errors; anything else becomes a clean 500 message."""
    try:
        return fn(*args, **kwargs)
    except ServiceError as e:
        raise HTTPException(e.status, e.message) from e


def require_read_auth(authorization: str | None = Header(default=None)) -> None:
    """Read routes: public when DRIFTREV_PUBLIC_READ=true, else the bearer check."""
    if not _flag("DRIFTREV_PUBLIC_READ"):
        require_auth(authorization)


def refuse_if_read_only() -> None:
    if _flag("DRIFTREV_READ_ONLY"):
        raise HTTPException(403, "read-only deployment")


AUTH = [Depends(require_auth)]
READ = [Depends(require_read_auth)]
STATIC_BRIEF = "https://witold-andelie.github.io/stock_analysis_wentao/brief.md"


def _hosted_status() -> str | None:
    """Hosted (bundle-synced) deployment with an empty store: 'syncing' or 'unavailable'; else None."""
    if not _flag("DRIFTREV_BUNDLE_SYNC") or (artifacts.artifacts_dir() / artifacts.METRICS).exists():
        return None
    from . import bundle

    return "unavailable" if bundle.initial_sync_done() else "syncing"


def require_synced_data() -> None:
    """On a hosted instance an empty store means 'not synced yet', never 'no events': answer 503, not a placeholder."""
    state = _hosted_status()
    if state == "syncing":
        raise HTTPException(503, "Warming up: downloading the newest daily results. Retry in about 30 seconds.",
                            headers={"Retry-After": "30"})
    if state == "unavailable":
        raise HTTPException(503, f"Results are temporarily unavailable on this host. Retry later, or read the static "
                                 f"brief: {STATIC_BRIEF}", headers={"Retry-After": "300"})


DATA = [*READ, Depends(require_synced_data)]
WRITE = [Depends(refuse_if_read_only), Depends(require_auth)]


class PipelineRequest(BaseModel):
    mode: Literal["update", "file"] = Field("update", description="'update' downloads latest data; 'file' uses the local snapshot.")
    retrain: bool = Field(False, description="Refit the model before scoring.")


class PreviewRequest(BaseModel):
    max_positions: int | None = Field(None, ge=1, le=50, description="Max simultaneous positions (default 5).")
    capital: float | None = Field(None, gt=0, description="Capital for sizing; defaults to broker equity or 10000.")


class SubmitRequest(BaseModel):
    confirm: bool = Field(False, description="Must be true. Server also needs DRIFTREV_ALLOW_ORDERS=true.")


@app.get("/health", operation_id="health", summary="Service health (public)",
         description="Public liveness check: data_through, which artifacts exist, last pipeline run status.")
def health():
    h = service.health()
    if state := _hosted_status():
        h |= {"status": state, "message": "Warming up: downloading the newest daily results." if state == "syncing"
              else f"Results are temporarily unavailable on this host; static brief: {STATIC_BRIEF}"}
    return h


@app.get("/v1/markets", operation_id="list_markets", summary="Markets served (public)",
         description="Each market's code, name, currency, URL prefix and data date. Prefix any route with it, "
                     "e.g. /de/v1/signals/latest.")
def markets():
    out = []
    for prefix, code in MARKET_PREFIXES:
        with artifacts.use_market(code):
            h = health()
        m = config.MARKETS[code]
        out.append({"code": code, "name": m.name, "currency": m.currency, "prefix": prefix, "status": h["status"],
                    "data_through": h["data_through"], "generated_at": h["generated_at"]})
    return {"markets": out}


@app.get("/v1/signals/latest", dependencies=DATA, operation_id="get_latest_signals",
         summary="Latest actionable signals",
         description="Newest signals ranked by probability, with market regime and a plain-English summary to relay.")
def latest_signals(min_prob: float | None = Query(None, ge=0, le=1, description="Minimum probability."),
                   tier: str | None = Query(None, description="STRONG_BUY, BUY, WATCH, SKIP, AVOID or NO_CALL."),
                   event_family: str | None = Query(None, description="'earnings' or 'shock'."),
                   limit: int = Query(20, ge=1, le=200)):
    return _run(service.latest_signals, min_prob, tier, event_family, limit)


@app.get("/v1/events/recent", dependencies=DATA, operation_id="get_recent_events",
         summary="Recent events with probabilities",
         description="Earnings and crash-day events of the last N days with model probabilities.")
def recent_events(days: int = Query(30, ge=1, le=365), ticker: str | None = None,
                  event_family: str | None = Query(None, description="'earnings' or 'shock'."),
                  limit: int = Query(100, ge=1, le=1000)):
    return _run(service.recent_events, days, ticker, event_family, limit)


@app.get("/v1/tickers/{ticker}", dependencies=DATA, operation_id="get_ticker",
         summary="Ticker detail",
         description="Universe info, last ~60 daily bars, recent events/signals and any open signal for a ticker.")
def ticker(ticker: str):
    return _run(service.ticker_info, ticker)


@app.get("/v1/backtest/summary", dependencies=DATA, operation_id="get_backtest_summary",
         summary="Backtest metrics", description="Out-of-sample strategy metrics (CAGR, Sharpe, max drawdown) vs benchmarks.")
def backtest_summary():
    return _run(service.backtest_summary)


@app.get("/v1/backtest/trades", dependencies=DATA, operation_id="get_backtest_trades",
         summary="Backtest trades", description="Simulated trades, newest first.")
def backtest_trades(strategy: str | None = None, limit: int = Query(100, ge=1, le=5000)):
    return _run(service.backtest_trades, strategy, limit)


@app.get("/v1/backtest/equity", dependencies=DATA, operation_id="get_backtest_equity",
         summary="Backtest equity curves", description="Equity per strategy; weekly downsampled by default.")
def backtest_equity(strategy: str | None = None, weekly: bool = True):
    return _run(service.backtest_equity, strategy, weekly)


@app.get("/v1/model", dependencies=DATA, operation_id="get_model_info",
         summary="Model info", description="Model metrics, top feature importances and precision breakdown by dimension.")
def model(top_n: int = Query(15, ge=1, le=100), dimension: str | None = Query(None, description="Filter breakdown, e.g. 'event_family'.")):
    return _run(service.model_info, top_n, dimension)


@app.get("/v1/research", dependencies=DATA, operation_id="get_research",
         summary="Research tables",
         description="Without `table`: list available research tables plus the walk-forward and strategy-guide verdict blocks. "
                     "With `table` (model_comparison, composition, walkforward, holding_period, uniquely_correct, guide_arms, "
                     "guide_sensitivity, cost_stress, survivorship, pred_eval, vector_sims, calibration, capacity_study, cost_models): its rows.")
def research(table: str | None = Query(None, description="Table name; omit to list."),
             limit: int = Query(200, ge=1, le=5000)):
    return _run(service.research, table, limit)


@app.get("/v1/regime", dependencies=DATA, operation_id="get_regime",
         summary="Market regime", description="Fragility monitor state (NORMAL/ELEVATED/STRESSED) and its triggers.")
def regime():
    return _run(service.regime)


@app.post("/v1/pipeline/run", dependencies=WRITE, operation_id="run_pipeline", status_code=202,
          summary="Start pipeline run",
          description="Starts the data+model pipeline in a background thread (minutes). Returns job_id; 409 if one is running.")
def pipeline_run(req: PipelineRequest):
    return _run(service.start_pipeline, req.mode, req.retrain)


@app.get("/v1/jobs/{job_id}", dependencies=AUTH, operation_id="get_job_status",
         summary="Pipeline job status", description="Status (running/succeeded/failed), result or error of a job.")
def job(job_id: str):
    return _run(service.job_status, job_id)


@app.get("/v1/runs", dependencies=DATA, operation_id="get_runs",
         summary="Pipeline run log", description="Recent pipeline runs from the run log.")
def runs(limit: int = Query(20, ge=1, le=200)):
    return _run(service.runs, limit)


@app.post("/v1/orders/preview", dependencies=WRITE, operation_id="preview_orders",
          summary="Preview orders (dry run)",
          description="Sizes bracket orders for current BUY/STRONG_BUY signals. Never sends anything.")
def orders_preview(req: PreviewRequest | None = None):
    req = req or PreviewRequest()
    return _run(service.orders_preview, req.max_positions, req.capital)


@app.post("/v1/orders/submit", dependencies=WRITE, operation_id="submit_orders",
          summary="Submit orders (guarded)",
          description="Places the previewed DAY bracket orders at Alpaca. Requires confirm=true AND server env DRIFTREV_ALLOW_ORDERS=true.")
def orders_submit(req: SubmitRequest):
    return _run(service.orders_submit, req.confirm)


@app.get("/v1/portfolio", dependencies=WRITE, operation_id="get_portfolio",
         summary="Broker account and positions", description="Alpaca account summary, or a 'broker not configured' message.")
def portfolio():
    return _run(service.portfolio)


@app.get("/v1/agent/tools", dependencies=READ, operation_id="get_agent_tools",
         summary="Function-calling tool list", description="OpenAI/xAI function-calling tool definitions for this API.")
def agent_tools():
    from . import agent_tools as at

    return at.TOOLS


app.add_middleware(MarketPrefixMiddleware)


def is_api_path(path: str) -> bool:
    return any(path == p or path.startswith(p + "/") for p in API_PATHS)


class WebFiles:
    """Pure ASGI wrapper: serve the built web app (Vite dist) around the API, SPA fallback to index.html.

    API paths (also behind /us or /de) go to the API; /assets/* and top-level files come from the dist folder;
    every other GET returns index.html so client-side routes such as /de/signals load the app."""

    def __init__(self, api, directory: Path) -> None:
        self.api = api
        self.dir = Path(directory).resolve()
        self.index = self.dir / "index.html"

    def _file(self, path: str) -> Path | None:
        target = (self.dir / path.lstrip("/")).resolve()
        if target != self.dir and self.dir in target.parents and target.is_file():
            return target
        return None

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope.get("method") not in ("GET", "HEAD"):
            await self.api(scope, receive, send)
            return
        _, path = split_market(scope.get("path", ""))
        if is_api_path(path):
            await self.api(scope, receive, send)
            return
        found = self._file(path) if path != "/" else None
        if path.startswith("/assets/"):
            resp = (FileResponse(found, headers={"Cache-Control": "public, max-age=31536000, immutable"})
                    if found else PlainTextResponse("Not Found", status_code=404))
        elif found is not None and found.parent == self.dir and found.name != "index.html":
            resp = FileResponse(found)
        else:
            resp = FileResponse(self.index, headers={"Cache-Control": "no-cache"})
        await resp(scope, receive, send)


class AccessLog:
    """One line per request (not /health): method, path with query, status, duration and User-Agent, so the
    operator can tell which agent (ChatGPT-User, Grok, a browser) reached the service. No IP addresses."""

    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") == "/health":
            await self.inner(scope, receive, send)
            return
        start, status = time.perf_counter(), {"code": 0}

        async def _send(message):
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
            await send(message)

        try:
            await self.inner(scope, receive, _send)
        finally:
            headers = dict(scope.get("headers") or [])
            ua = headers.get(b"user-agent", b"-").decode("latin-1").replace('"', "'")[:200]
            qs = scope.get("query_string", b"").decode("latin-1")[:200]
            log.info('access %s %s%s %d %.0fms ua="%s"', scope.get("method"), scope.get("path"),
                     f"?{qs}" if qs else "", status["code"], (time.perf_counter() - start) * 1000, ua)


def build_asgi(web_dir: str | Path | None = None):
    """The API, wrapped in WebFiles when `web_dir` (or DRIFTREV_WEB_DIR) holds an index.html, and in AccessLog
    on a hosted instance (DRIFTREV_BUNDLE_SYNC or DRIFTREV_ACCESS_LOG)."""
    raw = web_dir if web_dir is not None else os.environ.get("DRIFTREV_WEB_DIR", "")
    inner = WebFiles(app, Path(raw)) if raw and (Path(raw) / "index.html").is_file() else app
    if _flag("DRIFTREV_BUNDLE_SYNC") or _flag("DRIFTREV_ACCESS_LOG"):
        return AccessLog(inner)
    return inner


asgi = build_asgi()

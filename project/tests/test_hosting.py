"""R5.1 read-only hosting: market-scoped artifacts, public read / read-only API, web app serving, bundle sync."""

from __future__ import annotations

import io
import json
import zipfile

import pandas as pd
import pytest
from conftest import _write
from fastapi.testclient import TestClient

from driftrev import api, artifacts, bundle, config


# ---------------------------------------------------------------- fixtures
@pytest.fixture
def two_markets(tmp_path, monkeypatch):
    """US artifacts in <root>/artifacts, DE artifacts in <root>/de/artifacts, different dates and tickers."""
    root = tmp_path / "data"
    us, de = root / "artifacts", root / "de" / "artifacts"
    for d in (us, de):
        d.mkdir(parents=True)
        _write(d)
    for d, date in ((us, "2026-11-27"), (de, "2026-11-26")):
        m = json.loads((d / "metrics.json").read_text())
        (d / "metrics.json").write_text(json.dumps(m | {"data_through": date, "generated_at": date}))
    sig = pd.read_parquet(de / "signals_latest.parquet")
    sig.assign(ticker=["SAP", "SIE", "BAS"]).to_parquet(de / "signals_latest.parquet", index=False)
    monkeypatch.setattr(config, "DATA_ROOT", root)
    monkeypatch.setattr(config, "ARTIFACTS_DIR", us)
    for k in ("DRIFTREV_PUBLIC_READ", "DRIFTREV_READ_ONLY", "DRIFTREV_API_TOKEN", "DRIFTREV_ALLOW_NO_AUTH",
              "ALPACA_API_KEY", "ALPACA_SECRET_KEY", "DRIFTREV_ALLOW_ORDERS"):
        monkeypatch.delenv(k, raising=False)
    return {"root": root, "us": us, "de": de}


# ---------------------------------------------------------------- market scope
def test_market_artifacts_dir_and_scope(two_markets):
    assert artifacts.market_artifacts_dir("us") == two_markets["us"]
    assert artifacts.market_artifacts_dir("de") == two_markets["de"]
    assert artifacts.artifacts_dir() == two_markets["us"]
    with artifacts.use_market("de"):
        assert artifacts.artifacts_dir() == two_markets["de"]
        assert artifacts.load_metrics()["data_through"] == "2026-11-26"
        with artifacts.use_market("us"):
            assert artifacts.artifacts_dir() == two_markets["us"]
        assert artifacts.artifacts_dir() == two_markets["de"]
    assert artifacts.artifacts_dir() == two_markets["us"]
    with pytest.raises(KeyError):
        artifacts.market_artifacts_dir("cn")


def test_api_market_prefix(two_markets, monkeypatch):
    monkeypatch.setenv("DRIFTREV_ALLOW_NO_AUTH", "true")
    c = TestClient(api.app)
    assert c.get("/health").json()["data_through"] == "2026-11-27"
    assert c.get("/us/health").json()["data_through"] == "2026-11-27"
    assert c.get("/de/health").json()["data_through"] == "2026-11-26"
    # sync endpoints run in a threadpool: the market scope must reach them
    assert c.get("/de/v1/signals/latest").json()["signals"][0]["ticker"] == "SAP"
    assert c.get("/us/v1/signals/latest").json()["signals"][0]["ticker"] == "AAA"
    assert c.get("/v1/signals/latest").json()["signals"][0]["ticker"] == "AAA"
    assert c.get("/de/v1/signals/latest?tier=BUY").json()["signals"][0]["ticker"] == "SIE"
    assert c.get("/debug").status_code == 404           # '/debug' is not the '/de' prefix


def test_markets_endpoint(two_markets, monkeypatch):
    for token in (None, "secret"):
        if token:
            monkeypatch.setenv("DRIFTREV_API_TOKEN", token)
        r = TestClient(api.app).get("/v1/markets")
        assert r.status_code == 200
        ms = r.json()["markets"]
        assert [m["code"] for m in ms] == ["us", "de"]
        assert [m["prefix"] for m in ms] == ["/us", "/de"]
        assert [m["data_through"] for m in ms] == ["2026-11-27", "2026-11-26"]
        assert [m["currency"] for m in ms] == ["USD", "EUR"] and all(m["status"] == "ok" for m in ms)


def test_public_read_and_read_only(two_markets, monkeypatch):
    monkeypatch.setenv("DRIFTREV_API_TOKEN", "secret")
    c = TestClient(api.app)
    auth = {"Authorization": "Bearer secret"}
    assert c.get("/v1/regime").status_code == 401
    assert c.post("/v1/orders/submit", json={"confirm": True}).status_code == 401
    monkeypatch.setenv("DRIFTREV_PUBLIC_READ", "true")
    for path in ("/v1/signals/latest", "/v1/events/recent", "/v1/tickers/AAA", "/v1/backtest/summary",
                 "/v1/backtest/trades", "/v1/backtest/equity", "/v1/model", "/v1/research", "/v1/regime", "/v1/runs",
                 "/v1/agent/tools", "/de/v1/signals/latest"):
        assert c.get(path).status_code == 200, path
    assert c.get("/v1/portfolio").status_code == 401
    assert c.get("/v1/jobs/x").status_code == 401
    assert c.post("/v1/orders/preview", json={}).status_code == 401
    monkeypatch.setenv("DRIFTREV_READ_ONLY", "true")
    for method, path, body in (("post", "/v1/pipeline/run", {"mode": "update"}), ("post", "/v1/orders/preview", {}),
                               ("post", "/v1/orders/submit", {"confirm": True}), ("get", "/v1/portfolio", None)):
        for headers in ({}, auth):
            kw = {"headers": headers} | ({"json": body} if body is not None else {})
            r = getattr(c, method)(path, **kw)
            assert r.status_code == 403 and r.json()["detail"] == "read-only deployment", (path, headers)
    assert c.get("/v1/regime").status_code == 200


def test_empty_signal_day_is_not_missing_data(two_markets, monkeypatch):
    monkeypatch.setenv("DRIFTREV_ALLOW_NO_AUTH", "true")
    sig = pd.read_parquet(two_markets["de"] / "signals_latest.parquet")
    sig.iloc[0:0].to_parquet(two_markets["de"] / "signals_latest.parquet", index=False)
    j = TestClient(api.app).get("/de/v1/signals/latest").json()
    assert j["count"] == 0 and j["data_through"] == "2026-11-26" and "No pipeline artifacts" not in j["summary"]
    assert j["regime_detail"]["state"] == "NORMAL"


def test_feature_importance_top_n_per_model(two_markets, monkeypatch):
    monkeypatch.setenv("DRIFTREV_ALLOW_NO_AUTH", "true")
    pd.DataFrame({"model": ["tree"] * 3 + ["lgbm"] * 3, "feature": ["a", "b", "c", "a", "d", "e"],
                  "importance": [0.9, 0.5, 0.1, 300.0, 200.0, 100.0]}).to_parquet(
        two_markets["us"] / "feature_importance.parquet", index=False)
    fi = TestClient(api.app).get("/v1/model?top_n=2").json()["feature_importance"]
    assert [(f["model"], f["feature"]) for f in fi] == [("lgbm", "a"), ("lgbm", "d"), ("tree", "a"), ("tree", "b")]


# ---------------------------------------------------------------- web app
def test_web_static_and_spa_fallback(two_markets, tmp_path, monkeypatch):
    monkeypatch.setenv("DRIFTREV_ALLOW_NO_AUTH", "true")
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><div id=root></div>")
    (dist / "assets" / "app.js").write_text("console.log(1)")
    (dist / "favicon.svg").write_text("<svg/>")
    (tmp_path / "secret.txt").write_text("nope")
    c = TestClient(api.build_asgi(dist))
    for path in ("/", "/us/signals", "/de/ticker/SAP", "/de", "/track-record"):
        r = c.get(path)
        assert r.status_code == 200 and "id=root" in r.text, path
    r = c.get("/assets/app.js")
    assert r.status_code == 200 and r.text == "console.log(1)" and "immutable" in r.headers["cache-control"]
    assert c.get("/assets/missing.js").status_code == 404
    assert c.get("/favicon.svg").text == "<svg/>"
    assert "nope" not in c.get("/../secret.txt").text and "nope" not in c.get("/assets/../../secret.txt").text
    assert c.get("/v1/signals/latest").json()["count"] == 3
    assert c.get("/de/v1/signals/latest").json()["signals"][0]["ticker"] == "SAP"
    assert c.get("/openapi.json").json()["info"]["title"]
    assert "swagger" in c.get("/docs").text.lower()
    r = c.get("/v1/nope")
    assert r.status_code == 404 and r.headers["content-type"].startswith("application/json")
    assert api.build_asgi(tmp_path / "missing") is api.app
    assert TestClient(api.app).get("/").status_code == 404


# ---------------------------------------------------------------- bundle sync
class FakeResp:
    def __init__(self, status=200, payload=None, body=b"", headers=None):
        self.status_code, self._payload, self._body, self.headers = status, payload, body, headers or {}

    def json(self):
        return self._payload

    def iter_content(self, chunk_size=1):
        for i in range(0, len(self._body), 4):
            yield self._body[i:i + 4]


class FakeSession:
    """Routes GETs by URL; records (url, headers) for every call."""

    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def get(self, url, params=None, headers=None, **kw):
        key = url + (f"?page={params['page']}" if params and "page" in params else "")
        self.calls.append((key, dict(headers or {})))
        return self.routes[key]() if callable(self.routes[key]) else self.routes[key]


def _art(i, name, created, expired=False, branch="main"):
    return {"id": i, "name": name, "created_at": created, "expired": expired,
            "workflow_run": {"head_branch": branch}, "archive_download_url": f"https://api.github.com/zip/{i}"}


LIST = f"{bundle.API}/repos/{config.SETTINGS.serving.github_repo}/actions/artifacts"


def test_bundle_latest_artifact_selection():
    page1 = [_art(i, "github-pages", "2026-11-28T12:00:00Z") for i in range(90)] + [
        _art(100, "driftrev-results-2026-11-25-1", "2026-11-26T13:00:00Z"),
        _art(101, "driftrev-results-2026-11-27-3", "2026-11-28T12:51:49Z"),
        _art(102, "driftrev-results-2026-11-28-4", "2026-11-29T12:00:00Z", expired=True),
        _art(103, "driftrev-results-2026-11-28-5", "2026-11-29T13:00:00Z", branch="feature"),
        _art(104, "driftrev-de-results-2026-11-27-2", "2026-11-28T00:38:32Z")] + [
        _art(200 + i, "github-pages", "2026-11-20T00:00:00Z") for i in range(5)]
    page2 = [_art(300, "driftrev-de-results-2026-11-20-0", "2026-11-21T00:00:00Z")]
    sess = FakeSession({LIST + "?page=1": FakeResp(payload={"artifacts": page1}),
                        LIST + "?page=2": FakeResp(payload={"artifacts": page2})})
    assert bundle.latest_artifact("driftrev-results-", token="t", session=sess)["id"] == 101
    assert bundle.latest_artifact("driftrev-de-results-", token="t", session=sess)["id"] == 104
    assert all(h["Authorization"] == "Bearer t" for _, h in sess.calls)
    assert bundle.latest_artifact("nothing-", token="t", session=sess) is None


def test_bundle_download_strips_auth_on_redirect(monkeypatch):
    art = _art(1, "driftrev-results-x", "2026-11-28T00:00:00Z")
    sess = FakeSession({art["archive_download_url"]: FakeResp(302, headers={"Location": "https://blob.example/z"}),
                        "https://blob.example/z": FakeResp(200, body=b"0123456789")})
    assert bundle.download_artifact(art, token="tok", session=sess) == b"0123456789"
    (u1, h1), (u2, h2) = sess.calls
    assert h1["Authorization"] == "Bearer tok" and "Authorization" not in h2 and u2 == "https://blob.example/z"
    small = config.Serving(bundle_max_bytes=5)
    monkeypatch.setattr(bundle, "_settings", lambda: small)
    with pytest.raises(ValueError):
        bundle.download_artifact(art, token="tok", session=sess)
    bad = FakeSession({art["archive_download_url"]: FakeResp(403)})
    with pytest.raises(RuntimeError, match="403") as err:
        bundle.download_artifact(art, token="tok", session=bad)
    assert "tok" not in str(err.value)


def _zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_bundle_extract_allowlist(tmp_path):
    dest = tmp_path / "out" / "artifacts"
    data = _zip({"artifacts/a.parquet": b"A", "artifacts/metrics.json": b"{}", "artifacts/run_log.jsonl": b"\n",
                 "site/index.html": b"<html>", "artifacts/../evil.parquet": b"E", "artifacts/sub/x.parquet": b"X",
                 "artifacts/notes.txt": b"N", "../escape.parquet": b"E"})
    assert bundle.extract_bundle(data, dest) == ["a.parquet", "metrics.json", "run_log.jsonl"]
    assert sorted(p.name for p in dest.iterdir()) == ["a.parquet", "metrics.json", "run_log.jsonl"]
    assert not (tmp_path / "out" / "evil.parquet").exists() and not (tmp_path / "escape.parquet").exists()
    assert (dest / "a.parquet").read_bytes() == b"A"


def test_bundle_sync_market_states(two_markets, monkeypatch):
    monkeypatch.delenv("DRIFTREV_GITHUB_TOKEN", raising=False)
    sess = FakeSession({})
    assert bundle.sync_market("de", session=sess) == {"market": "de", "error": "DRIFTREV_GITHUB_TOKEN not set"}
    assert sess.calls == []
    art = _art(7, "driftrev-de-results-2026-11-28-9", "2026-11-29T00:00:00Z")
    downloads = []
    sess = FakeSession({LIST + "?page=1": FakeResp(payload={"artifacts": [art]}),
                        art["archive_download_url"]: lambda: downloads.append(1) or FakeResp(
                            200, body=_zip({"artifacts/metrics.json": b'{"data_through": "2026-11-28"}'}))})
    monkeypatch.setenv("DRIFTREV_GITHUB_TOKEN", "tok")
    rep = bundle.sync_market("de", session=sess)
    assert rep["market"] == "de" and rep["files"] == 1 and rep["name"] == art["name"]
    with artifacts.use_market("de"):
        assert artifacts.load_metrics()["data_through"] == "2026-11-28"
    state = json.loads((two_markets["de"] / "bundle.json").read_text())
    assert state["artifact_id"] == 7 and state["name"] == art["name"]
    assert bundle.sync_market("de", session=sess) == {"market": "de", "skipped": True, "name": art["name"]}
    assert bundle.sync_market("de", session=sess, force=True)["files"] == 1 and len(downloads) == 2
    assert (two_markets["us"] / "metrics.json").exists() and not (two_markets["us"] / "bundle.json").exists()

    def boom(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr(bundle, "sync_market", boom)
    reps = bundle.sync_all()
    assert [r["market"] for r in reps] == ["us", "de"] and all("RuntimeError: down" == r["error"] for r in reps)


# ---------------------------------------------------------------- warm-up after a cold start (2026-12-03)
def test_hosted_empty_store_answers_503_not_placeholder(two_markets, monkeypatch):
    """A free instance wakes with an empty store: data routes say 'retry', /health and /v1/markets say 'syncing'."""
    import threading

    monkeypatch.setenv("DRIFTREV_BUNDLE_SYNC", "true")
    monkeypatch.setenv("DRIFTREV_PUBLIC_READ", "true")
    monkeypatch.setattr(bundle, "_INITIAL", threading.Event())
    for f in two_markets["us"].iterdir():
        f.unlink()  # the US store is still empty, the German one is synced
    c = TestClient(api.app)
    r = c.get("/us/v1/signals/latest")
    assert r.status_code == 503 and r.headers["Retry-After"] == "30" and "Warming up" in r.json()["detail"]
    assert c.get("/de/v1/signals/latest").status_code == 200
    assert c.get("/v1/agent/tools").status_code == 200  # needs no data
    h = c.get("/health")
    assert h.status_code == 200 and h.json()["status"] == "syncing"  # Render's health check must keep passing
    assert {m["code"]: m["status"] for m in c.get("/v1/markets").json()["markets"]} == {"us": "syncing", "de": "ok"}
    bundle._INITIAL.set()  # first sync finished but the store is still empty: unavailable, point at the static brief
    r = c.get("/us/v1/regime")
    assert r.status_code == 503 and r.headers["Retry-After"] == "300" and "brief.md" in r.json()["detail"]
    assert c.get("/health").json()["status"] == "unavailable"
    monkeypatch.delenv("DRIFTREV_BUNDLE_SYNC")  # local/dev: an empty store keeps the 'run the pipeline' answer
    assert c.get("/us/v1/signals/latest").status_code == 200


def test_startup_waits_for_first_sync(two_markets, monkeypatch):
    """The port opens only after the first sync (bounded), so the request that woke the instance gets data."""
    import threading
    import time

    monkeypatch.setenv("DRIFTREV_BUNDLE_SYNC", "true")
    monkeypatch.setattr(bundle, "_INITIAL", threading.Event())
    monkeypatch.setattr(bundle, "_THREAD", None)
    calls = []

    def slow_sync():
        time.sleep(0.3)
        calls.append(time.monotonic())
        return [{"market": "us", "skipped": True}, {"market": "de", "skipped": True}]

    monkeypatch.setattr(bundle, "sync_all", slow_sync)
    monkeypatch.setattr(bundle, "_settings", lambda: config.Serving(bundle_refresh_hours=1000))
    t0 = time.monotonic()
    with TestClient(api.app):
        assert calls and calls[0] >= t0 + 0.3 and bundle.initial_sync_done()
    # a sync that outlives the bound does not block startup forever
    monkeypatch.setattr(bundle, "_INITIAL", threading.Event())
    monkeypatch.setattr(bundle, "_THREAD", None)
    monkeypatch.setattr(bundle, "sync_all", lambda: time.sleep(5) or [])
    monkeypatch.setattr(config, "SETTINGS", config.dataclasses.replace(
        config.SETTINGS, serving=config.Serving(initial_sync_wait_s=0.2)))
    t0 = time.monotonic()
    with TestClient(api.app):
        assert time.monotonic() - t0 < 3 and not bundle.initial_sync_done()


def test_access_log_records_user_agent(two_markets, monkeypatch, caplog):
    import logging

    monkeypatch.setenv("DRIFTREV_ACCESS_LOG", "true")
    monkeypatch.setenv("DRIFTREV_PUBLIC_READ", "true")
    c = TestClient(api.build_asgi(""))
    ua = "Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko); compatible; ChatGPT-User/1.0; +https://openai.com/bot"
    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        c.get("/de/v1/signals/latest?limit=3&probe=x1", headers={"User-Agent": ua})
        c.get("/health", headers={"User-Agent": ua})
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("access ")]
    assert len(lines) == 1  # /health (Render's own checks every 5 s) is not logged
    assert lines[0].startswith("access GET /de/v1/signals/latest?limit=3&probe=x1 200 ") and "ChatGPT-User/1.0" in lines[0]
    monkeypatch.delenv("DRIFTREV_ACCESS_LOG")
    assert api.build_asgi("") is api.app  # off unless hosted or asked for

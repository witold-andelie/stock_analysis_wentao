"""The Streamlit dashboard renders every tab without exceptions (fixture artifacts and empty store)."""

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")


def test_dashboard_renders_with_artifacts(art_dir):
    (art_dir / "metrics.json").write_text(json.dumps({
        "data_through": "2026-11-13", "universe_size": 3, "regime": {"state": "normal"},
        "strategies": [{"name": "model_top5", "cagr": 0.1, "sharpe": 1.0, "max_drawdown": -0.1,
                        "report_card": {"profit_factor": 1.5}}],
        "benchmarks": [{"name": "SPY_buy_hold", "cagr": 0.12, "sharpe": 1.1, "max_drawdown": -0.2}],
        "guide": {"verdict": "release does NOT add value"}, "walkforward": {"cagr": 0.08}}))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 8


def test_dashboard_renders_empty(empty_art_dir):
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, at.exception


def test_dashboard_market_switch(art_dir):
    """R5.1 mirror: the sidebar switches between the US and German stores; an empty store still renders."""
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert at.sidebar.radio[0].options == ["United States · S&P 1500", "Germany · DAX, MDAX, SDAX"]
    at.sidebar.radio[0].set_value("de").run()
    assert not at.exception, at.exception


def test_dashboard_hosted_syncs_bundle(art_dir, monkeypatch):
    """With a token (Streamlit Cloud secret) the newest Run Artifacts are synced; the token is never shown."""
    from driftrev import bundle

    calls = []
    monkeypatch.setenv("DRIFTREV_GITHUB_TOKEN", "github_pat_test_value")
    monkeypatch.setattr(bundle, "sync_all", lambda: calls.append(1) or [
        {"market": "us", "name": "driftrev-results-2026-11-27-1", "files": 10},
        {"market": "de", "error": "HTTPError: 401"}])
    import streamlit as st

    st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, at.exception
    assert calls == [1]
    captions = " ".join(c.value for c in at.sidebar.caption)
    assert "US: synced driftrev-results-2026-11-27-1" in captions and "DE: sync failed (HTTPError)" in captions
    assert "github_pat_test_value" not in str([e.value for e in at.sidebar.caption] + [e.value for e in at.sidebar.markdown])


def test_dashboard_explains_failed_sync(empty_art_dir, monkeypatch):
    """An empty hosted dashboard says why: the sync error is shown, not 'run the pipeline'."""
    from driftrev import bundle

    monkeypatch.setenv("DRIFTREV_GITHUB_TOKEN", "github_pat_test_value")
    monkeypatch.setattr(bundle, "sync_all", lambda: [{"market": "us", "error": "HTTPError: 401 Client Error"},
                                                     {"market": "de", "error": "HTTPError: 401 Client Error"}])
    import streamlit as st

    st.cache_resource.clear()  # another test may have cached a successful sync in this process
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, at.exception
    assert any("401 Client Error" in e.value for e in at.error)
    assert not any("Run the pipeline" in i.value for i in at.info)


def test_dashboard_sync_drops_stale_cache(art_dir, monkeypatch):
    """Frames read before a sync (empty store) must not hide the newly synced files for the cache TTL."""
    import streamlit as st

    from driftrev import bundle

    st.cache_resource.clear()
    st.cache_data.clear()
    real = (art_dir / "signals_latest.parquet").read_bytes()
    (art_dir / "signals_latest.parquet").unlink()
    at = AppTest.from_file(APP, default_timeout=60).run()  # no token yet: empty signals get cached
    assert not at.exception, at.exception

    def sync():
        (art_dir / "signals_latest.parquet").write_bytes(real)
        return [{"market": "us", "name": "driftrev-results-x", "files": 10}, {"market": "de", "skipped": True}]

    monkeypatch.setenv("DRIFTREV_GITHUB_TOKEN", "github_pat_test_value")
    monkeypatch.setattr(bundle, "sync_all", sync)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, at.exception
    assert at.metric[2].label == "Signals" and at.metric[2].value != "0"


def test_dashboard_signal_free_day_is_not_missing_data(art_dir):
    """A run whose newest session has no events says so; it does not ask to run the pipeline."""
    import streamlit as st

    st.cache_data.clear()
    (art_dir / "metrics.json").write_text(json.dumps({"data_through": "2026-11-27", "regime": {"state": "elevated"}}))
    (art_dir / "signals_latest.parquet").unlink()
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, at.exception
    infos = [i.value for i in at.info]
    assert any("No events on 2026-11-27" in v for v in infos)
    assert not any("Run the pipeline" in v for v in infos)

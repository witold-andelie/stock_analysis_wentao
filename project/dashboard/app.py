"""Streamlit monitoring dashboard. Reads pipeline ARTIFACTS only (never the DuckDB warehouse).

  PYTHONPATH=src streamlit run dashboard/app.py
Single page with tabs on purpose (no pages/ dir: avoids multipage auto-discovery bugs).

Hosted mirror (R5.1, Streamlit Community Cloud): main file `project/dashboard/app.py`, dependencies from
`dashboard/requirements.txt`, secret `DRIFTREV_GITHUB_TOKEN` (fine-grained, this repository, Actions: read).
With the token set, the newest daily Run Artifact of each market is synced on the first visit and every
6 hours (driftrev.bundle), independently of the Render web app. Without it the dashboard reads local artifacts.
"""

from __future__ import annotations

import os
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Drift or Reversal", layout="wide")


def _secret(key: str) -> str:
    """Streamlit secret at the top level or inside one [section]; never displayed or logged."""
    try:
        if st.secrets.get(key):
            return str(st.secrets[key])
        for value in st.secrets.values():
            if hasattr(value, "get") and value.get(key):
                return str(value[key])
    except Exception:  # noqa: BLE001 - no secrets.toml locally
        pass
    return ""


if not os.environ.get("DRIFTREV_GITHUB_TOKEN") and _secret("DRIFTREV_GITHUB_TOKEN"):
    # Streamlit Community Cloud: the token comes from the app's secrets; synced files go to a temp dir
    os.environ["DRIFTREV_GITHUB_TOKEN"] = _secret("DRIFTREV_GITHUB_TOKEN")
    os.environ.setdefault("DRIFTREV_DATA_DIR", str(Path(tempfile.gettempdir()) / "driftrev-data"))

from driftrev import artifacts, bundle, config  # noqa: E402 - after the secret reaches the environment

RENDER_URL = "https://driftrev.onrender.com"
MARKET_LABELS = {"us": "United States · S&P 1500", "de": "Germany · DAX, MDAX, SDAX"}
HOSTED = bool(os.environ.get("DRIFTREV_GITHUB_TOKEN"))
ON_CLOUD = Path(__file__).resolve().as_posix().startswith("/mount/src/")  # Streamlit Community Cloud checkout


@st.cache_resource(ttl=bundle._settings().bundle_refresh_hours * 3600, show_spinner="Fetching the newest daily results…")
def _sync() -> list[dict]:
    """Hosted mode: newest Run Artifact per market, at most once per refresh period for all visitors."""
    reports = bundle.sync_all()
    if any(r.get("files") for r in reports):
        # new files on disk: drop frames cached before them (e.g. an empty read before the secret was set)
        st.cache_data.clear()
    return reports


def _scope(market: str):
    """The default market reads config.ARTIFACTS_DIR; the other one its own store (artifacts.use_market)."""
    return nullcontext() if market == config.MARKET.code else artifacts.use_market(market)


@st.cache_data(ttl=300)
def _frame(market: str, name: str) -> pd.DataFrame:
    with _scope(market):
        return artifacts.load_frame(name)


@st.cache_data(ttl=300)
def _metrics(market: str) -> dict:
    with _scope(market):
        return artifacts.load_metrics()


def _run_log(market: str) -> list:
    with _scope(market):
        return artifacts.load_run_log(50)


def _empty(what: str) -> None:
    """Say why there is nothing to show: missing secret, failed sync, or no local pipeline run."""
    failed = next((r for r in sync_reports if r.get("market") == market and r.get("error")), None)
    if ON_CLOUD and not HOSTED:
        st.warning("This hosted dashboard has no `DRIFTREV_GITHUB_TOKEN` secret, so it cannot fetch the daily results. "
                   "App menu → Settings → Secrets, add the line `DRIFTREV_GITHUB_TOKEN = \"github_pat_...\"` "
                   "(fine-grained token: this repository, Actions: read), save, then reboot the app. "
                   f"Meanwhile the results are on {RENDER_URL}.")
    elif failed:
        st.error(f"Fetching the {MARKET_LABELS.get(market, market)} results failed: {failed['error'][:200]}. "
                 "Check that the token covers this repository with Actions: read and has not expired, then use "
                 f"**Retry sync** in the sidebar. Meanwhile the results are on {RENDER_URL}.")
    elif m:  # the run exists; this part of it is simply empty (e.g. a day without events)
        st.info(f"No {what} in the latest run (data through {m.get('data_through', '?')}).")
    else:
        st.info(f"No {what} yet. Run the pipeline: `python -m driftrev.pipeline --mode update`.")


sync_reports = _sync() if HOSTED else []
with st.sidebar:
    st.header("Drift or Reversal")
    codes = list(MARKET_LABELS)
    market = st.radio("Market", codes, index=codes.index(config.MARKET.code) if config.MARKET.code in codes else 0,
                      format_func=MARKET_LABELS.get)
    if st.button("Refresh"):
        st.cache_data.clear()
    st.markdown(f"Main web app: [{RENDER_URL[8:]}]({RENDER_URL})")
    if HOSTED:
        for rep in sync_reports:
            st.caption(f"{rep['market'].upper()}: " + (f"sync failed ({rep['error'].split(':')[0]})" if rep.get("error")
                                                       else f"synced {rep.get('name', '')}"))
        if any(r.get("error") for r in sync_reports) and st.button("Retry sync"):
            _sync.clear()
            st.rerun()
    elif ON_CLOUD:
        st.caption("Data sync off: the `DRIFTREV_GITHUB_TOKEN` secret is not set.")
    st.caption("Research output, not investment advice. Read-only: no orders are placed.")

m = _metrics(market)

st.title("Drift or Reversal? Signal monitor")
t_over, t_sig, t_eq, t_tr, t_model, t_res, t_guide, t_runs = st.tabs(
    ["Overview", "Latest signals", "Equity curves", "Trades", "Model", "Research", "Rolling-window guide", "Pipeline runs"])

with t_over:
    if not m:
        _empty("metrics")
    else:
        sig = _frame(market, "signals")
        reg = (m.get("regime") or {})
        c = st.columns(4)
        c[0].metric("Data through", str(m.get("data_through", "?")))
        c[1].metric("Regime", str(reg.get("state") or reg.get("regime_state") or "?"))
        c[2].metric("Signals", len(sig))
        c[3].metric("Universe", m.get("universe_size", "?"))
        strategies = m.get("strategies") or []
        if strategies:
            best = max(strategies, key=lambda s: s.get("sharpe") or -9)
            # the market's index (SPY / DAX buy & hold), not the HW1 momentum benchmark
            spy = next((b for b in m.get("benchmarks", []) if str(b.get("name", b.get("strategy", ""))).endswith("_buy_hold")), {})
            index_name = str(spy.get("name", "index")).split("_")[0]
            st.subheader(f"Best strategy: {best.get('name', best.get('strategy', '?'))}")
            k = st.columns(3)
            for col, key in zip(k, ("cagr", "sharpe", "max_drawdown")):
                v, b = best.get(key), spy.get(key)
                col.metric(key.upper(), f"{v:.2f}" if isinstance(v, (int, float)) else "n/a",
                           f"{index_name} {b:.2f}" if isinstance(b, (int, float)) else None, delta_color="off")
            table = pd.DataFrame(strategies + (m.get("benchmarks") or [])).drop(columns=["report_card"], errors="ignore")
            st.dataframe(table, use_container_width=True)

with t_sig:
    sig = _frame(market, "signals")
    if sig.empty and m:
        st.info(f"No events on {m.get('data_through', 'the latest session')}: no earnings release, crash day or "
                "breakout qualified, so there is nothing to rate. Recent events are on the Trades and Overview tabs "
                f"and on {RENDER_URL}/{market}/signals.")
    elif sig.empty:
        _empty("signals")
    else:
        tiers = st.multiselect("Tier", sorted(sig["tier"].dropna().unique()), default=[t for t in ("STRONG_BUY", "BUY") if t in set(sig["tier"])])
        view = sig[sig["tier"].isin(tiers)] if tiers else sig
        st.dataframe(view.sort_values("prob", ascending=False), use_container_width=True)

with t_eq:
    eq = _frame(market, "equity")
    if eq.empty:
        _empty("equity curves")
    else:
        fig = px.line(eq, x="date", y="equity", color="strategy",
                      log_y=st.checkbox("Log scale", value=False))
        st.plotly_chart(fig, use_container_width=True)

with t_tr:
    tr = _frame(market, "trades")
    if tr.empty:
        _empty("trades")
    else:
        strat = st.selectbox("Strategy", ["(all)"] + sorted(tr["strategy"].unique()))
        view = tr if strat == "(all)" else tr[tr["strategy"] == strat]
        st.dataframe(view.sort_values("entry_date", ascending=False), use_container_width=True)
        if "ret_net" in view:
            st.plotly_chart(px.histogram(view, x="ret_net", nbins=50, title="Net return per trade"),
                            use_container_width=True)

with t_model:
    imp, br = _frame(market, "importance"), _frame(market, "breakdown")
    if imp.empty and br.empty:
        _empty("model artifacts")
    if not imp.empty:
        if "model" in imp:  # each fitted model has its own importance scale: show one at a time
            imp = imp[imp["model"] == st.selectbox("Fitted model", list(imp["model"].unique()))]
        top = imp.sort_values("importance", ascending=False).head(20)
        st.plotly_chart(px.bar(top, x="importance", y="feature", orientation="h").update_yaxes(autorange="reversed"),
                        use_container_width=True)
    if not br.empty:
        dim = st.selectbox("Dimension", sorted(br["dimension"].unique()))
        st.dataframe(br[br["dimension"] == dim], use_container_width=True)

with t_res:
    wf_m = m.get("walkforward") or {}
    wf_eq = _frame(market, "walkforward_equity.parquet")
    st.subheader("Walk-forward track record (yearly expanding refits, stitched out-of-sample)")
    if wf_m:
        st.json({k: v for k, v in wf_m.items() if not isinstance(v, (list, dict))}, expanded=False)
    if not wf_eq.empty and {"date", "equity"} <= set(wf_eq.columns):
        color = "strategy" if "strategy" in wf_eq else None
        st.plotly_chart(px.line(wf_eq, x="date", y="equity", color=color, log_y=True), use_container_width=True)
    elif not wf_m:
        _empty("walk-forward results")
    for title, name in (("Model variants (validation picks; test shown for reference)", "model_comparison.parquet"),
                        ("Book composition rules (decided on validation)", "composition.parquet"),
                        ("Holding-period study (HW2 Q3)", "holding_period.parquet"),
                        ("Uniquely-correct predictions (HW3)", "uniquely_correct.parquet"),
                        ("Capacity-aware thresholds (HW4)", "capacity_study.parquet"),
                        ("Cost models: flat vs cap-aware", "cost_models.parquet"),
                        ("Filing text event study (R4)", "filing_text_study.parquet"),
                        ("Survivorship: current members vs point-in-time universe", "survivorship.parquet")):
        df = _frame(market, name)
        st.subheader(title)
        if df.empty:
            st.caption("not produced yet")
        else:
            st.dataframe(df.astype({c: str for c in df.columns if df[c].dtype == "object"}), use_container_width=True)

with t_guide:
    g = m.get("guide") or {}
    if not g:
        _empty("rolling-window analysis")
    else:
        st.markdown(f"**Key causal test:** {g.get('key_causal_test')}  \n**Verdict:** {g.get('verdict')}  \n"
                    f"**Arm D:** {g.get('arm_d')}")
        arms = _frame(market, "guide_arms.parquet")
        if not arms.empty:
            st.dataframe(arms, use_container_width=True)
        cards = [{"name": s["name"], "cagr": s.get("cagr"), "sharpe": s.get("sharpe"), "max_drawdown": s.get("max_drawdown"),
                  **{k: v for k, v in (s.get("report_card") or {}).items() if not isinstance(v, (dict, list))}}
                 for s in (m.get("strategies") or []) if s["name"].startswith("guide_")]
        if cards:
            st.subheader("Report card (guide Section 9.3), identical execution & risk framework")
            st.dataframe(pd.DataFrame(cards), use_container_width=True)
        stress = _frame(market, "cost_stress.parquet")
        if not stress.empty:
            st.subheader("Cost stress test")
            st.dataframe(stress.pivot_table(index="strategy", columns="cost_mult", values="cagr"), use_container_width=True)

with t_runs:
    log = _run_log(market)
    if not log:
        _empty("pipeline runs")
    else:
        st.dataframe(pd.DataFrame(log).iloc[::-1], use_container_width=True)

"""Static results report (OPM SD7 · Reporting): artifacts -> data/site/ for GitHub Pages.

Writes `index.html` (self-contained, no JS), `summary.md` (for the Actions job summary),
`signals.json`, `events_recent.json` and `metrics.json` (machine-readable, so a 24/7 agent can
read results from Pages even when the API is not deployed).

`write_brief` adds a small two-market brief at the Pages root (`brief.md`, `brief.json`, `brief.html`,
a few KB each) for personal agents: always on (no cold start), one fetch for both markets.

    python -m driftrev.report                 # this market's site under data/site/
    python -m driftrev.report brief pages     # brief.* from pages/ (US) and pages/de/ (Germany)
"""

from __future__ import annotations

import html
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from . import artifacts, config

SIG_COLS = ["date", "ticker", "company", "event_family", "ret_1d", "prob", "tier", "expected_net_return",
            "entry_ref_price", "stop_loss_price", "take_profit_price", "exit_by_date", "edgar_category"]
PCT = {"ret_1d", "expected_net_return", "cagr", "max_drawdown", "win_rate", "avg_trade_ret", "volatility"}


def _fmt(col: str, v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "–"
    if isinstance(v, float):
        return f"{v:.1%}" if col in PCT else f"{v:.3f}" if abs(v) < 100 else f"{v:,.0f}"
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d")
    return str(v)


def _table_html(df: pd.DataFrame, cols: list[str]) -> str:
    cols = [c for c in cols if c in df]
    if df.empty or not cols:
        return "<p class='muted'>No rows.</p>"
    head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(_fmt(c, r[c]))}</td>" for c in cols) + "</tr>"
                   for _, r in df.iterrows())
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def _table_md(df: pd.DataFrame, cols: list[str]) -> str:
    cols = [c for c in cols if c in df]
    if df.empty or not cols:
        return "_No rows._\n"
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(_fmt(c, r[c]) for c in cols) + " |" for _, r in df.iterrows()]
    return "\n".join(lines) + "\n"


PALETTE = ["var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)"]


def equity_svg(eq: pd.DataFrame, names: list[str], width: int = 900, height: int = 280) -> str:
    """Log-scale equity lines as inline SVG (no JS, no external libraries). Each series is
    rebased to 1.0 at its first point so strategies and benchmarks share one axis."""
    import math
    names = [n for n in names if n in set(eq.get("strategy", []))]
    if eq.empty or not names:
        return "<p class='muted'>No equity curves yet.</p>"
    w = eq[eq["strategy"].isin(names)].pivot_table(index="date", columns="strategy", values="equity").sort_index().ffill()
    w = w.resample("W").last().dropna(how="all")
    w = w / w.bfill().iloc[0]
    lo, hi = math.log(max(w.min().min(), 1e-6)), math.log(w.max().max())
    pad_l, pad_b, pad_t = 48, 22, 10
    x0, x1 = w.index[0].value, w.index[-1].value

    def xy(ts, v):
        x = pad_l + (ts.value - x0) / max(x1 - x0, 1) * (width - pad_l - 8)
        y = pad_t + (hi - math.log(v)) / max(hi - lo, 1e-9) * (height - pad_t - pad_b)
        return f"{x:.1f},{y:.1f}"

    parts = []
    for k in range(5):  # horizontal grid on the log scale
        val = math.exp(lo + (hi - lo) * k / 4)
        y = pad_t + (hi - math.log(val)) / max(hi - lo, 1e-9) * (height - pad_t - pad_b)
        parts.append(f"<line x1='{pad_l}' x2='{width - 8}' y1='{y:.1f}' y2='{y:.1f}' class='grid'/>"
                     f"<text x='{pad_l - 6}' y='{y + 4:.1f}' text-anchor='end' class='axis'>{val:.2f}×</text>")
    for yr in sorted({d.year for d in w.index})[1:]:
        ts = pd.Timestamp(f"{yr}-01-01")
        x = pad_l + (ts.value - x0) / max(x1 - x0, 1) * (width - pad_l - 8)
        parts.append(f"<text x='{x:.1f}' y='{height - 4}' text-anchor='middle' class='axis'>{yr}</text>")
    legend = []
    for i, n in enumerate(names):
        s_ = w[n].dropna()
        pts = " ".join(xy(t, v) for t, v in s_.items())
        parts.append(f"<polyline fill='none' stroke='{PALETTE[i % 4]}' stroke-width='2' points='{pts}'/>")
        legend.append(f"<span><i style='background:{PALETTE[i % 4]}'></i>{html.escape(n)} ({s_.iloc[-1]:.2f}×)</span>")
    return (f"<div class='legend'>{''.join(legend)}</div><svg viewBox='0 0 {width} {height}' role='img' "
            f"aria-label='Equity curves, log scale' class='chart'>{''.join(parts)}</svg>")


def build() -> dict:
    m = artifacts.load_metrics()
    sig = artifacts.load_frame("signals")
    ev = artifacts.load_frame("events")
    strat = pd.DataFrame((m.get("strategies") or []) + (m.get("benchmarks") or []))
    if not strat.empty:
        strat = strat.drop(columns=["report_card"], errors="ignore").sort_values("cagr", ascending=False)
    actionable = ev[ev["tier"].isin(["STRONG_BUY", "BUY"])].head(25) if not ev.empty else ev
    reg = m.get("regime") or {}
    model = m.get("model") or {}
    wf = m.get("walkforward") or {}
    eq = artifacts.load_frame("equity")
    # chart the PRE-DECLARED headline strategy (config book), never the best-looking one on TEST (that would be
    # selection on the test set, audit F)
    best_name = m.get("best_strategy") or None
    benchmark = f"{config.MARKET.primary_benchmark}_buy_hold"
    chart = equity_svg(eq, [n for n in (best_name, benchmark, "hw1_momentum_top_quintile") if n])
    wf_rows = pd.DataFrame([{k: v for k, v in wf.items() if not isinstance(v, (dict, list))}]) if wf else pd.DataFrame()
    guide = m.get("guide") or {}
    when = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    scols = ["name", "cagr", "sharpe", "max_drawdown", "n_trades", "win_rate"]

    md = [f"# Drift-or-Reversal · results for {m.get('data_through', '?')}",
          f"Generated {when}. Regime **{reg.get('state', '?')}** ({reg.get('points', '?')} pts). "
          f"Model **{model.get('name', '?')}**, threshold {model.get('threshold', '?')}, "
          f"test AUC {model.get('test_auc', float('nan')):.3f}.\n",
          "## Signals for the latest session", _table_md(sig, SIG_COLS),
          "## Actionable signals, last 90 days (STRONG_BUY / BUY)", _table_md(actionable, SIG_COLS),
          "## Strategies vs benchmarks (TEST 2024 →)", _table_md(strat, scols),
          "## Walk-forward track record (yearly refits, stitched out-of-sample)",
          _table_md(wf_rows, list(wf_rows.columns)) if not wf_rows.empty else "_Not produced yet._\n",
          f"## Strategy-guide causal test\n{guide.get('verdict', '–')}\n",
          "_Research output, not investment advice. Paper trading only._\n"]
    summary = "\n".join(md)

    css = """:root{--bg:#fff;--fg:#1d1d1f;--muted:#6e6e73;--line:#e5e5ea;--accent:#0a66c2}
@media (prefers-color-scheme:dark){:root{--bg:#111214;--fg:#eceef1;--muted:#9a9ca1;--line:#2a2c30;--accent:#6aa8ff}}
body{background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0;padding:24px 16px;max-width:1200px;margin:auto}
h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:28px 0 8px;border-bottom:1px solid var(--line);padding-bottom:4px}
.muted{color:var(--muted)}.kpis{display:flex;flex-wrap:wrap;gap:12px;margin:16px 0}
.kpi{border:1px solid var(--line);border-radius:8px;padding:10px 14px;min-width:140px}.kpi b{display:block;font-size:20px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}th{color:var(--muted);font-weight:600}
a{color:var(--accent)}
:root{--s1:#0a66c2;--s2:#c2410c;--s3:#15803d;--s4:#7c3aed}
@media (prefers-color-scheme:dark){:root{--s1:#6aa8ff;--s2:#fb923c;--s3:#4ade80;--s4:#c4b5fd}}
.chart{width:100%;height:auto}.chart .grid{stroke:var(--line);stroke-width:1}.chart .axis{fill:var(--muted);font-size:11px}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:13px;margin:6px 0}.legend i{display:inline-block;width:12px;height:3px;margin-right:6px;vertical-align:middle}"""
    best = strat.iloc[0] if not strat.empty else {}
    kpis = [("Data through", m.get("data_through", "?")), ("Regime", reg.get("state", "?")),
            ("Signals today", len(sig)), ("Universe", m.get("universe_size", "?")),
            ("Best CAGR (test)", f"{best.get('name', '?')}: {_fmt('cagr', best.get('cagr'))}" if len(strat) else "–")]
    description = ("Event-driven ML on Xetra DAX + MDAX + SDAX (earnings drift · crash reversal · momentum breakout)."
                   if config.MARKET.code == "de" else
                   "Event-driven ML on the S&amp;P 1500 (earnings drift · crash reversal · momentum breakout).")
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Drift or Reversal</title><style>{css}</style></head><body>
<h1>Drift or Reversal? Daily results</h1>
<p class="muted">{description} Generated {when} by GitHub Actions.
Machine-readable: <a href="signals.json">signals.json</a> · <a href="events_recent.json">events_recent.json</a> · <a href="metrics.json">metrics.json</a></p>
<div class="kpis">{''.join(f'<div class="kpi"><span class="muted">{html.escape(k)}</span><b>{html.escape(str(v))}</b></div>' for k, v in kpis)}</div>
<h2>Signals for the latest session</h2>{_table_html(sig, SIG_COLS)}
<h2>Actionable signals, last 90 days</h2>{_table_html(actionable, SIG_COLS)}
<h2>Equity on the out-of-sample test (log scale, rebased to 1×)</h2>{chart}
<h2>Strategies vs benchmarks (out-of-sample test, 2024 →)</h2>{_table_html(strat, scols)}
<h2>Walk-forward track record</h2>{_table_html(wf_rows, list(wf_rows.columns)) if not wf_rows.empty else "<p class='muted'>Not produced yet.</p>"}
<h2>Strategy-guide causal test</h2><p>{html.escape(guide.get('verdict', '–'))}</p>
<p class="muted">Research output, not investment advice. Orders are paper-only and disabled by default.</p>
</body></html>"""

    site = config.SITE_DIR
    if site.exists():
        shutil.rmtree(site)
    site.mkdir(parents=True)
    (site / "index.html").write_text(page)
    (site / "summary.md").write_text(summary)
    (site / "signals.json").write_text(json.dumps(artifacts.to_records(sig), default=str))
    (site / "events_recent.json").write_text(json.dumps(artifacts.to_records(ev), default=str))
    (site / "metrics.json").write_text(json.dumps(m, default=str, indent=1))
    (site / ".nojekyll").write_text("")
    return {"site": str(site), "signals": len(sig), "actionable_90d": len(actionable)}


RATED = ("STRONG_BUY", "BUY", "WATCH")
BRIEF_MARKETS = (("us", "", "United States · S&P 1500", "USD"), ("de", "de/", "Germany · DAX, MDAX, SDAX", "EUR"))
WEB_APP = "https://driftrev.onrender.com"
PAGES = "https://witold-andelie.github.io/stock_analysis_wentao/"
BRIEF_FIELDS = ("ticker", "company", "event_family", "tier", "prob", "expected_net_return", "entry_ref_price",
                "stop_loss_price", "take_profit_price", "exit_by_date")


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _round(v):
    return round(v, 4) if isinstance(v, float) else v


def _market_brief(site: Path, code: str, sub: str, label: str, currency: str) -> dict:
    m, sig = _read_json(site / "metrics.json"), _read_json(site / "signals.json")
    if not m:
        return {"market": code, "name": label, "status": "missing"}
    model, reg = m.get("model") or {}, m.get("regime") or {}
    rows = [r for r in (sig or []) if str(r.get("date", ""))[:10] == m.get("data_through")]
    pick = lambda r: {k: _round(r.get(k)) for k in BRIEF_FIELDS}  # noqa: E731
    rated = [pick(r) for r in rows if str(r.get("tier", "")).upper() in RATED]
    top = [pick(r) for r in sorted(rows, key=lambda r: -(r.get("prob") or 0))[:3]]
    return {"market": code, "name": label, "status": "ok", "currency": currency,
            "data_through": m.get("data_through"), "generated_at": m.get("generated_at"),
            "regime": {"state": reg.get("state"), "points": reg.get("points"),
                       "no_new_positions": reg.get("state") == "stressed"},
            "model": {"name": model.get("name"), "threshold": _round(model.get("threshold")),
                      "test_auc": _round(model.get("test_auc")), "test_base_rate": _round(model.get("test_base_rate"))},
            "n_events": len(rows), "rated": rated, "top_by_prob": top,
            "links": {"web": f"{WEB_APP}/{code}/signals", "summary": f"{PAGES}{sub}summary.md"}}


def _signal_line(r: dict, currency: str) -> str:
    pct = lambda v: "–" if v is None else f"{v:+.1%}"  # noqa: E731
    money = lambda v: "–" if v is None else f"{v:,.2f}"  # noqa: E731
    return (f"{r['ticker']} {r.get('company') or ''} · {str(r.get('event_family', '')).replace('_', ' ')} · "
            f"{r.get('tier')} · P(+2% in 10 sessions) {(r.get('prob') or 0):.0%} · expected net "
            f"{pct(r.get('expected_net_return'))} · ref {money(r.get('entry_ref_price'))} {currency} · stop "
            f"{money(r.get('stop_loss_price'))} / target {money(r.get('take_profit_price'))} · exit by {r.get('exit_by_date')}")


def _brief_lines(brief: dict) -> list[tuple[str, str]]:
    """(kind, text) lines shared by brief.md and brief.html: h1, h2, p, li."""
    out = [("h1", "DriftRev daily brief"),
           ("p", f"Generated {brief['generated_at']}. Research output, not investment advice. "
                 "P = model probability that the stock gains at least 2% from the next open to the close "
                 "10 sessions later; only WATCH or better passes the threshold.")]
    for mk in brief["markets"]:
        if mk["status"] != "ok":
            out += [("h2", mk["name"]), ("p", "No published results.")]
            continue
        reg, model = mk["regime"], mk["model"]
        out += [("h2", f"{mk['name']} · data through {mk['data_through']}"),
                ("p", f"Regime {reg['state']} ({reg['points']} of 5 points)"
                      + (": the strategy opens no new positions." if reg["no_new_positions"] else ".")
                      + f" Model {model['name']}, threshold {model['threshold']:.0%}, test AUC {model['test_auc']:.3f}, "
                        f"base rate {model['test_base_rate']:.0%}. Events on the latest session: {mk['n_events']}.")]
        if mk["rated"]:
            out += [("p", "Rated WATCH or better:")] + [("li", _signal_line(r, mk["currency"])) for r in mk["rated"]]
        elif mk["n_events"]:
            out += [("p", "No event reached WATCH. Highest probabilities, below the threshold and not traded:")]
            out += [("li", _signal_line(r, mk["currency"])) for r in mk["top_by_prob"]]
        else:
            out += [("p", "No earnings release, crash day or breakout qualified on this session.")]
        out += [("p", f"Details: {mk['links']['web']} · {mk['links']['summary']}")]
    return out


def write_brief(root: Path) -> dict:
    """Two-market brief at the Pages root from root/{metrics,signals}.json and root/de/... (both optional)."""
    root = Path(root)
    brief = {"generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
             "markets": [_market_brief(root / sub, code, sub, label, cur) for code, sub, label, cur in BRIEF_MARKETS]}
    lines = _brief_lines(brief)
    md = {"h1": "# {}\n", "h2": "\n## {}\n", "p": "{}\n", "li": "- {}"}
    (root / "brief.json").write_text(json.dumps(brief, indent=1, default=str))
    # a paragraph right after a list needs a blank line, or Markdown folds it into the last item
    md_lines = [("\n" if k == "p" and i and lines[i - 1][0] == "li" else "") + md[k].format(t) for i, (k, t) in enumerate(lines)]
    (root / "brief.md").write_text("\n".join(md_lines) + "\n")
    body, in_list = "", False
    for k, t in lines:
        if (k == "li") != in_list:
            body, in_list = body + ("<ul>" if k == "li" else "</ul>"), k == "li"
        body += f"<{k}>{html.escape(t)}</{k}>"
    body += "</ul>" if in_list else ""
    (root / "brief.html").write_text(
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
        'content="width=device-width,initial-scale=1"><title>DriftRev daily brief</title></head>'
        f'<body style="font-family:system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem">{body}</body></html>')
    return {m["market"]: m["status"] for m in brief["markets"]}


if __name__ == "__main__":
    if sys.argv[1:2] == ["brief"]:
        print(json.dumps(write_brief(Path(sys.argv[2] if len(sys.argv) > 2 else "pages")), indent=2))
    else:
        print(json.dumps(build(), indent=2))

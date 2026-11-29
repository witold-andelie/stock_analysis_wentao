import { useMemo, useState } from 'react';
import { useParams } from 'react-router-dom';
import { marketPath } from '../lib/api.js';
import { useApi } from '../lib/useApi.js';
import { SHORT, useMarkets } from '../lib/markets.jsx';
import { familyLabel, humanize, isBenchmark, strategyLabel } from '../lib/labels.js';
import { money, num, pct, signedPct, tone } from '../lib/format.js';
import { Badge, DataTable, Empty, Metrics, PageTitle, Resource } from '../components/ui.jsx';
import Chart from '../components/Chart.jsx';

const DEFAULT_LINES = ['model_top5', 'model_top3_concentrated', 'all_events_unconditional'];
// round to one significant digit (5,616 -> 5,000; 17,862 -> 20,000) so the log axis ends on readable values
const roundTo1 = (x, f) => { const p = 10 ** Math.floor(Math.log10(x)); return f(x / p) * p; };
const COLORS = ['#5549e8', '#0b7068', '#954b26', '#b07d12', '#2f6db3', '#8a3f8f', '#5c6980', '#3f8f5a', '#c2410c', '#0e7490'];

export default function TrackRecord() {
  const { market } = useParams();
  const summary = useApi(marketPath(market, '/v1/backtest/summary'));
  return <>
    <PageTitle eyebrow={`${SHORT[market]} · out-of-sample evaluation`} title="Track Record">
      <p>Every strategy trades the TEST period only, after modelled costs, with at most five positions at a time. Benchmarks hold the index
        over the same window. TEST was never used to choose models, thresholds or rules.</p>
    </PageTitle>
    <Resource state={summary}>{(data) => <Summary data={data} market={market} />}</Resource>
  </>;
}

function Summary({ data, market }) {
  const rows = [...(data.strategies || []).map((s) => ({ ...s, kind: 'Strategy' })), ...(data.benchmarks || []).map((b) => ({ ...b, kind: 'Benchmark' }))];
  const main = rows.find((r) => r.name === 'model_top5');
  const bench = rows.find((r) => r.kind === 'Benchmark' && r.name !== 'hw1_momentum_top_quintile');
  const best = [...(data.strategies || [])].filter((s) => s.cagr != null).sort((a, b) => b.cagr - a.cagr)[0];
  if (!rows.length) return <section className="card"><Empty title="No backtest results yet" /></section>;
  return <>
    <Metrics items={[
      [strategyLabel('model_top5'), signedPct(main?.cagr), `CAGR · Sharpe ${num(main?.sharpe, 2)}`],
      [bench ? strategyLabel(bench.name) : 'Benchmark', signedPct(bench?.cagr), `CAGR · Sharpe ${num(bench?.sharpe, 2)}`],
      ['Best strategy on TEST', best ? signedPct(best.cagr) : '—', best ? strategyLabel(best.name) : ''],
      ['Test window', main ? `${main.start?.slice(0, 7)} → ${main.end?.slice(0, 7)}` : '—', main ? `${num(main.n_trades)} trades, win rate ${pct(main.win_rate, 0)}` : ''],
    ]} />
    {best && bench && best.cagr < bench.cagr && <p className="notice">No strategy beats {strategyLabel(bench.name)} on this window. Choosing the best TEST row after the fact would also be selection bias; it is shown for reading, not as a result.</p>}
    <section className="card table-card">
      <div className="section-heading"><div><p className="eyebrow">{data.data_through}</p><h2>Strategies and benchmarks</h2></div></div>
      <DataTable label="Strategy metrics" rows={rows} initialSort={{ key: 'cagr', dir: 'desc' }} pageSize={40} className="wide" rowKey={(r) => r.name} columns={[
        { key: 'name', label: 'Strategy', render: (r) => <><strong>{strategyLabel(r.name)}</strong><span className="instrument-name">{r.exposure_note || r.name}</span></> , value: (r) => strategyLabel(r.name) },
        { key: 'kind', label: 'Type', render: (r) => <Badge tone={r.kind === 'Benchmark' ? 'neutral' : 'muted'}>{r.kind}</Badge> },
        { key: 'cagr', label: 'CAGR', num: true, render: (r) => <span className={tone(r.cagr)}>{signedPct(r.cagr)}</span> },
        { key: 'sharpe', label: 'Sharpe', num: true, render: (r) => num(r.sharpe, 2) },
        { key: 'max_drawdown', label: 'Max drawdown', num: true, render: (r) => pct(r.max_drawdown) },
        { key: 'volatility', label: 'Volatility', num: true, render: (r) => pct(r.volatility) },
        { key: 'n_trades', label: 'Trades', num: true, render: (r) => (r.n_trades == null ? '—' : num(r.n_trades)) },
        { key: 'win_rate', label: 'Win rate', num: true, render: (r) => pct(r.win_rate, 0) },
        { key: 'total_return', label: 'Total return', num: true, render: (r) => signedPct(r.total_return) },
      ]} />
      <p className="caption">CAGR and Sharpe are annualised over the TEST window. Rows are research arms of one study (model books, the rolling-window guide arms and an unconditional baseline), so many of them overlap.</p>
    </section>
    <Equity market={market} names={rows.map((r) => r.name)} />
    <Trades market={market} />
  </>;
}

function Equity({ market, names }) {
  const state = useApi(marketPath(market, '/v1/backtest/equity'));
  const benches = names.filter(isBenchmark);
  const [selected, setSelected] = useState(() => new Set([...DEFAULT_LINES, ...benches.filter((n) => n !== 'hw1_momentum_top_quintile')]));
  const series = useMemo(() => {
    const by = new Map();
    for (const p of state.data?.equity || []) {
      if (!by.has(p.strategy)) by.set(p.strategy, []);
      by.get(p.strategy).push([p.date, p.equity]);
    }
    return by;
  }, [state.data]);
  const all = [...series.keys()].sort((a, b) => Number(isBenchmark(a)) - Number(isBenchmark(b)) || strategyLabel(a).localeCompare(strategyLabel(b)));
  const colorOf = (name) => COLORS[all.indexOf(name) % COLORS.length];
  const shown = all.filter((n) => selected.has(n));
  const toggle = (name) => setSelected((s) => { const n = new Set(s); if (n.has(name)) n.delete(name); else n.add(name); return n; });
  const option = {
    tooltip: { trigger: 'axis', valueFormatter: (v) => num(v, 0) },
    xAxis: { type: 'time' },
    // a log axis otherwise snaps to whole decades (1,000 to 100,000) and flattens every curve
    yAxis: { type: 'log', logBase: 10, min: (v) => roundTo1(v.min * 0.95, Math.floor), max: (v) => roundTo1(v.max * 1.05, Math.ceil), splitNumber: 4, axisLabel: { formatter: (v) => num(v, 0) } },
    series: shown.map((name) => ({ name: strategyLabel(name), type: 'line', showSymbol: false, data: series.get(name), lineStyle: { width: isBenchmark(name) ? 2.5 : 1.8, type: isBenchmark(name) ? 'dashed' : 'solid', color: colorOf(name) }, itemStyle: { color: colorOf(name) } })),
  };
  return <section className="card">
    <div className="section-heading"><div><p className="eyebrow">Weekly, log scale, start = 10,000</p><h2>Equity curves</h2></div></div>
    {state.loading ? <div className="skeleton" style={{ height: 340 }} /> : !all.length ? <Empty title="No equity curves" /> : <>
      <Chart option={option} height={360} title="Equity by strategy"
        summary={shown.length ? `${shown.length} curve(s) shown. Final values: ${shown.map((n) => `${strategyLabel(n)} ${num(series.get(n).at(-1)?.[1], 0)}`).join('; ')}.` : 'Select at least one curve.'} />
      <div className="legend-chips" role="group" aria-label="Curves to show">{all.map((name) => <button key={name} type="button" className="legend-chip" aria-pressed={selected.has(name)} onClick={() => toggle(name)}><i style={{ background: colorOf(name) }} />{strategyLabel(name)}</button>)}</div>
    </>}
  </section>;
}

function Trades({ market }) {
  const { byCode } = useMarkets();
  const currency = byCode[market]?.currency || 'USD';
  const state = useApi(marketPath(market, '/v1/backtest/trades?limit=2000'));
  const [strategy, setStrategy] = useState('model_top5');
  const trades = state.data?.trades || [];
  const strategies = useMemo(() => [...new Set(trades.map((t) => t.strategy))].sort(), [trades]);
  const rows = trades.filter((t) => !strategy || t.strategy === strategy);
  return <section className="card table-card">
    <div className="section-heading"><div><p className="eyebrow">Newest first · up to 2,000 trades</p><h2>Simulated trades</h2></div><span className="muted">{rows.length} shown</span></div>
    <div className="filter-bar"><label>Strategy<select value={strategy} onChange={(e) => setStrategy(e.target.value)}><option value="">All strategies</option>{strategies.map((s) => <option key={s} value={s}>{strategyLabel(s)}</option>)}</select></label></div>
    {state.loading ? <div className="skeleton" style={{ height: 200, margin: '0 1.5rem 1.5rem' }} /> : rows.length ? <DataTable label="Simulated trades" rows={rows} initialSort={{ key: 'entry_date', dir: 'desc' }} className="wide" columns={[
      { key: 'entry_date', label: 'Entry' },
      { key: 'exit_date', label: 'Exit' },
      { key: 'ticker', label: 'Ticker', render: (r) => <strong>{r.ticker}</strong> },
      { key: 'event_family', label: 'Event', render: (r) => familyLabel(r.event_family) },
      { key: 'prob', label: 'Probability', num: true, render: (r) => pct(r.prob, 0) },
      { key: 'entry_price', label: 'Entry price', num: true, render: (r) => money(r.entry_price, currency) },
      { key: 'exit_price', label: 'Exit price', num: true, render: (r) => money(r.exit_price, currency) },
      { key: 'ret_net', label: 'Net return', num: true, render: (r) => <span className={tone(r.ret_net)}>{signedPct(r.ret_net)}</span> },
      { key: 'exit_reason', label: 'Exit reason', render: (r) => humanize(r.exit_reason) },
      { key: 'days_held', label: 'Days', num: true },
    ]} /> : <Empty title="No trades for this strategy" />}
  </section>;
}

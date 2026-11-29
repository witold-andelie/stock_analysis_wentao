import { Link, useParams } from 'react-router-dom';
import { marketPath } from '../lib/api.js';
import { useApi } from '../lib/useApi.js';
import { SHORT, useMarkets } from '../lib/markets.jsx';
import { familyLabel, humanize } from '../lib/labels.js';
import { compact, money, pct, signedPct, tone } from '../lib/format.js';
import { DataTable, Empty, ErrorState, Loading, Metrics, PageTitle, Tier } from '../components/ui.jsx';
import Chart from '../components/Chart.jsx';
import { ProbCell } from './Signals.jsx';

export default function Ticker() {
  const { market, ticker } = useParams();
  const { byCode } = useMarkets();
  const currency = byCode[market]?.currency || (market === 'de' ? 'EUR' : 'USD');
  const state = useApi(marketPath(market, `/v1/tickers/${encodeURIComponent(ticker)}`));
  const back = <Link className="button" to={`/${market}/signals`}>← All signals</Link>;
  if (state.loading) return <><PageTitle eyebrow={`${SHORT[market]} · instrument`} title={ticker} action={back} /><Loading /></>;
  if (state.error?.status === 404) return <><PageTitle eyebrow={`${SHORT[market]} · instrument`} title={ticker} action={back} /><section className="card"><Empty title="Ticker not in the published universe">Only tickers with recent events or prices in the latest run are available.</Empty></section></>;
  if (state.error) return <ErrorState error={state.error} retry={state.retry} />;
  const d = state.data;
  const u = d.universe || {};
  const prices = d.prices || [];
  const last = prices[prices.length - 1];
  const first = prices[0];
  const open = d.open_signal;
  return <>
    <PageTitle eyebrow={`${SHORT[market]} · ${humanize(u.cap_bucket)} cap · ${u.sector && u.sector !== 'unknown' ? u.sector : 'sector n/a'}`} title={`${d.ticker} · ${u.company || ''}`} action={back}>
      {u.sub_industry && <p>{u.sub_industry}{u.index_name ? ` · ${String(u.index_name).toUpperCase()}` : ''}</p>}
    </PageTitle>
    <Metrics items={[
      ['Last close', money(last?.close, currency), last?.date],
      ['Change over window', signedPct(last && first ? last.close / first.close - 1 : null), `${prices.length} sessions`],
      ['Volume (last)', compact(last?.volume)],
      ['Open signal', open ? `${pct(open.prob, 0)} · ${open.tier}` : 'None', open ? `exit by ${open.exit_by_date}` : 'no live event'],
    ]} />
    <section className="card">
      <div className="section-heading"><div><p className="eyebrow">Daily bars</p><h2>Price</h2></div>{open && <Tier value={open.tier} />}</div>
      {prices.length ? <PriceChart prices={prices} open={open} currency={currency} /> : <Empty title="No recent prices" />}
    </section>
    <section className="card table-card">
      <div className="section-heading"><div><p className="eyebrow">Last 90 days</p><h2>Events for {d.ticker}</h2></div></div>
      {(d.recent_events || []).length ? <DataTable label={`Events for ${d.ticker}`} rows={d.recent_events} initialSort={{ key: 'date', dir: 'desc' }} columns={[
        { key: 'date', label: 'Date' },
        { key: 'event_family', label: 'Event', render: (r) => familyLabel(r.event_family) },
        { key: 'tier', label: 'Tier', render: (r) => <Tier value={r.tier} /> },
        { key: 'prob', label: 'Probability', render: (r) => <ProbCell prob={r.prob} threshold={r.threshold} /> },
        { key: 'ret_1d', label: 'Event-day return', num: true, render: (r) => <span className={tone(r.ret_1d)}>{signedPct(r.ret_1d)}</span> },
        { key: 'growth_future_10d', label: 'Realised 10-session', num: true, render: (r) => (r.growth_future_10d == null ? 'pending' : signedPct(r.growth_future_10d - 1)) },
      ]} /> : <Empty title="No recent events" />}
    </section>
  </>;
}

function PriceChart({ prices, open, currency }) {
  const levels = open ? [['Entry ref', open.entry_ref_price, '#5549e8'], ['Stop', open.stop_loss_price, '#954b26'], ['Target', open.take_profit_price, '#0b7068']].filter(([, v]) => v != null) : [];
  const option = {
    tooltip: { trigger: 'axis', axisPointer: { type: 'cross' } },
    xAxis: { type: 'category', data: prices.map((p) => p.date), boundaryGap: true },
    yAxis: { type: 'value', scale: true, axisLabel: { formatter: (v) => money(v, currency, 0) } },
    series: [{
      type: 'candlestick', name: 'Daily bar',
      data: prices.map((p) => [p.open, p.close, p.low, p.high]),
      itemStyle: { color: '#0b7068', color0: '#954b26', borderColor: '#0b7068', borderColor0: '#954b26' },
      markLine: levels.length ? { symbol: 'none', label: { formatter: '{b}', position: 'insideEndTop' }, data: levels.map(([name, value, color]) => ({ name, yAxis: value, lineStyle: { color, type: 'dashed' } })) } : undefined,
    }],
  };
  const last = prices[prices.length - 1];
  return <Chart title="Daily candles" option={option} height={340}
    summary={`${prices.length} sessions from ${prices[0].date} to ${last.date}; last close ${money(last.close, currency)}.${levels.length ? ` Dashed lines: ${levels.map(([n, v]) => `${n.toLowerCase()} ${money(v, currency)}`).join(', ')}.` : ''}`}
    columns={[{ key: 'date', label: 'Date' }, { key: 'open', label: 'Open', num: true }, { key: 'high', label: 'High', num: true }, { key: 'low', label: 'Low', num: true }, { key: 'close', label: 'Close', num: true }, { key: 'volume', label: 'Volume', num: true }]}
    rows={prices.map((p) => ({ date: p.date, open: money(p.open, currency), high: money(p.high, currency), low: money(p.low, currency), close: money(p.close, currency), volume: compact(p.volume) }))} />;
}

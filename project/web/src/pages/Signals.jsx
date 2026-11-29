import { useMemo, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { marketPath } from '../lib/api.js';
import { useApi } from '../lib/useApi.js';
import { SHORT, useMarkets } from '../lib/markets.jsx';
import { familyLabel, TIER_ORDER, tierInfo } from '../lib/labels.js';
import { money, pct, signedPct, tone } from '../lib/format.js';
import { DataTable, Empty, PageTitle, RegimeBadge, Resource, Tier } from '../components/ui.jsx';

const ACTIONABLE = new Set(['STRONG_BUY', 'BUY', 'WATCH']);

export function ProbCell({ prob, threshold }) {
  return <div className="prob-cell"><strong>{pct(prob, 0)}</strong><div className="prob-bar" aria-hidden="true"><span style={{ width: `${Math.max(0, Math.min(1, prob || 0)) * 100}%` }} />{threshold != null && <i style={{ left: `${threshold * 100}%` }} />}</div></div>;
}

export const tickerCell = (market) => (r) => <><Link className="symbol" to={`/${market}/ticker/${encodeURIComponent(r.ticker)}`}>{r.ticker}</Link><span className="instrument-name">{r.company || ''}</span></>;

export default function Signals() {
  const { market } = useParams();
  const { byCode } = useMarkets();
  const currency = byCode[market]?.currency || (market === 'de' ? 'EUR' : 'USD');
  const latest = useApi(marketPath(market, '/v1/signals/latest?limit=200'));
  const events = useApi(marketPath(market, '/v1/events/recent?days=30&limit=1000'));
  return <>
    <PageTitle eyebrow={`${SHORT[market]} · latest session`} title="Signals" action={latest.data?.regime && <RegimeBadge state={latest.data.regime} points={latest.data.regime_detail?.points} />}>
      <p>Each row is one event on the newest trading day. The probability is the model estimate that the stock gains at least 2% from the next
        open to the close 10 sessions later; the tier turns it into a research label after costs and the market regime.</p>
    </PageTitle>
    <Resource state={latest}>{(data) => <LatestSignals data={data} market={market} currency={currency} />}</Resource>
    <Resource state={events} label="Loading recent events…">{(data) => <RecentEvents rows={data.events || []} market={market} currency={currency} />}</Resource>
  </>;
}

function LatestSignals({ data, market, currency }) {
  const rows = data.signals || [];
  const picks = rows.filter((r) => ACTIONABLE.has(String(r.tier).toUpperCase())).slice(0, 6);
  const stressed = String(data.regime || '').toLowerCase() === 'stressed';
  return <>
    {stressed && <p className="notice">The market regime is <strong>stressed</strong>: the strategy opens no new positions until it recovers.</p>}
    {picks.length > 0 ? <section aria-labelledby="picks">
      <div className="section-heading"><div><p className="eyebrow">Rated watch or better</p><h2 id="picks">Candidates on {data.data_through}</h2></div></div>
      <div className="signal-grid">{picks.map((r) => <SignalCard key={`${r.ticker}-${r.event_family}`} row={r} market={market} currency={currency} />)}</div>
    </section> : rows.length > 0 && <p className="notice">No event on {data.data_through} is rated <em>watch</em> or better: every probability is below the threshold after costs, so the strategy would not trade today.</p>}
    <section className="card table-card">
      <div className="section-heading"><div><p className="eyebrow">{data.data_through} · {rows.length} event(s)</p><h2>Latest session</h2></div></div>
      {rows.length ? <SignalTable rows={rows} market={market} currency={currency} label="Signals on the latest session" /> : <Empty title="No events on the latest session">No earnings release, crash day or breakout qualified on {data.data_through || 'the latest session'}. The last 30 days are listed below.</Empty>}
      <p className="caption">Stops and targets are the guide's ATR-based bracket levels; positions are closed on the exit date at the latest. Tier thresholds are set on VALIDATION data only.</p>
    </section>
  </>;
}

function SignalCard({ row, market, currency }) {
  return <article className="signal-card">
    <div className="signal-top"><span>{familyLabel(row.event_family)} · {row.sector || 'sector n/a'}</span><Tier value={row.tier} /></div>
    <h3><Link className="symbol" to={`/${market}/ticker/${encodeURIComponent(row.ticker)}`}>{row.ticker}</Link></h3>
    <span className="instrument-name">{row.company}</span>
    <dl className="signal-score"><div><dt>P(+2% in 10 sessions)</dt><dd>{pct(row.prob, 0)}</dd></div><div><dt>Expected net</dt><dd className={tone(row.expected_net_return)}>{signedPct(row.expected_net_return)}</dd></div></dl>
    <dl className="key-values">
      <dt>Entry</dt><dd>{row.entry_rule || 'next open'}{row.entry_ref_price != null && ` · ref ${money(row.entry_ref_price, currency)}`}</dd>
      <dt>Stop / target</dt><dd>{money(row.stop_loss_price, currency)} / {money(row.take_profit_price, currency)}</dd>
      <dt>Exit by</dt><dd>{row.exit_by_date || '—'}</dd>
      <dt>Suggested weight</dt><dd>{pct(row.suggested_weight, 0)}</dd>
    </dl>
  </article>;
}

function SignalTable({ rows, market, currency, label, withDate = false }) {
  const columns = [
    ...(withDate ? [{ key: 'date', label: 'Date' }] : []),
    { key: 'ticker', label: 'Ticker', render: tickerCell(market) },
    { key: 'event_family', label: 'Event', render: (r) => familyLabel(r.event_family) },
    { key: 'tier', label: 'Tier', render: (r) => <Tier value={r.tier} />, value: (r) => TIER_ORDER.indexOf(tierInfo(r.tier).key) * -1 },
    { key: 'prob', label: 'Probability', render: (r) => <ProbCell prob={r.prob} threshold={r.threshold} /> },
    { key: 'ret_1d', label: 'Event-day return', num: true, render: (r) => <span className={tone(r.ret_1d)}>{signedPct(r.ret_1d)}</span> },
    { key: 'expected_net_return', label: 'Expected net', num: true, render: (r) => signedPct(r.expected_net_return) },
    { key: 'entry_ref_price', label: 'Ref price', num: true, render: (r) => money(r.entry_ref_price, currency) },
    { key: 'stop_loss_price', label: 'Stop', num: true, render: (r) => money(r.stop_loss_price, currency) },
    { key: 'take_profit_price', label: 'Target', num: true, render: (r) => money(r.take_profit_price, currency) },
    { key: 'exit_by_date', label: 'Exit by' },
  ];
  return <DataTable label={label} columns={columns} rows={rows} initialSort={{ key: 'prob', dir: 'desc' }} className="wide" rowKey={(r) => `${r.date}-${r.ticker}-${r.event_family}`} />;
}

function RecentEvents({ rows, market, currency }) {
  const [family, setFamily] = useState('');
  const [tier, setTier] = useState('');
  const [query, setQuery] = useState('');
  const families = useMemo(() => [...new Set(rows.map((r) => r.event_family))].sort(), [rows]);
  const tiers = useMemo(() => TIER_ORDER.filter((t) => rows.some((r) => tierInfo(r.tier).key === t)), [rows]);
  const shown = useMemo(() => rows.filter((r) => (!family || r.event_family === family) && (!tier || tierInfo(r.tier).key === tier)
    && (!query || `${r.ticker} ${r.company || ''}`.toLowerCase().includes(query.toLowerCase()))), [rows, family, tier, query]);
  return <section className="card table-card">
    <div className="section-heading"><div><p className="eyebrow">Last 30 days · {rows.length} event(s)</p><h2>Recent events</h2></div><span className="muted">{shown.length} shown</span></div>
    <div className="filter-bar">
      <label>Search ticker or company<input type="search" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="e.g. SAP" /></label>
      <label>Event type<select value={family} onChange={(e) => setFamily(e.target.value)}><option value="">All events</option>{families.map((f) => <option key={f} value={f}>{familyLabel(f)}</option>)}</select></label>
      <label>Tier<select value={tier} onChange={(e) => setTier(e.target.value)}><option value="">All tiers</option>{tiers.map((t) => <option key={t} value={t}>{tierInfo(t).label}</option>)}</select></label>
    </div>
    {shown.length ? <SignalTable rows={shown} market={market} currency={currency} label="Recent events" withDate /> : <Empty title="No matching events">Change the filters to see more events.</Empty>}
  </section>;
}

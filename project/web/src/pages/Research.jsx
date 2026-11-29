import { Fragment, useMemo, useState } from 'react';
import { useParams } from 'react-router-dom';
import { marketPath } from '../lib/api.js';
import { useApi } from '../lib/useApi.js';
import { SHORT } from '../lib/markets.jsx';
import { humanize, strategyLabel } from '../lib/labels.js';
import { num, pct, signedPct, tone } from '../lib/format.js';
import { Badge, DataTable, Empty, Metrics, PageTitle, Resource } from '../components/ui.jsx';

const TABLES = {
  model_comparison: 'Model comparison (VALIDATION)',
  composition: 'Book composition',
  walkforward: 'Walk-forward predictions',
  holding_period: 'Holding period',
  uniquely_correct: 'Uniquely correct predictions',
  guide_arms: 'Rolling-window guide arms',
  guide_sensitivity: 'Guide sensitivity',
  cost_stress: 'Cost stress',
  survivorship: 'Survivorship bias',
  pred_eval: 'Prediction evaluation',
  vector_sims: 'Vectorised simulations',
  calibration: 'Calibration',
  capacity_study: 'Capacity study',
  cost_models: 'Cost models',
};

export default function Research() {
  const { market } = useParams();
  const state = useApi(marketPath(market, '/v1/research'));
  return <>
    <PageTitle eyebrow={`${SHORT[market]} · research`} title="Research">
      <p>Walk-forward retraining (expanding window, refit each year, scored only on the following year), the rolling-window strategy guide&apos;s
        causal test, and every research table the pipeline publishes.</p>
    </PageTitle>
    <Resource state={state}>{(data) => <Body data={data} market={market} />}</Resource>
  </>;
}

function Body({ data, market }) {
  const wf = data.walkforward;
  const g = data.guide;
  const tables = data.available_tables || [];
  const [table, setTable] = useState(tables.includes('model_comparison') ? 'model_comparison' : tables[0] || '');
  const bench = market === 'de' ? 'DAX' : 'SPY';
  return <>
    {wf ? <section className="card">
      <div className="section-heading"><div><p className="eyebrow">{wf.start} → {wf.end} · {wf.model} · {humanize(wf.feature_set)}</p><h2>Walk-forward track record</h2></div><Badge tone={wf.cagr > wf.spy_cagr ? 'positive' : 'warning'}>{wf.cagr > wf.spy_cagr ? `Beats ${bench}` : `Below ${bench}`}</Badge></div>
      <Metrics items={[
        ['Out-of-sample AUC', num(wf.oos_auc, 3), `${num(wf.n_oos_events)} events`],
        ['Precision of picks', pct(wf.oos_precision_selected), `base rate ${pct(wf.oos_base_rate)}`],
        [`${strategyLabel(wf.strategy)} CAGR`, <span key="c" className={tone(wf.cagr)}>{signedPct(wf.cagr)}</span>, `Sharpe ${num(wf.sharpe, 2)} · max DD ${pct(wf.max_drawdown)}`],
        [`${bench} over the same years`, signedPct(wf.spy_cagr), `Sharpe ${num(wf.spy_sharpe, 2)} · max DD ${pct(wf.spy_max_drawdown)}`],
      ]} />
      <p className="caption">{num(wf.n_trades)} trades, win rate {pct(wf.win_rate, 0)}, average trade {signedPct(wf.avg_trade_ret, 2)}; purge of {wf.purge_days} days between train and score years.</p>
    </section> : <section className="card"><Empty title="No walk-forward result" /></section>}
    {g && <section className="card">
      <div className="section-heading"><div><p className="eyebrow">Strategy guide · causal test</p><h2>{g.key_causal_test}</h2></div></div>
      <div className="verdict"><span className="verdict-icon" aria-hidden="true">i</span><div><p><strong>{String(g.verdict).split(' | ')[0]}</strong></p><p className="caption">{String(g.verdict).split(' | ')[1] || ''}</p></div></div>
      <div className="two-column" style={{ marginTop: '1.25rem' }}>
        <dl className="key-values">
          <dt>Arm B mean 10-session return (all years / test)</dt><dd>{signedPct(g.evidence?.arm_b_all_years_mean_10d, 2)} / {signedPct(g.evidence?.arm_b_test_mean_10d, 2)}</dd>
          <dt>Arm C mean 10-session return (all years / test)</dt><dd>{signedPct(g.evidence?.arm_c_all_years_mean_10d, 2)} / {signedPct(g.evidence?.arm_c_test_mean_10d, 2)}</dd>
          <dt>Sign stable across release thresholds</dt><dd>{g.evidence?.sensitivity_sign_stable ? 'Yes' : 'No'}</dd>
        </dl>
        <dl className="key-values">{Object.entries(g.arms_sharpe || {}).map(([k, v]) => <Fragment key={k}><dt>{strategyLabel(k)} Sharpe</dt><dd>{num(v, 2)}</dd></Fragment>)}</dl>
      </div>
      {g.arm_d && <p className="caption">Arm D (exchange-rule variant): {g.arm_d}.</p>}
    </section>}
    <section className="card table-card">
      <div className="section-heading"><div><p className="eyebrow">{tables.length} table(s)</p><h2>Research tables</h2></div></div>
      <div className="filter-bar"><label>Table<select value={table} onChange={(e) => setTable(e.target.value)}>{tables.map((t) => <option key={t} value={t}>{TABLES[t] || humanize(t)}</option>)}</select></label></div>
      {table ? <ResearchTable market={market} table={table} /> : <Empty title="No research tables" />}
    </section>
  </>;
}

const fmtCell = (v) => {
  if (v == null) return '—';
  if (typeof v === 'number') return Number.isInteger(v) ? num(v) : Math.abs(v) >= 100 ? num(v, 1) : num(v, 4);
  if (typeof v === 'boolean') return v ? 'yes' : 'no';
  if (typeof v === 'object') return JSON.stringify(v);
  return String(v);
};

function ResearchTable({ market, table }) {
  const state = useApi(marketPath(market, `/v1/research?table=${encodeURIComponent(table)}&limit=500`));
  const rows = state.data?.rows || [];
  const columns = useMemo(() => Object.keys(rows[0] || {}).slice(0, 16).map((key) => ({
    key, label: humanize(key), num: typeof rows[0][key] === 'number', render: (r) => fmtCell(r[key]),
  })), [rows]);
  if (state.loading) return <div className="skeleton" style={{ height: 220, margin: '0 1.5rem 1.5rem' }} />;
  if (state.error) return <Empty title="Table unavailable">{state.error.message}</Empty>;
  if (!rows.length) return <Empty title="This table is empty" />;
  return <>
    <DataTable label={TABLES[table] || table} rows={rows} columns={columns} className="wide" />
    <p className="caption">{state.data.count > rows.length ? `Showing the first ${rows.length} of ${num(state.data.count)} rows.` : `${rows.length} row(s).`}{Object.keys(rows[0]).length > 16 && ' The first 16 columns are shown; the API returns all of them.'}</p>
  </>;
}

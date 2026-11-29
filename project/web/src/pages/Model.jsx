import { useState } from 'react';
import { useParams } from 'react-router-dom';
import { marketPath } from '../lib/api.js';
import { useApi } from '../lib/useApi.js';
import { SHORT } from '../lib/markets.jsx';
import { humanize } from '../lib/labels.js';
import { num, pct, signedPct, tone } from '../lib/format.js';
import { DataTable, Empty, Metrics, PageTitle, Resource } from '../components/ui.jsx';
import Chart from '../components/Chart.jsx';

const MODEL_NAMES = { lgbm: 'LightGBM', xgb: 'XGBoost', rf: 'random forest', tree: 'decision tree' };

export default function Model() {
  const { market } = useParams();
  const state = useApi(marketPath(market, '/v1/model?top_n=15'));
  return <>
    <PageTitle eyebrow={`${SHORT[market]} · classifier`} title="Model">
      <p>The target is whether the stock gains at least 2% from the next open to the close 10 sessions later. Models and thresholds are chosen on
        VALIDATION; TEST is reported once. An AUC of 0.5 is a coin flip.</p>
    </PageTitle>
    <Resource state={state}>{(data) => <ModelBody data={data} />}</Resource>
  </>;
}

function ModelBody({ data }) {
  const m = data.model || {};
  const split = m.split_sizes || {};
  const all = data.feature_importance || [];
  const fitted = [...new Set(all.map((f) => f.model))];
  const preferred = [m.name, 'lgbm', 'xgb', 'rf', 'tree'].find((name) => fitted.includes(name)) || fitted[0];
  const [chosen, setChosen] = useState(null);
  const which = chosen && fitted.includes(chosen) ? chosen : preferred;
  const imp = all.filter((f) => f.model === which);
  const lift = m.test_precision_at_threshold != null && m.test_base_rate != null ? m.test_precision_at_threshold - m.test_base_rate : null;
  return <>
    <Metrics items={[
      ['Model', m.name || '—', `${num(m.n_features)} features · threshold ${num(m.threshold, 2)}`],
      ['AUC validation', num(m.val_auc, 3), 'chooses the model'],
      ['AUC test', num(m.test_auc, 3), 'reported once'],
      ['Precision at threshold (test)', pct(m.test_precision_at_threshold), `base rate ${pct(m.test_base_rate)} · lift ${signedPct(lift)}`],
      ['Train events', num(split.train)], ['Validation events', num(split.validation)], ['Test events', num(split.test)], ['Purged at the boundaries', num(split.purged), 'no label overlap'],
    ]} />
    <div className="two-column">
      <section className="card">
        <div className="section-heading"><div><p className="eyebrow">Top {imp.length} · {MODEL_NAMES[which] || which}</p><h2>Feature importance</h2></div>
          {fitted.length > 1 && <div className="segmented" role="group" aria-label="Fitted model">{fitted.map((name) => <button key={name} type="button" aria-pressed={name === which} onClick={() => setChosen(name)}>{name}</button>)}</div>}</div>
        {imp.length ? <Chart title={`Importance by feature (${which})`} height={Math.max(280, imp.length * 22)}
          summary={`Most important: ${imp.slice(0, 3).map((f) => `${f.feature} (${num(f.importance, 3)})`).join(', ')}.`}
          option={{
            tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' }, valueFormatter: (v) => num(v, 4) },
            grid: { left: 8, right: 24, top: 8, bottom: 8, containLabel: true },
            xAxis: { type: 'value' },
            yAxis: { type: 'category', inverse: true, data: imp.map((f) => f.feature), axisLabel: { fontSize: 11 } },
            series: [{ type: 'bar', data: imp.map((f) => f.importance), itemStyle: { color: '#5549e8', borderRadius: [0, 3, 3, 0] }, barMaxWidth: 14 }],
          }}
          columns={[{ key: 'feature', label: 'Feature' }, { key: 'importance', label: 'Importance', num: true }]}
          rows={imp.map((f) => ({ feature: f.feature, importance: num(f.importance, 4) }))} /> : <Empty title="No feature importance" />}
      </section>
      <section className="card">
        <p className="eyebrow">Read this model</p><h2>What the numbers mean</h2>
        <ul className="text-list">
          <li>The base rate is the share of TEST events that reached +2% anyway; precision above it is the model&apos;s lift.</li>
          <li>Features are point-in-time: row <em>t</em> uses only data available by the close of <em>t</em>.</li>
          <li>{m.target || 'Target: +2% in 10 sessions.'}</li>
          <li>Boundary events whose 10-session label would overlap the next split are purged.</li>
          <li>Each fitted model reports importance on its own scale (gain, impurity), so compare features within one model only.</li>
        </ul>
      </section>
    </div>
    <Breakdown rows={data.precision_breakdown || []} dimensions={data.dimensions || []} />
  </>;
}

function Breakdown({ rows, dimensions }) {
  const [dimension, setDimension] = useState(dimensions.includes('event_family') ? 'event_family' : dimensions[0] || '');
  const shown = rows.filter((r) => r.dimension === dimension);
  return <section className="card table-card">
    <div className="section-heading"><div><p className="eyebrow">TEST, by segment</p><h2>Where the model is right</h2></div></div>
    <div className="filter-bar"><label>Segment by<select value={dimension} onChange={(e) => setDimension(e.target.value)}>{dimensions.map((d) => <option key={d} value={d}>{humanize(d.replace(/^bin_/, ''))}</option>)}</select></label></div>
    {shown.length ? <DataTable label="Precision by segment" rows={shown} initialSort={{ key: 'n', dir: 'desc' }} columns={[
      { key: 'value', label: 'Segment', render: (r) => humanize(r.value) },
      { key: 'n', label: 'Events', num: true, render: (r) => num(r.n) },
      { key: 'base_rate', label: 'Base rate', num: true, render: (r) => pct(r.base_rate) },
      { key: 'n_selected', label: 'Selected', num: true, render: (r) => num(r.n_selected) },
      { key: 'precision', label: 'Precision', num: true, render: (r) => pct(r.precision) },
      { key: 'lift', label: 'Lift', num: true, render: (r) => <span className={tone(r.lift)}>{signedPct(r.lift)}</span> },
      { key: 'avg_growth', label: 'Avg 10-session move (selected)', num: true, render: (r) => signedPct(r.avg_growth == null ? null : r.avg_growth - 1) },
    ]} /> : <Empty title="No rows for this segment" />}
    <p className="caption">Segments with few selected events are noisy: a precision of 100% on one event says nothing.</p>
  </section>;
}

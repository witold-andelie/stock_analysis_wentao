import { useParams } from 'react-router-dom';
import { marketPath } from '../lib/api.js';
import { useApi } from '../lib/useApi.js';
import { SHORT } from '../lib/markets.jsx';
import { dateOnly, duration, num } from '../lib/format.js';
import { Badge, DataTable, Empty, PageTitle, Resource } from '../components/ui.jsx';

const time = (iso) => (iso ? `${dateOnly(iso)} ${String(iso).slice(11, 16)} UTC` : '—');

export default function Runs() {
  const { market } = useParams();
  const state = useApi(marketPath(market, '/v1/runs?limit=60'));
  return <>
    <PageTitle eyebrow={`${SHORT[market]} · automation`} title="Pipeline Runs">
      <p>Every trading day GitHub Actions restores the warehouse, downloads only the new data, rebuilds features, scores the events and
        publishes these results; on Sundays it also retrains the models and recomputes every backtest.</p>
    </PageTitle>
    <Resource state={state}>{(data) => {
      const runs = [...(data.runs || [])].reverse();
      if (!runs.length) return <section className="card"><Empty title="No runs recorded" /></section>;
      return <section className="card table-card">
        <div className="section-heading"><div><p className="eyebrow">Newest first</p><h2>Run log</h2></div></div>
        <DataTable label="Pipeline runs" rows={runs} pageSize={30} className="wide" columns={[
          { key: 'started', label: 'Started', render: (r) => time(r.started) },
          { key: 'status', label: 'Status', render: (r) => <Badge tone={r.status === 'success' ? 'ok' : 'failed'}>{r.status}</Badge> },
          { key: 'mode', label: 'Mode', render: (r) => `${r.mode || '—'}${r.retrain ? ' + retrain' : ''}` },
          { key: 'seconds', label: 'Duration', num: true, render: (r) => duration(r.seconds) },
          { key: 'data', label: 'Data through', sortable: false, render: (r) => r.steps?.publish?.data_through || '—' },
          { key: 'events', label: 'Events', num: true, sortable: false, render: (r) => num(r.steps?.transform?.events) },
          { key: 'signals', label: 'Signals today', num: true, sortable: false, render: (r) => num(r.steps?.publish?.n_signals_today) },
          { key: 'error', label: 'Error', sortable: false, render: (r) => (r.error ? <span className="negative">{String(r.error).slice(0, 120)}</span> : '—') },
        ]} />
      </section>;
    }}</Resource>
  </>;
}

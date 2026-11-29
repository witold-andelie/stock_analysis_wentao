import { useParams } from 'react-router-dom';
import { marketPath } from '../lib/api.js';
import { useApi } from '../lib/useApi.js';
import { SHORT } from '../lib/markets.jsx';
import { num, pct } from '../lib/format.js';
import { Badge, Empty, Metrics, PageTitle, RegimeBadge, Resource, TableScroll } from '../components/ui.jsx';

const FLAGS = {
  us: { flag_trend: 'SPY below its 200-day average', flag_vix_term: 'VIX above VIX3M (inverted term structure)', flag_corr: 'Sector correlation above its 90th percentile', flag_breadth: 'Fewer than 40% of stocks above their 200-day average', flag_credit: 'Baa–10y credit spread up 25 bp in 20 days' },
  de: { flag_trend: 'DAX below its 200-day average', flag_vix_term: 'DAX realised-volatility term (20/60 days) above 1', flag_corr: 'Sector correlation (not available for Germany)', flag_breadth: 'Fewer than 40% of stocks above their 200-day average', flag_credit: 'Credit spread (not available for Germany)' },
};

export default function Regime() {
  const { market } = useParams();
  const state = useApi(marketPath(market, '/v1/regime'));
  return <>
    <PageTitle eyebrow={`${SHORT[market]} · fragility monitor`} title="Market Regime">
      <p>Fragility is measured, not predicted. Each trigger adds one point: 0–1 is normal, 2–3 elevated, 4 or more stressed. In a stressed market the
        strategy opens no new positions.</p>
    </PageTitle>
    <Resource state={state}>{(data) => {
      const r = data.regime;
      if (!r) return <section className="card"><Empty title="Regime unavailable">{data.message}</Empty></section>;
      const flags = Object.entries(r.flags || {});
      return <>
        <Metrics items={[
          ['State', <RegimeBadge key="s" state={r.state} />, `as of ${r.as_of}`],
          ['Points', `${num(r.points)} of 5`, `${flags.filter(([, v]) => v).length} trigger(s) on`],
          [market === 'de' ? 'Volatility level' : 'VIX', num(r.vix, 1), market === 'de' ? 'annualised, %' : 'index points'],
          ['Breadth', pct(r.breadth_above_200, 0), 'stocks above 200-day average'],
        ]} />
        <section className="card table-card">
          <div className="section-heading"><div><p className="eyebrow">{r.as_of}</p><h2>Triggers</h2></div></div>
          <TableScroll label="Regime triggers"><table><thead><tr><th scope="col">Trigger</th><th scope="col">Code</th><th scope="col">State</th></tr></thead>
            <tbody>{flags.map(([k, v]) => <tr key={k}><th scope="row" style={{ background: 'white', fontWeight: 500, whiteSpace: 'normal' }}>{FLAGS[market]?.[k] || k}</th><td><code>{k}</code></td><td>{v ? <Badge tone="warning">▲ On · +1</Badge> : <Badge tone="ok">Off</Badge>}</td></tr>)}</tbody></table></TableScroll>
          <p className="caption">{r.explain}{r.vix_term != null && ` Current term ratio: ${num(r.vix_term, 2)}.`}</p>
        </section>
      </>;
    }}</Resource>
  </>;
}

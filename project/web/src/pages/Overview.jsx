import { Link } from 'react-router-dom';
import { marketPath } from '../lib/api.js';
import { useApi } from '../lib/useApi.js';
import { SHORT, UNIVERSE, useMarkets } from '../lib/markets.jsx';
import { isBenchmark, strategyLabel } from '../lib/labels.js';
import { num, pct, signedPct } from '../lib/format.js';
import { Badge, PageTitle, RegimeBadge } from '../components/ui.jsx';

const JOURNEYS = [
  ['signals', '✧', 'Signals', 'Today\'s events ranked by the model probability, with entry, stop, target and exit date.'],
  ['track-record', '↗', 'Track record', 'Out-of-sample backtests after costs, against buy-and-hold benchmarks.'],
  ['model', '◫', 'Model', 'Validation and test AUC, feature importance and precision by segment.'],
  ['research', '≋', 'Research', 'Walk-forward retraining, the rolling-window guide test and the research tables.'],
  ['regime', '◎', 'Market regime', 'The fragility monitor that pauses new entries when the market is stressed.'],
  ['runs', '⟳', 'Pipeline runs', 'The daily automated runs that produced these results.'],
];

export default function Overview() {
  const { markets } = useMarkets();
  return <>
    <section className="hero">
      <div>
        <p className="eyebrow">Stock Markets Analytics Zoomcamp · final project</p>
        <PageTitle title="Drift or reversal?" />
        <p className="subtitle">After an earnings release, a crash day or a breakout, does the price keep drifting or reverse? For every event in
          the US (S&amp;P 1500) and German (DAX, MDAX, SDAX) universes, a model estimates the probability that the stock gains at least 2%
          from the next open to the close 10 sessions later.</p>
        <div className="hero-actions">
          <Link className="button primary" to="/us/signals">US signals</Link>
          <Link className="button" to="/de/signals">German signals</Link>
          <Link className="button" to="/us/track-record">Track record</Link>
        </div>
      </div>
      <aside className="run-preview" aria-label="Latest runs">
        <p className="eyebrow">Latest published data</p>
        <h2>Two markets, one pipeline</h2>
        <dl>{(markets.length ? markets : [{ code: 'us' }, { code: 'de' }]).map((m) => <div key={m.code}><dt>{SHORT[m.code]} · {UNIVERSE[m.code]}</dt><dd>{m.data_through || '…'}</dd></div>)}</dl>
        <p className="caption">GitHub Actions downloads, transforms, scores and backtests every trading day; this site only reads the results.</p>
      </aside>
    </section>
    <div className="two-column">{['us', 'de'].map((code) => <MarketCard key={code} code={code} />)}</div>
    <WalkForward />
    <section>
      <div className="section-heading"><div><p className="eyebrow">Explore</p><h2>What you can read here</h2></div></div>
      <div className="three-column">{JOURNEYS.map(([path, icon, title, text]) => <div key={path} className="journey-card"><span className="journey-icon" aria-hidden="true">{icon}</span><h3><Link className="text-link" to={`/us/${path}`}>{title}</Link></h3><p>{text}</p><p><Link className="text-link" to={`/us/${path}`}>United States</Link> · <Link className="text-link" to={`/de/${path}`}>Germany</Link></p></div>)}</div>
    </section>
  </>;
}

function MarketCard({ code }) {
  const summary = useApi(marketPath(code, '/v1/backtest/summary'));
  const model = useApi(marketPath(code, '/v1/model?top_n=1'));
  const regime = useApi(marketPath(code, '/v1/regime'));
  const strategies = summary.data?.strategies || [];
  const benches = summary.data?.benchmarks || [];
  const main = strategies.find((s) => s.name === 'model_top5');
  const primary = benches.find((b) => isBenchmark(b.name) && b.name !== 'hw1_momentum_top_quintile');
  const m = model.data?.model;
  const beats = main && primary && main.cagr != null && primary.cagr != null ? main.cagr > primary.cagr : null;
  return <section className="card market-card">
    <div className="section-heading"><div><p className="eyebrow">{UNIVERSE[code]}</p><h3>{SHORT[code]}</h3></div>{regime.data?.regime && <RegimeBadge state={regime.data.regime.state} points={regime.data.regime.points} />}</div>
    <dl className="key-values">
      <dt>Model</dt><dd>{m ? `${m.name} · ${num(m.n_features)} features` : '…'}</dd>
      <dt>AUC validation / test</dt><dd>{m ? `${num(m.val_auc, 3)} / ${num(m.test_auc, 3)}` : '…'}</dd>
      <dt>Base rate (test)</dt><dd>{m ? pct(m.test_base_rate) : '…'}</dd>
      <dt>{strategyLabel('model_top5')} CAGR</dt><dd className={main?.cagr > 0 ? 'positive' : 'negative'}>{main ? signedPct(main.cagr) : '…'}</dd>
      <dt>{primary ? strategyLabel(primary.name) : 'Benchmark'} CAGR</dt><dd>{primary ? signedPct(primary.cagr) : '…'}</dd>
    </dl>
    {beats != null && <p><Badge tone={beats ? 'positive' : 'warning'}>{beats ? 'Beats its index on this test window' : 'Does not beat its index'}</Badge></p>}
    <p className="caption">Test window {main?.start || '…'} to {main?.end || '…'}, after modelled costs, at most 5 positions. AUC near 0.5 means the ranking is only slightly better than chance.</p>
    <p><Link className="text-link" to={`/${code}/track-record`}>Full track record</Link> · <Link className="text-link" to={`/${code}/signals`}>Latest signals</Link></p>
  </section>;
}

function WalkForward() {
  const us = useApi('/us/v1/research');
  const wf = us.data?.walkforward;
  if (!wf) return null;
  return <section className="card">
    <div className="section-heading"><div><p className="eyebrow">Honest verdict · US walk-forward {wf.first_year}–{String(wf.end).slice(0, 4)}</p><h2>Retrained every year, tested only on the following year</h2></div></div>
    <div className="verdict"><span className="verdict-icon" aria-hidden="true">i</span><div>
      <p>The walk-forward model reached an out-of-sample AUC of <strong>{num(wf.oos_auc, 3)}</strong> on {num(wf.n_oos_events)} events. Its top-5 book
        returned <strong>{signedPct(wf.cagr)}</strong> a year (Sharpe {num(wf.sharpe, 2)}, max drawdown {pct(wf.max_drawdown)}), while SPY returned{' '}
        <strong>{signedPct(wf.spy_cagr)}</strong> (Sharpe {num(wf.spy_sharpe, 2)}).{' '}
        {wf.cagr < wf.spy_cagr ? 'The ranking carries some information, but the book does not beat simply holding the index.' : 'On this window the book beats simply holding the index.'}</p>
    </div></div>
    <p className="caption"><Link className="text-link" to="/us/research">Walk-forward details and research tables</Link></p>
  </section>;
}

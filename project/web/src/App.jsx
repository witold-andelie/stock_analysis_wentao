import { useEffect, useMemo, useRef, useState } from 'react';
import { createBrowserRouter, Link, Navigate, NavLink, Outlet, RouterProvider, useLocation, useMatch, useParams } from 'react-router-dom';
import { isMarket } from './lib/api.js';
import { useApi } from './lib/useApi.js';
import { MarketsContext, SHORT, UNIVERSE } from './lib/markets.jsx';
import { dateOnly } from './lib/format.js';
import { Empty, PageTitle } from './components/ui.jsx';
import Overview from './pages/Overview.jsx';
import Signals from './pages/Signals.jsx';
import Ticker from './pages/Ticker.jsx';
import TrackRecord from './pages/TrackRecord.jsx';
import Model from './pages/Model.jsx';
import Research from './pages/Research.jsx';
import Regime from './pages/Regime.jsx';
import Runs from './pages/Runs.jsx';

const PAGES = [
  ['signals', 'Signals', '✧'],
  ['track-record', 'Track Record', '↗'],
  ['model', 'Model', '◫'],
  ['research', 'Research', '≋'],
  ['regime', 'Market Regime', '◎'],
  ['runs', 'Pipeline Runs', '⟳'],
];

function BrandMark() {
  return <span className="brand-mark" aria-hidden="true"><svg viewBox="0 0 40 40"><path d="M5 27c5 0 7-14 13-14s6 9 9 9 4-6 7-8" fill="none" stroke="#c1bcff" strokeWidth="3.2" strokeLinecap="round" /><circle cx="34" cy="14" r="2.8" fill="#7fd6c2" /></svg></span>;
}

function Layout() {
  const markets = useApi('/v1/markets');
  const location = useLocation();
  const match = useMatch('/:market/*');
  const market = match && isMarket(match.params.market) ? match.params.market : null;
  const sub = market ? (match.params['*'] || 'signals').split('/')[0] : null;
  const navMarket = market || 'us';
  const [open, setOpen] = useState(false);
  const menu = useRef(null);
  const main = useRef(null);
  useEffect(() => { setOpen(false); window.scrollTo(0, 0); }, [location.pathname]);
  const ctx = useMemo(() => {
    const list = markets.data?.markets || [];
    return { markets: list, byCode: Object.fromEntries(list.map((m) => [m.code, m])), retry: markets.retry, loading: markets.loading, error: markets.error };
  }, [markets.data, markets.retry, markets.loading, markets.error]);
  const current = market ? ctx.byCode[market] : null;
  const tabTarget = (code) => `/${code}/${sub === 'ticker' ? 'signals' : sub}`;
  return <MarketsContext.Provider value={ctx}><div className="app">
    <a className="skip-link" href="#main-content" onClick={() => main.current?.focus()}>Skip to main content</a>
    <aside className="sidebar" onKeyDown={(e) => { if (open && e.key === 'Escape') { setOpen(false); menu.current?.focus(); } }}>
      <Link className="brand" to="/"><BrandMark /><span>Drift or Reversal<small>EVENT-DRIVEN SIGNALS</small></span></Link>
      <button ref={menu} className="menu-toggle button" type="button" onClick={() => setOpen(!open)} aria-expanded={open} aria-controls="workspace-nav">{open ? 'Close menu' : 'Menu'}</button>
      <nav id="workspace-nav" className={open ? 'navigation open' : 'navigation'} aria-label="Main navigation">
        <p className="nav-label">WORKSPACE</p>
        <NavLink to="/" end className={({ isActive }) => `nav-link ${isActive ? 'selected' : ''}`}><span aria-hidden="true">⌂</span>Overview</NavLink>
        {PAGES.map(([path, label, icon]) => <NavLink key={path} to={`/${navMarket}/${path}`} className={() => `nav-link ${sub === path || (path === 'signals' && sub === 'ticker') ? 'selected' : ''}`} aria-current={sub === path ? 'page' : undefined}><span aria-hidden="true">{icon}</span>{label}</NavLink>)}
      </nav>
      <div className="sidebar-note"><span className="status-dot" />READ-ONLY SITE<p>Does the price keep drifting after the news, or reverse?</p><small>Research output, not investment advice. No orders are placed.</small></div>
    </aside>
    <div className="workspace">
      <header className="topbar"><div className="workspace-label"><span className="agent-indicator" aria-hidden="true">✧</span><span>Research workspace <span className="muted">/ {current ? `${SHORT[market]} · ${UNIVERSE[market]}` : 'United States and Germany'}</span></span></div>
        <div className="topbar-links"><a className="button" href="/docs">API docs</a><a className="button" href="https://github.com/witold-andelie/stock_analysis_wentao/tree/main/project" rel="noreferrer">Source code</a></div></header>
      <section aria-label="Run context">
        <div className="mode-banner info" role="note"><span aria-hidden="true">⚑</span><span><strong>Read-only research site.</strong> Results come from the latest daily GitHub Actions run; nothing is computed or traded here. Probabilities are model output, not investment advice.</span></div>
        {market && current && current.status !== 'ok' && <div className="mode-banner" role="status"><span aria-hidden="true">⏳</span><span>{SHORT[market]} data is still syncing after a restart (a free instance sleeps when idle). <button className="button" type="button" onClick={ctx.retry}>Check again</button></span></div>}
        {market && <><div className="run-info">
          <span>DATA THROUGH<strong>{current?.data_through || '—'}</strong></span>
          <span>MARKET<strong>{current?.name || SHORT[market]}</strong></span>
          <span>CURRENCY<strong>{current?.currency || '—'}</strong></span>
          <span>PUBLISHED<strong>{dateOnly(current?.generated_at)}</strong></span>
          <span>HORIZON<strong>10 sessions, +2% target</strong></span>
        </div>
        <nav className="pool-tabs" aria-label="Markets">{['us', 'de'].map((code) => <NavLink key={code} to={tabTarget(code)} className={() => (code === market ? 'active' : '')} aria-current={code === market ? 'page' : undefined}>{SHORT[code]} · {UNIVERSE[code]}<span>{ctx.byCode[code]?.data_through || '…'}</span></NavLink>)}</nav></>}
      </section>
      <main id="main-content" ref={main} tabIndex={-1} className="main-content"><Outlet /></main>
      <footer><strong>Drift or Reversal</strong><p>Stock Markets Analytics Zoomcamp final project. Model probabilities and tiers are research labels from historical data, not orders or advice. Backtests include modelled costs; past results do not predict future returns.</p><span>Evidence before conviction.</span></footer>
    </div>
  </div></MarketsContext.Provider>;
}

function MarketRoute({ children }) {
  const { market } = useParams();
  if (!isMarket(market)) return <NotFound />;
  return children;
}

function NotFound() {
  return <><PageTitle eyebrow="Unavailable destination" title="Page not found" /><section className="card"><Empty title="Page not found" action={<Link className="button primary" to="/">Back to overview</Link>}>This address is not part of the research site.</Empty></section></>;
}

const wrap = (element) => <MarketRoute>{element}</MarketRoute>;
const router = createBrowserRouter([{
  element: <Layout />,
  children: [
    { index: true, element: <Overview /> },
    { path: ':market', element: wrap(<Navigate to="signals" replace />) },
    { path: ':market/signals', element: wrap(<Signals />) },
    { path: ':market/ticker/:ticker', element: wrap(<Ticker />) },
    { path: ':market/track-record', element: wrap(<TrackRecord />) },
    { path: ':market/model', element: wrap(<Model />) },
    { path: ':market/research', element: wrap(<Research />) },
    { path: ':market/regime', element: wrap(<Regime />) },
    { path: ':market/runs', element: wrap(<Runs />) },
    { path: '*', element: <NotFound /> },
  ],
}]);

export default function App() {
  return <RouterProvider router={router} />;
}

import { useEffect, useMemo, useRef, useState } from 'react';
import { regimeInfo, tierInfo } from '../lib/labels.js';

export function Badge({ tone = 'muted', children, title }) {
  return <span className={`badge tone-${tone}`} title={title}>{children}</span>;
}

export function Tier({ value }) {
  const t = tierInfo(value);
  return <Badge tone={t.tone}><span aria-hidden="true">{t.icon}</span>{t.label}</Badge>;
}

export function RegimeBadge({ state, points }) {
  const r = regimeInfo(state);
  return <Badge tone={r.tone}>{r.label}{points != null && ` · ${points} of 5 points`}</Badge>;
}

export function PageTitle({ eyebrow, title, children, action }) {
  const ref = useRef(null);
  useEffect(() => { document.title = `${title} · Drift or Reversal`; }, [title]);
  return <div className="page-title"><div>{eyebrow && <p className="eyebrow">{eyebrow}</p>}<h1 ref={ref} tabIndex={-1} id="page-title">{title}</h1>{children && <div className="subtitle">{children}</div>}</div>{action}</div>;
}

export function Metrics({ items }) {
  return <dl className="metrics">{items.map(([label, value, note]) => <div key={label}><dt>{label}</dt><dd>{value}{note && <small>{note}</small>}</dd></div>)}</dl>;
}

export function Empty({ title = 'No data available', children, action }) {
  return <div className="empty"><span aria-hidden="true" className="empty-symbol">∅</span><h2>{title}</h2>{children && <div className="muted">{children}</div>}{action}</div>;
}

export function Loading({ label = 'Loading research data…' }) {
  return <div aria-busy="true" role="status" className="loading"><span className="muted">{label}</span><div className="skeleton" style={{ height: '6rem' }} /><div className="two-column"><div className="skeleton" style={{ height: '9rem' }} /><div className="skeleton" style={{ height: '9rem' }} /></div><div className="skeleton" style={{ height: '16rem' }} /></div>;
}

export function ErrorState({ error, retry }) {
  return <section className="card" role="alert"><Empty title="Research data is unavailable" action={retry && <button className="button primary" type="button" onClick={retry}>Retry</button>}><p>{error?.message || String(error)}</p></Empty></section>;
}

/** Loading / error / content switch for one useApi() result. */
export function Resource({ state, children, label }) {
  if (state.loading && !state.data) return <Loading label={label} />;
  if (state.error) return <ErrorState error={state.error} retry={state.retry} />;
  if (!state.data) return null;
  return children(state.data);
}

export function TableScroll({ label, children }) {
  return <div className="table-scroll" role="region" aria-label={label} tabIndex={0}>{children}</div>;
}

export function Disclosure({ title, children }) {
  return <details className="disclosure"><summary>{title}</summary>{children}</details>;
}

/**
 * Sortable, paginated table. columns: [{ key, label, render(row), value(row), num, sortable = true }].
 */
export function DataTable({ label, columns, rows, initialSort, pageSize = 25, className = '', rowKey }) {
  const [sort, setSort] = useState(initialSort || null);
  const [page, setPage] = useState(0);
  useEffect(() => setPage(0), [rows, sort]);
  const sorted = useMemo(() => {
    if (!sort) return rows;
    const col = columns.find((c) => c.key === sort.key);
    const value = col?.value || ((r) => r[sort.key]);
    const dir = sort.dir === 'asc' ? 1 : -1;
    return [...rows].sort((a, b) => {
      const x = value(a), y = value(b);
      if (x == null && y == null) return 0;
      if (x == null) return 1;
      if (y == null) return -1;
      return (typeof x === 'number' && typeof y === 'number' ? x - y : String(x).localeCompare(String(y))) * dir;
    });
  }, [rows, sort, columns]);
  const pages = Math.max(1, Math.ceil(sorted.length / pageSize));
  const shown = sorted.slice(page * pageSize, page * pageSize + pageSize);
  const toggle = (key) => setSort((s) => (s?.key === key ? { key, dir: s.dir === 'asc' ? 'desc' : 'asc' } : { key, dir: 'desc' }));
  return <>
    <TableScroll label={label}><table className={className}><caption className="sr-only">{label}</caption>
      <thead><tr>{columns.map((c) => {
        const active = sort?.key === c.key;
        const aria = active ? (sort.dir === 'asc' ? 'ascending' : 'descending') : 'none';
        return <th key={c.key} scope="col" className={`${c.num ? 'num ' : ''}${c.sortable === false ? '' : 'sortable'}`} aria-sort={c.sortable === false ? undefined : aria}>
          {c.sortable === false ? c.label : <button type="button" onClick={() => toggle(c.key)}>{c.label}<span aria-hidden="true">{active ? (sort.dir === 'asc' ? '↑' : '↓') : '↕'}</span></button>}
        </th>;
      })}</tr></thead>
      <tbody>{shown.map((row, i) => <tr key={rowKey ? rowKey(row) : i}>{columns.map((c) => <td key={c.key} className={c.num ? 'num' : /date|^started$|^entry$|^exit$/.test(c.key) ? 'nowrap' : ''}>{c.render ? c.render(row) : (row[c.key] ?? '—')}</td>)}</tr>)}</tbody>
    </table></TableScroll>
    {sorted.length > pageSize && <div className="pagination"><span>{page * pageSize + 1}–{Math.min(sorted.length, (page + 1) * pageSize)} of {sorted.length}</span><div className="segmented" role="group" aria-label={`${label} pages`}>
      <button type="button" aria-pressed="false" disabled={page === 0} onClick={() => setPage((p) => p - 1)}>Previous</button>
      <button type="button" aria-pressed="false" disabled={page >= pages - 1} onClick={() => setPage((p) => p + 1)}>Next</button>
    </div></div>}
  </>;
}

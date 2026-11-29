import { lazy, Suspense, useId, useState } from 'react';

const ChartEngine = lazy(() => import('./ChartEngine.jsx'));

/** A chart with a text summary and the exact values as a table on request (charts are never the only source). */
export default function Chart({ title, summary, option, height = 300, columns, rows }) {
  const [table, setTable] = useState(false);
  const id = useId();
  return <figure className="chart-figure">
    {title && <h3>{title}</h3>}
    <div role="img" aria-label={[title, summary].filter(Boolean).join('. ')}>
      <Suspense fallback={<div className="skeleton" style={{ height }} role="status"><span className="sr-only">Loading chart…</span></div>}>
        <ChartEngine option={option} height={height} />
      </Suspense>
    </div>
    {summary && <figcaption>{summary}</figcaption>}
    {columns && rows && <div className="chart-tools">
      <button className="button" type="button" aria-expanded={table} aria-controls={id} onClick={() => setTable((v) => !v)}>{table ? 'Hide data table' : 'Show data as table'}</button>
    </div>}
    {table && columns && rows && <div id={id} className="table-scroll" role="region" aria-label={`${title || 'Chart'} data`} tabIndex={0}>
      <table className="compact"><caption>{title || 'Chart'}: data</caption>
        <thead><tr>{columns.map((c) => <th key={c.key} scope="col" className={c.num ? 'num' : ''}>{c.label}</th>)}</tr></thead>
        <tbody>{rows.map((r, i) => <tr key={i}>{columns.map((c) => <td key={c.key} className={c.num ? 'num' : ''}>{r[c.key] ?? '—'}</td>)}</tr>)}</tbody>
      </table>
    </div>}
  </figure>;
}

// Number formatting. Missing or non-finite values always render as an em dash, never as 0.
const finite = (value) => value != null && Number.isFinite(Number(value));

export function num(value, digits = 0) {
  return finite(value) ? Number(value).toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits }) : '—';
}

export function pct(value, digits = 1) {
  return finite(value) ? `${(Number(value) * 100).toFixed(digits)}%` : '—';
}

export function signedPct(value, digits = 1) {
  if (!finite(value)) return '—';
  const v = Number(value) * 100;
  return `${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v).toFixed(digits)}%`;
}

export function money(value, currency = 'USD', digits = 2) {
  if (!finite(value)) return '—';
  return Number(value).toLocaleString('en-US', { style: 'currency', currency, minimumFractionDigits: digits, maximumFractionDigits: digits });
}

export function compact(value) {
  if (!finite(value)) return '—';
  return Number(value).toLocaleString('en-US', { notation: 'compact', maximumFractionDigits: 1 });
}

export function tone(value) {
  if (!finite(value) || Number(value) === 0) return '';
  return Number(value) > 0 ? 'positive' : 'negative';
}

export function dateOnly(value) {
  if (!value) return '—';
  return String(value).slice(0, 10);
}

export function duration(seconds) {
  if (!finite(seconds)) return '—';
  const s = Math.round(Number(seconds));
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  return m < 60 ? `${m} min ${s % 60} s` : `${Math.floor(m / 60)} h ${m % 60} min`;
}

// Vocabulary shown to people. Tiers are research labels from the model, never orders.
export const TIER_ORDER = ['STRONG_BUY', 'BUY', 'WATCH', 'SKIP', 'AVOID', 'NO_CALL'];

const TIERS = {
  STRONG_BUY: ['Strong buy', 'strong-positive', '▲▲'],
  BUY: ['Buy', 'positive', '▲'],
  WATCH: ['Watch', 'neutral', '◇'],
  SKIP: ['Skip', 'muted', '–'],
  AVOID: ['Avoid', 'negative', '▼'],
  NO_CALL: ['No call', 'muted', '∅'],
};

export function tierInfo(tier) {
  const key = String(tier || 'NO_CALL').toUpperCase();
  const [label, tone, icon] = TIERS[key] || [key.replaceAll('_', ' ').toLowerCase(), 'muted', '·'];
  return { key, label, tone, icon };
}

const FAMILIES = {
  earnings_up: 'Earnings up',
  earnings_down: 'Earnings down',
  earnings_crash: 'Earnings crash',
  shock_crash: 'Crash day',
  momentum_breakout: 'Momentum breakout',
  earnings: 'Earnings',
  shock: 'Crash day',
};

export const familyLabel = (family) => FAMILIES[family] || humanize(family);

const STRATEGIES = {
  all_events_unconditional: 'All events, no model',
  model_top5: 'Model top 5',
  model_top3_concentrated: 'Model top 3, concentrated',
  model_top5_risk_managed: 'Model top 5, risk-managed',
  model_pead_only: 'Model, earnings drift only',
  model_crash_only: 'Model, crash reversal only',
  model_breakout_only: 'Model, breakouts only',
  model_long_short: 'Model long / short',
  guide_armA_momentum_breakout: 'Guide arm A · breakout',
  guide_armB_plus_consolidation: 'Guide arm B · + consolidation',
  guide_armC_plus_window_release: 'Guide arm C · + window release',
  guide_model_breakout_R: 'Guide model · breakouts (R)',
  guide_model_all_events_R: 'Guide model · all events (R)',
  hw1_momentum_top_quintile: 'Momentum top quintile (HW1)',
  wf_model_top5: 'Walk-forward model top 5',
};

export function strategyLabel(name) {
  if (STRATEGIES[name]) return STRATEGIES[name];
  const bench = /^\^?([A-Z0-9]+)_buy_hold$/.exec(name || '');
  if (bench) return `${{ GDAXI: 'DAX', SDAXI: 'SDAX', MDAXI: 'MDAX' }[bench[1]] || bench[1]} buy & hold`;
  return humanize(name);
}

export const isBenchmark = (name) => /_buy_hold$/.test(name || '') || name === 'hw1_momentum_top_quintile';

export function regimeInfo(state) {
  const key = String(state || 'unknown').toLowerCase();
  const tone = { normal: 'normal', elevated: 'elevated', stressed: 'stressed' }[key] || 'muted';
  return { key, label: key === 'unknown' ? 'Unknown' : key[0].toUpperCase() + key.slice(1), tone };
}

export function humanize(value) {
  if (value == null || value === '') return '—';
  const text = String(value).replaceAll('_', ' ');
  return text[0].toUpperCase() + text.slice(1);
}

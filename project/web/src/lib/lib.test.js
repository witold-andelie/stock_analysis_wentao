import { describe, expect, it } from 'vitest';
import { compact, dateOnly, duration, money, num, pct, signedPct, tone } from './format.js';
import { familyLabel, humanize, isBenchmark, regimeInfo, strategyLabel, tierInfo } from './labels.js';
import { ApiError, clearCache, getJson, marketPath } from './api.js';

describe('format', () => {
  it('renders missing values as an em dash, never zero', () => {
    for (const f of [num, pct, signedPct, money, compact, duration]) {
      expect(f(null)).toBe('—');
      expect(f(Number.NaN)).toBe('—');
    }
    expect(dateOnly(null)).toBe('—');
  });
  it('formats numbers', () => {
    expect(pct(0.4931)).toBe('49.3%');
    expect(pct(0.5, 0)).toBe('50%');
    expect(signedPct(-0.0274)).toBe('−2.7%');
    expect(signedPct(0.1)).toBe('+10.0%');
    expect(num(1234.5, 1)).toBe('1,234.5');
    expect(money(40.53, 'EUR')).toBe('€40.53');
    expect(money(40.5, 'USD')).toBe('$40.50');
    expect(tone(-1)).toBe('negative');
    expect(tone(0)).toBe('');
    expect(dateOnly('2026-11-28T12:51:43+00:00')).toBe('2026-11-28');
    expect(duration(2415.1)).toBe('40 min 15 s');
  });
});

describe('labels', () => {
  it('maps every tier and keeps unknown ones visible', () => {
    expect(tierInfo('STRONG_BUY')).toMatchObject({ label: 'Strong buy', tone: 'strong-positive' });
    expect(tierInfo('skip').label).toBe('Skip');
    expect(tierInfo(null).key).toBe('NO_CALL');
    expect(tierInfo('NEW_TIER').label).toBe('new tier');
  });
  it('names strategies, benchmarks and families', () => {
    expect(strategyLabel('model_top5')).toBe('Model top 5');
    expect(strategyLabel('^GDAXI_buy_hold')).toBe('DAX buy & hold');
    expect(strategyLabel('SPY_buy_hold')).toBe('SPY buy & hold');
    expect(strategyLabel('something_new')).toBe('Something new');
    expect(isBenchmark('^SDAXI_buy_hold') && isBenchmark('hw1_momentum_top_quintile') && !isBenchmark('model_top5')).toBe(true);
    expect(familyLabel('shock_crash')).toBe('Crash day');
    expect(regimeInfo('ELEVATED')).toEqual({ key: 'elevated', label: 'Elevated', tone: 'elevated' });
    expect(humanize('')).toBe('—');
  });
});

describe('api', () => {
  it('prefixes market routes and rejects unknown markets', () => {
    expect(marketPath('de', '/v1/model')).toBe('/de/v1/model');
    expect(marketPath('us', 'v1/regime')).toBe('/us/v1/regime');
    expect(() => marketPath('cn', '/v1/model')).toThrow();
  });
  it('caches successes and surfaces API errors', async () => {
    clearCache();
    let calls = 0;
    const ok = async () => { calls += 1; return { ok: true, json: async () => ({ a: 1 }) }; };
    expect(await getJson('/x', { fetchImpl: ok })).toEqual({ a: 1 });
    await getJson('/x', { fetchImpl: ok });
    expect(calls).toBe(1);
    await getJson('/x', { fetchImpl: ok, force: true });
    expect(calls).toBe(2);
    const bad = async () => ({ ok: false, status: 403, json: async () => ({ detail: 'read-only deployment' }) });
    await expect(getJson('/y', { fetchImpl: bad })).rejects.toMatchObject({ status: 403, message: 'read-only deployment' });
    const down = async () => { throw new TypeError('network'); };
    await expect(getJson('/z', { fetchImpl: down })).rejects.toBeInstanceOf(ApiError);
  });
});

// Read-only client for the driftrev serving API. Every market route is prefixed: /us/v1/..., /de/v1/...
export const MARKET_CODES = ['us', 'de'];
export const isMarket = (code) => MARKET_CODES.includes(code);

export function marketPath(market, path) {
  if (!isMarket(market)) throw new Error(`Unknown market: ${market}`);
  return `/${market}${path.startsWith('/') ? path : `/${path}`}`;
}

export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

const cache = new Map();
const TTL_MS = 5 * 60 * 1000;

export async function getJson(url, { fetchImpl = globalThis.fetch, force = false } = {}) {
  const hit = cache.get(url);
  if (!force && hit && Date.now() - hit.at < TTL_MS) return hit.data;
  let response;
  try {
    response = await fetchImpl(url, { headers: { Accept: 'application/json' } });
  } catch {
    throw new ApiError(0, 'The server could not be reached. A free instance may be waking up; retry in a minute.');
  }
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const body = await response.json();
      if (body?.detail) detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
    } catch { /* not JSON */ }
    throw new ApiError(response.status, detail);
  }
  const data = await response.json();
  cache.set(url, { at: Date.now(), data });
  return data;
}

export function clearCache() {
  cache.clear();
}

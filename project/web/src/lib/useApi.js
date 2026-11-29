import { useCallback, useEffect, useState } from 'react';
import { getJson } from './api.js';

/** Fetch JSON for `url` (null = skip). Returns { data, error, loading, retry }. */
export function useApi(url) {
  const [state, setState] = useState({ data: null, error: null, loading: Boolean(url) });
  const [nonce, setNonce] = useState(0);
  useEffect(() => {
    if (!url) return undefined;
    let live = true;
    setState({ data: null, error: null, loading: true });
    getJson(url, { force: nonce > 0 })
      .then((data) => live && setState({ data, error: null, loading: false }))
      .catch((error) => live && setState({ data: null, error, loading: false }));
    return () => { live = false; };
  }, [url, nonce]);
  const retry = useCallback(() => setNonce((n) => n + 1), []);
  return { ...state, retry };
}

import { createContext, useContext } from 'react';

export const MarketsContext = createContext({ markets: [], byCode: {}, retry: () => {} });
export const useMarkets = () => useContext(MarketsContext);

export const SHORT = { us: 'United States', de: 'Germany' };
export const UNIVERSE = { us: 'S&P 1500', de: 'DAX · MDAX · SDAX' };

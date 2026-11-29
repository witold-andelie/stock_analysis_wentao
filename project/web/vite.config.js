import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Dev: `npm run dev` proxies the API to a local `uvicorn driftrev.api:app --port 8000`.
// Prod: the built dist/ is served by the API itself (DRIFTREV_WEB_DIR, `uvicorn driftrev.api:asgi`).
const target = process.env.DRIFTREV_API_URL || 'http://localhost:8000';
const apiPaths = ['/v1', '/health', '/us/v1', '/us/health', '/de/v1', '/de/health', '/docs', '/openapi.json'];

export default defineConfig({
  plugins: [react()],
  build: { chunkSizeWarningLimit: 900 },
  server: { proxy: Object.fromEntries(apiPaths.map((path) => [path, { target, changeOrigin: true }])) },
  test: { environment: 'node', include: ['src/**/*.test.js'] },
});

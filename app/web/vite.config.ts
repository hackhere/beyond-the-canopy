import path from 'node:path'
import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The API (app/api.py) serves the built site itself; the proxy is only for `npm run dev`.
export default defineConfig(({ mode }) => ({
  // Keep exported data, model assets and local hosting configuration between builds.
  build: { emptyOutDir: mode !== 'static' },
  plugins: [react(), tailwindcss()],
  resolve: { alias: { '@': path.resolve(import.meta.dirname, './src') } },
  server: { proxy: { '/api': 'http://127.0.0.1:8765' } },
}))

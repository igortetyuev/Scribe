import react from '@vitejs/plugin-react'
import { defineConfig, loadEnv, type ProxyOptions } from 'vite'

const DEFAULT_API_TARGET = 'http://127.0.0.1:8765'

export default defineConfig(({ mode }) => {
  const fileEnv = loadEnv(mode, process.cwd(), '')
  const configuredTarget = process.env.VITE_API_TARGET || fileEnv.VITE_API_TARGET
  const apiTarget = (configuredTarget || DEFAULT_API_TARGET).trim() || DEFAULT_API_TARGET
  const configuredBase = process.env.VITE_BASE_PATH || fileEnv.VITE_BASE_PATH || '/'
  const baseWithSlash = configuredBase.startsWith('/') ? configuredBase : `/${configuredBase}`
  const base = baseWithSlash.endsWith('/') ? baseWithSlash : `${baseWithSlash}/`
  const basePrefix = base === '/' ? '' : base.slice(0, -1)
  // Scribe backend routes already live under /api, so the path must not be rewritten.
  const apiProxy: Record<string, ProxyOptions> = {
    '/api': {
      target: apiTarget,
      changeOrigin: true,
      ws: true,
    },
  }
  if (basePrefix) {
    apiProxy[`${basePrefix}/api`] = {
      target: apiTarget,
      changeOrigin: true,
      ws: true,
      rewrite: (path: string) => path.slice(basePrefix.length),
    }
  }

  return {
    base,
    plugins: [react()],
    server: {
      port: 5173,
      proxy: apiProxy,
    },
    preview: {
      proxy: apiProxy,
    },
  }
})

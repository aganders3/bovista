import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

// `npm run dev` serves the page itself, and gets the rest from a running
// `python -m napari_bovista.web`. Open it with that one's ?token=...
const napari = 'http://127.0.0.1:8765';

export default defineConfig({
  base: './',
  plugins: [react(), tailwindcss()],
  resolve: { alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) } },
  build: {
    outDir: '../src/napari_bovista/web/static',
    emptyOutDir: false, // pkg/ is there too
    chunkSizeWarningLimit: 1000,
    rollupOptions: {
      output: {
        // no hashes, so that a new build replaces the old one
        entryFileNames: 'assets/[name].js',
        chunkFileNames: 'assets/[name].js',
        assetFileNames: 'assets/[name][extname]',
      },
    },
  },
  server: {
    proxy: {
      '/socket': { target: napari, ws: true, changeOrigin: true, rewriteWsOrigin: true },
      '/settings.json': napari,
      '/upload': napari,
      '/pkg': napari,
    },
  },
});

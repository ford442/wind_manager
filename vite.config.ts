/// <reference types="vitest/config" />
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';
import { VitePWA } from 'vite-plugin-pwa';
import { sceneShared } from './tools/sceneSharedPlugin.ts';

export default defineConfig({
  // Relative asset URLs: the same `dist/` serves from a domain root, a
  // GitHub Pages project path, or any static folder.
  base: './',
  plugins: [
    sceneShared(),
    // Offline copy of the static build (classroom demos without a network):
    // a precached service worker and an installable manifest. The pages
    // register it themselves (src/pwa.ts), never in dev or on ?harness pages.
    VitePWA({
      registerType: 'autoUpdate',
      injectRegister: null,
      manifest: {
        name: 'wind_manager — evaporative downdraft',
        short_name: 'wind_manager',
        description: 'Coupled air ⇄ droplet ⇄ heat simulation of a garden spray on WebGPU: a 2D slice and a 3D yard.',
        start_url: './',
        scope: './',
        display: 'standalone',
        background_color: '#0a0f14',
        theme_color: '#0a0f14',
        icons: [
          { src: 'icons/icon-192.png', sizes: '192x192', type: 'image/png' },
          { src: 'icons/icon-512.png', sizes: '512x512', type: 'image/png', purpose: 'any' },
          { src: 'icons/maskable-512.png', sizes: '512x512', type: 'image/png', purpose: 'maskable' },
          { src: 'icons/icon.svg', sizes: 'any', type: 'image/svg+xml' },
        ],
        shortcuts: [
          { name: 'Physics slice', url: './' },
          { name: 'Yard volume', url: './volume.html' },
        ],
      },
      workbox: {
        // Both pages, their code and shaders, the gallery, the yard model.
        globPatterns: ['**/*.{js,css,html,svg,png,jpg,webp,glb,gltf,bin,json,wasm}'],
        maximumFileSizeToCacheInBytes: 8 * 1024 * 1024,
        // ?tier=, ?gpu=, share links… all open the cached page.
        ignoreURLParametersMatching: [/.*/],
        // Multi-page: no single-page fallback.
        navigateFallback: null,
        cleanupOutdatedCaches: true,
      },
    }),
  ],
  server: {
    open: true,
  },
  build: {
    target: 'es2022',
    rollupOptions: {
      // The slice app and the yard volume are separate pages.
      input: {
        main: fileURLToPath(new URL('./index.html', import.meta.url)),
        volume: fileURLToPath(new URL('./volume.html', import.meta.url)),
      },
    },
  },
  test: {
    environment: 'node',
    include: ['test/**/*.test.ts'],
    // The CPU multigrid checks sweep a 96 × 24 × 48 grid.
    testTimeout: 30_000,
  },
});

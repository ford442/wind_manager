/// <reference types="vitest/config" />
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';
import { sceneShared } from './tools/sceneSharedPlugin.ts';

export default defineConfig({
  // Relative asset URLs: the same `dist/` serves from a domain root, a
  // GitHub Pages project path, or any static folder.
  base: './',
  plugins: [sceneShared()],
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

#!/usr/bin/env node
// @ts-check
// The static build works offline (vite-plugin-pwa, vite.config.ts):
//
//   1. serve dist/ (vite preview) and open the slice once, online, so the
//      service worker installs and precaches the build;
//   2. take the browser offline;
//   3. both apps open from the cache, start on WebGPU and step (harness
//      pages at ?tier=low, query strings and all), the manifest and the
//      legacy playground still load.
//
// Usage: npm run build && npm run check:offline
// Needs Playwright with Chromium (PLAYWRIGHT_MODULE=/path/to/playwright to
// override the import) and a WebGPU adapter (SwiftShader without a GPU).

import { existsSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { preview } from 'vite';

const ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));
if (!existsSync(join(ROOT, 'dist', 'sw.js'))) {
  console.error('dist/sw.js is missing: run `npm run build` first.');
  process.exit(2);
}

const { chromium } = await import(process.env.PLAYWRIGHT_MODULE ?? 'playwright');
const server = await preview({ root: ROOT, preview: { port: 4173, strictPort: false, host: '127.0.0.1', open: false }, logLevel: 'error' });
const base = server.resolvedUrls?.local[0];
if (!base) throw new Error('vite preview reported no local URL');
const browser = await chromium.launch({
  headless: true,
  args: [
    '--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-webgpu-adapter=swiftshader',
    '--use-angle=swiftshader', '--disable-gpu-sandbox', '--no-sandbox', '--ignore-gpu-blocklist',
  ],
});
const context = await browser.newContext();

/** @type {{ name: string, ok: boolean, detail: string }[]} */
const results = [];
/**
 * @param {string} name
 * @param {boolean} ok
 * @param {string} detail
 */
function report(name, ok, detail) {
  results.push({ name, ok, detail });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name} — ${detail}`);
}

try {
  // 1. Online: install the service worker (autoUpdate: skipWaiting + clientsClaim).
  const first = await context.newPage();
  await first.goto(`${base}index.html?tier=low&bench=0`, { waitUntil: 'load' });
  const controlled = await first.evaluate(async () => {
    if (!('serviceWorker' in navigator)) return 'no serviceWorker in navigator';
    await navigator.serviceWorker.ready;
    for (let i = 0; i < 200 && !navigator.serviceWorker.controller; i++) await new Promise((r) => setTimeout(r, 100));
    return navigator.serviceWorker.controller ? 'controlled' : 'active but not controlling the page';
  });
  report('service worker installs', controlled === 'controlled', controlled);
  await first.close();

  // 2. Offline.
  await context.setOffline(true);

  // 3. Each page from the cache.
  for (const [path, global] of /** @type {const} */ ([
    ['index.html?harness&tier=low', '__wmSlice'],
    ['volume.html?harness&tier=low', '__wmVolume'],
  ])) {
    const page = await context.newPage();
    page.on('pageerror', (/** @type {Error} */ e) => console.log(`  [page error] ${e.message}`));
    try {
      await page.goto(`${base}${path}`, { waitUntil: 'load', timeout: 60_000 });
      await page.waitForFunction((/** @type {string} */ g) => {
        const w = /** @type {Record<string, unknown>} */ (/** @type {unknown} */ (window));
        return w[g] || w[`${g}Error`];
      }, global, { timeout: 300_000 });
      const out = await page.evaluate(async (/** @type {string} */ g) => {
        const w = /** @type {Record<string, any>} */ (/** @type {unknown} */ (window));
        if (w[`${g}Error`]) return { ok: false, detail: String(w[`${g}Error`]) };
        const api = w[g];
        await api.run(2);
        const tier = api.tier?.();
        return { ok: true, detail: `started offline, ${tier ? `${tier.tier} tier` : 'no tier info'}` };
      }, global);
      report(`offline: ${path.split('?')[0]}`, out.ok, out.detail);
    } catch (e) {
      report(`offline: ${path.split('?')[0]}`, false, e instanceof Error ? e.message.split('\n')[0] ?? '' : String(e));
    } finally {
      await page.close();
    }
  }

  const page = await context.newPage();
  try {
    await page.goto(`${base}prototype.html`, { waitUntil: 'load', timeout: 60_000 });
    const manifest = await page.evaluate(async () => {
      const r = await fetch('manifest.webmanifest');
      return r.ok ? /** @type {{ name?: string, icons?: unknown[] }} */ (await r.json()) : null;
    });
    report('offline: manifest', Boolean(manifest?.name && manifest.icons?.length), manifest ? `${manifest.name}, ${manifest.icons?.length} icons` : 'not served');
    // Its scripts (public/prototype/) come from the cache too: the emitter panel is theirs.
    const selected = await page.locator('#selected-info').innerText();
    report('offline: prototype.html', /WATER JET/.test(selected), selected.split('\n')[0] ?? '');
  } catch (e) {
    report('offline: manifest and playground', false, e instanceof Error ? e.message.split('\n')[0] ?? '' : String(e));
  } finally {
    await page.close();
  }
} finally {
  await browser.close();
  await new Promise((r) => server.httpServer.close(() => r(undefined)));
}

const failed = results.filter((r) => !r.ok);
console.log(failed.length ? `\n${failed.length} of ${results.length} offline checks fail.` : `\nAll ${results.length} offline checks pass.`);
process.exit(failed.length ? 1 : 0);

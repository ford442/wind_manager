#!/usr/bin/env node
// @ts-check
// GPU-executing checks for CI: both apps start and step on a real WebGPU
// device (SwiftShader in headless Chromium when there is no GPU), at the
// quality tier their adapter gets, and the slice's presets render what the
// committed golden images show.
//
//   1. Tiers (src/gpu/tiers.ts), slice harness:
//      - as-is: a core adapter starts at the high tier (the app as it was);
//      - ?gpu=mobile&bench=1: an emulated phone (WebGPU's minimum core limits,
//        no timestamp-query) starts at a reduced tier, never a GpuLimitError,
//        and the startup benchmark runs (and steps down when slow);
//      - ?gpu=compat: a compatibility-mode device (OpenGL ES / D3D11 class);
//      - ?gpu=compat-min: compatibility mode at its default limits does not
//        fit; the start fails cleanly, naming the limit.
//      Every run that starts steps frames and its fields stay finite.
//   2. Volume (--no-volume to skip): the yard starts at ?tier=low, steps and
//      its probe is finite.
//   3. Goldens: slice presets at ?tier=low, drawn as the physics view
//      (temperature overlay, drops, arrows, tracers), FRAMES frames from reset, against
//      test/golden/slice-<preset>.png (half resolution). A pixel differs when
//      a channel differs by more than THRESHOLD; the check fails when more
//      than MAX_FRAC of the pixels differ or the mean difference exceeds
//      MAX_MEAN. Renders and amplified diffs go to --out.
//
// Usage: npm run check:gpu   [-- --out DIR] [--update-goldens] [--frames 60]
//                            [--presets a,b] [--no-volume] [--threshold 24]
//                            [--max-frac 0.005] [--max-mean 1.5]
// Needs Playwright with Chromium (PLAYWRIGHT_MODULE=/path/to/playwright to
// override the import) and a WebGPU adapter; without a GPU it uses
// SwiftShader. Goldens are rendered by SwiftShader: on a real GPU, expect
// differences (`--update-goldens` writes this machine's renders instead).

import { mkdirSync, readFileSync, writeFileSync, existsSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

/**
 * @param {string} name
 * @param {string} dflt
 */
const arg = (name, dflt) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] ?? dflt : dflt;
};
const flag = (/** @type {string} */ name) => process.argv.includes(`--${name}`);

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const OUT = resolve(arg('out', join(ROOT, 'build', 'gpu-check')));
const GOLDEN_DIR = join(ROOT, 'test', 'golden');
const UPDATE = flag('update-goldens');
const FRAMES = Math.max(1, Number(arg('frames', '60')));
/** What the goldens draw: the physics view (temperature overlay, drops, arrows, tracers), not the painted scene. */
const GOLDEN_VIEW = { stylizedView: false, overlay: 2, showDroplets: true, showArrows: true, showTracers: true };
const PRESETS = arg('presets', 'default,house-spray,latent-off,water-plus-air').split(',').filter(Boolean);
const THRESHOLD = Number(arg('threshold', '24'));
const MAX_FRAC = Number(arg('max-frac', '0.005'));
const MAX_MEAN = Number(arg('max-mean', '1.5'));
/** Goldens are stored at half the harness size (1200 × 400): smaller files, less rasterization noise. */
const GOLDEN_SIZE = { width: 600, height: 200 };
/** Frames each tier run steps before its finiteness check. */
const SMOKE_FRAMES = 6;

mkdirSync(OUT, { recursive: true });

/** @type {{ name: string, ok: boolean, detail: string }[]} */
const results = [];
/**
 * @param {string} name
 * @param {boolean} ok
 * @param {string} detail
 */
function check(name, ok, detail) {
  results.push({ name, ok, detail });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name} — ${detail}`);
}

/**
 * The slice of Playwright's `Page` used here (Playwright is installed outside
 * this repo, so its own types are not available).
 * @typedef {object} PageLike
 * @property {(url: string, options?: { waitUntil?: string }) => Promise<unknown>} goto
 * @property {(fn: (arg: any) => unknown, arg?: unknown, options?: { timeout?: number }) => Promise<unknown>} waitForFunction
 * @property {<A, R>(fn: (arg: A) => R | Promise<R>, arg?: A) => Promise<R>} evaluate
 * @property {{ (event: 'console', handler: (m: { type(): string, text(): string }) => void): void, (event: 'pageerror', handler: (e: Error) => void): void }} on
 * @property {() => Promise<void>} close
 */
/** @typedef {NonNullable<Window['__wmSlice']>} Slice */
/** @typedef {NonNullable<Window['__wmVolume']>} Volume */

const { chromium } = await import(process.env.PLAYWRIGHT_MODULE ?? 'playwright');
const server = await createServer({ root: ROOT, server: { port: 0, host: '127.0.0.1', open: false, hmr: false, watch: null }, logLevel: 'error' });
await server.listen();
const base = server.resolvedUrls?.local[0];
if (!base) throw new Error('Vite dev server reported no local URL');
const browser = await chromium.launch({
  headless: true,
  args: [
    '--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-webgpu-adapter=swiftshader',
    '--use-angle=swiftshader', '--disable-gpu-sandbox', '--no-sandbox', '--ignore-gpu-blocklist',
  ],
});

/**
 * Open `page` (e.g. `index.html?harness&gpu=mobile`) and wait for its harness or its error.
 * @param {string} path
 * @param {'__wmSlice' | '__wmVolume'} global
 * @returns {Promise<{ page: PageLike, error: string | null }>}
 */
async function open(path, global) {
  /** @type {PageLike} */
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.log(`  [page error] ${e.message}`));
  page.on('console', (m) => {
    if (m.type() === 'error' || m.type() === 'warning') console.log(`  [${m.type()}] ${m.text().split('\n')[0]?.slice(0, 300)}`);
  });
  await page.goto(`${base}${path}`, { waitUntil: 'load' });
  await page.waitForFunction((g) => /** @type {Record<string, unknown>} */ (/** @type {unknown} */ (window))[g] ||
    /** @type {Record<string, unknown>} */ (/** @type {unknown} */ (window))[`${g}Error`], global, { timeout: 300_000 });
  const error = await page.evaluate((g) => /** @type {string | undefined} */ (
    /** @type {Record<string, unknown>} */ (/** @type {unknown} */ (window))[`${g}Error`]) ?? null, global);
  return { page, error };
}

/**
 * @param {string} dataUrl
 * @param {string} file
 */
function savePng(dataUrl, file) {
  writeFileSync(file, Buffer.from(dataUrl.split(',')[1] ?? '', 'base64'));
}

/**
 * Start the slice at `query`, step SMOKE_FRAMES frames, check its tier and fields.
 * @param {string} label
 * @param {string} query
 * @param {(tier: string, info: NonNullable<ReturnType<Slice['tier']>>) => [boolean, string]} expectTier
 */
async function sliceTierRun(label, query, expectTier) {
  const t0 = Date.now();
  const { page, error } = await open(`index.html?harness${query}`, '__wmSlice');
  try {
    if (error) {
      check(`${label}: starts`, false, error);
      return;
    }
    const info = await page.evaluate(() => /** @type {Slice} */ (window.__wmSlice).tier());
    if (!info) throw new Error('no tier info');
    check(`${label}: starts`, true, `${info.tier} tier, ${info.featureLevel} device, ${((Date.now() - t0) / 1000).toFixed(0)} s` +
      (info.benchmarks.length ? `, benchmark ${info.benchmarks.map((b) => `${b.tier} ${b.result.msPerFrame.toFixed(0)} ms (${b.result.source})`).join(' → ')}` : ''));
    const [ok, detail] = expectTier(info.tier, info);
    check(`${label}: tier`, ok, detail);
    await page.evaluate((n) => /** @type {Slice} */ (window.__wmSlice).run(n), SMOKE_FRAMES);
    const d = await page.evaluate(() => /** @type {Slice} */ (window.__wmSlice).diagnostics());
    const grid = await page.evaluate(() => { const p = /** @type {Slice} */ (window.__wmSlice).params; return `${p.nx}×${p.ny}, ${p.maxDroplets} drops`; });
    check(`${label}: steps with finite fields`, d.finite && d.emitted > 0,
      `${grid}; T ${d.minT.toFixed(2)}…${d.maxT.toFixed(2)} °C, max |u| ${d.maxSpeed.toFixed(3)} m/s, ${d.emitted} emitted`);
    savePng(await page.evaluate(() => /** @type {Slice} */ (window.__wmSlice).snapshot()), join(OUT, `tier-${label.replace(/\W+/g, '-')}.png`));
  } finally {
    await page.close();
  }
}

try {
  // --- 1. Tiers ----------------------------------------------------------------
  console.log('=== tiers (slice) ===');
  await sliceTierRun('core adapter', '', (tier) => [tier === 'high', `${tier} (expected high: unchanged on a capable adapter)`]);
  await sliceTierRun('emulated phone', '&gpu=mobile&bench=1', (tier, info) => [
    tier !== 'high' && info.benchmarks.length > 0,
    `${tier} (expected a reduced tier, after a benchmark); ${info.notes.join('; ')}`,
  ]);
  await sliceTierRun('compatibility mode', '&gpu=compat', (tier, info) => [
    info.featureLevel === 'compatibility', `${info.featureLevel} device at ${tier}`,
  ]);
  {
    const { page, error } = await open('index.html?harness&gpu=compat-min', '__wmSlice');
    const panel = await page.evaluate(() => document.querySelector('#gpu-error')?.textContent ?? '');
    check('compatibility defaults: fails cleanly, naming the limit', Boolean(error) && /maxStorageBuffersIn(Vertex|Fragment)Stage/.test(error ?? '') && panel.includes('maxStorageBuffers'),
      error ?? 'started (unexpected)');
    await page.close();
  }

  // --- 2. Volume ---------------------------------------------------------------
  if (!flag('no-volume')) {
    console.log('\n=== volume (low tier) ===');
    const t0 = Date.now();
    const { page, error } = await open('volume.html?harness&tier=low', '__wmVolume');
    try {
      check('volume: starts at the low tier', !error, error ?? `${((Date.now() - t0) / 1000).toFixed(0)} s`);
      if (!error) {
        const info = await page.evaluate(() => {
          const v = /** @type {Volume} */ (window.__wmVolume);
          return { tier: v.tier()?.tier, grid: v.params.gridId, pool: v.params.maxDroplets, scale: v.params.parcelScale };
        });
        check('volume: low tier configuration', info.tier === 'low' && info.grid === 'coarse',
          `${info.tier}: grid ${info.grid}, pool ${info.pool}, parcel scale ${info.scale}`);
        await page.evaluate(() => /** @type {Volume} */ (window.__wmVolume).run(3));
        const p = await page.evaluate(() => /** @type {Volume} */ (window.__wmVolume).probe());
        check('volume: steps with finite fields', p.finite && p.liveDrops > 0,
          `t = ${p.time.toFixed(2)} s, ${p.liveDrops} parcels, max |u| ${p.maxSpeed.toFixed(3)} m/s`);
        savePng(await page.evaluate(() => /** @type {Volume} */ (window.__wmVolume).snapshot()), join(OUT, 'volume-low.png'));
      }
    } finally {
      await page.close();
    }
  }

  // --- 3. Goldens ----------------------------------------------------------------
  console.log(`\n=== goldens: slice presets at the low tier, ${FRAMES} frames ===`);
  mkdirSync(GOLDEN_DIR, { recursive: true });
  const { page, error } = await open('index.html?harness&tier=low', '__wmSlice');
  try {
    if (error) throw new Error(`slice failed to start: ${error}`);
    for (const preset of PRESETS) {
      await page.evaluate(async ([id, n, view]) => {
        const s = /** @type {Slice} */ (window.__wmSlice);
        await s.applyPreset(String(id));
        await s.set(/** @type {Record<string, unknown>} */ (view));
        await s.reset();
        await s.run(Number(n));
      }, [preset, FRAMES, GOLDEN_VIEW]);
      const shot = await page.evaluate(() => /** @type {Slice} */ (window.__wmSlice).snapshot());
      const goldenFile = join(GOLDEN_DIR, `slice-${preset}.png`);
      const golden = existsSync(goldenFile) && !UPDATE ? `data:image/png;base64,${readFileSync(goldenFile).toString('base64')}` : null;
      const r = await page.evaluate(compareImages, { current: shot, golden, size: GOLDEN_SIZE, threshold: THRESHOLD });
      savePng(r.current, join(OUT, `golden-${preset}.png`));
      if (!golden) {
        savePng(r.current, goldenFile);
        check(`golden ${preset}`, !(!UPDATE && process.env.CI), UPDATE ? `wrote ${goldenFile}` : `no golden yet: wrote ${goldenFile}`);
        continue;
      }
      if (r.diff) savePng(r.diff, join(OUT, `golden-${preset}-diff.png`));
      check(`golden ${preset}`, r.frac <= MAX_FRAC && r.mean <= MAX_MEAN,
        `${(r.frac * 100).toFixed(2)} % of pixels differ by > ${THRESHOLD} (max ${(MAX_FRAC * 100).toFixed(1)} %), ` +
        `mean |Δ| ${r.mean.toFixed(2)} (max ${MAX_MEAN}), largest ${r.max}`);
    }
  } finally {
    await page.close();
  }
} finally {
  await browser.close();
  await server.close();
}

/**
 * In the page: scale both images to `size`, compare per channel. Returns the
 * scaled render, the share of pixels where a channel differs by more than
 * `threshold`, the mean absolute difference (0–255) and an amplified diff image.
 * @param {{ current: string, golden: string | null, size: { width: number, height: number }, threshold: number }} a
 */
async function compareImages({ current, golden, size, threshold }) {
  const load = (/** @type {string} */ src) => new Promise((ok, fail) => {
    const img = new Image();
    img.onload = () => ok(img);
    img.onerror = fail;
    img.src = src;
  });
  const pixels = async (/** @type {string} */ src) => {
    const c = document.createElement('canvas');
    c.width = size.width;
    c.height = size.height;
    const g = /** @type {CanvasRenderingContext2D} */ (c.getContext('2d'));
    g.imageSmoothingQuality = 'high';
    g.drawImage(/** @type {HTMLImageElement} */ (await load(src)), 0, 0, size.width, size.height);
    return { c, g, data: g.getImageData(0, 0, size.width, size.height) };
  };
  const cur = await pixels(current);
  const out = { current: cur.c.toDataURL('image/png'), frac: 0, mean: 0, max: 0, diff: /** @type {string | null} */ (null) };
  if (!golden) return out;
  const gold = await pixels(golden);
  const a = cur.data.data;
  const b = gold.data.data;
  const diff = new ImageData(size.width, size.height);
  let over = 0;
  let sum = 0;
  for (let i = 0; i < a.length; i += 4) {
    let m = 0;
    for (let k = 0; k < 3; k++) {
      const d = Math.abs((a[i + k] ?? 0) - (b[i + k] ?? 0));
      sum += d;
      m = Math.max(m, d);
    }
    out.max = Math.max(out.max, m);
    if (m > threshold) over++;
    const grey = ((a[i] ?? 0) + (a[i + 1] ?? 0) + (a[i + 2] ?? 0)) / 12;
    diff.data[i] = m > threshold ? 255 : Math.min(255, grey + m * 4);
    diff.data[i + 1] = m > threshold ? 32 : grey;
    diff.data[i + 2] = m > threshold ? 32 : grey;
    diff.data[i + 3] = 255;
  }
  const n = a.length / 4;
  out.frac = over / n;
  out.mean = sum / (n * 3);
  cur.g.putImageData(diff, 0, 0);
  out.diff = cur.c.toDataURL('image/png');
  return out;
}

const failed = results.filter((r) => !r.ok);
writeFileSync(join(OUT, 'results.json'), JSON.stringify(results, null, 2));
console.log(`\nRenders and diffs in ${OUT}`);
if (failed.length) {
  console.log(`${failed.length} check(s) failed.`);
  process.exit(1);
}
console.log(`All ${results.length} GPU checks pass.`);

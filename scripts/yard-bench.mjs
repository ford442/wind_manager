#!/usr/bin/env node
// @ts-check
// GPU time of each pass of the yard volume (volume.html), here and on another
// revision, on the GPU of this machine: does a change to the renderer cost more
// or less than what it replaces?
//
// Both revisions run the same preset for the same sim time, in two pages of one
// browser, and take turns drawing the same frames, so clock changes and other
// load fall on both. Every pass is timed by its label from outside the app, so
// it works on revisions that time their passes otherwise or not at all.
//
// Usage: npm run bench:yard   [-- --before REV] [--size 1920x1080]
//                             [--quality low|medium|high] [--seconds 10]
//                             [--rounds 8] [--frames 30] [--channel chrome]
//                             [--json FILE] [--software]
//   --before REV     compare with git revision REV (a temporary worktree)
//   --rounds N       turns per revision and camera; the table shows the median
//   --frames N       frames per turn (the scene moving, the solver paused)
//   --channel NAME   an installed browser (chrome, msedge) instead of Playwright's Chromium
//   --software       run on SwiftShader, headless: checks the script, says nothing about a GPU
// Opens a window: headless Chromium has no GPU on most systems. Needs
// Playwright (PLAYWRIGHT_MODULE=/path/to/playwright to override the import) and
// an adapter with timestamp-query.

import { execFileSync } from 'node:child_process';
import { mkdtempSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

/**
 * @param {string} name
 * @param {string} dflt
 */
const arg = (name, dflt) => {
  const i = process.argv.indexOf(`--${name}`);
  if (i < 0) return dflt;
  const v = process.argv[i + 1];
  if (v === undefined || v.startsWith('--')) throw new Error(`--${name} needs a value`);
  return v;
};
/**
 * A whole number of at least 1.
 * @param {string} name
 * @param {string} text
 */
const count = (name, text) => {
  const v = Number(text);
  if (!Number.isInteger(v) || v < 1) throw new Error(`--${name}: ${text} is not a whole number of at least 1`);
  return v;
};
const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const BEFORE = arg('before', '');
const [WIDTH, HEIGHT] = /** @type {[number, number]} */ (/^(\d+)x(\d+)$/.exec(arg('size', '1920x1080'))?.slice(1).map((n) => count('size', n)) ?? []);
if (!HEIGHT) throw new Error('--size: write it as 1920x1080');
const QUALITY = arg('quality', 'medium');
const SECONDS = Number(arg('seconds', '10'));
if (!(SECONDS >= 0 && SECONDS < Infinity)) throw new Error(`--seconds: ${arg('seconds', '')} is not a time`);
const ROUNDS = count('rounds', arg('rounds', '8'));
const FRAMES = count('frames', arg('frames', '30'));
const CHANNEL = arg('channel', '');
const JSON_OUT = arg('json', '');
const SOFTWARE = process.argv.includes('--software');

/** Cameras of the yard: the app's orbit, and first person beside the hose (at its x, z). */
const POSES = {
  orbit: () => ({ mode: 'orbit', target: [24, 1, 8], yaw: 1.25, pitch: 0.36, dist: 17 }),
  'first person': (/** @type {number} */ x, /** @type {number} */ z) => ({ mode: 'walk', x: x - 3.2, z: z + 2.4, yaw: -1.05, pitch: 0.08 }),
};
/** Pass labels folded into one row; any other pass is its own row. */
const ROW_OF = {
  'yard mist march': 'volume (march, composite, drops)', 'yard composite': 'volume (march, composite, drops)',
  'yard prefilter': 'post (bloom, tonemap)', 'yard down': 'post (bloom, tonemap)', 'yard up': 'post (bloom, tonemap)', 'yard output': 'post (bloom, tonemap)',
};

/** @typedef {Record<string, number>} PassTimes  ms by row */
/** @typedef {{ name: string, page: any, times: Record<string, PassTimes[]>, close(): Promise<void> }} Subject */

const median = (/** @type {number[]} */ xs) => {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] ?? NaN : ((s[m - 1] ?? NaN) + (s[m] ?? NaN)) / 2;
};

/**
 * Runs in the page before its scripts: draws at WIDTH × HEIGHT, and while
 * `__bench.on`, puts a pair of timestamps on every pass of a frame.
 * @param {[number, number]} size
 */
function instrument([w, h]) {
  const bench = { on: false, frames: /** @type {Record<string, number>[]} */ ([]), pending: /** @type {Promise<void>[]} */ ([]) };
  /** @type {any} */ (window).__bench = bench;
  // The harness draws offscreen at its canvas's size.
  const texture = GPUDevice.prototype.createTexture;
  GPUDevice.prototype.createTexture = function (/** @type {GPUTextureDescriptor} */ d) {
    return texture.call(this, /offscreen$/.test(d.label ?? '') ? { ...d, size: [w, h] } : d);
  };
  for (const [side, dflt, size] of /** @type {const} */ ([['width', 960, w], ['height', 600, h]])) {
    const p = /** @type {Required<PropertyDescriptor>} */ (Object.getOwnPropertyDescriptor(HTMLCanvasElement.prototype, side));
    Object.defineProperty(HTMLCanvasElement.prototype, side, {
      get: p.get,
      set(/** @type {number} */ v) { p.set.call(this, this.id === 'c' && v === dflt ? size : v); },
    });
  }
  /** @type {WeakMap<GPUCommandEncoder, { device: GPUDevice, set: GPUQuerySet, labels: string[] }>} */
  const timed = new WeakMap();
  const encoder = GPUDevice.prototype.createCommandEncoder;
  GPUDevice.prototype.createCommandEncoder = function (/** @type {GPUCommandEncoderDescriptor | undefined} */ d) {
    const e = encoder.call(this, d);
    if (bench.on) timed.set(e, { device: this, set: this.createQuerySet({ type: 'timestamp', count: 256 }), labels: [] });
    return e;
  };
  for (const kind of /** @type {const} */ (['beginRenderPass', 'beginComputePass'])) {
    const begin = /** @type {(this: GPUCommandEncoder, d: any) => any} */ (GPUCommandEncoder.prototype[kind]);
    /** @type {any} */ (GPUCommandEncoder.prototype)[kind] = function (/** @type {any} */ d) {
      const t = timed.get(this);
      if (!t) return begin.call(this, d);
      const at = t.labels.push(d?.label ?? '?') * 2 - 2;
      return begin.call(this, { ...d, timestampWrites: { querySet: t.set, beginningOfPassWriteIndex: at, endOfPassWriteIndex: at + 1 } });
    };
  }
  const finish = GPUCommandEncoder.prototype.finish;
  GPUCommandEncoder.prototype.finish = function (/** @type {GPUCommandBufferDescriptor | undefined} */ d) {
    const t = timed.get(this);
    if (!t || !t.labels.length) return finish.call(this, d);
    const size = t.labels.length * 16;
    const raw = t.device.createBuffer({ size, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const out = t.device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.resolveQuerySet(t.set, 0, t.labels.length * 2, raw, 0);
    this.copyBufferToBuffer(raw, 0, out, 0, size);
    const done = finish.call(this, d);
    // Mapped once the caller has submitted this command buffer.
    bench.pending.push(Promise.resolve().then(() => new Promise((ok) => { setTimeout(ok, 0); })).then(async () => {
      await out.mapAsync(GPUMapMode.READ);
      const ns = new BigInt64Array(out.getMappedRange());
      /** @type {Record<string, number>} */
      const ms = {};
      t.labels.forEach((label, i) => {
        ms[label] = (ms[label] ?? 0) + Number((ns[2 * i + 1] ?? 0n) - (ns[2 * i] ?? 0n)) / 1e6;
      });
      if (Object.keys(ms).some((l) => l.startsWith('yard '))) bench.frames.push(ms);
      out.destroy();
      raw.destroy();
      t.set.destroy();
    }));
    return done;
  };
}

const { chromium } = await import(process.env.PLAYWRIGHT_MODULE ?? 'playwright');
const browser = await chromium.launch({
  headless: SOFTWARE,
  ...(CHANNEL && { channel: CHANNEL }),
  args: [
    '--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--disable-dawn-features=timestamp_quantization',
    ...(process.platform === 'linux' ? ['--enable-features=Vulkan'] : []),
    ...(SOFTWARE ? ['--use-webgpu-adapter=swiftshader', '--use-angle=swiftshader', '--disable-gpu-sandbox', '--no-sandbox'] : []),
  ],
});

/**
 * Serve a checkout, open its yard, run the preset, and show the yard.
 * @param {string} name
 * @param {string} root
 * @returns {Promise<Subject>}
 */
async function open(name, root) {
  const server = await createServer({ root, server: { port: 0, host: '127.0.0.1', open: false, hmr: false, watch: null }, logLevel: 'error' });
  await server.listen();
  const page = await browser.newPage();
  page.on('pageerror', (/** @type {Error} */ e) => console.log(`[${name} error]`, e.message));
  page.on('console', (/** @type {{ type(): string, text(): string }} */ m) => { if (m.type() === 'error') console.log(`[${name}]`, m.text().slice(0, 400)); });
  await page.addInitScript(instrument, [WIDTH, HEIGHT]);
  await page.goto(`${server.resolvedUrls?.local[0]}volume.html?harness`, { waitUntil: 'load' });
  await page.waitForFunction(() => window.__wmVolume || window.__wmVolumeError, null, { timeout: 120000 });
  const err = await page.evaluate(() => window.__wmVolumeError);
  if (err) throw new Error(`${name}: the page failed to start: ${err}`);
  const adapter = await page.evaluate(() => /** @type {any} */ (window.__wmVolume).adapter());
  if (!SOFTWARE && /swiftshader|llvmpipe|software|basic render/i.test(adapter)) {
    throw new Error(`the browser runs WebGPU on the CPU (${adapter}); try --channel chrome, or --software to test this script`);
  }
  console.log(`${name}: ${adapter}`);
  await page.evaluate(async (/** @type {[number, string]} */ [seconds, quality]) => {
    const h = /** @type {any} */ (window.__wmVolume);
    h.applyPreset('hose-tree');
    await h.set({ viewMode: 'side' });
    await h.run(Math.max(1, Math.round(seconds / (h.params.dt * h.params.substeps))));
    await h.set({ viewMode: 'yard', quality, showVolume: true, showDroplets: true, showGrass: true, showLeaves: true, showTracers: true });
  }, [SECONDS, QUALITY]);
  return {
    name, page, times: {},
    async close() { await page.close(); await server.close(); },
  };
}

/**
 * One turn: draw FRAMES frames and note the median time of each pass.
 * @param {Subject} s
 * @param {keyof typeof POSES} pose
 */
async function turn(s, pose) {
  await s.page.bringToFront();
  const [x, z] = await s.page.evaluate(() => {
    const em = /** @type {any} */ (window.__wmVolume).params.emitters[0];
    return [em.x, em.z];
  });
  /** @type {Record<string, number>[]} */
  const frames = await s.page.evaluate(async (/** @type {[unknown, number]} */ [p, n]) => {
    const h = /** @type {any} */ (window.__wmVolume);
    const bench = /** @type {any} */ (window).__bench;
    h.camera(p);
    await h.render(Math.max(2, n >> 2), true); // clocks up, caches warm
    bench.frames.length = 0;
    bench.on = true;
    await h.render(n, true);
    bench.on = false;
    await Promise.all(bench.pending.splice(0));
    return bench.frames;
  }, [POSES[pose](x, z), FRAMES]);
  /** @type {Record<string, number[]>} */
  const rows = {};
  for (const f of frames) {
    /** @type {PassTimes} */
    const sum = { total: 0 };
    for (const [label, ms] of Object.entries(f)) {
      if (!label.startsWith('yard ')) continue;
      const row = /** @type {Record<string, string>} */ (ROW_OF)[label] ?? label.replace('yard ', '');
      sum[row] = (sum[row] ?? 0) + ms;
      sum.total = (sum.total ?? 0) + ms;
    }
    for (const [row, ms] of Object.entries(sum)) (rows[row] ??= []).push(ms);
  }
  (s.times[pose] ??= []).push(Object.fromEntries(Object.entries(rows).map(([row, ms]) => [row, median(ms)])));
}

/** @type {string | null} */
let worktree = null;
const removeWorktree = () => {
  if (worktree) execFileSync('git', ['worktree', 'remove', '--force', worktree], { cwd: ROOT, stdio: 'ignore' });
  worktree = null;
};
for (const signal of ['SIGINT', 'SIGTERM']) process.once(signal, () => { removeWorktree(); process.exit(1); });
/** @type {Subject[]} */
const subjects = [];
try {
  if (BEFORE) {
    worktree = mkdtempSync(join(tmpdir(), 'wm-bench-'));
    rmSync(worktree, { recursive: true, force: true });
    execFileSync('git', ['worktree', 'add', '--detach', worktree, BEFORE], { cwd: ROOT, stdio: 'ignore' });
    symlinkSync(join(ROOT, 'node_modules'), join(worktree, 'node_modules'), 'dir');
    subjects.push(await open(`before (${BEFORE})`, worktree));
  }
  subjects.push(await open('now', ROOT));
  console.log(`${WIDTH} × ${HEIGHT}, quality ${QUALITY}, hose-tree at ${SECONDS} s; median of ${ROUNDS} turns of ${FRAMES} frames (lowest–highest turn), ms`);
  for (const pose of /** @type {(keyof typeof POSES)[]} */ (Object.keys(POSES))) {
    for (let r = 0; r < ROUNDS; r++) {
      // Take turns in both orders.
      for (const s of r % 2 ? [...subjects].reverse() : subjects) await turn(s, pose);
    }
    const names = [...new Set(subjects.flatMap((s) => (s.times[pose] ?? []).flatMap((t) => Object.keys(t))))]
      .sort((a, b) => Number(a === 'total') - Number(b === 'total'));
    /** @param {Subject} s @param {string} row */
    const cell = (s, row) => {
      const ms = (s.times[pose] ?? []).map((t) => t[row]).filter((v) => v !== undefined);
      return ms.length ? `${median(ms).toFixed(2)} (${Math.min(...ms).toFixed(2)}–${Math.max(...ms).toFixed(2)})` : '—';
    };
    console.log(`\n| ${pose} | ${subjects.map((s) => s.name).join(' | ')} |\n|---|${subjects.map(() => '---:|').join('')}`);
    for (const row of names) console.log(`| ${row} | ${subjects.map((s) => cell(s, row)).join(' | ')} |`);
  }
  if (JSON_OUT) writeFileSync(JSON_OUT, JSON.stringify(subjects.map((s) => ({ name: s.name, times: s.times })), null, 1));
} finally {
  for (const s of subjects) await s.close();
  await browser.close();
  removeWorktree();
}
process.exit(0);

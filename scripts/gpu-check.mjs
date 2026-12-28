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
//   3. Soil column (--no-soil to skip; docs/physics.md "Soil column"):
//      - kernel parity: the WGSL `soil_column` (both variants, through the
//        harnesses' soilKernel) against soilStep (src/physics/soil.ts) on
//        synthetic columns: dry, hosed, saturated with runoff, capillary
//        rise, night, a burst at the accumulator's cap;
//      - slice acceptance at ?tier=low: dry ground keeps its water and stays
//        hot; saturated ground drains, evaporates into the air and stays
//        cooler; the soil-sprinkler preset soaks and cools the ground where
//        the water lands, and with the sprinkler off (once the drops in
//        flight have landed and the air above can take water: the slice has
//        no condensation, so the spray plume can stay supersaturated) the
//        surface water goes down; every store in range and the fields finite throughout;
//      - volume acceptance at ?tier=low: a hose aimed at the lawn stores
//        water in the soil there, with every store in range.
//   4. Ambient wind (--no-wind to skip; docs/physics.md "Ambient wind"), ?tier=low:
//      - slice and volume without emitters or solids: the uniform wind stays
//        exactly uniform, T and q stay ambient, nothing diverges;
//      - over houses and terrain: fields finite, speeds and divergence bounded,
//        T and q still ambient (the wind injects no heat or vapour);
//      - with a hose: the cold plume's centre moves downwind of the calm run's.
//   5. Goldens: slice presets at ?tier=low, drawn as the physics view
//      (temperature overlay, drops, arrows, tracers), FRAMES frames from reset, against
//      test/golden/slice-<preset>.png (half resolution). A pixel differs when
//      a channel differs by more than THRESHOLD; the check fails when more
//      than MAX_FRAC of the pixels differ or the mean difference exceeds
//      MAX_MEAN. Renders and amplified diffs go to --out.
//
// Usage: npm run check:gpu   [-- --out DIR] [--update-goldens] [--frames 60]
//                            [--presets a,b] [--no-tiers] [--no-volume] [--no-soil] [--no-wind] [--threshold 24]
//                            [--max-frac 0.005] [--max-mean 1.5]
// Needs Playwright with Chromium (PLAYWRIGHT_MODULE=/path/to/playwright to
// override the import) and a WebGPU adapter; without a GPU it uses
// SwiftShader. Goldens are rendered by SwiftShader: on a real GPU, expect
// differences (`--update-goldens` writes this machine's renders instead).

import { mkdirSync, readFileSync, writeFileSync, existsSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer, runnerImport } from 'vite';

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

/**
 * The two apps under wind. `plumes`: [label, "from" degrees, centre axis (0: x
 * east, 2: z south), downwind sign].
 * @type {{ name: string, page: string, global: '__wmSlice' | '__wmVolume', preset: string,
 *   quiet: Record<string, unknown>, diagonal: number, maxDiv: number, plumeFrames: number, minShift: number,
 *   plumes: [string, number, number, number][] }[]}
 */
const WIND_APPS = [
  {
    name: 'slice', page: 'index.html', global: '__wmSlice', preset: 'default', quiet: {},
    diagonal: 270, maxDiv: 1, plumeFrames: 90, minShift: 0.3,
    plumes: [['west', 270, 0, 1], ['east', 90, 0, -1]],
  },
  {
    name: 'volume', page: 'volume.html', global: '__wmVolume', preset: 'hose-tree',
    quiet: { showVolume: false, showDroplets: false, showGrass: false },
    diagonal: 225, maxDiv: 1, plumeFrames: 90, minShift: 0.7,
    plumes: [['west', 270, 0, 1], ['north', 0, 2, 1]],
  },
];

/**
 * In the page: apply `preset` and `patch`, reset, run, and summarize the fields.
 * The centre is that of the air more than 0.05 K below ambient, weighted by
 * its deficit; `upwind` the largest |ΔT| in the cells the wind enters by.
 * @param {{ global: string, preset: string, frames: number, patch: Record<string, unknown> }} a
 */
async function windStats(a) {
  const h = /** @type {any} */ (window)[a.global];
  await h.applyPreset(a.preset);
  // Toggle the obstacles there and back: the yard only re-voxelizes on a change
  // made through `set`, so a preset alone keeps the previous run's mask.
  const solid = a.patch.solidObstacles ?? true;
  await h.set({ solidObstacles: !solid });
  await h.set({ solidObstacles: solid });
  await h.set(a.patch);
  await h.reset();
  await h.run(a.frames);
  const d = await h.dump();
  const p = h.params;
  const slice = a.global === '__wmSlice';
  const stride = slice ? 2 : 4;
  const yard = /** @type {Record<string, number[]>} */ ({ coarse: [64, 16, 32], yard: [96, 24, 48] });
  const [nx, ny, nz] = /** @type {[number, number, number]} */ (slice ? [p.nx, p.ny, 1] : yard[p.gridId]);
  // Cell size east and south (m).
  const hx = (slice ? p.domainW : 32) / nx, hz = slice ? 1 : 16 / nz;
  const rad = (p.windFromDeg * Math.PI) / 180;
  const windX = p.windSpeed > 0 ? -p.windSpeed * Math.sin(rad) : 0;
  const windZ = p.windSpeed > 0 && !slice ? p.windSpeed * Math.cos(rad) : 0;
  // The first solid mask word per cell: the yard dumps it, the slice has the CPU copy.
  const mask = slice ? (await h.mask()) : d.solid;
  const probe = slice ? await h.diagnostics() : await h.probe();
  let qAmb = NaN;
  let maxUErr = 0, maxDT = 0, maxDq = 0, warmest = -Infinity, upwind = 0, sumU = 0, cells = 0, deficit = 0;
  let east = 0, south = 0;
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = (k * ny + j) * nx + i;
    if (mask[c]) continue;
    // Ambient q, read where the wind prescribes it (the upwind end of the top row).
    if (Number.isNaN(qAmb)) qAmb = d.q[(Math.floor(nz / 2) * ny + ny - 1) * nx + (windX < 0 ? nx - 1 : 0)];
    const u = d.vel[c * stride], v = d.vel[c * stride + 1], w = slice ? 0 : d.vel[c * stride + 2];
    maxUErr = Math.max(maxUErr, Math.hypot(u - windX, v, w - windZ));
    const def = p.tAmb - d.T[c];
    maxDT = Math.max(maxDT, Math.abs(def));
    maxDq = Math.max(maxDq, Math.abs(d.q[c] - qAmb));
    warmest = Math.max(warmest, -def);
    sumU += u;
    cells++;
    const inflow = (windX > 0.1 && i === 0) || (windX < -0.1 && i === nx - 1) ||
      (windZ > 0.1 && k === 0) || (windZ < -0.1 && k === nz - 1);
    if (inflow) upwind = Math.max(upwind, Math.abs(def));
    if (def > 0.05) {
      deficit += def;
      east += def * (i + 0.5) * hx;
      south += def * (k + 0.5) * hz;
    }
  }
  return {
    finite: Boolean(probe.finite), maxSpeed: probe.maxSpeed, maxDiv: probe.maxDivergence,
    maxUErr, maxDT, maxDq, warmest, upwind, meanU: sumU / cells, windX,
    centre: [east / deficit, 0, south / deficit],
  };
}

try {
  // --- 1. Tiers ----------------------------------------------------------------
  if (!flag('no-tiers')) await tierChecks();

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

  // --- 3. Soil column ------------------------------------------------------------
  if (!flag('no-soil')) await soilChecks();

  // --- 4. Ambient wind -----------------------------------------------------------
  if (!flag('no-wind')) await windChecks();

if (!flag('no-scales')) await scaleChecks();

  // --- 5. Goldens ----------------------------------------------------------------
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

/** Section 1: the slice starts at the right tier on each kind of adapter. */
async function tierChecks() {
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
}

/**
 * Section 3: the soil column on the GPU (docs/physics.md "Soil column").
 */
async function soilChecks() {
  /** @type {typeof import('../src/physics/soil')} */
  const soil = (await runnerImport(join(ROOT, 'src/physics/soil.ts'), { configFile: false, logLevel: 'silent' })).module;
  /** @type {typeof import('../src/physics/params')} */
  const phys = (await runnerImport(join(ROOT, 'src/physics/params.ts'), { configFile: false, logLevel: 'silent' })).module;
  const { PHYS } = /** @type {typeof import('../src/physics/constants')} */ (
    (await runnerImport(join(ROOT, 'src/physics/constants.ts'), { configFile: false, logLevel: 'silent' })).module);
  const f32 = Math.fround;
  const col = (/** @type {number} */ ts, /** @type {number} */ pond, /** @type {number[]} */ theta, /** @type {number[]} */ temp) =>
    ({ ts: f32(ts), pond: f32(pond), theta: theta.map(f32), temp: temp.map(f32) });
  const qAmb = f32(phys.ambientHumidity({ tAmb: 30, rhAmb: 20 }));
  const sun = f32(548.24);
  const dry = soil.soilInitColumn(sun, 30, qAmb, 0.135);
  /** The synthetic columns: every branch of soil_step (infiltration, runoff, both directions between layers, drainage). */
  const CASES = [
    { label: 'dry sunlit lawn, still air', column: col(dry.ts, 0, dry.theta, dry.temp), sw: sun, ta: 30, qa: qAmb, speed: 0, rain: 0 },
    { label: 'hose on a wetted lawn', column: col(44, 0.6, [0.2, 0.15, 0.135, 0.135], [50, 48, 40, 31.6]), sw: sun, ta: 24, qa: 0.009, speed: 1, rain: 6e-4 },
    { label: 'saturated, ponded: runoff', column: col(34, 1.99, [0.45, 0.45, 0.45, 0.45], [34, 33.5, 32, 30.5]), sw: sun, ta: 29, qa: qAmb, speed: 2, rain: 0.05 },
    { label: 'dry crust over wet soil', column: col(40, 0, [0.12, 0.35, 0.3, 0.25], [39, 35, 32, 30]), sw: 200, ta: 31, qa: qAmb, speed: 0.5, rain: 0 },
    { label: 'night, damp', column: col(20, 0.3, [0.35, 0.3, 0.28, 0.25], [22, 24, 26, 28]), sw: 0, ta: 18, qa: 0.008, speed: 1, rain: 0 },
    { label: 'burst at the accumulator cap', column: col(45, 1.5, [0.44, 0.44, 0.3, 0.2], [44, 40, 35, 31]), sw: sun, ta: 30, qa: qAmb, speed: 1, rain: 0.95 },
  ].map((c) => ({ ...c, sw: f32(c.sw), ta: f32(c.ta), qa: f32(c.qa), speed: f32(c.speed) }));
  // f32 on the GPU against f64 here: temperatures to a few mK, water to 1e-5 kg/m².
  const TOL = { t: 3e-3, theta: 2e-6, pond: 1e-5, q: 2e-8, wet: 1e-5 };

  /**
   * @param {string} app
   * @param {{ results: import('../src/solver/soilKernel').SoilKernelResult[], dt: number, tAmb: number, dz: number }} k
   */
  const kernelParity = (app, k) => {
    let worst = { t: 0, theta: 0, pond: 0, q: 0, wet: 0 };
    let ok = true;
    CASES.forEach((c, i) => {
      const g = k.results[i];
      if (!g) { ok = false; return; }
      const r = soil.soilStep(c.column, { sw: c.sw, ta: c.ta, qa: c.qa, speed: c.speed, tAmb: k.tAmb, rain: g.rain, dz: k.dz, dt: k.dt });
      const ta = c.ta + (r.h * k.dt) / (PHYS.RHO_AIR * PHYS.CP_AIR * k.dz);
      const qa = c.qa + (r.e * k.dt) / (PHYS.RHO_AIR * k.dz);
      const d = {
        t: Math.max(Math.abs(g.column.ts - r.ts), ...r.temp.map((v, j) => Math.abs((g.column.temp[j] ?? NaN) - v)), Math.abs(g.ta - ta)),
        theta: Math.max(...r.theta.map((v, j) => Math.abs((g.column.theta[j] ?? NaN) - v))),
        pond: Math.abs(g.column.pond - r.pond),
        q: Math.abs(g.qa - qa),
        wet: Math.abs(g.wetness - soil.soilSurfaceWetness(r.pond, r.theta[0] ?? 0)),
      };
      for (const key of /** @type {(keyof typeof TOL)[]} */ (Object.keys(TOL))) {
        if (!(d[key] <= TOL[key])) {
          ok = false;
          console.log(`  ${app} ${c.label}: |Δ${key}| ${d[key].toExponential(2)} > ${TOL[key]}`);
        }
        worst[key] = Math.max(worst[key], d[key]);
      }
    });
    check(`${app}: soil_column kernel matches soilStep (${CASES.length} columns)`, ok,
      `dt ${k.dt.toFixed(5)} s, dz ${k.dz.toFixed(4)} m; max |Δ| T ${worst.t.toExponential(1)} K, θ ${worst.theta.toExponential(1)}, ` +
      `pond ${worst.pond.toExponential(1)} kg/m², q ${worst.q.toExponential(1)}, wetness ${worst.wet.toExponential(1)}`);
  };

  /** @param {import('../src/solver/soilKernel').SoilReadout} r */
  const inRange = (r) => r.ts.every((t, f) => (r.sw[f] ?? -1) < 0 || (Number.isFinite(t) && Math.abs(t) < 150)) &&
    r.pond.every((p) => p >= 0 && p <= PHYS.SOIL_POND_MAX) &&
    r.theta.every((layer) => layer.every((th) => th >= 0 && th <= PHYS.SOIL_THETA_S)) &&
    r.temp.every((layer) => layer.every((t) => Number.isFinite(t)));
  /** Water stored per floor slot (kg/m²) and its sum over the slots with a column. */
  const water = (/** @type {import('../src/solver/soilKernel').SoilReadout} */ r) =>
    r.pond.map((p, f) => ((r.sw[f] ?? -1) < 0 ? 0 : soil.columnWater({ pond: p, theta: r.theta.map((l) => l[f] ?? 0) })));
  const sum = (/** @type {number[]} */ v) => v.reduce((a, b) => a + b, 0);
  const mean = (/** @type {number[]} */ v) => (v.length ? sum(v) / v.length : NaN);
  const sunlit = (/** @type {import('../src/solver/soilKernel').SoilReadout} */ r) => r.sw.map((s, f) => (s > 300 ? f : -1)).filter((f) => f >= 0);

  console.log('\n=== soil column ===');
  {
    const { page, error } = await open('index.html?harness&tier=low', '__wmSlice');
    try {
      if (error) throw new Error(`slice failed to start: ${error}`);
      kernelParity('slice', await page.evaluate((cases) => /** @type {Slice} */ (window.__wmSlice).soilKernel(cases), CASES));

      /** Start the soil-sprinkler preset with `patch`, run `frames`; the soil before and after, diagnostics, ground-row q. */
      const soilRun = (/** @type {Record<string, unknown>} */ patch, /** @type {number} */ frames, fresh = true) => page.evaluate(async ([p, n, start]) => {
        const s = /** @type {Slice} */ (window.__wmSlice);
        if (start) {
          await s.applyPreset('soil-sprinkler');
          await s.set(/** @type {Record<string, unknown>} */ (p));
          await s.reset();
        } else {
          await s.set(/** @type {Record<string, unknown>} */ (p));
        }
        const before = await s.soil();
        await s.run(Number(n));
        const after = await s.soil();
        const d = await s.diagnostics();
        const q = (await s.dump()).q ?? [];
        return { before, after, d, qGround: q.slice(0, s.params.nx), time: Number(n) * s.params.substeps * s.params.dt };
      }, [patch, frames, fresh]);
      // dt 1/60 s: the sprinkler's drops land within the run on SwiftShader.
      const quick = { dt: 1 / 60 };

      const dryRun = await soilRun({ ...quick, emitters: [], soilMoisture: 30 }, 30);
      const light = sunlit(dryRun.after);
      const dTheta = Math.max(...dryRun.after.theta.flatMap((l, i) => l.map((v, f) => Math.abs(v - (dryRun.before.theta[i]?.[f] ?? v)))));
      const dTs = Math.max(...light.map((f) => Math.abs((dryRun.after.ts[f] ?? 0) - (dryRun.before.ts[f] ?? 0))));
      check('slice soil: dry ground keeps its water and stays at its sunlit equilibrium',
        dryRun.d.finite && inRange(dryRun.after) && dTheta < 1e-6 && sum(dryRun.after.pond) === 0 && dTs < 0.5,
        `${dryRun.time.toFixed(2)} s, ${light.length} sunlit slots: max |Δθ| ${dTheta.toExponential(1)}, max |ΔT_s| ${dTs.toFixed(3)} K, ` +
        `T_s ${mean(light.map((f) => dryRun.after.ts[f] ?? 0)).toFixed(2)} °C`);

      const satRun = await soilRun({ ...quick, emitters: [], soilMoisture: 100 }, 30);
      const th0 = (/** @type {import('../src/solver/soilKernel').SoilReadout} */ r, /** @type {number} */ i) => mean(light.map((f) => r.theta[i]?.[f] ?? 0));
      const tsSat = mean(light.map((f) => satRun.after.ts[f] ?? 0));
      const tsDry = mean(light.map((f) => dryRun.after.ts[f] ?? 0));
      const qSat = mean(satRun.qGround);
      const qDry = mean(dryRun.qGround);
      check('slice soil: saturated ground drains, evaporates into the air and stays cooler',
        satRun.d.finite && inRange(satRun.after) && th0(satRun.after, 0) < th0(satRun.before, 0) &&
          th0(satRun.after, 3) < th0(satRun.before, 3) && tsSat < tsDry - 10 && qSat > qDry,
        `θ₁ ${th0(satRun.before, 0).toFixed(6)} → ${th0(satRun.after, 0).toFixed(6)}, θ₄ ${th0(satRun.before, 3).toFixed(6)} → ` +
        `${th0(satRun.after, 3).toFixed(6)}; T_s ${tsSat.toFixed(2)} vs dry ${tsDry.toFixed(2)} °C; ground-row q ${qSat.toExponential(3)} vs dry ${qDry.toExponential(3)}`);

      const sprayRun = await soilRun({ ...quick }, 90);
      const gained = water(sprayRun.after).map((w, f) => w - (water(sprayRun.before)[f] ?? 0));
      const wetted = gained.map((g, f) => (g > 1e-4 ? f : -1)).filter((f) => f >= 0);
      const cooling = mean(wetted.map((f) => (sprayRun.before.ts[f] ?? 0) - (sprayRun.after.ts[f] ?? 0)));
      check('slice soil: the sprinkler soaks and cools the ground where it lands',
        sprayRun.d.finite && inRange(sprayRun.after) && wetted.length > 0 && sum(gained) > 0 && cooling > 0.05 &&
          sprayRun.d.maxSpeed < 30,
        `${sprayRun.time.toFixed(2)} s: ${wetted.length} slots wetted, +${sum(gained).toFixed(4)} kg/m² summed over slots, ` +
        `their skin ${cooling.toFixed(3)} K cooler, max |u| ${sprayRun.d.maxSpeed.toFixed(2)} m/s`);

      // Sprinkler off, in a ventilated yard (relaxation at its maximum). The
      // slice has no condensation, so the spray can leave the ground layer
      // supersaturated, and the soil takes no dew: wait until the drops in
      // flight have landed and the air above every wetted slot can take water
      // again (q below q_sat of the air and of the skin), then watch the ground.
      /** Run `n` frames (after `patch`); the soil, live drops, ground-row T and q, diagnostics, seconds per frame. */
      const step = (/** @type {number} */ n, /** @type {Record<string, unknown> | null} */ patch = null) => page.evaluate(async ([k, p]) => {
        const s = /** @type {Slice} */ (window.__wmSlice);
        if (p) await s.set(/** @type {Record<string, unknown>} */ (p));
        await s.run(Number(k));
        const dump = await s.dump();
        return {
          soil: await s.soil(), live: (await s.dropStats()).live, d: await s.diagnostics(), frame: s.params.substeps * s.params.dt,
          tGround: (dump.T ?? []).slice(0, s.params.nx), qGround: (dump.q ?? []).slice(0, s.params.nx),
        };
      }, [n, patch]);
      /** @param {Awaited<ReturnType<typeof step>>} r */
      const canDry = (r) => r.live === 0 && wetted.every((f) => {
        const q = r.qGround[f] ?? 0;
        return q < phys.qSat(r.tGround[f] ?? 0) && q < phys.qSat(r.soil.ts[f] ?? 0);
      });
      let start = await step(0, { emitters: [], relax: 0.1 });
      let waited = 0;
      while (!canDry(start) && waited < 900) {
        start = await step(30);
        waited += 30;
      }
      const end = await step(45);
      const pondBefore = sum(wetted.map((f) => start.soil.pond[f] ?? 0));
      const pondAfter = sum(wetted.map((f) => end.soil.pond[f] ?? 0));
      const waterBefore = sum(wetted.map((f) => water(start.soil)[f] ?? 0));
      const waterAfter = sum(wetted.map((f) => water(end.soil)[f] ?? 0));
      const air = (/** @type {Awaited<ReturnType<typeof step>>} */ r) => wetted.map((f) =>
        `q ${(r.qGround[f] ?? 0).toExponential(2)} vs q_sat ${phys.qSat(r.tGround[f] ?? 0).toExponential(2)} (air ${(r.tGround[f] ?? 0).toFixed(1)} °C), ` +
        `${phys.qSat(r.soil.ts[f] ?? 0).toExponential(2)} (skin ${(r.soil.ts[f] ?? 0).toFixed(1)} °C)`).join('; ');
      check('slice soil: with the sprinkler off and the air above unsaturated, the surface water goes and nothing is gained',
        end.d.finite && inRange(end.soil) && canDry(start) && pondAfter < pondBefore && waterAfter <= waterBefore + 1e-5,
        `${(waited * start.frame).toFixed(2)} s until the air above can take water (${air(start)}), then ${(45 * end.frame).toFixed(2)} s: ` +
        `surface water ${pondBefore.toFixed(5)} → ${pondAfter.toFixed(5)}, stored ${waterBefore.toFixed(5)} → ${waterAfter.toFixed(5)} kg/m² summed over the wetted slots`);
      savePng(await page.evaluate(() => /** @type {Slice} */ (window.__wmSlice).snapshot()), join(OUT, 'soil-slice.png'));
    } finally {
      await page.close();
    }
  }

  if (!flag('no-volume')) {
    const { page, error } = await open('volume.html?harness&tier=low', '__wmVolume');
    try {
      if (error) throw new Error(`volume failed to start: ${error}`);
      kernelParity('volume', await page.evaluate((cases) => /** @type {Volume} */ (window.__wmVolume).soilKernel(cases), CASES));
      const r = await page.evaluate(async () => {
        const v = /** @type {Volume} */ (window.__wmVolume);
        v.applyPreset('soil-hose');
        // Aim the hose down at the lawn, so its water lands within the run.
        const hose = v.params.emitters[0];
        await v.set({ emitters: hose ? [{ ...hose, y: 0.8, angleDeg: 150, speed: 4 }] : [] });
        v.reset();
        const before = await v.soil();
        await v.run(45);
        const after = await v.soil();
        const p = await v.probe();
        return { before, after, finite: p.finite, time: p.time };
      });
      const gained = water(r.after).map((w, f) => w - (water(r.before)[f] ?? 0));
      const wetted = gained.filter((g) => g > 1e-4).length;
      check('volume soil: the hose stores water in the lawn, every store in range',
        r.finite && inRange(r.after) && wetted > 0 && sum(gained) > 0,
        `t = ${r.time.toFixed(2)} s: ${wetted} floor cells wetted, +${sum(gained).toFixed(4)} kg/m² summed over cells`);
    } finally {
      await page.close();
    }
  }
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

/**
 * Section 4: the ambient wind on the GPU (docs/physics.md "Ambient wind"). Both
 * harnesses give the same numbers from their field dumps; see `windStats`.
 */
async function windChecks() {
  console.log('\n=== ambient wind (low tier) ===');
  for (const app of WIND_APPS) {
    const { page, error } = await open(`${app.page}?harness&tier=low`, app.global);
    try {
      if (error) {
        check(`wind ${app.name}: starts`, false, error);
        continue;
      }
      /** @param {Record<string, unknown>} patch @param {number} frames */
      const run = (patch, frames) => page.evaluate(windStats, {
        global: app.global, preset: app.preset, frames, patch: { ...app.quiet, ...patch },
      });

      // A diagonal in the yard: both horizontal components, two inflow sides.
      const uniform = await run({ emitters: [], solidObstacles: false, windSpeed: 3, windFromDeg: app.diagonal }, 20);
      check(`wind ${app.name}: a uniform wind stays uniform and injects nothing`,
        uniform.finite && uniform.maxUErr < 1e-3 && uniform.maxDT < 1e-3 && uniform.maxDq < 1e-7 && uniform.maxDiv < 1e-3,
        `max |u − wind| ${uniform.maxUErr.toExponential(1)} m/s, |ΔT| ${uniform.maxDT.toExponential(1)} K, ` +
        `|Δq| ${uniform.maxDq.toExponential(1)}, divergence ${uniform.maxDiv.toExponential(1)} 1/s`);

      for (const [label, patch] of /** @type {[string, Record<string, unknown>][]} */ ([
        ['past the houses', { windSpeed: 3, windFromDeg: 270 }],
        ['down a slope', { windSpeed: 3, windFromDeg: 90, terrain: 'slope', terrainRise: 2 }],
      ])) {
        const r = await run({ emitters: [], ...patch }, 40);
        check(`wind ${app.name}: ${label}, stable and ambient`,
          r.finite && r.maxSpeed < 4 * 3 && r.maxDiv < app.maxDiv && r.maxDT < 1e-2 && r.maxDq < 1e-6 && Math.abs(r.meanU - r.windX) < 1.5,
          `max |u| ${r.maxSpeed.toFixed(2)} m/s, mean u ${r.meanU.toFixed(2)} (wind ${r.windX.toFixed(2)}), ` +
          `divergence ${r.maxDiv.toFixed(3)} 1/s, |ΔT| ${r.maxDT.toExponential(1)} K`);
      }

      const calm = await run({ windSpeed: 0 }, app.plumeFrames);
      for (const [label, deg, axis, sign] of app.plumes) {
        const r = await run({ windSpeed: 2, windFromDeg: deg }, app.plumeFrames);
        const shift = sign * ((r.centre[axis] ?? NaN) - (calm.centre[axis] ?? NaN));
        check(`wind ${app.name}: a ${label} wind carries the plume downwind`,
          r.finite && shift > app.minShift && r.warmest < 0.05 && r.upwind < 0.05,
          `cold-air centre moved ${shift.toFixed(2)} m (min ${app.minShift}), upwind |ΔT| ${r.upwind.toExponential(1)} K, ` +
          `warmest cell ${r.warmest.toExponential(1)} K over ambient, max |u| ${r.maxSpeed.toFixed(2)} m/s`);
        savePng(await page.evaluate((g) => /** @type {Slice} */ (/** @type {unknown} */ (
          /** @type {Record<string, unknown>} */ (/** @type {unknown} */ (window))[g])).snapshot(), app.global),
        join(OUT, `wind-${app.name}-${label}.png`));
      }
    } finally {
      await page.close();
    }
  }
}

/**
 * Section 5: what the colour scales and the hover readout rest on. The readout
 * must say what a probe at the same point says, and the automatic range must be
 * the extent of the shown field over the fluid cells: each overlay's extent
 * from its shader against the same sums over the field dump.
 */
async function scaleChecks() {
  console.log('\n=== readout and colour scales (low tier) ===');
  /** @param {string} path */
  const load = async (path) => (await runnerImport(join(ROOT, path), { configFile: false, logLevel: 'silent' })).module;
  const fields = /** @type {typeof import('../src/scale/fields')} */ (await load('src/scale/fields.ts'));
  const { qSat, ambientHumidity } = /** @type {typeof import('../src/physics/params')} */ (await load('src/physics/params.ts'));
  const { virtualTemperature: tv } = /** @type {typeof import('../src/analysis/theory')} */ (await load('src/analysis/theory.ts'));

  /**
   * Probes at `points` after a last frame against the readout there.
   * @param {string} name
   * @param {{ probes: import('../src/instruments/layout').ProbeReading[], read: import('../src/instruments/layout').ProbeReading[] }} r
   */
  function readoutMatches(name, r) {
    let worst = 0;
    let same = r.probes.length === r.read.length && r.read.length > 0;
    r.read.forEach((a, i) => {
      const b = r.probes[i];
      if (!b) return;
      same &&= a.inSolid === b.inSolid;
      for (const k of /** @type {const} */ (['u', 'v', 'w', 'speed', 'T', 'q', 'rh'])) {
        worst = Math.max(worst, Math.abs(a[k] - b[k]) / Math.max(1e-6, Math.abs(b[k])));
      }
    });
    const moving = r.read.some((a) => a.speed > 0.01);
    check(`readout ${name}: matches probes at the same points`, same && moving && worst < 1e-6,
      `${r.read.length} points, largest relative difference ${worst.toExponential(1)}; speeds ` +
      `${r.read.map((a) => a.speed.toFixed(2)).join(', ')} m/s, T ${r.read.map((a) => a.T.toFixed(2)).join(', ')} °C`);
  }

  /**
   * @param {string} name
   * @param {import('../src/scale/fields').ScaleFieldId} id
   * @param {{ lo: number, hi: number }} got
   * @param {number[]} values the field over the fluid cells, in the display unit
   */
  function extentMatches(name, id, got, values) {
    let extent = null;
    for (const v of values) if (Number.isFinite(v)) extent = fields.unionExtent(extent, { min: v, max: v });
    const spec = fields.SCALE_FIELDS[id];
    const want = extent ? fields.autoTarget(spec, extent) : spec.fixed;
    const tol = 2e-3 * Math.max(Math.abs(want[0]), Math.abs(want[1])) + 1e-4;
    check(`scales ${name}: automatic ${id} range is the field's extent`,
      Boolean(extent) && Math.abs(got.lo - want[0]) <= tol && Math.abs(got.hi - want[1]) <= tol,
      `GPU ${got.lo.toPrecision(4)} … ${got.hi.toPrecision(4)}, from the dump ${want[0].toPrecision(4)} … ${want[1].toPrecision(4)} ${spec.unit} ` +
      `(data ${extent?.min.toPrecision(3)} … ${extent?.max.toPrecision(3)})`);
  }

  {
    const { page, error } = await open('index.html?harness&tier=low', '__wmSlice');
    try {
      if (error) throw new Error(`slice failed to start: ${error}`);
      const r = await page.evaluate(async () => {
        const s = /** @type {Slice} */ (window.__wmSlice);
        await s.applyPreset('default');
        await s.set({ overlay: 2 });
        await s.run(60);
        const em = s.params.emitters[0];
        const [x, y] = [em?.x ?? 16, em?.y ?? 0.3];
        /** @type {[number, number][]} */
        const points = [[x, y + 0.4], [x + 0.13, y + 0.9], [x - 0.21, y + 1.6], [x + 0.63, 0.21]];
        s.tool.setProbes(points.map(([px, py]) => ({ kind: 'anemometer', x: px, y: py, z: 0 })));
        await s.run(1);
        await s.tool.drain();
        const read = [];
        for (const [px, py] of points) read.push(await s.readAt(px, py));
        return { probes: s.tool.latestRaw()?.probes ?? [], read };
      });
      readoutMatches('slice', r);

      for (const [overlay, id] of /** @type {const} */ ([
        [1, 'speed'], [2, 'temp'], [3, 'humidity'], [5, 'tvirt'], [6, 'vorticity'], [7, 'pressure'],
      ])) {
        const d = await page.evaluate(async (mode) => {
          const s = /** @type {Slice} */ (window.__wmSlice);
          await s.set({ overlay: mode });
          const range = await s.autoRange();
          const { nx, ny, dt, tAmb, rhAmb, domainW } = s.params;
          return { range, dump: await s.dump(), mask: await s.mask(), p: { nx, ny, dt, tAmb, rhAmb, domainW } };
        }, overlay);
        const { nx, ny, tAmb } = d.p;
        const h = d.p.domainW / nx;
        const qAmb = ambientHumidity(d.p);
        const vel = /** @type {number[]} */ (d.dump.vel);
        const T = /** @type {number[]} */ (d.dump.T);
        const q = /** @type {number[]} */ (d.dump.q);
        const p = /** @type {number[]} */ (d.dump.p);
        const values = [];
        for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
          const k = j * nx + i;
          if (d.mask[k]) continue;
          /** Velocity component `c` next door: zero in a solid, own past the edge. @param {number} a @param {number} b @param {number} c */
          const nb = (a, b, c) => (a < 0 || b < 0 || a >= nx || b >= ny ? vel[2 * k + c] ?? 0
            : d.mask[b * nx + a] ? 0 : vel[2 * (b * nx + a) + c] ?? 0);
          values.push({
            speed: () => Math.hypot(vel[2 * k] ?? 0, vel[2 * k + 1] ?? 0),
            temp: () => (T[k] ?? 0) - tAmb,
            humidity: () => 100 * Math.min(1, Math.max(0, (q[k] ?? 0) / qSat(T[k] ?? 0))),
            tvirt: () => tv(T[k] ?? 0, q[k] ?? 0) - tv(tAmb, qAmb),
            vorticity: () => (nb(i + 1, j, 1) - nb(i - 1, j, 1) - nb(i, j + 1, 0) + nb(i, j - 1, 0)) / (2 * h),
            pressure: () => (p[k] ?? 0) * fields.pressureScale(d.p.dt),
          }[id]());
        }
        extentMatches('slice', id, d.range, values);
      }
      savePng(await page.evaluate(() => /** @type {Slice} */ (window.__wmSlice).snapshot()), join(OUT, 'scales-slice-pressure.png'));
    } finally {
      await page.close();
    }
  }

  if (flag('no-volume')) return;
  const { page, error } = await open('volume.html?harness&tier=low', '__wmVolume');
  try {
    if (error) throw new Error(`volume failed to start: ${error}`);
    const r = await page.evaluate(async () => {
      const v = /** @type {Volume} */ (window.__wmVolume);
      await v.set({ viewMode: 'side', showVolume: false, showDroplets: false, showGrass: false });
      await v.run(45, 45);
      const em = v.params.emitters[0];
      const [x, y, z] = [em?.x ?? 16, em?.y ?? 0.3, em?.z ?? 8];
      /** @type {[number, number, number][]} */
      const points = [[x, y + 0.4, z], [x + 0.13, y + 0.9, z - 0.1], [x - 0.31, y + 1.45, z + 0.13], [x + 0.63, 0.31, z - 0.4]];
      v.tool.setProbes(points.map(([px, py, pz]) => ({ kind: 'anemometer', x: px, y: py, z: pz })));
      await v.run(1);
      await v.tool.drain();
      const read = [];
      for (const [px, py, pz] of points) read.push(await v.readAt(px, py, pz));
      return { probes: v.tool.latestRaw()?.probes ?? [], read };
    });
    readoutMatches('volume', r);

    // Both slice axes, between cell centres along the normal.
    for (const [sideField, sideAxis] of /** @type {const} */ ([
      ['speed', 'z'], ['temp', 'x'], ['humidity', 'z'], ['tvirt', 'x'], ['vorticity', 'z'], ['vorticity', 'x'], ['pressure', 'z'],
    ])) {
      const d = await page.evaluate(async (a) => {
        const v = /** @type {Volume} */ (window.__wmVolume);
        const em = v.params.emitters[0];
        await v.set({ sideField: a.sideField, sideAxis: a.sideAxis, sideX: (em?.x ?? 16) + 0.1, sideZ: (em?.z ?? 8) - 0.1 });
        const range = await v.autoRange();
        const { dt, tAmb, rhAmb, sideX, sideZ, gridId } = v.params;
        return { range, dump: await v.dump(), p: { dt, tAmb, rhAmb, sideX, sideZ, gridId } };
      }, { sideField, sideAxis });
      const [nx, ny, nz] = /** @type {[number, number, number]} */ (d.p.gridId === 'coarse' ? [64, 16, 32] : [96, 24, 48]);
      const h = [32 / nx, 8 / ny, 16 / nz];
      const vel = /** @type {number[]} */ (d.dump.vel);
      const T = /** @type {number[]} */ (d.dump.T);
      const q = /** @type {number[]} */ (d.dump.q);
      const p = /** @type {number[]} */ (d.dump.p);
      const solid = /** @type {number[]} */ (d.dump.solid);
      const qAmb = ambientHumidity(d.p);
      const at = (/** @type {number} */ i, /** @type {number} */ j, /** @type {number} */ k) => (k * ny + j) * nx + i;
      /** What the baked textures hold at a cell (yard_sim.wgsl `bake`, `bake_diag`). */
      const cell = (/** @type {number} */ i, /** @type {number} */ j, /** @type {number} */ k) => {
        const c = at(i, j, k);
        const fluid = !solid[c];
        const nb = (/** @type {number} */ a, /** @type {number} */ b, /** @type {number} */ e, /** @type {number} */ comp) =>
          (a < 0 || b < 0 || e < 0 || a >= nx || b >= ny || e >= nz ? vel[4 * c + comp] ?? 0
            : solid[at(a, b, e)] ? 0 : vel[4 * at(a, b, e) + comp] ?? 0);
        const u = [0, 1, 2].map((comp) => (fluid ? vel[4 * c + comp] ?? 0 : 0));
        const wx = (nb(i, j + 1, k, 2) - nb(i, j - 1, k, 2)) / (2 * (h[1] ?? 1)) - (nb(i, j, k + 1, 1) - nb(i, j, k - 1, 1)) / (2 * (h[2] ?? 1));
        const wz = (nb(i + 1, j, k, 1) - nb(i - 1, j, k, 1)) / (2 * (h[0] ?? 1)) - (nb(i, j + 1, k, 0) - nb(i, j - 1, k, 0)) / (2 * (h[1] ?? 1));
        return [
          u[0] ?? 0, u[1] ?? 0, u[2] ?? 0,
          (T[c] ?? 0) - d.p.tAmb,
          Math.min(1.5, Math.max(0, (q[c] ?? 0) / qSat(T[c] ?? 0))),
          fluid ? tv(T[c] ?? 0, q[c] ?? 0) - tv(d.p.tAmb, qAmb) : 0,
          fluid ? (sideAxis === 'x' ? -wx : wz) : 0,
          fluid ? (p[c] ?? 0) * fields.pressureScale(d.p.dt) : 0,
        ];
      };
      // The slice's cells across and up; linear between the two layers around the plane.
      const x = sideAxis === 'x';
      const pos = x ? d.p.sideX : d.p.sideZ;
      const hn = (x ? h[0] : h[2]) ?? 1;
      const layers = x ? nx : nz;
      const s = pos / hn - 0.5;
      const f = s - Math.floor(s);
      const k0 = Math.min(layers - 1, Math.max(0, Math.floor(s)));
      const k1 = Math.min(layers - 1, Math.max(0, Math.floor(s) + 1));
      const own = Math.min(layers - 1, Math.floor(pos / hn));
      const values = [];
      for (let j = 0; j < ny; j++) for (let a = 0; a < (x ? nz : nx); a++) {
        if (solid[x ? at(own, j, a) : at(a, j, own)]) continue;
        const lo = x ? cell(k0, j, a) : cell(a, j, k0);
        const hi = x ? cell(k1, j, a) : cell(a, j, k1);
        const m = lo.map((v, c) => v + ((hi[c] ?? 0) - v) * f);
        const [u = 0, v = 0, w = 0, dT = 0, rh = 0, dtv = 0, vort = 0, pa = 0] = m;
        values.push({ speed: Math.hypot(u, v, w), temp: dT, humidity: 100 * rh, tvirt: dtv, vorticity: vort, pressure: pa }[sideField]);
      }
      extentMatches(`volume ${sideAxis}-slice`, sideField, d.range, values);
    }
  } finally {
    await page.close();
  }
}

#!/usr/bin/env node
// @ts-check
// Headless acceptance run for the measure-and-compare tool (index.html?harness).
//
// Starts a Vite dev server, drives the slice in Chromium with WebGPU, and checks:
//   1. Replay: a run with a seed, probes and recorded changes (ambient
//      temperature, the ambient wind switched on, and a burst) yields a replay link. Two pages opened
//      on that link render the identical frame, and it is the frame of the
//      original run (byte-for-byte PNG), also when the page draws only after
//      every fourth simulation frame, as on a slow display. The same link with
//      another seed renders a different frame.
//   2. Export: a probe's CSV series equals what the probe chart draws, row by
//      row (time and value), and the CSV parses back to the stored numbers.
//      Checked for scenario A alone and for A beside B (charts on a joined
//      time axis).
//   3. Instruments: the GPU record (reductions + probes) agrees with the CPU
//      twin (src/instruments/cpu.ts) on the same fields.
//   4. A/B: scenario B, a copy of A with the same seed, renders A's frame
//      (two instances on one device do not interfere), and switching B on and
//      off releases every buffer and texture it created.
//   5. The yard volume's instruments (3D: four ground sectors, trilinear
//      probes) agree with the CPU twin too, its CSV has a row per frame, and
//      its last record is the same with three simulation frames per draw.
//   6. The yard's replay link: two pages opened on one render the same frame,
//      and it is the original run's (frame and temperature field).
//
// Usage: npm run check:tool   [-- --frames 40]
// Needs Playwright with Chromium (PLAYWRIGHT_MODULE=/path/to/playwright to
// override the import) and a WebGPU adapter. Without a GPU it uses SwiftShader
// (slow: a few minutes).

import { createServer } from 'vite';

/**
 * @param {string} name
 * @param {string} dflt
 */
const arg = (name, dflt) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] ?? dflt : dflt;
};
const FRAMES = Math.max(10, Number(arg('frames', '40')));
const HALF = Math.floor(FRAMES / 2);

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

/** @param {string} hash `#s=<base64url JSON>` */
function decodeHash(hash) {
  const b64 = hash.slice(3).replace(/-/g, '+').replace(/_/g, '/');
  return JSON.parse(Buffer.from(b64, 'base64').toString('utf8'));
}
/** @param {unknown} state */
function encodeHash(state) {
  return `#s=${Buffer.from(JSON.stringify(state), 'utf8').toString('base64').replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/g, '')}`;
}

const { chromium } = await import(process.env.PLAYWRIGHT_MODULE ?? 'playwright');
const server = await createServer({ server: { port: 0, host: '127.0.0.1', open: false, hmr: false, watch: null }, logLevel: 'error' });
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
 * Open the slice harness at `hash` and wait for `window.__wmSlice`.
 * @param {string} hash
 * @param {() => void} [init] runs in the page before its scripts
 */
async function open(hash = '', init) {
  const page = await browser.newPage();
  if (init) await page.addInitScript(init);
  page.on('console', (/** @type {{ type(): string, text(): string }} */ m) => {
    if (m.type() === 'error') console.log('[page]', m.text().slice(0, 400));
  });
  page.on('pageerror', (/** @type {Error} */ e) => console.log('[page error]', e.message));
  await page.goto(`${base}?harness${hash}`, { waitUntil: 'load' });
  await page.waitForFunction(() => {
    const w = /** @type {any} */ (window);
    return w.__wmSlice || w.__wmSliceError;
  }, null, { timeout: 120000 });
  const err = await page.evaluate(() => /** @type {any} */ (window).__wmSliceError);
  if (err) throw new Error(`slice failed to start: ${String(err)}`);
  return page;
}

/**
 * Compare a GPU record with the CPU twin's; returns the mismatches.
 * @param {any} g
 * @param {any} c
 * @returns {string[]}
 */
function compareRecords(g, c) {
  /** @type {string[]} */
  const bad = [];
  /**
   * @param {string} what
   * @param {number} a
   * @param {number} b
   * @param {number} tol
   */
  const near = (what, a, b, tol) => {
    if (!(Math.abs(a - b) <= tol * Math.max(1, Math.abs(b)))) bad.push(`${what}: gpu ${a} cpu ${b}`);
  };
  for (const k of ['minT', 'maxT', 'maxSpeed', 'outflow', 'maxDepth']) near(k, g[k], c[k], 1e-5);
  for (const k of ['qExcess', 'tDeficit', 'sumDepth', 'sumBuoy']) near(k, g[k], c[k], 1e-3);
  if (g.coldCols !== c.coldCols) bad.push(`coldCols ${g.coldCols} vs ${c.coldCols}`);
  if (g.bad !== c.bad) bad.push(`non-finite cells ${g.bad} vs ${c.bad}`);
  for (let s = 0; s < 4; s++) {
    near(`coldFront[${s}]`, g.coldFront[s], c.coldFront[s], 1e-5);
    near(`gustFront[${s}]`, g.gustFront[s], c.gustFront[s], 1e-5);
  }
  g.probes.forEach((/** @type {any} */ p, /** @type {number} */ i) => {
    for (const k of ['u', 'v', 'w', 'speed', 'T', 'q', 'rh']) near(`probe ${i} ${k}`, p[k], c.probes[i][k], 1e-4);
    if (p.inSolid !== c.probes[i].inSolid) bad.push(`probe ${i} inSolid`);
  });
  return bad;
}

/**
 * Run `frames` frames, wait for the GPU and the instrument samples, snapshot.
 * @param {any} page
 * @param {number} frames
 * @param {number} [perDraw] simulation frames per drawn frame
 * @returns {Promise<string>}
 */
async function runAndSnap(page, frames, perDraw = 1) {
  return page.evaluate(async (/** @type {[number, number]} */ [n, k]) => {
    const h = /** @type {any} */ (window).__wmSlice;
    await h.run(n, k);
    await h.tool.drain();
    return h.snapshot();
  }, [frames, perDraw]);
}

const t0 = Date.now();
try {
  // --- 1. the original run, recorded ----------------------------------------------
  const rec = await open();
  const adapter = await rec.evaluate(() => /** @type {any} */ (window).__wmSlice.adapter());
  console.log(`adapter: ${adapter}; ${FRAMES} frames per run`);
  /** @type {{ link: string, snap: string, csv: string, chart: { labels: string[], data: (number|null)[][] }, raw: any, cpu: any }} */
  const original = await rec.evaluate(async (/** @type {number} */ half) => {
    const h = /** @type {any} */ (window).__wmSlice;
    await h.set({ seed: 777 });
    h.tool.setProbes([
      { kind: 'anemometer', x: 17.5, y: 0.3, z: 0 },
      { kind: 'thermometer', x: 16.2, y: 1.2, z: 0 },
      { kind: 'hygrometer', x: 20, y: 0.5, z: 0 },
    ]);
    await h.reset();
    await h.run(half);
    await h.set({ tAmb: 27.5, windSpeed: 2, windFromDeg: 250 });
    h.tool.burst();
    await h.run(half);
    await h.tool.drain();
    h.tool.setProbeQuantity('speed');
    return {
      link: h.tool.replayLink(),
      snap: await h.snapshot(),
      csv: h.tool.csv(),
      chart: h.tool.chart('probes'),
      raw: h.tool.latestRaw(),
      cpu: await h.tool.cpuRecord(),
    };
  }, HALF);
  const link = new URL(original.link);
  const state = decodeHash(link.hash);
  check('replay link records the run', state.v === 2 && state.seed === 777 && state.replay?.events?.length === 1 &&
    state.replay.events[0].f === HALF && state.replay.events[0].burst === 1 && state.replay.events[0].set?.tAmb === 27.5 &&
    state.replay.events[0].set?.windSpeed === 2 && state.replay.events[0].set?.windFromDeg === 250,
  `v${state.v}, seed ${state.seed}, events ${JSON.stringify(state.replay?.events)}`);

  // --- 2. CSV vs chart ---------------------------------------------------------------
  {
    const lines = original.csv.trim().split('\n');
    const header = /** @type {string[]} */ (lines[0]?.split(',') ?? []);
    const rows = lines.slice(1).map((l) => l.split(',').map((x) => (x === '' ? null : Number(x))));
    const ti = header.indexOf('time_s');
    const pi = header.indexOf('p1_speed_m_s');
    const li = original.chart.labels.indexOf('P1');
    const x = original.chart.data[0] ?? [];
    const y = original.chart.data[li + 1] ?? [];
    let mismatches = 0;
    rows.forEach((r, i) => {
      if (r[ti] !== x[i] || r[pi] !== y[i]) mismatches++;
    });
    check('CSV equals the probe chart (A)', pi >= 0 && li >= 0 && rows.length === x.length && rows.length > 0 && mismatches === 0,
      `${rows.length} CSV rows vs ${x.length} chart points, ${mismatches} mismatches (P1 speed)`);
  }

  // --- 3. GPU instruments vs the CPU twin -----------------------------------------
  {
    const g = original.raw;
    const bad = compareRecords(g, original.cpu);
    check('GPU instruments match the CPU twin', bad.length === 0,
      bad.length ? bad.slice(0, 6).join('; ') : `cold columns ${g.coldCols}, outflow ${g.outflow.toFixed(3)} m/s, ${g.probes.length} probes`);
  }
  await rec.close();

  // --- 1b. two pages on the same link, and another seed ---------------------------
  const p1 = await open(link.hash);
  const s1 = await runAndSnap(p1, FRAMES);
  const left = await p1.evaluate(() => /** @type {any} */ (window).__wmSlice.tool.replayRemaining());
  await p1.close();
  const p2 = await open(link.hash);
  const s2 = await runAndSnap(p2, FRAMES);
  await p2.close();
  const slow = await open(link.hash);
  const s4 = await runAndSnap(slow, FRAMES, 4);
  await slow.close();
  check('two pages on one replay link render the same frame', s1 === s2, `${s1.length} / ${s2.length} bytes of PNG data URL`);
  check('the replay renders the original run\'s frame', s1 === original.snap && left === 0,
    `${s1 === original.snap ? 'identical' : 'different'}; ${left} change(s) left unreplayed`);
  check('a display that draws every 4th simulation frame shows the same run', s4 === s1, s4 === s1 ? 'identical' : 'different');
  const other = await open(encodeHash({ ...state, seed: 778 }));
  const s3 = await runAndSnap(other, FRAMES);
  await other.close();
  check('another seed renders a different frame', s3 !== s1, s3 === s1 ? 'identical' : 'different');

  // --- 4. A beside B -------------------------------------------------------------------
  {
    const ab = await open();
    /** @type {{ a: string, b: string, csvB: string, chart: { labels: string[], data: (number|null)[][] } }} */
    const r = await ab.evaluate(async (/** @type {number} */ n) => {
      const h = /** @type {any} */ (window).__wmSlice;
      h.tool.setProbes([{ kind: 'anemometer', x: 17.5, y: 0.3, z: 0 }]);
      await h.tool.compare(true);
      await h.run(n);
      await h.tool.drain();
      h.tool.setProbeQuantity('speed');
      return { a: await h.snapshot(), b: await h.tool.snapshotB(), csvB: h.tool.csv('B'), chart: h.tool.chart('probes') };
    }, HALF);
    await ab.close();
    check('scenario B (copy of A, same seed) renders A\'s frame', r.a === r.b, r.a === r.b ? 'identical' : 'different');
    const lines = r.csvB.trim().split('\n');
    const header = /** @type {string[]} */ (lines[0]?.split(',') ?? []);
    const pi = header.indexOf('p1_speed_m_s');
    const li = r.chart.labels.indexOf('P1 B');
    const x = r.chart.data[0] ?? [];
    const y = r.chart.data[li + 1] ?? [];
    /** @type {Map<number, number | null>} */
    const drawn = new Map();
    x.forEach((t, i) => {
      if (t !== null && y[i] !== null && y[i] !== undefined) drawn.set(t, y[i] ?? null);
    });
    let mismatches = 0;
    const rows = lines.slice(1).map((l) => l.split(',').map((v) => (v === '' ? null : Number(v))));
    for (const row of rows) {
      if (drawn.get(/** @type {number} */ (row[0])) !== row[pi]) mismatches++;
    }
    check('CSV equals the probe chart (B, joined axis)', li >= 0 && rows.length > 0 && mismatches === 0,
      `${rows.length} rows of B, ${mismatches} mismatches`);
  }

  // A/B release: the buffers and textures the page holds, counted at the API.
  {
    const counted = await open('', () => {
      const w = /** @type {any} */ (window);
      const live = new Set();
      w.__wmLive = live;
      for (const [create, type] of [['createBuffer', w.GPUBuffer], ['createTexture', w.GPUTexture]]) {
        const make = w.GPUDevice.prototype[/** @type {string} */ (create)];
        w.GPUDevice.prototype[/** @type {string} */ (create)] = function (/** @type {unknown} */ d) {
          const resource = make.call(this, d);
          live.add(resource);
          return resource;
        };
        const destroy = type.prototype.destroy;
        type.prototype.destroy = function () {
          live.delete(this);
          destroy.call(this);
        };
      }
    });
    const counts = await counted.evaluate(async () => {
      const w = /** @type {any} */ (window);
      const h = w.__wmSlice;
      // The first frames create what is made lazily (upload staging).
      await h.run(2);
      await h.tool.drain();
      const off = [w.__wmLive.size];
      const on = [];
      for (let i = 0; i < 3; i++) {
        await h.tool.compare(true);
        await h.run(2);
        await h.tool.drain();
        on.push(w.__wmLive.size);
        await h.tool.compare(false);
        await h.run(2);
        await h.tool.drain();
        off.push(w.__wmLive.size);
      }
      return { on, off };
    });
    await counted.close();
    check('switching A/B off releases every buffer and texture of B',
      counts.on.every((/** @type {number} */ n) => n > (counts.off[0] ?? 0)) && counts.off.every((/** @type {number} */ n) => n === counts.off[0]),
      `live with B off ${counts.off.join(', ')}; with B on ${counts.on.join(', ')}`);
  }

  // --- 5. the yard volume ------------------------------------------------------------
  {
    const page = await browser.newPage();
    page.on('pageerror', (/** @type {Error} */ e) => console.log('[volume error]', e.message));
    await page.goto(`${base}volume.html?harness`, { waitUntil: 'load' });
    await page.waitForFunction(() => {
      const w = /** @type {any} */ (window);
      return w.__wmVolume || w.__wmVolumeError;
    }, null, { timeout: 180000 });
    const err = await page.evaluate(() => /** @type {any} */ (window).__wmVolumeError);
    if (err) throw new Error(`volume failed to start: ${String(err)}`);
    const n = Math.max(6, Math.floor(HALF / 2));
    /** @type {{ raw: any, cpu: any, rows: number, slowRaw: any }} */
    const v = await page.evaluate(async (/** @type {number} */ frames) => {
      const h = /** @type {any} */ (window).__wmVolume;
      h.tool.setProbes([
        { kind: 'anemometer', x: 17, y: 0.3, z: 8 },
        { kind: 'thermometer', x: 16, y: 1.5, z: 9.5 },
      ]);
      h.reset();
      await h.run(frames);
      await h.tool.drain();
      const once = { raw: h.tool.latestRaw(), cpu: await h.tool.cpuRecord(), rows: h.tool.csv().trim().split('\n').length - 1 };
      h.reset();
      await h.run(frames, 3);
      await h.tool.drain();
      return { ...once, slowRaw: h.tool.latestRaw() };
    }, n);
    await page.close();
    const bad = v.raw ? compareRecords(v.raw, v.cpu) : ['no sample delivered'];
    check('yard volume: GPU instruments match the CPU twin', bad.length === 0,
      bad.length ? bad.slice(0, 6).join('; ') : `outflow ${v.raw.outflow.toFixed(3)} m/s, min T ${v.raw.minT.toFixed(2)} °C, 2 probes`);
    check('yard volume: one CSV row per frame', v.rows === n, `${v.rows} rows for ${n} frames`);
    const same = JSON.stringify(v.slowRaw) === JSON.stringify(v.raw);
    check('yard volume: 3 simulation frames per draw give the same record', same, same ? 'identical' : 'different');
  }

  // --- 6. the yard's replay link ----------------------------------------------------
  {
    const openYard = async (hash = '') => {
      const page = await browser.newPage();
      page.on('pageerror', (/** @type {Error} */ e) => console.log('[volume error]', e.message));
      await page.goto(`${base}volume.html?harness${hash}`, { waitUntil: 'load' });
      await page.waitForFunction(() => {
        const w = /** @type {any} */ (window);
        return w.__wmVolume || w.__wmVolumeError;
      }, null, { timeout: 180000 });
      const err = await page.evaluate(() => /** @type {any} */ (window).__wmVolumeError);
      if (err) throw new Error(`volume failed to start: ${String(err)}`);
      return page;
    };
    const third = Math.max(3, Math.floor(HALF / 3));
    const rec = await openYard();
    // A run with a different seed, a moved camera and changes on the way: wind,
    // sun and a source, then solids off (a re-voxelization in mid-replay).
    /** @type {{ link: string, snap: string, T: number[] }} */
    const run = await rec.evaluate(async (/** @type {number} */ k) => {
      const h = /** @type {any} */ (window).__wmVolume;
      await h.set({ seed: 777 });
      h.camera({ mode: 'orbit', target: [14, 1, 8], yaw: 0.7, pitch: 0.4, dist: 17 });
      h.reset();
      await h.run(k);
      await h.set({ windSpeed: 2, windFromDeg: 250, sunElevationDeg: 18 });
      h.params.emitters[0].speed = 9;
      await h.run(k);
      await h.set({ solidObstacles: false });
      await h.run(k);
      return { link: h.replayLink(), snap: await h.snapshot(), T: (await h.dump()).T };
    }, third);
    await rec.close();
    const hash = new URL(run.link).hash;
    const replayed = [];
    for (let i = 0; i < 2; i++) {
      const page = await openYard(hash);
      replayed.push(await page.evaluate(async (/** @type {number} */ n) => {
        const h = /** @type {any} */ (window).__wmVolume;
        await h.run(n);
        return { snap: await h.snapshot(), T: (await h.dump()).T, seed: h.params.seed };
      }, 3 * third));
      await page.close();
    }
    const [a, b] = replayed;
    check('yard volume: two pages on one replay link render the same frame', a.snap === b.snap,
      `${a.snap.length} / ${b.snap.length} bytes of PNG data URL`);
    const sameT = JSON.stringify(a.T) === JSON.stringify(run.T);
    check('yard volume: the replay reproduces the original run', sameT && a.snap === run.snap && a.seed === 777,
      `temperature field ${sameT ? 'identical' : 'different'}, frame ${a.snap === run.snap ? 'identical' : 'different'}, seed ${a.seed}`);
  }
} finally {
  await browser.close();
  await server.close();
}

const failed = results.filter((r) => !r.ok);
console.log(`\n${results.length - failed.length}/${results.length} checks passed in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
process.exit(failed.length ? 1 : 0);

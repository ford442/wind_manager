#!/usr/bin/env node
// @ts-check
// Solver parity: capture what both apps compute, then compare two captures.
//
// A refactor of the solver (or of anything that records it) should not change
// what the slice and the yard volume compute. This script drives both pages in
// headless Chromium + WebGPU through their `?harness` APIs (`window.__wmSlice`,
// `window.__wmVolume`), runs a fixed set of presets from reset, and at fixed
// frame counts saves every solver field, the HUD diagnostics / probes and a
// screenshot. Run it on two revisions and compare:
//
//   npm run parity -- capture --out .parity/base     # on the old revision
//   npm run parity -- capture --out .parity/new      # on the new one
//   npm run parity -- compare .parity/base .parity/new
//
// Options (capture): --app slice|volume|both (default both), --quick (fewer
// frames), --presets id,id. Needs Playwright with Chromium (PLAYWRIGHT_MODULE
// to override the import) and a WebGPU adapter; without a GPU it uses
// SwiftShader, which is deterministic run to run for both apps (see README).
//
// What "same" means. Fields are compared relative to their own variation
// (|a - b| over the spread of a around its mean), so a 30 °C ambient does not
// hide a 0.1 K difference. A change in float rounding grows chaotically with
// sim time, so the gates tighten toward the first frames: early checkpoints
// must agree closely, later ones only in their diagnostics, probes and pictures.

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const argv = process.argv.slice(2);
const mode = argv[0];
/**
 * @param {string} name
 * @param {string | null} dflt
 */
const opt = (name, dflt) => {
  const i = argv.indexOf(`--${name}`);
  return i >= 0 ? argv[i + 1] ?? dflt : dflt;
};
const flag = (/** @type {string} */ name) => argv.includes(`--${name}`);

/**
 * @typedef {object} Checkpoint
 * @property {number} frame
 * @property {Record<string, number | boolean>} stats Diagnostics (slice) or probe summary (volume).
 * @property {Record<string, { file: string, length: number }>} fields
 */
/**
 * @typedef {object} PresetCapture
 * @property {Checkpoint[]} checkpoints
 * @property {{ png: string, rgba: string, width: number, height: number } | null} shot
 */
/** @typedef {{ adapter: string, apps: Record<string, Record<string, PresetCapture>> }} Manifest */

const APPS = {
  slice: {
    page: 'index.html?harness',
    global: '__wmSlice',
    presets: ['default', 'vertical-hose-left', 'house-spray', 'latent-off', 'water-plus-air', 'tree-shake'],
    frames: [1, 10, 60, 300],
    quick: [1, 10, 60],
  },
  volume: {
    page: 'volume.html?harness',
    global: '__wmVolume',
    presets: ['hose-tree', 'hose-tree-dry', 'house-spray', 'hose-plus-fan'],
    frames: [1, 10, 60, 240],
    quick: [1, 10, 60],
  },
};

// --- capture -------------------------------------------------------------------

async function capture() {
  const out = opt('out', null);
  if (!out) throw new Error('capture needs --out DIR');
  const which = opt('app', 'both');
  const only = opt('presets', null)?.split(',');
  mkdirSync(out, { recursive: true });

  const { createServer } = await import('vite');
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
  /** @type {Manifest} */
  const manifest = { adapter: '', apps: {} };
  try {
    for (const [app, cfg] of Object.entries(APPS)) {
      if (which !== 'both' && which !== app) continue;
      const page = await browser.newPage();
      page.on('console', (/** @type {{ type(): string, text(): string }} */ m) => {
        if (m.type() === 'error') console.log(`[${app}]`, m.text().slice(0, 400));
      });
      page.on('pageerror', (/** @type {Error} */ e) => console.log(`[${app} error]`, e.message));
      await page.goto(`${base}${cfg.page}`, { waitUntil: 'load' });
      const g = cfg.global;
      await page.waitForFunction((/** @type {string} */ name) => {
        const w = /** @type {Record<string, unknown>} */ (/** @type {unknown} */ (window));
        return w[name] || w[`${name}Error`];
      }, g, { timeout: 120000 });
      const err = await page.evaluate((/** @type {string} */ name) => /** @type {Record<string, unknown>} */ (/** @type {unknown} */ (window))[`${name}Error`], g);
      if (err) throw new Error(`${app} failed to start: ${String(err)}`);
      manifest.adapter = await page.evaluate((/** @type {string} */ name) => /** @type {any} */ (window)[name].adapter(), g);
      /** @type {Record<string, PresetCapture>} */
      const captures = {};
      manifest.apps[app] = captures;
      const frames = flag('quick') ? cfg.quick : cfg.frames;
      for (const preset of cfg.presets.filter((p) => !only || only.includes(p))) {
        const t0 = Date.now();
        captures[preset] = await capturePreset(page, app, g, preset, frames, out);
        console.log(`${app} ${preset}: ${((Date.now() - t0) / 1000).toFixed(0)} s`);
      }
      await page.close();
    }
  } finally {
    await browser.close();
    await server.close();
  }
  writeFileSync(join(out, 'manifest.json'), JSON.stringify(manifest, null, 1));
  console.log(`wrote ${out}/manifest.json`);
}

/**
 * @param {any} page Playwright page
 * @param {string} app
 * @param {string} g
 * @param {string} preset
 * @param {number[]} frames
 * @param {string} out
 * @returns {Promise<PresetCapture>}
 */
async function capturePreset(page, app, g, preset, frames, out) {
  const quiet = app === 'volume' ? { showVolume: false, showDroplets: false, showGrass: false } : {};
  await page.evaluate(async (/** @type {[string, string, Record<string, unknown>]} */ [name, id, patch]) => {
    const h = /** @type {any} */ (window)[name];
    await h.applyPreset(id);
    await h.set(patch);
    await h.reset();
  }, [g, preset, quiet]);
  /** @type {Checkpoint[]} */
  const checkpoints = [];
  let done = 0;
  for (const frame of frames) {
    await page.evaluate(async (/** @type {[string, number]} */ [name, n]) => /** @type {any} */ (window)[name].run(n), [g, frame - done]);
    done = frame;
    /** @type {Record<string, number[]>} */
    const dump = await page.evaluate(async (/** @type {string} */ name) => /** @type {any} */ (window)[name].dump(), g);
    const stats = app === 'slice'
      ? await page.evaluate(async (/** @type {string} */ name) => /** @type {any} */ (window)[name].diagnostics(), g)
      : flattenProbe(await page.evaluate(async (/** @type {string} */ name) => /** @type {any} */ (window)[name].probe(), g));
    /** @type {Checkpoint['fields']} */
    const fields = {};
    for (const [key, values] of Object.entries(dump)) {
      const file = `${app}-${preset}-${frame}-${key}.bin`;
      const typed = key === 'solid' || key === 'emitted' ? Uint32Array.from(values) : Float32Array.from(values);
      writeFileSync(join(out, file), Buffer.from(typed.buffer));
      fields[key] = { file, length: values.length };
    }
    checkpoints.push({ frame, stats, fields });
  }
  // Screenshot at the last checkpoint, with the volume's scene layers on.
  if (app === 'volume') {
    await page.evaluate(async (/** @type {string} */ name) => {
      const h = /** @type {any} */ (window)[name];
      await h.set({ showVolume: true, showDroplets: true, showGrass: true });
      h.params.paused = true;
      await h.run(1);
      h.params.paused = false;
    }, g);
  }
  const shot = await page.evaluate(async (/** @type {string} */ name) => {
    const url = await /** @type {any} */ (window)[name].snapshot();
    const img = await createImageBitmap(await (await fetch(url)).blob());
    const c = new OffscreenCanvas(img.width, img.height);
    const ctx = /** @type {OffscreenCanvasRenderingContext2D} */ (c.getContext('2d'));
    ctx.drawImage(img, 0, 0);
    const data = ctx.getImageData(0, 0, img.width, img.height).data;
    let bin = '';
    for (let i = 0; i < data.length; i += 0x8000) bin += String.fromCharCode(...data.subarray(i, i + 0x8000));
    return { url, rgba: btoa(bin), width: img.width, height: img.height };
  }, g);
  const png = `${app}-${preset}.png`;
  const rgba = `${app}-${preset}.rgba`;
  writeFileSync(join(out, png), Buffer.from(shot.url.split(',')[1] ?? '', 'base64'));
  writeFileSync(join(out, rgba), Buffer.from(shot.rgba, 'base64'));
  return { checkpoints, shot: { png, rgba, width: shot.width, height: shot.height } };
}

/**
 * Numbers of a volume probe, flattened to `a.b` keys.
 * @param {Record<string, unknown>} probe
 * @param {string} [prefix]
 * @returns {Record<string, number | boolean>}
 */
function flattenProbe(probe, prefix = '') {
  /** @type {Record<string, number | boolean>} */
  const out = {};
  for (const [k, v] of Object.entries(probe)) {
    if (typeof v === 'number' || typeof v === 'boolean') out[prefix + k] = v;
    else if (v && typeof v === 'object' && !Array.isArray(v)) Object.assign(out, flattenProbe(/** @type {Record<string, unknown>} */ (v), `${prefix}${k}.`));
  }
  return out;
}

// --- compare -------------------------------------------------------------------

/**
 * Gate on the field difference relative to the field's own variation, by
 * checkpoint frame. Past the last listed frame only stats and pictures gate.
 * @type {[maxFrame: number, relVariation: number][]}
 */
const FIELD_GATES = [[1, 1e-3], [10, 1e-2], [60, 0.1]];
/** Diagnostics / probe numbers at the last checkpoint: relative (or absolute floor). */
const STAT_REL = 0.15;
/** Mean absolute pixel difference (0–255) of the final screenshots. */
const SHOT_MEAN = 6;

function compare() {
  const [a, b] = argv.slice(1, 3);
  if (!a || !b) throw new Error('compare needs two capture directories');
  /** @type {Manifest} */
  const ma = JSON.parse(readFileSync(join(a, 'manifest.json'), 'utf8'));
  /** @type {Manifest} */
  const mb = JSON.parse(readFileSync(join(b, 'manifest.json'), 'utf8'));
  let failures = 0;
  let identical = 0;
  let compared = 0;
  for (const [app, presets] of Object.entries(ma.apps)) {
    for (const [preset, ca] of Object.entries(presets)) {
      const cb = mb.apps[app]?.[preset];
      if (!cb) { console.log(`MISSING ${app}/${preset} in ${b}`); failures++; continue; }
      console.log(`\n${app} / ${preset}`);
      for (const pa of ca.checkpoints) {
        const pb = cb.checkpoints.find((c) => c.frame === pa.frame);
        if (!pb) { console.log(`  MISSING frame ${pa.frame}`); failures++; continue; }
        const gate = FIELD_GATES.find(([f]) => pa.frame <= f)?.[1];
        const parts = [];
        for (const [key, fa] of Object.entries(pa.fields)) {
          const fb = pb.fields[key];
          if (!fb) { parts.push(`${key}: MISSING`); failures++; continue; }
          const d = fieldDiff(readField(a, fa.file, key), readField(b, fb.file, key));
          compared++;
          if (d.identical) { identical++; parts.push(`${key} =`); continue; }
          const bad = gate !== undefined && d.rel > gate;
          if (bad) failures++;
          parts.push(`${key} ${d.rel.toExponential(1)}${bad ? ' FAIL' : ''}`);
        }
        console.log(`  frame ${String(pa.frame).padStart(4)}  ${parts.join('  ')}`);
      }
      const last = ca.checkpoints.at(-1);
      const lastB = last && cb.checkpoints.find((c) => c.frame === last.frame);
      if (last && lastB) {
        const lines = [];
        for (const [k, va] of Object.entries(last.stats)) {
          const vb = lastB.stats[k];
          if (typeof va === 'boolean' || typeof vb === 'boolean') {
            if (va !== vb) { lines.push(`${k} ${va} → ${vb} FAIL`); failures++; }
            continue;
          }
          if (typeof vb !== 'number') continue;
          const scale = Math.max(Math.abs(va), floorFor(k));
          const rel = Math.abs(va - vb) / scale;
          const bad = rel > STAT_REL;
          if (bad) failures++;
          if (bad || rel > 0.02) lines.push(`${k} ${fmt(va)} → ${fmt(vb)}${bad ? ' FAIL' : ''}`);
        }
        console.log(`  stats @${last.frame}: ${lines.length ? lines.join(' · ') : 'all within 2 %'}`);
      }
      if (ca.shot && cb.shot) {
        const ia = readFileSync(join(a, ca.shot.rgba));
        const ib = readFileSync(join(b, cb.shot.rgba));
        if (ia.length !== ib.length) { console.log('  screenshot: size differs FAIL'); failures++; }
        else {
          let sum = 0;
          let over = 0;
          for (let i = 0; i < ia.length; i++) {
            const d = Math.abs((ia[i] ?? 0) - (ib[i] ?? 0));
            sum += d;
            if (d > 32) over++;
          }
          const mean = sum / ia.length;
          const bad = mean > SHOT_MEAN;
          if (bad) failures++;
          console.log(`  screenshot: mean |Δ| ${mean.toFixed(2)}/255, ${(100 * over / ia.length).toFixed(2)} % channels off by > 32${bad ? ' FAIL' : ''}`);
        }
      }
    }
  }
  console.log(`\n${identical} of ${compared} field snapshots bit-identical; ${failures} gate failure(s).`);
  console.log(`gates: fields ≤ ${FIELD_GATES.map(([f, r]) => `${r} @≤${f}`).join(', ')} of their variation; stats ±${STAT_REL * 100} %; screenshots mean |Δ| ≤ ${SHOT_MEAN}`);
  if (failures) process.exit(1);
}

/**
 * Absolute floor for a stat's relative comparison (quantities near zero).
 * @param {string} key
 */
function floorFor(key) {
  if (/divergence/i.test(key)) return 0.05;
  if (/front|outflow|ground|sway|cooling|speed|Speed/i.test(key)) return 0.5;
  if (/minT|maxT|minTemperature/i.test(key)) return 5;
  return 1e-9;
}

/** @param {number} v */
const fmt = (v) => (Math.abs(v) >= 100 || (Math.abs(v) < 0.01 && v !== 0) ? v.toExponential(2) : v.toFixed(3));

/**
 * @param {string} dir
 * @param {string} file
 * @param {string} key
 */
function readField(dir, file, key) {
  const buf = readFileSync(join(dir, file));
  const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  return key === 'solid' || key === 'emitted' ? Float64Array.from(new Uint32Array(ab)) : new Float32Array(ab);
}

/**
 * Max |a - b| over the spread of `a` (max |a - mean(a)|, floored).
 * @param {ArrayLike<number>} a
 * @param {ArrayLike<number>} b
 */
function fieldDiff(a, b) {
  if (a.length !== b.length) return { identical: false, rel: Infinity };
  let mean = 0;
  for (let i = 0; i < a.length; i++) mean += a[i] ?? 0;
  mean /= Math.max(1, a.length);
  let spread = 0;
  let diff = 0;
  let identical = true;
  for (let i = 0; i < a.length; i++) {
    const x = a[i] ?? 0;
    const y = b[i] ?? 0;
    if (!Object.is(x, y)) identical = false;
    spread = Math.max(spread, Math.abs(x - mean));
    const d = Math.abs(x - y);
    diff = Math.max(diff, Number.isNaN(d) ? Infinity : d);
  }
  return { identical, rel: diff / Math.max(spread, 1e-12) };
}

if (mode === 'capture') await capture();
else if (mode === 'compare') compare();
else {
  console.error('usage: parity.mjs capture --out DIR [--app slice|volume|both] [--quick] [--presets a,b]\n       parity.mjs compare BASE NEW');
  process.exit(2);
}

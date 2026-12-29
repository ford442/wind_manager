#!/usr/bin/env node
// @ts-check
// Acceptance run of the scene editor (docs/scenes.md) on a real WebGPU device
// (SwiftShader in headless Chromium without a GPU), both apps at ?tier=low:
//
//   slice  1. edits with the mouse (move, resize, wall brush), a finger and the
//             keyboard; undo, redo, reset; each edit is in the GPU's solid mask;
//          2. every example and an edited scene under wind and spray: fields
//             finite, no wind into or inside a solid face;
//          3. a link restores the scene and its mask exactly; a link from before
//             scenes loads the default one.
//   yard   4. the same edits, turning an object, and importing a .glb;
//          5. GPU and CPU voxelizers agree cell for cell on edited and imported
//             scenes, on every grid, flat and on terrain;
//          6. those scenes under wind and spray: finite, no wind through faces,
//             also with air sealed inside a closed shell;
//          7. links (a model is reported missing, and put back by its file) and
//             JSON files (with the model) restore the scene exactly; a replay link
//             of a run with edits gives the same fields;
//          8. malformed and oversized files are refused with a message, the
//             scene untouched.
//
// Usage: npm run check:scene [-- --only slice|yard] [--shots DIR]
// Needs Playwright with Chromium (PLAYWRIGHT_MODULE=/path/to/playwright to
// override the import). About two minutes on SwiftShader.

import { mkdirSync, writeFileSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

/** @param {string} name */
const arg = (name) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] ?? null : null;
};
const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const ONLY = arg('only');
const SHOTS = arg('shots');
if (SHOTS) mkdirSync(SHOTS, { recursive: true });

/** @typedef {NonNullable<Window['__wmSlice']>} Slice */
/** @typedef {NonNullable<Window['__wmVolume']>} Volume */
/** @typedef {import('../src/scene/objects').SceneObject} SceneObject */
/** Playwright is installed outside this repo: its own types are not available. @typedef {any} Page */

/** @type {{ name: string, ok: boolean }[]} */
const results = [];
/**
 * @param {string} name
 * @param {boolean} ok
 * @param {string} detail
 */
function check(name, ok, detail) {
  results.push({ name, ok });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name} — ${detail}`);
}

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

/** Requests a page made to anywhere but the dev server. @type {string[]} */
const outside = [];

/**
 * @param {'index.html' | 'volume.html'} app
 * @param {string} [hash]
 * @returns {Promise<Page>}
 */
async function open(app, hash = '') {
  const context = await browser.newContext({ viewport: { width: 1400, height: 1200 }, hasTouch: true, acceptDownloads: true });
  const page = await context.newPage();
  page.on('pageerror', (/** @type {Error} */ e) => check(`${app}: no page errors`, false, e.message));
  page.on('dialog', (/** @type {any} */ d) => { console.log(`  [dialog] ${d.message()}`); void d.dismiss(); });
  page.on('request', (/** @type {any} */ r) => { if (!/^(data|blob):/.test(r.url()) && !r.url().startsWith(base)) outside.push(r.url()); });
  await page.goto(`${base}${app}?harness&tier=low${hash}`, { waitUntil: 'load' });
  await page.waitForFunction(() => window.__wmSlice ?? window.__wmVolume ?? window.__wmSliceError ?? window.__wmVolumeError, undefined, { timeout: 300_000 });
  const error = await page.evaluate(() => window.__wmSliceError ?? window.__wmVolumeError ?? null);
  if (error) throw new Error(`${app} failed to start: ${error}`);
  return page;
}

/**
 * One finger from `a` to `b` (client px).
 * @param {Page} page
 * @param {number[]} a
 * @param {number[]} b
 */
async function swipe(page, a, b) {
  const cdp = await page.context().newCDPSession(page);
  const send = (/** @type {string} */ type, /** @type {number[][]} */ points) =>
    cdp.send('Input.dispatchTouchEvent', { type, touchPoints: points.map(([x, y]) => ({ x, y })) });
  await send('touchStart', [a]);
  for (let s = 1; s <= 5; s++) await send('touchMove', [a.map((v, i) => v + ((/** @type {number} */ (b[i]) - v) * s) / 5)]);
  await send('touchEnd', []);
  await cdp.detach();
}

/**
 * @param {Page} page
 * @param {number[]} a
 * @param {number[]} b
 */
async function drag(page, a, b) {
  await page.mouse.move(...a);
  await page.mouse.down();
  await page.mouse.move(...b, { steps: 5 });
  await page.mouse.up();
}

/** @param {Page} page @returns {Promise<string>} */
const status = (page) => page.textContent('#scene-status');
/** @param {Page} page @returns {Promise<{ x: number, z: number, yaw: number, w: number, h: number }>} */
const fields = (page) => page.evaluate(() => Object.fromEntries(['x', 'z', 'yaw', 'w', 'h'].map((k) =>
  [k, Number(/** @type {HTMLInputElement} */ (document.getElementById(`scene-${k}`)).value)])));

// --- Slice --------------------------------------------------------------------------

/** In the page: the GPU's solid mask against the CPU rasterizer's, and the wind at its faces. */
async function sliceFields() {
  const h = /** @type {Slice} */ (window.__wmSlice);
  // @ts-expect-error a module of the dev server
  const { rasterizeSolids } = await import('/src/sim/solids.ts');
  const { nx, ny } = h.params;
  const mask = await h.mask();
  /** @type {Uint32Array} */
  const cpu = rasterizeSolids(h.params).mask;
  let differ = 0, solid = 0, intoFace = 0, inside = 0, finite = true;
  for (let c = 0; c < cpu.length; c++) if (cpu[c] !== mask[c]) differ++;
  const { vel, T, q, p, wet } = /** @type {Record<string, number[]>} */ (await h.dump());
  for (const f of [vel, T, q, p, wet]) if (!f || !f.every(Number.isFinite)) finite = false;
  const isSolid = (/** @type {number} */ i, /** @type {number} */ j) => i >= 0 && j >= 0 && i < nx && j < ny && mask[j * nx + i] !== 0;
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = j * nx + i;
    const [u, v] = [/** @type {number} */ (vel?.[c * 2]), /** @type {number} */ (vel?.[c * 2 + 1])];
    if (mask[c]) {
      solid++;
      inside = Math.max(inside, Math.hypot(u, v));
      continue;
    }
    if (isSolid(i + 1, j)) intoFace = Math.max(intoFace, u);
    if (isSolid(i - 1, j)) intoFace = Math.max(intoFace, -u);
    if (isSolid(i, j + 1)) intoFace = Math.max(intoFace, v);
    if (isSolid(i, j - 1)) intoFace = Math.max(intoFace, -v);
  }
  const d = await h.diagnostics();
  return { differ, solid, intoFace, inside, finite: finite && d.finite, maxSpeed: d.maxSpeed, maxDivergence: d.maxDivergence };
}

/** @param {{ differ: number, solid: number, intoFace: number, inside: number, finite: boolean, maxSpeed: number, maxDivergence: number }} f */
const holds = (f) => f.finite && f.differ === 0 && f.solid > 0 && f.intoFace < 1e-5 && f.inside < 1e-6 && f.maxSpeed > 0.5 && f.maxSpeed < 60;
/** @param {{ differ: number, solid: number, intoFace: number, inside: number, finite: boolean, maxSpeed: number, maxDivergence: number }} f */
const say = (f) => `${f.solid} solid cells, ${f.differ} differ from the CPU's; into faces ${f.intoFace.toExponential(1)}, inside ${f.inside.toExponential(1)}, max |u| ${f.maxSpeed.toFixed(2)} m/s, ${f.finite ? 'finite' : 'NOT FINITE'}`;

async function sliceChecks() {
  const page = await open('index.html');
  const scene = () => page.evaluate(() => /** @type {Slice} */ (window.__wmSlice).params.scene);
  const run = (/** @type {number} */ n) => page.evaluate((/** @type {number} */ k) => /** @type {Slice} */ (window.__wmSlice).run(k, k), n);
  await run(1);
  check('slice: the default scene is not written out', await scene() === null, 'params.scene is null');
  const before = await page.evaluate(sliceFields);

  // 1. Mouse, touch and keyboard.
  await page.click('#scene-toggle');
  const box = await page.locator('#c').boundingBox();
  const at = (/** @type {number} */ x, /** @type {number} */ y) => [box.x + (x / 32) * box.width, box.y + (1 - y / 8) * box.height];
  const house = (await page.evaluate(() => /** @type {HTMLSelectElement} */ (document.getElementById('scene-object')).options.length)) > 1;
  await page.selectOption('#scene-object', '0');
  const start = await fields(page);
  await drag(page, at(start.x, 0.5), at(start.x + 3, 0.5));
  const moved = await fields(page);
  check('slice mouse: a house is dragged', house && Math.abs(moved.x - start.x - 3) < 0.08, `x ${start.x} → ${moved.x} m`);
  await drag(page, at(moved.x + moved.w / 2, moved.h / 2), at(moved.x + moved.w / 2 + 1, moved.h / 2));
  const wider = await fields(page);
  check('slice mouse: a side handle resizes it, the other side stays', Math.abs(wider.w - moved.w - 1) < 0.2 && Math.abs((wider.x - wider.w / 2) - (moved.x - moved.w / 2)) < 0.02,
    `width ${moved.w} → ${wider.w} m`);
  await swipe(page, at(wider.x, 0.5), at(wider.x - 2, 0.5));
  const swiped = await fields(page);
  check('slice touch: a finger drags it', Math.abs(swiped.x - wider.x + 2) < 0.12, `x ${wider.x} → ${swiped.x} m`);
  const objects = (await scene()).length;
  await page.click('#scene-brush');
  await drag(page, at(18, 0.1), at(18, 3));
  await page.click('#scene-brush');
  const painted = /** @type {SceneObject[]} */ (await scene()).slice(objects);
  check('slice mouse: the brush paints a wall', painted.length === 1 && painted[0]?.kind === 'block', `${await status(page)} ${JSON.stringify(painted[0])}`);
  await page.focus('#c');
  await page.keyboard.press('w');
  const added = await fields(page);
  for (const k of ['Shift+ArrowRight', 'ArrowRight', ']', '=']) await page.keyboard.press(k);
  const keyed = await fields(page);
  check('slice keyboard: a wall is added, moved and resized', Math.abs(keyed.x - added.x - 0.6) < 1e-3 && Math.abs(keyed.w - added.w - 0.1) < 1e-3 && Math.abs(keyed.h - added.h - 0.1) < 1e-3,
    `${JSON.stringify(added)} → ${JSON.stringify(keyed)}`);
  const edited = await scene();
  for (let i = 0; i < 64; i++) await page.keyboard.press('b');
  const full = /** @type {SceneObject[]} */ (await scene()).length;
  check('slice keyboard: a full scene says so and adds nothing', full === 64 && /scene is full/.test(await status(page)), `${full} objects: ${await status(page)}`);
  await run(1);
  const crowded = await page.evaluate(sliceFields);
  check('slice: 64 objects are in the GPU mask', crowded.differ === 0 && crowded.finite, say(crowded));
  while ((await scene()).length > edited.length) await page.keyboard.press('Control+z');
  await run(1);
  const after = await page.evaluate(sliceFields);
  check('slice: the edited scene is in the GPU mask', after.differ === 0 && after.solid !== before.solid, say(after));
  let steps = 0;
  while (!(await page.isDisabled('#scene-undo')) && steps < 50) {
    await page.click('#scene-undo');
    steps++;
  }
  const undone = await scene();
  for (let i = 0; i < steps; i++) await page.click('#scene-redo');
  check('slice: undo goes back to the default scene, redo to the edited one', undone === null && JSON.stringify(await scene()) === JSON.stringify(edited), `${steps} steps`);

  // 2. Examples and the edited scene, under wind and spray.
  for (const id of ['', 'windbreak', 'courtyard', 'canyon']) {
    if (id) await page.selectOption('#scene-example', id);
    await page.evaluate(async () => {
      const h = /** @type {Slice} */ (window.__wmSlice);
      await h.set({ windSpeed: 4, windFromDeg: 270 });
      await h.reset();
      await h.run(40, 40);
    });
    const f = await page.evaluate(sliceFields);
    check(`slice: ${id || 'edited scene'} holds the wind out`, holds(f), say(f));
    if (SHOTS) await shoot(page, '__wmSlice', `slice-${id || 'edited'}`);
  }

  // 3. Saved scenes.
  const shown = await scene();
  await page.click('#share-link');
  const hash = await page.evaluate(() => location.hash);
  const old = await page.evaluate(async () => {
    // @ts-expect-error a module of the dev server
    const s = await import('/src/sim/state.ts');
    // @ts-expect-error a module of the dev server
    const b = await import('/src/sim/base64url.ts');
    const { scene: _scene, ...rest } = JSON.parse(s.exportStateJson(/** @type {Slice} */ (window.__wmSlice).params));
    return s.encodeStateHash(/** @type {Slice} */ (window.__wmSlice).params).replace(/[^=]*$/, '') + b.toBase64Url(JSON.stringify(rest));
  });
  await page.click('#scene-reset');
  check('slice: reset brings the default scene back', await scene() === null, 'params.scene is null');
  await page.close();
  const [again, before77] = await Promise.all([open('index.html', hash), open('index.html', old)]);
  await again.evaluate(() => /** @type {Slice} */ (window.__wmSlice).run(1));
  const back = await again.evaluate(sliceFields);
  const restored = await again.evaluate(() => /** @type {Slice} */ (window.__wmSlice).params.scene);
  check('slice: a link restores the scene exactly', JSON.stringify(restored) === JSON.stringify(shown) && back.differ === 0, `${restored?.length} objects, ${say(back)}`);
  const oldState = await before77.evaluate(() => {
    const { scene: s, windSpeed } = /** @type {Slice} */ (window.__wmSlice).params;
    return { scene: s, windSpeed };
  });
  check('slice: an older link loads the default scene', oldState.scene === null && oldState.windSpeed === 4, JSON.stringify(oldState));
  await Promise.all([again.close(), before77.close()]);
}

// --- Yard ---------------------------------------------------------------------------

/**
 * @param {Page} page
 * @param {'__wmSlice' | '__wmVolume'} global
 * @param {string} name
 */
async function shoot(page, global, name) {
  const url = await page.evaluate((/** @type {'__wmSlice' | '__wmVolume'} */ g) => window[g]?.snapshot(), global);
  writeFileSync(join(/** @type {string} */ (SHOTS), `${name}.png`), Buffer.from(url.split(',')[1], 'base64'));
}

/** In the page: files to import, base64: a shed, a sealed shell of thin sheets, and what must be refused. */
async function files() {
  // @ts-expect-error a module of the dev server
  const m = await import('/test/meshes.ts');
  const b64 = (/** @type {Uint8Array} */ u) => {
    let s = '';
    for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode(...u.subarray(i, i + 0x8000));
    return btoa(s);
  };
  const sheet = (/** @type {string} */ name, /** @type {number[]} */ lo, /** @type {number[]} */ hi) => ({ name, lo, hi });
  const t = 0.02;
  const sealed = m.boxesGlb([
    sheet('west', [0, 0, 0], [t, 3, 4]), sheet('east', [4 - t, 0, 0], [4, 3, 4]), sheet('north', [0, 0, 0], [4, 3, t]),
    sheet('south', [0, 0, 4 - t], [4, 3, 4]), sheet('lid', [0, 3 - t, 0], [4, 3, 4]),
  ]);
  const box = m.boxMesh([0, 0, 0], [1, 1, 1]);
  const heavy = m.boxesGlb([sheet('a', [0, 0, 0], [1, 1, 1])], {
    meshes: [{ name: 'a', primitives: [{ positions: box.positions, indices: Array.from({ length: 9000 }, () => box.indices).flat(), material: 0 }] }],
  });
  const external = new TextEncoder().encode(JSON.stringify({
    asset: { version: '2.0' }, nodes: [{ mesh: 0 }], meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }],
    accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' }], bufferViews: [{ buffer: 0, byteLength: 36 }],
    buffers: [{ uri: 'https://example.com/model.bin', byteLength: 36 }],
  }));
  // One model of 128 parts, placed twice: more solids than a grid tells apart.
  // @ts-expect-error a module of the dev server
  const models = await import('/src/volume/models.ts');
  const many = models.readModel(m.boxesGlb(Array.from({ length: 128 }, (_, i) => sheet(`p${i}`, [i, 0, 0], [i + 1, 1, 1]))), 'many.glb');
  const crowded = JSON.stringify({
    models: [models.saveModel(many)],
    scene: [5, 10].map((z) => ({ kind: 'model', x: 16, z, yaw: 0, model: many.id, name: many.name, scale: 0.1, size: many.size, solid: many.solid })),
  });
  const shed = m.shedGlb();
  return { crowded, shed: b64(shed), sealed: b64(sealed), heavy: b64(heavy), external: b64(external), cut: b64(shed.slice(0, 900)) };
}

async function yardChecks() {
  const page = await open('volume.html');
  const scene = () => page.evaluate(() => /** @type {Volume} */ (window.__wmVolume).params.scene);
  // The pointer maths needs the canvas the size the harness draws at.
  await page.evaluate(() => {
    const c = /** @type {HTMLCanvasElement} */ (document.getElementById('c'));
    Object.assign(c, { width: 960, height: 600 });
    /** @type {HTMLElement} */ (c.parentElement).style.aspectRatio = '960 / 600';
  });
  const model = await page.evaluate(files);
  const buffer = (/** @type {string} */ b) => Buffer.from(b, 'base64');
  const pick = (/** @type {string} */ name, /** @type {Buffer} */ data) =>
    page.setInputFiles('#scene-import-file', { name, mimeType: 'model/gltf-binary', buffer: data });
  const settled = () => page.waitForFunction(() => !/^Reading/.test(document.getElementById('scene-status')?.textContent ?? ''));

  // 4. Mouse, touch and keyboard.
  await page.evaluate(() => /** @type {Volume} */ (window.__wmVolume).render(1));
  await page.click('#scene-toggle');
  await page.selectOption('#scene-object', '1');
  /** The middle of what matches `selector` in the overlay. */
  const middle = (/** @type {string} */ selector) => page.evaluate((/** @type {string} */ s) => {
    const r = /** @type {Element} */ (document.querySelector(`svg.scene-overlay ${s}`)).getBoundingClientRect();
    return [r.x + r.width / 2, r.y + r.height / 2];
  }, selector);
  const yard = page;
  const from = await middle('.sel');
  const start = await fields(yard);
  await drag(yard, from, [from[0] + 90, from[1] + 30]);
  const moved = await fields(yard);
  check('yard mouse: a house is dragged over the ground', Math.hypot(moved.x - start.x, moved.z - start.z) > 1 && moved.yaw === start.yaw, `(${start.x}, ${start.z}) → (${moved.x}, ${moved.z}) m`);
  const knob = await middle('.handle');
  await drag(yard, knob, [knob[0] - 70, knob[1] + 45]);
  const turned = await fields(yard);
  check('yard mouse: its handle turns it', turned.yaw !== moved.yaw && turned.yaw % 5 === 0, `${moved.yaw}° → ${turned.yaw}°`);
  const body = await middle('.sel');
  await swipe(yard, body, [body[0] - 80, body[1] - 20]);
  const swiped = await fields(yard);
  check('yard touch: a finger drags it', Math.hypot(swiped.x - turned.x, swiped.z - turned.z) > 1, `(${turned.x}, ${turned.z}) → (${swiped.x}, ${swiped.z}) m`);
  await page.focus('#c');
  await page.keyboard.press('w');
  const added = await fields(yard);
  for (const k of ['ArrowLeft', 'Shift+ArrowUp', '.', '.', ']']) await page.keyboard.press(k);
  const keyed = await fields(yard);
  check('yard keyboard: a wall is added, moved, turned and resized',
    Math.abs(keyed.x - added.x + 0.1) < 1e-3 && Math.abs(keyed.z - added.z + 0.5) < 1e-3 && keyed.yaw === 10 && Math.abs(keyed.w - added.w - 0.1) < 1e-3,
    `${JSON.stringify(added)} → ${JSON.stringify(keyed)}`);
  await pick('shed.glb', buffer(model.shed));
  await settled();
  const imported = /** @type {SceneObject[]} */ (await scene()).at(-1);
  check('yard: a .glb is imported, all its parts solid', imported?.kind === 'model' && imported.solid.length === 5, await status(page));
  await page.click('[data-part="4"]');
  const four = /** @type {SceneObject[]} */ (await scene()).at(-1);
  check('yard: a part is made open to the wind', four?.kind === 'model' && four.solid.join() === '0,1,2,3', JSON.stringify(four));
  await page.click('[data-part="4"]');
  const edited = await scene();
  if (SHOTS) {
    await page.evaluate(() => /** @type {Volume} */ (window.__wmVolume).render(2));
    await shoot(page, '__wmVolume', 'yard-edited');
  }

  // 5. Voxelizers, on every grid.
  const turnedScene = await page.evaluate(async () => {
    // @ts-expect-error a module of the dev server
    const { newObject } = await import('/src/scene/defaults.ts');
    // @ts-expect-error a module of the dev server
    const { normalizeObject } = await import('/src/scene/objects.ts');
    const kinds = ['house', 'wall', 'fence', 'block', 'tree'];
    return Array.from({ length: 20 }, (_, i) => normalizeObject({
      ...newObject(kinds[i % 5], 'yard', 4 + (i % 7) * 4 + 0.137 * i, 3.4 + Math.floor(i / 7) * 4.2 + 0.071 * i), yaw: 17.3 * i, d: 0.11 + 0.13 * (i % 9),
    }));
  });
  /** @type {[string, SceneObject[]][]} */
  const scenes = [['edited and imported', edited], ['20 turned objects', turnedScene]];
  for (const [name, s] of scenes) {
    const parity = await page.evaluate(async (/** @type {SceneObject[]} */ sc) => {
      const h = /** @type {Volume} */ (window.__wmVolume);
      await h.set({ scene: sc });
      return h.voxelParity(['yard', 'fine', 'coarse', 'slab'].flatMap((gridId) =>
        /** @type {const} */ ([['flat', 0], ['valley', 2]]).map(([terrain, rise]) => ({ gridId, terrain, rise }))));
    }, s);
    const wrong = parity.filter((/** @type {{ mismatches: number }} */ p) => p.mismatches > 0);
    check(`yard: GPU voxels equal the CPU's, ${name}`, parity.length === 8 && wrong.length === 0 && parity.every((/** @type {{ solid: number }} */ p) => p.solid > 0),
      parity.map((/** @type {any} */ p) => `${p.gridId}/${p.terrain} ${p.solid} solid, ${p.mismatches} differ`).join('; '));
  }

  // 6. Under wind and spray.
  await page.evaluate((/** @type {SceneObject[]} */ s) => /** @type {Volume} */ (window.__wmVolume).set({ scene: s }), edited);
  await page.click('#scene-reset');
  check('yard: reset brings the default scene back', await scene() === null, 'params.scene is null');
  await page.evaluate(async (/** @type {string} */ b) => {
    const h = /** @type {Volume} */ (window.__wmVolume);
    await h.set({ scene: [] });
    await h.importModel('sealed.glb', b);
  }, model.sealed);
  const sealed = await scene();
  for (const id of ['edited and imported', 'turned', 'sealed', 'windbreak', 'courtyard', 'canyon']) {
    const fixed = { 'edited and imported': edited, turned: turnedScene, sealed }[id];
    if (fixed) await page.evaluate((/** @type {SceneObject[]} */ s) => /** @type {Volume} */ (window.__wmVolume).set({ scene: s }), fixed);
    else await page.selectOption('#scene-example', id);
    const f = await page.evaluate(async () => {
      const h = /** @type {Volume} */ (window.__wmVolume);
      await h.set({ windSpeed: 4, windFromDeg: 225 });
      h.reset();
      await h.run(8, 8);
      const [p, m] = [await h.probe(), h.maskCheck()];
      const all = Object.values(await h.dump()).every((f) => f.every(Number.isFinite));
      return {
        differ: m.mismatches, solid: m.solid, intoFace: p.solid.maxIntoFace, inside: p.solid.maxInside,
        finite: p.finite && all, maxSpeed: p.maxSpeed, maxDivergence: p.maxDivergence,
      };
    });
    check(`yard: ${id} holds the wind out`, holds(f), say(f));
    if (SHOTS) await shoot(page, '__wmVolume', `yard-${id.replace(/\W+/g, '-')}`);
  }

  // 7. Saved scenes. A run with an edit in the middle, for the replay link.
  const replay = await page.evaluate(async (/** @type {SceneObject[]} */ s) => {
    const h = /** @type {Volume} */ (window.__wmVolume);
    await h.set({ scene: s });
    h.reset();
    await h.run(3, 3);
    await h.set({ scene: s.map((o, i) => (i === 0 ? { ...o, x: o.x + 2 } : o)) });
    await h.run(3, 3);
    await h.set({ scene: s.slice(1) });
    await h.run(2, 2);
    return { url: /** @type {string} */ (h.replayLink()), dump: await h.dump() };
  }, turnedScene);
  await page.evaluate((/** @type {SceneObject[]} */ s) => /** @type {Volume} */ (window.__wmVolume).set({ scene: s, windSpeed: 2 }), edited);
  const [download] = await Promise.all([page.waitForEvent('download'), page.click('#share-export')]);
  const saved = await readFile(await download.path());
  check('yard: the exported file holds the model, the text area does not', saved.includes('"models"') && !(await page.inputValue('#share-json')).includes('"models"'),
    `${(saved.length / 1024).toFixed(0)} kB; ${await page.textContent('#share-status')}`);
  await page.click('#share-link');
  // The address bar follows once the clipboard has answered.
  await page.waitForFunction(() => /^Shareable link|^Copy failed/.test(document.getElementById('share-status')?.textContent ?? ''));
  const hash = await page.evaluate(() => location.hash);
  const solid = await page.evaluate(async () => (await /** @type {Volume} */ (window.__wmVolume).dump()).solid);
  const old = await page.evaluate(async () => {
    // @ts-expect-error a module of the dev server
    const s = await import('/src/volume/state.ts');
    const { state } = s.decodeYardHash(location.hash);
    delete state.scene;
    return s.encodeYardHash(state);
  });

  // 8. Refused files.
  const same = JSON.stringify(await scene());
  /** @type {[string, string, Buffer, RegExp][]} */
  const bad = [
    ['not a model', 'notes.glb', Buffer.from('hello'), /not a \.glb/],
    ['a truncated file', 'cut.glb', buffer(model.cut), /length exceeds/],
    ['an external buffer', 'linked.gltf', buffer(model.external), /external file/],
    ['too many triangles', 'heavy.glb', buffer(model.heavy), /elements|triangles/],
    ['an oversized file', 'huge.glb', Buffer.alloc(16 * 1024 * 1024 + 1), /at most 16\.0 MB/],
  ];
  for (const [name, file, data, why] of bad) {
    await pick(file, data);
    await page.waitForFunction((/** @type {string} */ f) => document.getElementById('scene-status')?.textContent?.startsWith(`Could not import ${f}`), file, { timeout: 20_000 })
      .catch(() => undefined);
    const said = await status(page);
    check(`yard: ${name} is refused, the scene untouched`, why.test(said) && JSON.stringify(await scene()) === same, said);
  }
  await page.close();

  const [linked, replayed, older] = await Promise.all([
    open('volume.html', hash), open('volume.html', new URL(replay.url).hash), open('volume.html', old),
  ]);
  const sceneOf = (/** @type {Page} */ p) => p.evaluate(() => JSON.stringify(/** @type {Volume} */ (window.__wmVolume).params.scene));
  const solidOf = (/** @type {Page} */ p) => p.evaluate(async () => {
    const h = /** @type {Volume} */ (window.__wmVolume);
    await h.run(0);
    return (await h.dump()).solid;
  });
  const oldWind = await older.evaluate(() => /** @type {Volume} */ (window.__wmVolume).params.windSpeed);
  check('yard: an older link loads the default scene', await sceneOf(older) === 'null' && oldWind === 2, `scene ${await sceneOf(older)}, wind ${oldWind} m/s`);
  await linked.click('#scene-toggle');
  check('yard: a link restores the scene and says the model is missing',
    await sceneOf(linked) === JSON.stringify(edited) && /shed\.glb is missing/.test(await linked.textContent('#share-status')) && (await linked.locator('.scene-overlay .missing').count()) === 1,
    await linked.textContent('#share-status'));
  await linked.setInputFiles('#scene-import-file', { name: 'renamed.glb', mimeType: 'model/gltf-binary', buffer: buffer(model.shed) });
  await linked.waitForFunction(() => /back in the yard/.test(document.getElementById('scene-status')?.textContent ?? ''));
  check('yard: the same file puts it back, cell for cell', await sceneOf(linked) === JSON.stringify(edited) && JSON.stringify(await solidOf(linked)) === JSON.stringify(solid),
    await status(linked));
  await older.setInputFiles('#share-file', { name: 'setup.json', mimeType: 'application/json', buffer: saved });
  await older.waitForFunction(() => /Loaded the yard setup/.test(document.getElementById('share-status')?.textContent ?? ''));
  check('yard: a file restores the scene with its model, cell for cell',
    await sceneOf(older) === JSON.stringify(edited) && JSON.stringify(await solidOf(older)) === JSON.stringify(solid), await older.textContent('#share-status'));
  const windOf = () => older.evaluate(() => /** @type {Volume} */ (window.__wmVolume).params.windSpeed);
  const wind = await windOf();
  const crowded = JSON.stringify({ ...JSON.parse(String(saved)), ...JSON.parse(model.crowded), windSpeed: wind + 1 });
  await older.setInputFiles('#share-file', { name: 'crowded.json', mimeType: 'application/json', buffer: Buffer.from(crowded) });
  await older.waitForFunction(() => /unchanged/.test(document.getElementById('share-status')?.textContent ?? ''), undefined, { timeout: 20_000 })
    .catch(() => undefined);
  check('yard: a file with more solids than the grid holds is refused, the yard untouched',
    /256 solid parts/.test(await older.textContent('#share-status') ?? '') && await sceneOf(older) === JSON.stringify(edited)
    && await windOf() === wind && JSON.stringify(await solidOf(older)) === JSON.stringify(solid), await older.textContent('#share-status'));
  const again = await replayed.evaluate(async () => {
    const h = /** @type {Volume} */ (window.__wmVolume);
    await h.run(8, 1);
    return h.dump();
  });
  const drift = Object.entries(replay.dump).filter(([k, v]) => JSON.stringify(again[k]) !== JSON.stringify(v)).map(([k]) => k);
  check('yard: a replay link of a run with edits gives the same fields', drift.length === 0, drift.length ? `differ: ${drift.join(', ')}` : Object.keys(again).join(', '));
  await Promise.all([linked.close(), replayed.close(), older.close()]);
}

const t0 = Date.now();
try {
  await Promise.all([ONLY !== 'yard' && sliceChecks(), ONLY !== 'slice' && yardChecks()]);
  check('nothing was fetched from anywhere else', outside.length === 0, outside.length ? outside.join(', ') : 'only the page\'s own files');
} finally {
  await browser.close();
  await server.close();
}
const failed = results.filter((r) => !r.ok);
console.log(`\n${results.length - failed.length}/${results.length} checks passed in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
for (const f of failed) console.log(`  FAIL ${f.name}`);
process.exitCode = failed.length ? 1 : 0;

#!/usr/bin/env node
// @ts-check
// Headless acceptance run for the yard volume (volume.html?harness).
//
// Starts a Vite dev server, drives the page in Chromium with WebGPU, and checks
// the "done when" list of the 3D issue against probes read back from the GPU:
//   1. A vertical hose's outflow moves in +x and +z along the ground, and the
//      hero tree responds when that front arrives.
//   2. Latent heat OFF does not produce that front.
//   3. A house footprint stops velocity in 3D as in 2D: zero inside, zero
//      into every face (checked with the hose aimed at a house).
//   4. The glTF yard's colliders voxelize on the GPU to exactly the CPU
//      reference mask (src/volume/voxelize.ts).
//   5. Frame cost at the default grid is reported (software WebGPU here, so it
//      is an upper bound, not the interactive number on a real GPU; the app's
//      GPU budget panel has the timestamp-query split on real hardware).
//   6. Terrain (src/volume/terrain.ts). Geometry: on every grid and profile the
//      GPU voxelization equals the CPU reference cell for cell, and the
//      staircase stays within half a cell of the column heights; on the
//      slope, hill and valley the live mask, the solver's ground rows, the
//      rendered ground (read back from the depth buffer) and the height table
//      agree, and the walker stands on the drawn surface, walks over the hill
//      and is stopped by a house on it. Physics: a hose halfway up the slope
//      drains its cold outflow farther downhill than uphill; with it and with
//      a hose aimed at the house on the hill, no flow enters or stays inside
//      the ground or a solid, no live spray parcel is inside one, and the
//      spray wets and cools the ground around the source.
//
// The physics runs draw only the side view (the solver, the field bake and
// the tree sway still run); the full lit yard is rendered for the shots.
//
// Usage: npm run check:volume   [-- --seconds 20] [--dt 0.0167] [--shots DIR]
//                               [--quality low|medium|high] [--before REV]
//                               [--only flat|terrain]
//   --only GROUP     run one group of checks: flat (1–5) or terrain (6); the
//                    mask and buffer checks always run
//   --shots DIR      save a PNG per experiment (orbit view at its end), plus a
//                    first-person shot into the sun and a wind-tracer shot
//   --before REV     also run the same presets on git revision REV (a temporary
//                    worktree, its own dev server) and save DIR/compare-*.png:
//                    before | after, same camera, layers and sim time, for
//                    every flat-ground shot
// Needs Playwright with Chromium (PLAYWRIGHT_MODULE=/path/to/playwright to
// override the import) and a WebGPU adapter. Without a GPU it uses SwiftShader.

import { execFileSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

/**
 * @param {string} name
 * @param {string | null} dflt
 * @returns {string | null}
 */
const arg = (name, dflt) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] ?? dflt : dflt;
};

/**
 * Last element of a non-empty series.
 * @template T
 * @param {T[]} xs
 * @returns {T}
 */
const last = (xs) => {
  const x = xs[xs.length - 1];
  if (x === undefined) throw new Error('no probes were recorded');
  return x;
};

/** The in-page harness (src/volume/main.ts), once `window.__wmVolume` is set. */
/** @typedef {NonNullable<Window['__wmVolume']>} Harness */

/**
 * The slice of Playwright's `Page` used here. Playwright is installed outside
 * this repo (see PLAYWRIGHT_MODULE), so its own types are not available.
 * @typedef {object} PageLike
 * @property {(url: string, options?: { waitUntil?: string }) => Promise<unknown>} goto
 * @property {(fn: () => unknown, arg?: unknown, options?: { timeout?: number }) => Promise<unknown>} waitForFunction
 * @property {<A, R>(fn: (arg: A) => R | Promise<R>, arg?: A) => Promise<R>} evaluate
 * @property {{ (event: 'console', handler: (m: { type(): string, text(): string }) => void): void, (event: 'pageerror', handler: (e: Error) => void): void }} on
 */
const SECONDS = Number(arg('seconds', '20'));
// Substep length (s). Defaults to the app's; a larger one runs faster in software.
const DT = arg('dt', null);
const SHOTS = arg('shots', null);
const QUALITY = arg('quality', 'medium');
const BEFORE = arg('before', null);
const ONLY = arg('only', null);
if (ONLY !== null && ONLY !== 'flat' && ONLY !== 'terrain') throw new Error(`--only takes flat or terrain, not ${ONLY}`);
/** @param {'flat' | 'terrain'} group */
const runs = (group) => ONLY === null || ONLY === group;
const PROBE_EVERY = 2; // s of sim time
/**
 * Before a shot: frames with the solver paused and the scene stepping over the
 * frozen wind (the physics runs drew only the side view, so grass springs,
 * tracers and dust have not moved yet), then still frames so the mist's
 * temporal accumulation converges.
 */
const WARM_FRAMES = 45;
const SHOT_FRAMES = 12;
const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
/** What the physics runs draw: the side view only, every yard layer off. */
const PHYSICS_VIEW = {
  viewMode: 'side', showVolume: false, showDroplets: false, showGrass: false,
  showLeaves: false, showTracers: false, showDust: false, quality: 'low',
};
/** What the shots draw: the default view at the chosen quality. */
const SHOT_VIEW = {
  viewMode: 'split', showVolume: true, showDroplets: true, showGrass: true,
  showLeaves: true, showTracers: true, showDust: false, mistGain: 1, hazeGain: 1, quality: QUALITY,
};
const FRONT_SPEED = 0.15; // m/s, as src/volume/probe.ts
const EYE_HEIGHT = 1.7; // m, as src/volume/camera.ts
/**
 * The terrain profiles checked in the yard: [kind, rise (m)].
 * @type {[import('../src/sim/terrain').TerrainKind, number][]}
 */
const PROFILES = [['slope', 2], ['hill', 2.5], ['valley', 1.5]];
/** Looking straight down at the whole yard (the ground check's view). */
const TOP_VIEW = { mode: 'orbit', target: [16, 0, 8], yaw: Math.PI / 2, pitch: 1.55, dist: 40 };

/** The app's own orbit view of the yard. */
const ORBIT_VIEW = { mode: 'orbit', target: [24, 1, 8], yaw: 1.25, pitch: 0.36, dist: 17 };

/**
 * A picture of the lit yard: its file name, what it draws besides SHOT_VIEW,
 * and from where (default ORBIT_VIEW).
 * @typedef {object} Shot
 * @property {string} name
 * @property {Record<string, unknown>} [view]
 * @property {Record<string, unknown>} [pose]
 */
/**
 * The flat-ground shots, by preset, with the hose at (x, z).
 * @param {{ x: number, z: number }} hose
 * @returns {Record<'hose-tree' | 'hose-tree-dry' | 'house-spray', Shot[]>}
 */
const flatShots = ({ x, z }) => ({
  'hose-tree': [
    { name: 'volume-latent-on' },
    // Standing beside the spray, looking into the low sun: the mist forward-scatters.
    { name: 'volume-first-person', pose: { mode: 'walk', x: x - 3.2, z: z + 2.4, yaw: -1.05, pitch: 0.08 } },
    // Wind only: tracers and dust (the march draws dust), no spray or haze.
    {
      name: 'volume-wind', view: { showDust: true, showDroplets: false, mistGain: 0, hazeGain: 0 },
      pose: { mode: 'orbit', target: [x + 1, 0.5, z], yaw: 1.0, pitch: 0.55, dist: 13 },
    },
  ],
  'hose-tree-dry': [{ name: 'volume-latent-off' }],
  'house-spray': [{ name: 'volume-house' }],
});

const { chromium } = await import(process.env.PLAYWRIGHT_MODULE ?? 'playwright');

/** @param {string} root */
async function devServer(root) {
  const srv = await createServer({ root, server: { port: 0, host: '127.0.0.1', open: false, hmr: false, watch: null }, logLevel: 'error' });
  await srv.listen();
  const base = srv.resolvedUrls?.local[0];
  if (!base) throw new Error('Vite dev server reported no local URL');
  return { srv, url: `${base}volume.html?harness` };
}
const { srv: server, url } = await devServer(ROOT);

const browser = await chromium.launch({
  headless: true,
  args: [
    '--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-webgpu-adapter=swiftshader',
    '--use-angle=swiftshader', '--disable-gpu-sandbox', '--no-sandbox', '--ignore-gpu-blocklist',
  ],
});
let failures = 0;
/**
 * @param {string} name
 * @param {boolean} ok
 * @param {string} detail
 */
const check = (name, ok, detail) => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}  (${detail})`);
  if (!ok) failures++;
};

try {
  /** @type {PageLike} */
  const page = await browser.newPage();
  page.on('console', (m) => { if (m.type() === 'error') console.log('[page]', m.text().slice(0, 400)); });
  page.on('pageerror', (e) => console.log('[page error]', e.message));
  await page.goto(url, { waitUntil: 'load' });
  await page.waitForFunction(() => window.__wmVolume || window.__wmVolumeError, null, { timeout: 120000 });
  const err = await page.evaluate(() => window.__wmVolumeError);
  if (err) throw new Error(`page failed to start: ${err}`);
  console.log(`adapter: ${await page.evaluate(() => /** @type {Harness} */ (window.__wmVolume).adapter())}`);

  const table = await page.evaluate(() => /** @type {Harness} */ (window.__wmVolume).bufferTable());
  const limit = await page.evaluate(async () => {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error('no WebGPU adapter');
    return adapter.limits.maxStorageBufferBindingSize;
  });
  const big = table.reduce((a, r) => (r.bytes > a.bytes ? r : a));
  check('every buffer fits maxStorageBufferBindingSize', table.every((r) => !r.storage || r.bytes <= limit),
    `largest ${big.name} ${(big.bytes / 2 ** 20).toFixed(2)} MiB of ${(limit / 2 ** 20).toFixed(0)} MiB`);

  /** Shots of this run, by name, as PNG data URLs (for the before/after compare). */
  /** @type {Map<string, string>} */
  const shots = new Map();
  /**
   * Save a shot of this run, then back to the physics view.
   * @param {Shot} shot
   */
  const shoot = async (shot) => {
    if (!SHOTS) return;
    mkdirSync(SHOTS, { recursive: true });
    const data = await drawShot(page, shot);
    if (data === null) throw new Error(`${shot.name}: the harness cannot place the camera`);
    shots.set(shot.name, data);
    savePng(shot.name, data);
  };

  /**
   * Load a preset, run SECONDS of sim time, probe every PROBE_EVERY s.
   * @param {string} preset
   * @param {Record<string, unknown>} [patch]
   */
  async function experiment(preset, patch = {}) {
    await page.evaluate((/** @type {[string, Record<string, unknown>]} */ [id, pt]) => {
      const v = /** @type {Harness} */ (window.__wmVolume);
      v.applyPreset(id);
      return v.set(pt);
    }, /** @type {[string, Record<string, unknown>]} */ ([preset, { ...PHYSICS_VIEW, ...(DT ? { ...patch, dt: Number(DT) } : patch) }]));
    const framesPer = await page.evaluate((/** @type {number} */ s) => {
      const v = /** @type {Harness} */ (window.__wmVolume);
      return Math.round(s / (v.params.dt * v.params.substeps));
    }, PROBE_EVERY);
    /** @typedef {Awaited<ReturnType<Harness['probe']>>} Probe */
    /** @type {(Probe & { tree: NonNullable<Probe['tree']> })[]} */
    const series = [];
    const t0 = Date.now();
    let frames = 0;
    for (let t = PROBE_EVERY; t <= SECONDS + 1e-6; t += PROBE_EVERY) {
      await page.evaluate((/** @type {number} */ n) => /** @type {Harness} */ (window.__wmVolume).run(n), framesPer);
      frames += framesPer;
      const seen = await page.evaluate(() => /** @type {Harness} */ (window.__wmVolume).probe());
      if (!seen.tree) throw new Error('the default scene has a hero tree');
      const p = { ...seen, tree: seen.tree };
      series.push(p);
      console.log(`  t=${p.time.toFixed(1).padStart(5)}s front +x ${p.front.px.toFixed(2)} +z ${p.front.pz.toFixed(2)} -x ${p.front.mx.toFixed(2)} -z ${p.front.mz.toFixed(2)} m` +
        ` | u(2m) +x ${p.outflow2m.px.toFixed(2)} +z ${p.outflow2m.pz.toFixed(2)} | cool ${p.coolingAtSource.toFixed(2)} K` +
        ` | tree outward: ground ${p.tree.ground.toFixed(2)} m/s, sway ${(p.tree.sway * 100).toFixed(2)} cm | parcels ${p.liveDrops} | div ${p.maxDivergence.toExponential(1)}`);
    }
    const msPerFrame = (Date.now() - t0) / frames;
    return { series, msPerFrame };
  }

  const mask = await page.evaluate(() => /** @type {Harness} */ (window.__wmVolume).maskCheck());
  check('glTF yard: houses, trunks and the fence are colliders', ['house_0', 'tree_4_collider', 'fence_back'].every((n) => mask.colliders.includes(n)),
    `${mask.colliders.length} colliders: ${mask.colliders.join(', ')}`);
  check('GPU voxelization equals the CPU reference', mask.mismatches === 0 && mask.solid > 0,
    `${mask.solid} solid cells of ${mask.cells}, ${mask.mismatches} differ`);

  if (runs('flat')) await flatChecks();
  if (runs('terrain')) await terrainChecks();

  /** 1–5: the hose, latent heat and the houses on flat ground. */
  async function flatChecks() {
    const hose = await page.evaluate(() => {
      const v = /** @type {Harness} */ (window.__wmVolume);
      v.applyPreset('hose-tree');
      const em = v.params.emitters[0];
      if (!em) throw new Error('hose-tree preset has no emitter');
      return { x: em.x, z: em.z };
    });
    const pictures = flatShots(hose);
    const treeDist = 4.2; // defaultHose(): 4.2 m in -x of the hero tree
    console.log(`\n=== latent ON: vertical hose at x=${hose.x.toFixed(2)} z=${hose.z.toFixed(2)}, hero tree ${treeDist} m in +x ===`);
    const on = await experiment('hose-tree');
    for (const x of pictures['hose-tree']) await shoot(x);
    const endOn = last(on.series);
    const reach = 3;
    check('outflow front moves in +x along the ground', endOn.front.px >= reach, `+x front ${endOn.front.px.toFixed(2)} m`);
    check('outflow front moves in +z along the ground', endOn.front.pz >= reach, `+z front ${endOn.front.pz.toFixed(2)} m`);
    check('the hose cools the air at the ground', endOn.coolingAtSource > 0.5, `${endOn.coolingAtSource.toFixed(2)} K below ambient`);
    // Tree wind and sway are measured along hose → tree: the front pushes the
    // crown away from the hose; entrainment into the spray draws it back.
    // Arrival is judged at the tree: its ground wind passes the front speed.
    const calm = on.series.filter((p) => p.tree.ground < 0.05);
    const arrive = on.series.find((p) => p.tree.ground >= FRONT_SPEED);
    const after = arrive ? on.series.filter((p) => p.time >= arrive.time) : [];
    const swayCalm = Math.max(0, ...calm.map((p) => p.tree.sway));
    const swayAfter = Math.max(0, ...after.map((p) => p.tree.sway));
    check('front reaches the hero tree', Boolean(arrive) && on.series.some((p) => p.front.px >= treeDist - 0.6),
      arrive ? `ground wind at the tree ${arrive.tree.ground.toFixed(2)} m/s at t=${arrive.time.toFixed(1)} s` : 'never');
    check('hero tree responds when the front arrives', calm.length > 0 && swayAfter > Math.max(0.01, 3 * swayCalm),
      `outward crown sway ≤ ${(swayCalm * 100).toFixed(2)} cm while its base is calm, ${(swayAfter * 100).toFixed(2)} cm after the front arrives`);
    check('fields stay finite (latent ON)', on.series.every((p) => p.finite), 'all probes');

    console.log('\n=== latent OFF: same hose ===');
    const off = await experiment('hose-tree-dry');
    for (const x of pictures['hose-tree-dry']) await shoot(x);
    const endOff = last(off.series);
    const maxOffX = Math.max(...off.series.map((p) => p.front.px));
    const maxOffZ = Math.max(...off.series.map((p) => p.front.pz));
    check('latent OFF does not produce the +x front', maxOffX < 0.5 * endOn.front.px, `max +x front ${maxOffX.toFixed(2)} m vs ${endOn.front.px.toFixed(2)} m with latent ON`);
    check('latent OFF does not produce the +z front', maxOffZ < 0.5 * endOn.front.pz, `max +z front ${maxOffZ.toFixed(2)} m vs ${endOn.front.pz.toFixed(2)} m with latent ON`);
    const swayOff = Math.max(0, ...off.series.map((p) => p.tree.sway));
    check('latent OFF does not push the hero tree outward', swayOff < 0.3 * swayAfter,
      `outward crown sway ${(swayOff * 100).toFixed(2)} cm vs ${(swayAfter * 100).toFixed(2)} cm with latent ON`);
    check('no cooling with latent OFF', endOff.coolingAtSource < 0.2, `${endOff.coolingAtSource.toFixed(2)} K`);

    console.log('\n=== hose aimed at the left house ===');
    const house = await experiment('house-spray');
    for (const x of pictures['house-spray']) await shoot(x);
    const worst = house.series.reduce((m, p) => ({
      inside: Math.max(m.inside, p.solid.maxInside), face: Math.max(m.face, p.solid.maxIntoFace),
    }), { inside: 0, face: 0 });
    const cells = last(house.series).solid.cells;
    check('solid cells exist in the mask', cells > 0, `${cells} cells`);
    check('no velocity inside houses or trunks', worst.inside === 0, `max |u| inside ${worst.inside}`);
    check('no velocity into any solid face', worst.face <= 1e-6, `max into-face ${worst.face.toExponential(2)} m/s`);
    // Approximate projection: the face divergence of cell-averaged velocities
    // is not zero, but must stay well below the flow's own rate of strain.
    check('face divergence after projection stays small', house.series.every((p) => p.maxDivergence < 0.5),
      `max ${Math.max(...house.series.map((p) => p.maxDivergence)).toExponential(2)} /s`);

    console.log(`\nframe cost on this adapter: ${on.msPerFrame.toFixed(0)} ms/frame (solver + field bake + side view; yard layers off)`);

    if (BEFORE && SHOTS) await compareWithBefore(BEFORE, pictures, shots, page);
  }

  /** 6: terrain geometry, camera and physics. */
  async function terrainChecks() {
    console.log('\n=== terrain: CPU/GPU voxelization on every grid ===');
    /** @type {import('../src/volume/harness').VoxelCase[]} */
    const cases = [];
    /** @type {[import('../src/sim/terrain').TerrainKind, number][]} */
    const profiles = [...PROFILES, ['slope', 3], ['hill', 0.75], ['valley', 3]];
    for (const gridId of ['yard', 'coarse', 'fine', 'slab']) {
      for (const [terrain, rise] of profiles) cases.push({ gridId, terrain, rise });
    }
    const parity = await page.evaluate((/** @type {import('../src/volume/harness').VoxelCase[]} */ c) => /** @type {Harness} */ (window.__wmVolume).voxelParity(c), cases);
    for (const r of parity) {
      console.log(`  ${r.gridId.padEnd(6)} ${r.terrain.padEnd(6)} rise ${r.rise.toFixed(2)} m: ${r.ground} ground + ${r.solid - r.ground} collider cells, ${r.mismatches} differ, stair gap ${r.maxStairGap.toFixed(3)} m (half a cell ${r.halfCell.toFixed(3)} m)`);
    }
    const differ = parity.reduce((s, r) => s + r.mismatches, 0);
    check('terrain: GPU voxelization equals the CPU reference cell for cell', differ === 0 && parity.every((r) => r.ground > 0),
      `${parity.length} grid × profile cases, ${parity.reduce((s, r) => s + r.cells, 0)} cells, ${differ} differ`);
    const worstGap = parity.reduce((a, r) => (r.maxStairGap / r.halfCell > a.maxStairGap / a.halfCell ? r : a));
    check('terrain: the staircase stays within half a cell of the column heights', parity.every((r) => r.maxStairGap <= r.halfCell + 1e-6),
      `worst ${worstGap.maxStairGap.toFixed(3)} m of ${worstGap.halfCell.toFixed(3)} m (${worstGap.gridId} ${worstGap.terrain} ${worstGap.rise})`);

    /** @type {[number, number][]} */
    const points = [];
    for (let x = 0.25; x < 32; x += 0.5) for (const z of [2.5, 5, 7.5, 9, 11, 14]) points.push([x, z]);
    for (const [terrain, rise] of PROFILES) {
      console.log(`\n=== terrain: ${terrain}, rise ${rise} m ===`);
      const r = await page.evaluate(async (/** @type {[import('../src/sim/terrain').TerrainKind, number, [number, number][], unknown]} */ [t, rr, pts, pose]) => {
        const v = /** @type {Harness} */ (window.__wmVolume);
        await v.set({
          terrain: t, terrainRise: rr, solidObstacles: true, paused: true,
          viewMode: 'yard', showVolume: false, showDroplets: false, showGrass: false, showLeaves: false, showTracers: false, showDust: false, quality: 'low',
        });
        const mask = v.maskCheck();
        v.camera(/** @type {import('../src/volume/harness').CameraPose} */ (pose));
        await v.render(2);
        const ground = await v.groundCheck(pts);
        // Over the hill (or across the slope or valley) along a lane clear of the houses and trunks.
        v.camera({ mode: 'walk', x: 3, z: 7, yaw: 0, pitch: 0 });
        const lane = v.walk(10);
        return { mask, ground, lane };
      }, /** @type {[import('../src/sim/terrain').TerrainKind, number, [number, number][], unknown]} */ ([terrain, rise, points, TOP_VIEW]));
      check(`${terrain}: live mask equals the placed colliders plus the CPU ground`, r.mask.mismatches === 0 && r.mask.ground > 0,
        `${r.mask.ground} ground + ${r.mask.solid - r.mask.ground} collider cells, ${r.mask.mismatches} differ`);
      check(`${terrain}: the solver's ground rows are the staircase's`, r.mask.groundRowMismatches === 0,
        `${r.mask.groundRowMismatches} of ${r.mask.columns} columns differ`);
      check(`${terrain}: the rendered ground matches the height table`,
        r.ground.visible >= 0.9 * r.ground.asked && r.ground.maxError <= 0.02 && r.ground.maskMismatches === 0,
        `${r.ground.visible}/${r.ground.asked} points visible from above, depth-buffer height off by ≤ ${(r.ground.maxError * 100).toFixed(2)} cm, ${r.ground.maskMismatches} columns whose ground cells end > ½ cell from it`);
      check(`${terrain}: the walker crosses the yard on the drawn ground`, r.lane.x > 3 + 10 && Math.abs(r.lane.eyeAboveGround - EYE_HEIGHT) < 1e-4,
        `walked to x = ${r.lane.x.toFixed(2)} m, eye ${r.lane.eyeAboveGround.toFixed(4)} m above the ground`);
      await page.evaluate(() => /** @type {Harness} */ (window.__wmVolume).set({ paused: false }));
      await shoot({ name: `volume-terrain-${terrain}`, pose: { mode: 'orbit', target: [16, 1, 8], yaw: Math.PI / 2, pitch: 0.25, dist: 28 } });
    }

    console.log('\n=== hill: hose aimed at the house on the hillside ===');
    const house = await page.evaluate(() => {
      const v = /** @type {Harness} */ (window.__wmVolume);
      v.applyPreset('hill-house-spray');
      const em = v.params.emitters[0];
      if (!em) throw new Error('hill-house-spray preset has no emitter');
      return { x: em.x + 2.2, z: em.z }; // params.ts: the hose stands 2.2 m in -x of house_0
    });
    const blocked = await page.evaluate(async (/** @type {{ x: number, z: number }} */ hs) => {
      const v = /** @type {Harness} */ (window.__wmVolume);
      await v.set({});
      v.camera({ mode: 'walk', x: hs.x - 4, z: hs.z, yaw: 0, pitch: 0 });
      return v.walk(6);
    }, house);
    check('hill: walking uphill into the house stops at its wall', blocked.x < house.x - 0.3 && blocked.x > house.x - 4 + 2 && Math.abs(blocked.eyeAboveGround - EYE_HEIGHT) < 1e-4,
      `stopped at x = ${blocked.x.toFixed(2)} m, house centre ${house.x.toFixed(2)} m, eye ${blocked.eyeAboveGround.toFixed(4)} m above the ground`);
    const hill = await experiment('hill-house-spray');
    await shoot({ name: 'volume-hill-house', pose: { mode: 'orbit', target: [house.x - 1, 2, house.z], yaw: 1.9, pitch: 0.4, dist: 11 } });
    terrainPhysics('hill', hill.series);

    console.log('\n=== slope: hose halfway up a 2 m slope ===');
    const slope = await experiment('slope-hose');
    await shoot({ name: 'volume-slope-hose' });
    terrainPhysics('slope', slope.series);
    const downhill = Math.max(...slope.series.map((p) => p.front.mx));
    const uphill = Math.max(...slope.series.map((p) => p.front.px));
    check('slope: the cold outflow drains farther downhill than uphill', downhill > uphill,
      `front reach −x (downhill) ${downhill.toFixed(2)} m, +x (uphill) ${uphill.toFixed(2)} m`);
  }

  /**
   * Spray, flow and solids on non-flat ground, over a run's probes.
   * @param {string} name
   * @param {Awaited<ReturnType<Harness['probe']>>[]} series
   */
  function terrainPhysics(name, series) {
    const end = last(series);
    check(`${name}: fields stay finite`, series.every((p) => p.finite), 'all probes');
    check(`${name}: the solid cells include the ground`, end.solid.cells > end.solid.ground && end.solid.ground > 0,
      `${end.solid.cells} solid cells, ${end.solid.ground} of them ground`);
    const inside = Math.max(...series.map((p) => p.solid.maxInside));
    const face = Math.max(...series.map((p) => p.solid.maxIntoFace));
    check(`${name}: no velocity inside the ground or a solid`, inside === 0, `max |u| inside ${inside}`);
    check(`${name}: no velocity into any ground or solid face`, face <= 1e-6, `max into-face ${face.toExponential(2)} m/s`);
    check(`${name}: face divergence after projection stays small`, series.every((p) => p.maxDivergence < 0.5),
      `max ${Math.max(...series.map((p) => p.maxDivergence)).toExponential(2)} /s`);
    const inSolid = Math.max(...series.map((p) => p.spray.inSolid));
    check(`${name}: no live spray parcel inside the ground or a solid`, inSolid === 0 && end.liveDrops > 0,
      `${inSolid} of up to ${Math.max(...series.map((p) => p.liveDrops))} live parcels`);
    check(`${name}: the spray wets the ground around the source`, end.spray.wetColumns > 0 && end.spray.wetReach < 8,
      `${end.spray.wetColumns} wet ground columns, the farthest ${end.spray.wetReach.toFixed(2)} m from the source`);
    check(`${name}: the hose cools the air on the ground`, end.coolingAtSource > 0.5, `${end.coolingAtSource.toFixed(2)} K below ambient`);
  }
} finally {
  await browser.close();
  await server.close();
}

/**
 * Draw the lit yard (sim paused) on a harness page; its PNG as a data URL.
 * Leaves the page with the physics view. A revision whose harness has no
 * `camera` and `render` yet (`--before 248b224`) draws its own orbit view, one
 * simulation frame on; null for a shot from anywhere else.
 * @param {PageLike} page
 * @param {Shot} shot
 * @returns {Promise<string | null>}
 */
async function drawShot(page, { view = {}, pose = ORBIT_VIEW }) {
  const data = await page.evaluate(async (/** @type {[Record<string, unknown>, unknown, unknown, number, number, boolean]} */ [v, p, orbit, warm, frames, own]) => {
    const h = /** @type {Harness} */ (window.__wmVolume);
    if (!('camera' in h && 'render' in h)) {
      const old = /** @type {Harness} */ (h);
      if (!own) return null;
      await old.set(v);
      await old.run(1);
      return old.snapshot();
    }
    h.camera(/** @type {import('../src/volume/harness').CameraPose} */ (p));
    // Warm up without drawing the spray (the slow part in software): the
    // scene steps the same; the mist history starts with the still frames.
    await h.set({ ...v, showDroplets: false, showVolume: false });
    await h.render(warm, true);
    await h.set(v);
    await h.render(frames);
    const png = await h.snapshot();
    h.camera(/** @type {import('../src/volume/harness').CameraPose} */ (orbit));
    return png;
  }, /** @type {[Record<string, unknown>, unknown, unknown, number, number, boolean]} */ ([{ ...SHOT_VIEW, ...view }, pose, ORBIT_VIEW, WARM_FRAMES, SHOT_FRAMES, pose === ORBIT_VIEW]));
  await page.evaluate((/** @type {Record<string, unknown>} */ v) => /** @type {Harness} */ (window.__wmVolume).set(v), PHYSICS_VIEW);
  return data;
}

/**
 * @param {string} name
 * @param {string} data  PNG data URL
 */
function savePng(name, data) {
  writeFileSync(`${SHOTS}/${name}.png`, Buffer.from(data.split(',')[1] ?? '', 'base64'));
  console.log(`  saved ${SHOTS}/${name}.png`);
}

/**
 * Run the same presets for the same sim time on git revision `rev` (its own
 * worktree, dev server and harness), take the same shots, and save
 * `compare-<name>.png`: before | after.
 * @param {string} rev
 * @param {Record<string, Shot[]>} pictures  by preset
 * @param {Map<string, string>} after
 * @param {PageLike} page  a page of this run, used to compose the images
 */
async function compareWithBefore(rev, pictures, after, page) {
  if (!SHOTS) return;
  const dir = mkdtempSync(join(tmpdir(), 'wm-before-'));
  rmSync(dir, { recursive: true, force: true });
  execFileSync('git', ['worktree', 'add', '--detach', dir, rev], { cwd: ROOT, stdio: 'ignore' });
  console.log(`\n=== before: ${rev} (${execFileSync('git', ['rev-parse', '--short', rev], { cwd: ROOT }).toString().trim()}) ===`);
  symlinkSync(join(ROOT, 'node_modules'), join(dir, 'node_modules'), 'dir');
  const before = await devServer(dir);
  try {
    /** @type {PageLike} */
    const old = await browser.newPage();
    old.on('pageerror', (e) => console.log('[before page error]', e.message));
    await old.goto(before.url, { waitUntil: 'load' });
    await old.waitForFunction(() => window.__wmVolume || window.__wmVolumeError, null, { timeout: 120000 });
    for (const [preset, list] of Object.entries(pictures)) {
      await old.evaluate(async (/** @type {[string, Record<string, unknown>, number]} */ [id, view, seconds]) => {
        const v = /** @type {Harness} */ (window.__wmVolume);
        v.applyPreset(id);
        await v.set(view);
        await v.run(Math.round(seconds / (v.params.dt * v.params.substeps)));
      }, /** @type {[string, Record<string, unknown>, number]} */ ([preset, { ...PHYSICS_VIEW, ...(DT ? { dt: Number(DT) } : {}) }, SECONDS]));
      for (const shot of list) {
        const { name } = shot;
        const data = await drawShot(old, shot);
        if (data === null) {
          console.log(`  skipped ${name}: ${rev} cannot place the camera`);
          continue;
        }
        savePng(`before-${name}`, data);
        const now = after.get(name);
        if (!now) continue;
        const both = await page.evaluate(async (/** @type {[string, string, string]} */ [a, b, label]) => {
          const load = (/** @type {string} */ src) => new Promise((ok, fail) => {
            const img = new Image();
            img.onload = () => ok(img);
            img.onerror = fail;
            img.src = src;
          });
          const imgs = /** @type {HTMLImageElement[]} */ (await Promise.all([load(a), load(b)]));
          const ia = /** @type {HTMLImageElement} */ (imgs[0]);
          const ib = /** @type {HTMLImageElement} */ (imgs[1]);
          const c = document.createElement('canvas');
          c.width = ia.width + ib.width + 8;
          c.height = Math.max(ia.height, ib.height);
          const g = /** @type {CanvasRenderingContext2D} */ (c.getContext('2d'));
          g.fillStyle = '#000';
          g.fillRect(0, 0, c.width, c.height);
          g.drawImage(ia, 0, 0);
          g.drawImage(ib, ia.width + 8, 0);
          g.font = 'bold 16px sans-serif';
          g.fillStyle = '#fff';
          g.fillText(`before (${label})`, 10, 22);
          g.fillText('after', ia.width + 18, 22);
          return c.toDataURL('image/png');
        }, /** @type {[string, string, string]} */ ([String(data), now, rev]));
        writeFileSync(`${SHOTS}/compare-${name}.png`, Buffer.from(both.split(',')[1] ?? '', 'base64'));
        console.log(`  saved ${SHOTS}/compare-${name}.png`);
      }
    }
  } finally {
    await before.srv.close();
    execFileSync('git', ['worktree', 'remove', '--force', dir], { cwd: ROOT, stdio: 'ignore' });
  }
}

if (failures) {
  console.log(`\n${failures} check(s) failed.`);
  process.exit(1);
}
console.log('\nAll volume acceptance checks pass.');

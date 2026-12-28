import { GpuApp, type FrameContext, type GpuAppState, type StepContext } from '../gpu/app';
import { bindLoopControls, describeRenderScale, describeSpeed } from '../gpu/loopControls';
import { formatSpanTimes, type GpuProfiler } from '../gpu/profiler';
import { bindGpuStatusPanel } from '../gpu/statusPanel';
import { compileShaderModule } from '../gpu/shader';
import { voxelizeModule } from '../shaders/modules';
import { YardCamera, combineInputs, gamepadInput, keyboardInput, type CameraInput } from './camera';
import { PointerGestures } from './gestures';
import { registerOffline } from '../pwa';
import { bindViewPrefControls, initViewPrefs, labelSliders, viewPrefs } from '../ui/viewPrefs';
import { createVolumeFields, type VolumeFields } from './fields';
import type { VolCrown } from './cellData';
import { checkVolumeBuffers, formatBytes, gridById, spacing, volumeBufferTable } from './grid';
import { applyVolumeTier, tierGrids, volumeNeeds } from './tiers';
import { bindTierMenu } from '../gpu/tierMenu';
import type { Tier } from '../gpu/tiers';
import {
  MAX_EMITTERS, VOLUME_PRESETS, airEmitter, clampVolumeEmitter, defaultVolumeParams, waterEmitter, waterFlowGs,
  type VolumeEmitter, type VolumeParams,
  isCameraMode, isQuality, isSideField, isTonemapper, isViewMode, type NumericEmitterKey,
} from './params';
import { createProbeBuffers, probeVolume, type ProbeBuffers, type VolumeProbe } from './probe';
import { PACKED_COLOR_FEATURE, YARD_PIXEL_SPANS, YARD_SPANS, createYardRenderer, viewports, type YardRenderer } from './scene';
import { createVoxelizer, type VoxelGround, type Voxelizer } from './voxelize';
import { groundAt, isGroundMask, placeYard, volumeGround } from './terrain';
import { TERRAIN_KINDS, TERRAIN_LABEL, isTerrainKind } from '../sim/terrain';
import { YARD_ASSET, loadYard, type YardScene } from './yardScene';
import { createVolumeSim, type VolumeSim } from './step';
import { installVolumeHarness } from './harness';
import { formatPhysics, physicsRange } from '../ui/physicsRange';
import { buildPhysicsExtras } from '../ui/physicsExtras';
import { DIST_LABEL, DROP_SIZE_DISTS, clampDropSize, isDropSizeDist, sauterRadius } from '../physics/dropsize';
import type { Instruments } from '../instruments/gpu';
import { $, $button, $canvas, $input, $select, createEl, findById, isFormControl } from '../ui/dom';
import { createVolumeInstruments, setupVolumeTool, type VolumeTool } from './tool';

/**
 * Yard volume app (volume.html). One canvas (extended-range `rgba16float`
 * where the browser supports it): solver substeps per simulation frame, the
 * yard renderer (src/volume/scene.ts) per displayed frame. The yard itself is
 * a glTF asset (public/models/yard.glb) whose solid nodes the GPU voxelizes
 * into the solver's mask (src/volume/voxelize.ts) at start, on a grid change
 * and when solids are toggled. Parameters, camera and UI live for the page's
 * lifetime; the GPU side is a `VolumeGpu` that `GpuApp` builds on start and
 * again after a device loss.
 *
 * `?harness` renders into an offscreen texture, does not start the frame loop
 * and exposes `window.__wmVolume` (src/volume/harness.ts) for
 * scripts/volume-acceptance.mjs and scripts/parity.mjs.
 */

function canvasParent(canvas: HTMLCanvasElement): HTMLElement {
  if (!canvas.parentElement) throw new Error('#c has no parent element');
  return canvas.parentElement;
}

/** Every GPU resource of the yard volume on one device. */
export interface VolumeGpu {
  device: GPUDevice;
  fields: VolumeFields;
  sim: VolumeSim;
  renderer: YardRenderer;
  probe: ProbeBuffers;
  voxelizer: Voxelizer;
  /** The yard as the asset describes it, and placed on the current ground (src/volume/terrain.ts). */
  yard: YardScene;
  placed: YardScene;
  /** Probes and diagnostics (src/volume/tool.ts). */
  instruments: Instruments;
}

/** Highlight headroom assumed on an HDR display (× SDR white); WebGPU does not report it. */
const HDR_HEADROOM = 3;

/** The yard asset, fetched once per page (a device loss rebuilds from the same scene). */
let yardScene: Promise<YardScene> | null = null;
function yardOnce(): Promise<YardScene> {
  yardScene ??= loadYard(new URL(YARD_ASSET, document.baseURI).href);
  return yardScene;
}

async function buildVolumeGpu(device: GPUDevice, format: GPUTextureFormat, params: VolumeParams): Promise<VolumeGpu> {
  const yard = await yardOnce();
  for (const w of yard.warnings) console.warn(`[yard asset] ${w}`);
  const ground = volumeGround(params.terrain, params.terrainRise, gridById(params.gridId));
  const placed = placeYard(yard, ground);
  const spec = voxelizeModule();
  const voxelizer = await createVoxelizer(device, placed.colliders, await compileShaderModule(device, spec.name, spec.parts));
  const fields = createVolumeFields(device, params, yardCrowns(placed), ground);
  fields.setMask(device.queue, await voxelizer.run(fields.solid, fields.grid, spacing(fields.grid), params.solidObstacles, voxelGround(fields)));
  const instruments = await createVolumeInstruments(device);
  instruments.allocate(fields);
  const sim = await createVolumeSim(device, fields, () => instruments.budget);
  instruments.setFields(fields, sim.params);
  const renderer = await createYardRenderer(device, format, placed);
  const probe = createProbeBuffers(device, fields, params.maxDroplets);
  return { device, fields, sim, renderer, probe, voxelizer, yard, placed, instruments };
}

/** The ground the voxelizer adds to the mask (none on flat ground). */
export const voxelGround = (f: VolumeFields): VoxelGround | null =>
  (f.ground.flat ? null : { heights: f.groundHeights });

/** The yard trees' crowns, as leaf area for the canopy terms. */
const yardCrowns = (yard: YardScene): VolCrown[] =>
  yard.trees.map((t) => ({ centre: t.crown, radius: t.crownRadius }));

function destroyVolumeGpu(r: VolumeGpu): void {
  r.fields.destroy();
  r.probe.destroy();
  r.renderer.destroy();
  r.voxelizer.destroy();
  r.instruments.destroy();
}

function main(): void {
  const harness = new URLSearchParams(location.search).has('harness');
  initViewPrefs(harness);
  registerOffline(harness);
  const params = defaultVolumeParams();
  const camera = new YardCamera();
  const canvas = $canvas('c');

  const app: GpuApp<VolumeGpu> = new GpuApp<VolumeGpu>({
    label: 'wind_manager volume',
    canvas,
    container: canvasParent(canvas),
    offscreen: harness ? { width: 960, height: 600 } : null,
    hdr: true,
    // Grids, droplet pool and render quality per GPU (src/volume/tiers.ts).
    // Core devices only: the yard renderer reads depth textures in compute.
    tiers: { page: 'volume', needs: volumeNeeds, apply: applyTier, features: [PACKED_COLOR_FEATURE] },
    // GPU time of the solver substeps and of each renderer stage: the numbers
    // to read for "60 fps at the budget" on real hardware (frame ms alone
    // includes vsync waits). The panel draws them against 16.7 ms.
    spans: ['solver', ...YARD_SPANS],
    pixelSpans: YARD_PIXEL_SPANS,
    build: (gpu, format) => buildVolumeGpu(gpu.device, format, params),
    destroy: destroyVolumeGpu,
    onReady: (r) => {
      // A new device starts from t = 0 with the current parameters.
      probe = null;
      tool.bind(r);
      camera.standOnGround();
      reset();
      renderBufferTable();
      syncUi();
      syncTierMenu();
      loopControls.sync();
    },
    sim: {
      // The solver waits while solids are re-voxelized.
      state: () => (params.paused ? 'paused' : solidsJob ? 'held' : 'running'),
      frameSeconds,
      record: stepFrame,
      span: 'solver',
      prepareBenchmark: (r) => r.fields.fillDrops(r.device.queue, params),
    },
    frame: drawFrame,
    // A resized canvas would break the video.
    holdRenderScale: () => tool.recording(),
    afterSubmit: (r) => tool.afterSubmit(r),
    afterFrame: afterFrame,
    onState: onAppState,
    onGpuError: (_kind, message) => {
      window.__wmVolumeError = message;
      return 'stop';
    },
  });
  const showPanel = bindGpuStatusPanel($('gpu-error'), app);
  const syncTierMenu = bindTierMenu($select('tier-select'), $('tier-status'), app, 'volume');
  const loopControls = bindLoopControls(
    { speed: $select('sim-speed'), step: $button('sim-step'), scale: $select('render-scale') }, app, pause,
  );

  /** The device's tier: pool, parcel scale, grid and the grids the menu offers. */
  function applyTier(tier: Tier): void {
    applyVolumeTier(params, tier);
    gridSel.innerHTML = '';
    for (const g of tierGrids(tier)) gridSel.add(new Option(g.label, g.id));
  }

  function onAppState(state: GpuAppState, message: string): void {
    showPanel(state, message);
    if (state === 'failed') {
      window.__wmVolumeError = message;
      $('hud').textContent = 'unavailable';
    } else if (state === 'recovering') {
      $('hud').textContent = 'recovering GPU…';
    } else if (state === 'idle' && harness) {
      $('hud').textContent = 'harness';
    }
  }

  function reset(): void {
    app.resources?.sim.reset(params);
    app.resources?.renderer.reset();
    tool.reset(app.resources);
  }

  const tool: VolumeTool = setupVolumeTool(app, canvas, params, { reset, onAmbient: () => syncUi() });

  // --- Solids: the glTF colliders voxelized on the GPU ---------------------------------

  /** Pending re-voxelization; the solver does not step until the new mask's pressure graphs are in. */
  let solidsJob: Promise<void> | null = null;

  /** Voxelize the yard into the current grid (`params.solidObstacles` off: an empty mask). */
  function applySolids(): Promise<void> {
    const r = app.resources;
    if (!r) return Promise.resolve();
    const f = r.fields;
    const job = r.voxelizer.run(f.solid, f.grid, spacing(f.grid), params.solidObstacles, voxelGround(f)).then((mask) => {
      if (app.resources === r && r.fields === f) f.setMask(r.device.queue, mask);
    });
    solidsJob = job;
    const done = () => { if (solidsJob === job) solidsJob = null; };
    job.then(done, (e: unknown) => {
      done();
      if (app.resources === r) console.warn('voxelize failed', e);
    });
    return job;
  }

  // Walking collides with the voxelized solids; it stands on the drawn ground
  // (the terrain's cells are what the surface approximates, not walls).
  camera.blocked = (x, y, z) => {
    const f = app.resources?.fields;
    if (!f) return false;
    const g = f.grid;
    const [hx, hy, hz] = spacing(g);
    const i = Math.floor(x / hx), j = Math.floor(y / hy), k = Math.floor(z / hz);
    if (i < 0 || j < 0 || k < 0 || i >= g.nx || j >= g.ny || k >= g.nz) return false;
    const m = f.mask[(k * g.ny + j) * g.nx + i]!;
    return m !== 0 && !isGroundMask(m);
  };
  camera.ground = (x, z) => {
    const f = app.resources?.fields;
    return f ? groundAt(f.ground, x, z) : 0;
  };

  /** True when the buffers were built for another grid or ground than `params` asks for. */
  const worldChanged = (f: VolumeFields): boolean =>
    f.grid.id !== params.gridId
    || f.ground.kind !== volumeGround(params.terrain, params.terrainRise, f.grid).kind
    || f.ground.rise !== volumeGround(params.terrain, params.terrainRise, f.grid).rise;

  /**
   * Reallocate the grid buffers for `params.gridId` and place the yard on
   * `params.terrain`; false (and nothing changed) if they do not fit.
   */
  function rebuildGrid(): boolean {
    const r = app.resources;
    if (!r) return true; // the next build uses the new grid
    const grid = gridById(params.gridId);
    const table = volumeBufferTable(grid, params.maxDroplets);
    const problem = checkVolumeBuffers(table, r.device.limits);
    if (problem) {
      alert(`${problem.row.name} needs ${formatBytes(problem.row.bytes)}; this device allows ${formatBytes(problem.available)} (${problem.limit}).`);
      return false;
    }
    const ground = volumeGround(params.terrain, params.terrainRise, grid);
    r.placed = placeYard(r.yard, ground);
    r.voxelizer.setColliders(r.placed.colliders);
    r.renderer.setYard(r.placed);
    r.fields.destroy();
    r.probe.destroy();
    r.fields = createVolumeFields(r.device, params, yardCrowns(r.placed), ground);
    camera.standOnGround();
    r.probe = createProbeBuffers(r.device, r.fields, params.maxDroplets);
    r.instruments.setFields(r.fields, r.sim.params);
    r.sim.setFields(r.fields);
    void applySolids();
    reset();
    renderBufferTable();
    return true;
  }

  // --- Frame ----------------------------------------------------------------

  let probe: VolumeProbe | null = null;
  let probeBusy = false;
  let lastProbe = 0;

  /** Harness only: step the scene over the frozen wind while the solver is paused. */
  let animateScene = false;

  /** Sim time of one simulation frame (s). */
  function frameSeconds(): number {
    return params.substeps * params.dt;
  }

  function stepFrame(r: VolumeGpu, s: StepContext): void {
    r.sim.step(params, s.enc, s.timing);
    // Startup benchmark frames (GpuApp) do not measure; the run resets after them.
    if (!s.benchmark) tool.record(r, s.enc);
  }

  /** The scene animates by the sim time that passed since the last displayed frame (none while paused). */
  function drawFrame(r: VolumeGpu, f: FrameContext): void {
    camera.update(pollInput(), f.dt);
    const steps = animateScene && !solidsJob ? 1 : f.steps;
    r.renderer.draw({
      enc: f.enc, target: f.view, width: f.width, height: f.height, fields: r.fields, params, camera,
      dt: steps * frameSeconds(), headroom: headroom(),
      timing: (span) => f.timing(span),
    });
  }

  /** Extended-range canvas on an HDR display: highlights may rise to HDR_HEADROOM × SDR white. */
  function headroom(): number {
    return app.extendedRange && matchMedia('(dynamic-range: high)').matches ? HDR_HEADROOM : 1;
  }

  function afterFrame(r: VolumeGpu): void {
    tool.afterFrame();
    const now = performance.now();
    if (!probeBusy && now - lastProbe > 1000 && !params.paused) {
      probeBusy = true;
      lastProbe = now;
      probeVolume(r.device, r.probe, r.fields, r.renderer.state, params, r.sim.time)
        .then((p) => { if (app.resources === r) probe = p; })
        // A probe in flight when the device is lost fails; only report live ones.
        .catch((e: unknown) => { if (app.resources === r) console.warn('probe failed', e); })
        .finally(() => { probeBusy = false; });
    }
    renderHud(r);
    renderBudget(app.profiler);
  }

  /** GPU budget bars: each span's GPU ms against the 16.7 ms of a 60 fps frame. */
  function renderBudget(profiler: GpuProfiler | null): void {
    const el = $('budget');
    if (!profiler) {
      el.innerHTML = '<div class="hint">This adapter has no <code>timestamp-query</code>; only wall-clock fps is available.</div>';
      return;
    }
    const t = profiler.latest;
    if (!t) return;
    const budget = 1000 / 60;
    const spans = ['solver', ...YARD_SPANS].filter((s) => t[s] !== undefined);
    const total = spans.reduce((sum, s) => sum + t[s]!, 0);
    const bar = (label: string, ms: number, cls = '') =>
      `<div class="budget-row${cls}"><span>${label}</span><span class="budget-bar"><i style="width:${Math.min(100, (ms / budget) * 100).toFixed(1)}%"></i></span><span class="num">${ms.toFixed(2)} ms</span></div>`;
    el.innerHTML = spans.map((s) => bar(s, t[s]!)).join('') +
      bar('total GPU', total, total > budget ? ' over' : ' total') +
      `<div class="hint">${total <= budget ? 'within' : 'over'} the 16.7 ms budget of 60 fps · ${app.extendedRange ? 'HDR canvas' : 'SDR canvas'}</div>`;
  }

  function renderHud(r: VolumeGpu): void {
    const g = r.fields.grid;
    const { fps, frameMs } = app.stats;
    const lines = [
      `${fps.toFixed(0)} fps · ${frameMs.toFixed(1)} ms/frame · t = ${r.sim.time.toFixed(1)} s · ${describeSpeed(app.clock, params.paused)}`,
      `grid ${g.nx}×${g.ny}×${g.nz} · ${r.fields.solidCells.toLocaleString()} solid cells${solidsJob ? ' (voxelizing…)' : ''} · latent ${params.latentOn ? 'ON' : 'OFF'} · ${params.pressureCycles} V-cycles`,
      `${camera.mode === 'walk' ? `first person at (${camera.walkPos[0].toFixed(1)}, ${camera.walkPos[2].toFixed(1)}) m` : 'orbit'} · ${params.quality} quality · ${describeRenderScale(app)} · ${app.extendedRange ? `HDR ×${headroom()}` : 'SDR'}`,
      `GPU: ${formatSpanTimes(app.profiler)}${app.generation > 1 ? ` · device #${app.generation}` : ''}`,
    ];
    if (probe) {
      const p = probe;
      lines.push(
        `ground front +x ${p.front.px.toFixed(1)} m · +z ${p.front.pz.toFixed(1)} m · −x ${p.front.mx.toFixed(1)} · −z ${p.front.mz.toFixed(1)}`,
        `cooling at hose ${p.coolingAtSource.toFixed(2)} K · min T ${p.minT.toFixed(2)} °C`,
        `hero tree, outward from the hose: ground wind ${p.tree.ground.toFixed(2)} m/s · crown sway ${(p.tree.sway * 100).toFixed(1)} cm`,
        `max |u| ${p.maxSpeed.toFixed(2)} m/s · max div ${p.maxDivergence.toExponential(1)} /s · drops ${p.liveDrops.toLocaleString()}`,
      );
      if (!p.finite) lines.push('<span class="bad">NaN in fields</span>');
    }
    $('hud').innerHTML = lines.join('<br>');
  }

  // --- Camera input -----------------------------------------------------------
  // Orbit: drag orbits, right/shift-drag pans, wheel zooms. First person:
  // click to lock the pointer (mouse looks, Esc releases), WASD / arrows walk,
  // Shift runs, Q/E turn, R/F look up/down. A standard-mapping gamepad does
  // the same in either mode (sticks move and look, triggers zoom).

  const keys = new Set<string>();
  window.addEventListener('keydown', (e) => {
    if (isFormControl(e.target)) return;
    keys.add(e.key.toLowerCase());
    if (camera.mode === 'walk' && document.pointerLockElement === canvas && e.key.startsWith('Arrow')) e.preventDefault();
  });
  window.addEventListener('keyup', (e) => keys.delete(e.key.toLowerCase()));
  window.addEventListener('blur', () => keys.clear());

  function pollInput(): CameraInput {
    let input = keyboardInput(keys);
    for (const pad of navigator.getGamepads?.() ?? []) {
      if (pad?.connected && pad.mapping === 'standard') input = combineInputs(input, gamepadInput(pad.axes, pad.buttons));
    }
    return input;
  }

  const locked = () => document.pointerLockElement === canvas;
  canvas.addEventListener('click', () => {
    if (camera.mode === 'walk' && !locked()) {
      // Not every browser returns a promise; either may reject outside a user gesture.
      try {
        void Promise.resolve(canvas.requestPointerLock()).catch(() => undefined);
      } catch { /* pointer lock unavailable: drag to look instead */ }
    }
  });
  document.addEventListener('pointerlockchange', () => {
    canvas.style.cursor = locked() ? 'none' : '';
  });
  canvas.addEventListener('mousemove', (e) => {
    if (locked()) camera.look(e.movementX, e.movementY);
  });

  // Touch: one finger orbits (first person: looks), two fingers pinch to
  // zoom (walk forward / back) and drag together to pan, a double tap moves
  // the selected source like a double-click.
  const gestures = new PointerGestures();
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('pointerdown', (e) => {
    if (locked()) return;
    try {
      canvas.setPointerCapture(e.pointerId);
    } catch { /* the pointer is already gone (or synthetic): track it without capture */ }
    gestures.down(e.pointerId, e.clientX, e.clientY, e.timeStamp, e.button === 2 || e.shiftKey);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (locked()) return;
    const step = gestures.move(e.pointerId, e.clientX, e.clientY);
    if (!step) return;
    if (step.kind === 'rotate') camera.rotate(step.dx, step.dy);
    else if (step.kind === 'pan') camera.pan(step.dx, step.dy);
    else {
      if (camera.mode === 'walk') camera.move(step.dy * 0.02, -step.dx * 0.02);
      else camera.pan(step.dx, step.dy);
      if (step.zoom) camera.zoom(step.zoom);
    }
  });
  const lift = (e: PointerEvent) => {
    const tap = gestures.up(e.pointerId, e.timeStamp, e.type === 'pointercancel');
    if (tap === 'double-tap' && e.pointerType !== 'mouse') moveSourceTo(e.clientX, e.clientY);
  };
  canvas.addEventListener('pointerup', lift);
  canvas.addEventListener('pointercancel', lift);
  window.addEventListener('blur', () => gestures.reset());
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    camera.zoom(e.deltaY);
  }, { passive: false });
  canvas.addEventListener('dblclick', (e) => moveSourceTo(e.clientX, e.clientY));

  /** Put the selected source where the ray through (clientX, clientY) meets the ground. */
  function moveSourceTo(clientX: number, clientY: number): void {
    const vp = viewports(params, canvas.width, canvas.height).yard;
    const em = params.emitters[selected];
    if (!vp || !em) return;
    const rect = canvas.getBoundingClientRect();
    const px = ((clientX - rect.left) / rect.width) * canvas.width;
    const py = ((clientY - rect.top) / rect.height) * canvas.height;
    if (px < vp[0] || py < vp[1] || px > vp[0] + vp[2] || py > vp[1] + vp[3]) return;
    const ndcX = ((px - vp[0]) / vp[2]) * 2 - 1;
    const ndcY = 1 - ((py - vp[1]) / vp[3]) * 2;
    const ray = camera.ray(ndcX, ndcY, vp[2] / vp[3]);
    const hit = camera.groundHit(ray);
    if (!hit) return;
    em.x = hit[0];
    em.z = hit[2];
    clampVolumeEmitter(em);
    params.sideZ = em.z;
    syncUi();
  }

  // --- Panel ------------------------------------------------------------------

  let selected = 0;
  const presetSel = $select('preset');
  for (const pr of VOLUME_PRESETS) presetSel.add(new Option(pr.label, pr.id));
  const gridSel = $select('grid');
  for (const g of tierGrids(params.tier)) gridSel.add(new Option(g.label, g.id));

  function applyPreset(id: string): void {
    VOLUME_PRESETS.find((p) => p.id === id)?.apply(params);
    selected = 0;
    // A preset on other ground re-places the yard (rebuildGrid resets).
    const f = app.resources?.fields;
    if (!f || !worldChanged(f) || !rebuildGrid()) reset();
    syncUi();
  }

  const terrainSel = $select('terrain');
  for (const k of TERRAIN_KINDS) terrainSel.add(new Option(TERRAIN_LABEL[k], k));
  /** Re-place the yard on the selected ground (re-voxelize, restart). */
  function changeTerrain(): void {
    const f = app.resources?.fields;
    if (f && worldChanged(f)) rebuildGrid();
  }

  const isGridId = (v: string): v is string => tierGrids(params.tier).some((g) => g.id === v);

  const bindCheck = (id: string, get: () => boolean, set: (v: boolean) => void) => {
    const el = $input(id);
    el.addEventListener('change', () => { set(el.checked); syncUi(); });
    return () => { el.checked = get(); };
  };
  const bindRange = (id: string, get: () => number, set: (v: number) => void, fmt: (v: number) => string) => {
    const el = $input(id);
    el.addEventListener('input', () => { set(Number(el.value)); syncUi(); });
    return () => { el.value = String(get()); $(`${id}-v`).textContent = fmt(get()); };
  };
  const bindSelect = <T extends string>(
    id: string, accepts: (v: string) => v is T, get: () => T, set: (v: T) => void,
  ) => {
    const el = $select(id);
    el.addEventListener('change', () => {
      if (accepts(el.value)) set(el.value);
      syncUi();
    });
    return () => { el.value = get(); };
  };

  const syncers = [
    bindCheck('latent', () => params.latentOn, (v) => { params.latentOn = v; }),
    bindCheck('solids', () => params.solidObstacles, (v) => {
      params.solidObstacles = v;
      void applySolids();
    }),
    bindRange(physicsRange($input('tamb'), 'tAmb').id, () => params.tAmb,
      (v) => { params.tAmb = v; }, (v) => formatPhysics('tAmb', v)),
    bindRange(physicsRange($input('rh'), 'rhAmb').id, () => params.rhAmb,
      (v) => { params.rhAmb = v; }, (v) => formatPhysics('rhAmb', v)),
    bindRange(physicsRange($input('wind-speed'), 'windSpeed').id, () => params.windSpeed,
      (v) => { params.windSpeed = v; }, (v) => formatPhysics('windSpeed', v)),
    bindRange(physicsRange($input('wind-from'), 'windFromDeg').id, () => params.windFromDeg,
      (v) => { params.windFromDeg = v; }, (v) => formatPhysics('windFromDeg', v)),
    bindSelect('grid', isGridId, () => params.gridId, (v) => {
      const prev = params.gridId;
      params.gridId = v;
      if (!rebuildGrid()) params.gridId = prev;
    }),
    bindSelect('terrain', isTerrainKind, () => params.terrain, (v) => {
      params.terrain = v;
      changeTerrain();
    }),
    bindRange('terrain-rise', () => params.terrainRise, (v) => {
      params.terrainRise = v;
      changeTerrain();
    }, (v) => `${v.toFixed(2)} m`),
    () => { $input('terrain-rise').disabled = params.terrain === 'flat'; },
    bindSelect('view-mode', isViewMode, () => params.viewMode, (v) => { params.viewMode = v; }),
    bindSelect('camera-mode', isCameraMode, () => camera.mode, (v) => {
      camera.mode = v;
      params.cameraMode = v;
      if (v !== 'walk' && locked()) document.exitPointerLock();
    }),
    bindCheck('show-volume', () => params.showVolume, (v) => { params.showVolume = v; }),
    bindCheck('show-thermal', () => params.showThermal, (v) => { params.showThermal = v; }),
    bindRange('contrast', () => params.volumeContrast, (v) => { params.volumeContrast = v; }, (v) => `${v}`),
    bindCheck('show-drops', () => params.showDroplets, (v) => { params.showDroplets = v; }),
    bindCheck('show-grass', () => params.showGrass, (v) => { params.showGrass = v; }),
    bindCheck('show-leaves', () => params.showLeaves, (v) => { params.showLeaves = v; }),
    bindCheck('show-tracers', () => params.showTracers, (v) => { params.showTracers = v; }),
    bindCheck('show-dust', () => params.showDust, (v) => { params.showDust = v; }),
    bindRange('dust-threshold', () => params.dustThreshold, (v) => { params.dustThreshold = v; }, (v) => `${v.toFixed(2)} m/s`),
    bindSelect('quality', isQuality, () => params.quality, (v) => { params.quality = v; }),
    bindRange('sun-elev', () => params.sunElevationDeg, (v) => { params.sunElevationDeg = v; }, (v) => `${v.toFixed(0)}°`),
    bindRange('sun-azim', () => params.sunAzimuthDeg, (v) => { params.sunAzimuthDeg = v; }, (v) => `${v.toFixed(0)}°`),
    bindRange('exposure', () => params.exposureEv, (v) => { params.exposureEv = v; }, (v) => `${v >= 0 ? '+' : ''}${v.toFixed(1)} EV`),
    bindSelect('tonemap', isTonemapper, () => params.tonemap, (v) => { params.tonemap = v; }),
    bindRange('bloom', () => params.bloom, (v) => { params.bloom = v; }, (v) => v.toFixed(2)),
    bindRange('mist-gain', () => params.mistGain, (v) => { params.mistGain = v; }, (v) => `×${v.toFixed(1)}`),
    bindRange('haze-gain', () => params.hazeGain, (v) => { params.hazeGain = v; }, (v) => `×${v.toFixed(1)}`),
    bindRange('side-z', () => params.sideZ, (v) => { params.sideZ = v; }, (v) => v.toFixed(2)),
    bindSelect('side-field', isSideField, () => params.sideField, (v) => { params.sideField = v; }),
    // Canopy and sun changes reach the GPU at the next frame (VolumeFields.sync).
    buildPhysicsExtras($('extended-physics'), params, 'volume'),
  ];

  $('load-preset').addEventListener('click', () => applyPreset(presetSel.value));
  $('reset').addEventListener('click', reset);
  $('pause').addEventListener('click', () => {
    params.paused = !params.paused;
    $('pause').textContent = params.paused ? 'Resume' : 'Pause';
  });
  function pause(): void {
    params.paused = true;
    $('pause').textContent = 'Resume';
  }
  labelSliders();
  bindViewPrefControls(
    findById('palette-select', HTMLSelectElement),
    findById('reduce-motion', HTMLInputElement),
    (reduce) => { if (reduce) pause(); },
  );
  if (viewPrefs.reduceMotion && !harness) pause();
  $('add-water').addEventListener('click', () => addEmitter(waterEmitter(camera.target[0], camera.target[2])));
  $('add-air').addEventListener('click', () => addEmitter(airEmitter(camera.target[0], camera.target[2])));
  $('remove-emitter').addEventListener('click', () => {
    if (params.emitters.length === 0) return;
    params.emitters.splice(selected, 1);
    selected = Math.max(0, Math.min(selected, params.emitters.length - 1));
    syncUi();
  });
  const emitterSel = $select('emitter-select');
  emitterSel.addEventListener('change', () => {
    selected = Number(emitterSel.value);
    syncUi();
  });

  function addEmitter(em: VolumeEmitter): void {
    if (params.emitters.length >= MAX_EMITTERS) return;
    clampVolumeEmitter(em);
    params.emitters.push(em);
    selected = params.emitters.length - 1;
    syncUi();
  }

  const EMITTER_FIELDS: [NumericEmitterKey, string, number, number, number][] = [
    ['x', 'x (m)', 0, 32, 0.1], ['z', 'z (m)', 0, 16, 0.1], ['y', 'height (m)', 0.1, 7, 0.05],
    ['size', 'nozzle radius (m)', 0.02, 1.5, 0.02], ['angleDeg', 'tilt from vertical (°)', 0, 180, 1],
    ['azimuthDeg', 'azimuth (°, 0 = +x)', -180, 180, 1], ['spreadDeg', 'cone half-angle (°)', 0, 60, 1],
    ['speed', 'speed (m/s)', 0, 30, 0.5], ['rate', 'parcels or impulses (/s)', 0, 150000, 1000],
    ['dropsPerParcel', 'drops per parcel', 1, 500, 1],
    ['rMinUm', 'smallest drop (µm)', 5, 2000, 5], ['rMaxUm', 'largest drop (µm)', 5, 2000, 5],
  ];
  function renderEmitterFields(): void {
    const sel = $select('emitter-select');
    sel.innerHTML = '';
    params.emitters.forEach((em, i) => sel.add(new Option(`${i + 1}: ${em.type === 'water' ? 'hose' : 'fan'}`, String(i))));
    sel.value = String(selected);
    const host = $('emitter-fields');
    host.innerHTML = '';
    const em = params.emitters[selected];
    if (!em) return;
    if (em.type === 'water') {
      host.append(createEl('div', {
        className: 'hint',
        textContent: `Water flow ≈ ${waterFlowGs(em).toFixed(0)} g/s (${(waterFlowGs(em) * 0.06).toFixed(1)} L/min)`,
      }));
    }
    if (em.type === 'water') renderDropSizeFields(host, em);
    for (const [key, label, min, max, step] of EMITTER_FIELDS) {
      if (em.type === 'air' && (key === 'dropsPerParcel' || key === 'rMinUm' || key === 'rMaxUm')) continue;
      const row = createEl('label', { className: 'row', textContent: label });
      const input = createEl('input', {
        type: 'number', min: String(min), max: String(max), step: String(step),
        value: em[key].toFixed(step < 1 ? 2 : 0),
      });
      input.addEventListener('change', () => {
        em[key] = Number(input.value);
        clampVolumeEmitter(em);
        if (key === 'z') params.sideZ = em.z;
        syncUi();
      });
      row.append(input);
      host.append(row);
    }
  }

  /** Drop-size distribution of a hose: kind, then its scale and shape (src/physics/dropsize.ts). */
  function renderDropSizeFields(host: HTMLElement, em: VolumeEmitter): void {
    const row = createEl('label', { className: 'row', textContent: 'drop sizes ' });
    const sel = createEl('select');
    for (const d of DROP_SIZE_DISTS) sel.add(new Option(DIST_LABEL[d], d));
    sel.value = em.dist;
    sel.addEventListener('change', () => {
      if (isDropSizeDist(sel.value)) em.dist = sel.value;
      clampDropSize(em);
      syncUi();
    });
    row.append(sel);
    host.append(row);
    if (em.dist === 'loguniform') return;
    const rr = em.dist === 'rosin-rammler';
    const fields: [('dScaleUm' | 'dShape'), string, number][] = [
      ['dScaleUm', rr ? 'characteristic radius X (µm)' : 'median radius (µm)', 5],
      ['dShape', rr ? 'spread n' : 'spread σ_g', 0.05],
    ];
    for (const [key, label, step] of fields) {
      const r = createEl('label', { className: 'row', textContent: label });
      const input = createEl('input', { type: 'number', step: String(step), value: em[key].toFixed(step < 1 ? 2 : 0) });
      input.addEventListener('change', () => {
        em[key] = Number(input.value);
        clampDropSize(em);
        syncUi();
      });
      r.append(input);
      host.append(r);
    }
    host.append(createEl('div', {
      className: 'hint',
      textContent: `Sauter mean radius r₃₂ ≈ ${(sauterRadius(em) * 1e6).toFixed(0)} µm`,
    }));
  }

  function renderBufferTable(): void {
    const r = app.resources;
    if (!r) return;
    const rows = volumeBufferTable(r.fields.grid, params.maxDroplets);
    const lim = r.device.limits.maxStorageBufferBindingSize;
    $('buffer-table').innerHTML = `<table>${rows.map((row) =>
      `<tr><td>${row.name}</td><td class="num${row.bytes > lim ? ' bad' : ''}">${formatBytes(row.bytes)}</td></tr>`).join('')}
      <tr><td>maxStorageBufferBindingSize</td><td class="num">${formatBytes(lim)}</td></tr></table>`;
  }

  function syncUi(): void {
    for (const s of syncers) s();
    renderEmitterFields();
  }
  syncUi();

  // Not `beforeunload`, which also fires for navigations that then do not
  // happen; a persisted page may come back from the back/forward cache.
  window.addEventListener('pagehide', (e) => { if (!e.persisted) app.dispose(); });
  if (harness) {
    installVolumeHarness(app, params, camera, {
      applyPreset, reset, rebuildGrid, applySolids, solidsPending: () => solidsJob,
      animateScene: (on) => { animateScene = on; },
      tool: tool.harness,
    });
  }
  void app.start();
}

main();

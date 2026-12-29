import { GpuApp, type FrameContext, type GpuAppState, type StepContext } from '../gpu/app';
import { bindLoopControls, describeRenderScale, describeSpeed } from '../gpu/loopControls';
import { formatSpanTimes, type GpuProfiler } from '../gpu/profiler';
import { bindGpuStatusPanel } from '../gpu/statusPanel';
import { compileShaderModule } from '../gpu/shader';
import { voxelizeModule } from '../shaders/modules';
import { YardCamera } from './camera';
import { bindCameraInput } from './input';
import { setupVolumePanel } from './panel';
import { registerOffline } from '../pwa';
import { bindViewPrefControls, initViewPrefs, labelSliders, viewPrefs } from '../ui/viewPrefs';
import { createVolumeFields, type VolumeFields } from './fields';
import type { VolCrown } from './cellData';
import { checkVolumeBuffers, formatBytes, gridById, spacing, volumeBufferTable } from './grid';
import { applyVolumeTier, volumeNeeds } from './tiers';
import { bindTierMenu } from '../gpu/tierMenu';
import type { Tier } from '../gpu/tiers';
import { defaultVolumeParams, heroTree, type VolumeParams } from './params';
import { createProbeBuffers, probeVolume, type ProbeBuffers, type ProbeTree, type VolumeProbe } from './probe';
import { YARD_PIXEL_SPANS, YARD_SPANS, createYardRenderer, type YardRenderer } from './scene';
import { PACKED_COLOR_FEATURE } from './scenePipelines';
import { createVoxelizer, type VoxelGround, type Voxelizer } from './voxelize';
import { groundAt, isGroundMask, placeYard, volumeGround } from './terrain';
import { YARD_ASSET, loadYard, type YardScene } from './yardScene';
import { ModelStore } from './models';
import { missingKey, sceneProblem, sceneYard } from './sceneYard';
import { setupYardEditor } from './yardEditor';
import type { Scene } from '../scene/objects';
import type { VolumeGrid } from './grid';
import { createVolumeSim, type VolumeSim } from './step';
import { installVolumeHarness } from './harness';
import type { Instruments } from '../instruments/gpu';
import { $, $button, $canvas, $select, findById } from '../ui/dom';
import { createVolumeInstruments, setupVolumeTool, type VolumeTool } from './tool';
import { setupYardShare } from './share';
import { createReadout, type Readout } from '../instruments/readout';
import { VOLUME_VARIANT } from '../solver/variant';
import { setupYardScales } from './scaleUi';
import { setupYardReadout } from './readout';

/**
 * Yard volume app (volume.html). One canvas (extended-range `rgba16float`
 * where the browser supports it): solver substeps per simulation frame, the
 * yard renderer (src/volume/scene.ts) per displayed frame. The yard itself is
 * a glTF asset (public/models/yard.glb), or the meshes of an edited scene
 * (src/volume/sceneYard.ts), whose solid nodes the GPU voxelizes into the
 * solver's mask (src/volume/voxelize.ts) at start, on a grid change, when the
 * scene is edited and when solids are toggled; no step runs in between. Parameters, camera and UI live for the page's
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
  /** The yard as the asset describes it: the default scene. */
  asset: YardScene;
  /** The yard placed on the current ground (src/volume/terrain.ts), and the scene and missing models it was made with. */
  placed: YardScene;
  placedFor: PlacedFor;
  /** Probes and diagnostics (src/volume/tool.ts). */
  instruments: Instruments;
  /** The side view's hover / tap readout (src/volume/readout.ts). */
  readout: Readout;
}

export interface PlacedFor { scene: Scene | null; missing: string }

/** Highlight headroom assumed on an HDR display (× SDR white); WebGPU does not report it. */
const HDR_HEADROOM = 3;

/** The yard asset, fetched once per page (a device loss rebuilds from the same scene). */
let yardScene: Promise<YardScene> | null = null;
function yardOnce(): Promise<YardScene> {
  yardScene ??= loadYard(new URL(YARD_ASSET, document.baseURI).href);
  return yardScene;
}

/** Imported models, for the page's lifetime. */
const models = new ModelStore();

/** The yard `scene` describes, on flat ground, for `grid`. */
export const yardOf = (scene: Scene | null, asset: YardScene, grid: VolumeGrid): YardScene =>
  (scene ? sceneYard(scene, spacing(grid), models) : asset);

const placedFor = (p: VolumeParams): PlacedFor => ({ scene: p.scene, missing: missingKey(p.scene, models) });

/** The tree the probe watches: the hero tree, or the tallest one of an edited scene. */
export function probeTree(p: VolumeParams, placed: YardScene): ProbeTree | null {
  if (!p.scene) return heroTree();
  let best = -1;
  const tall = (i: number) => placed.trees[i]!.height * placed.trees[i]!.depth;
  placed.trees.forEach((_, i) => { if (best < 0 || tall(i) > tall(best)) best = i; });
  const crown = placed.trees[best]?.crown;
  return crown ? { x: crown[0], z: crown[2], index: best } : null;
}

async function buildVolumeGpu(device: GPUDevice, format: GPUTextureFormat, params: VolumeParams): Promise<VolumeGpu> {
  const asset = await yardOnce();
  for (const w of asset.warnings) console.warn(`[yard asset] ${w}`);
  const ground = volumeGround(params.terrain, params.terrainRise, gridById(params.gridId));
  const made = placedFor(params);
  const placed = placeYard(yardOf(params.scene, asset, gridById(params.gridId)), ground);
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
  const readout = await createReadout(device, VOLUME_VARIANT, 'volume');
  readout.bind(sim.params);
  return { device, fields, sim, renderer, probe, voxelizer, asset, placed, placedFor: made, instruments, readout };
}

/** The ground the voxelizer adds to the mask (none on flat ground). */
export const voxelGround = (f: VolumeFields): VoxelGround | null =>
  (f.ground.flat ? null : { heights: f.groundHeights });

/** The yard trees' crowns, as leaf area for the canopy terms. */
const yardCrowns = (yard: YardScene): VolCrown[] =>
  yard.trees.map((t) => ({ centre: t.crown, radius: t.crownRadius }));

function destroyVolumeGpu(r: VolumeGpu): void {
  r.sim.destroy();
  r.fields.destroy();
  r.probe.destroy();
  r.renderer.destroy();
  r.voxelizer.destroy();
  r.instruments.destroy();
  r.readout.destroy();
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
      scales.bind(r.renderer);
      readout.bind(r);
      camera.standOnGround();
      // A share link's setup and camera replace the defaults (and restart the run).
      if (!share.startFromLink()) reset();
      panel.renderBufferTable();
      panel.syncUi();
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
    afterSubmit,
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
    panel.setTier(tier);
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
    // A new run finds its own extents.
    scales.store.auto.clear();
    app.resources?.sim.reset(params);
    app.resources?.renderer.reset();
    tool.reset(app.resources);
    share.restart();
  }

  const scales = setupYardScales(params, {
    legendHost: $('legend'),
    controlHost: $('scale-range'),
    changed: () => scales.sync(),
  });
  const readout = setupYardReadout(params, () => app.resources, {
    canvas, wrap: canvasParent(canvas), panel: $('readout'), toggle: $button('read-toggle'),
  });
  const tool: VolumeTool = setupVolumeTool(app, canvas, params, {
    reset, onAmbient: () => panel.syncUi(), legends: scales.legends,
  });

  // --- Solids: the glTF colliders voxelized on the GPU ---------------------------------

  /** Pending re-voxelization; the solver does not step until the new mask's pressure graphs are in. */
  let solidsJob: Promise<void> | null = null;

  /** What the last voxelization was started for. */
  let voxelized: { fields: VolumeFields; scene: Scene | null; missing: string; solid: boolean; failed?: boolean } | null = null;

  /** Put the scene of `params` on screen: its meshes, trees and colliders, on the current ground. */
  function placeScene(r: VolumeGpu, again = false): void {
    const next = placedFor(params);
    if (!again && r.placedFor.scene === next.scene && r.placedFor.missing === next.missing) return;
    r.placedFor = next;
    r.placed = placeYard(yardOf(params.scene, r.asset, r.fields.grid), r.fields.ground);
    r.voxelizer.setColliders(r.placed.colliders);
    r.renderer.setYard(r.placed);
    r.fields.setCrowns(yardCrowns(r.placed));
  }

  /** The mask the solver has (or is waiting for) is of the current scene. */
  const solidsCurrent = (r: VolumeGpu): boolean => voxelized !== null && voxelized.fields === r.fields
    && voxelized.scene === params.scene && voxelized.missing === placedFor(params).missing && voxelized.solid === params.solidObstacles;

  /**
   * Bring the yard up to the scene in `params`, whoever changed it (the editor,
   * undo, a link, a replay): called before every step and every frame drawn.
   * One voxelization runs at a time; a scene that changed meanwhile gets its own.
   */
  function syncScene(r: VolumeGpu): void {
    placeScene(r);
    if (!solidsJob && !solidsCurrent(r)) void applySolids();
  }

  /** Voxelize the yard into the current grid (`params.solidObstacles` off: an empty mask). */
  function applySolids(): Promise<void> {
    const r = app.resources;
    if (!r) return Promise.resolve();
    const f = r.fields;
    placeScene(r);
    const started: NonNullable<typeof voxelized> = { fields: f, ...r.placedFor, solid: params.solidObstacles };
    voxelized = started;
    const job = r.voxelizer.run(f.solid, f.grid, spacing(f.grid), params.solidObstacles, voxelGround(f)).then((mask) => {
      if (app.resources === r && r.fields === f) f.setMask(r.device.queue, mask);
    });
    solidsJob = job;
    const done = () => { if (solidsJob === job) solidsJob = null; };
    job.then(() => {
      done();
      editor.settled();
    }, (e: unknown) => {
      done();
      // Not tried again until the scene changes: the mask before it stays.
      started.failed = true;
      if (app.resources !== r) return;
      console.warn('voxelize failed', e);
      editor.settled(e instanceof Error ? e.message : String(e));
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
    // An imported model may be too detailed for a finer grid.
    const tooMuch = sceneProblem(params.scene, ground, grid, models);
    if (tooMuch) {
      alert(tooMuch);
      return false;
    }
    r.fields.destroy();
    r.probe.destroy();
    r.fields = createVolumeFields(r.device, params, [], ground);
    placeScene(r, true);
    camera.standOnGround();
    r.probe = createProbeBuffers(r.device, r.fields, params.maxDroplets);
    r.instruments.setFields(r.fields, r.sim.params);
    r.sim.setFields(r.fields);
    r.readout.bind(r.sim.params);
    readout.bind(r);
    void applySolids();
    reset();
    panel.renderBufferTable();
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
    if (!s.benchmark) {
      share.play(r.sim.frame);
      // A new scene (the editor's or a recorded one's) needs its own mask and
      // pressure levels first: this frame waits for them.
      syncScene(r);
      if (solidsJob) return;
      share.record(r.sim.frame);
    }
    r.sim.step(params, s.enc, s.timing);
    // Startup benchmark frames (GpuApp) do not measure; the run resets after them.
    if (!s.benchmark) tool.record(r, s.enc);
  }

  /** The scene animates by the sim time that passed since the last displayed frame (none while paused). */
  function drawFrame(r: VolumeGpu, f: FrameContext): void {
    camera.update(input.poll(), f.dt);
    syncScene(r);
    const steps = solidsJob ? 0 : animateScene ? 1 : f.steps;
    r.renderer.draw({
      enc: f.enc, target: f.view, width: f.width, height: f.height, fields: r.fields, params, camera,
      dt: steps * frameSeconds(), headroom: headroom(),
      timing: (span) => f.timing(span),
      scale: scales.frameScale(),
    });
  }

  function afterSubmit(r: VolumeGpu): void {
    tool.afterSubmit(r);
    r.renderer.collect();
    readout.afterSubmit(r);
  }

  /** Extended-range canvas on an HDR display: highlights may rise to HDR_HEADROOM × SDR white. */
  function headroom(): number {
    return app.extendedRange && matchMedia('(dynamic-range: high)').matches ? HDR_HEADROOM : 1;
  }

  function afterFrame(r: VolumeGpu): void {
    tool.afterFrame();
    scales.sync();
    readout.sync();
    editor.frame();
    const now = performance.now();
    if (!probeBusy && now - lastProbe > 1000 && !params.paused) {
      probeBusy = true;
      lastProbe = now;
      probeVolume(r.device, r.probe, r.fields, r.renderer.state, params, r.sim.time, probeTree(params, r.placed))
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
        ...(p.tree
          ? [`${params.scene ? 'tallest' : 'hero'} tree, outward from the hose: ground wind ${p.tree.ground.toFixed(2)} m/s · crown sway ${(p.tree.sway * 100).toFixed(1)} cm`]
          : []),
        `max |u| ${p.maxSpeed.toFixed(2)} m/s · max div ${p.maxDivergence.toExponential(1)} /s · drops ${p.liveDrops.toLocaleString()}`,
      );
      if (!p.finite) lines.push('<span class="bad">NaN in fields</span>');
    }
    $('hud').innerHTML = lines.join('<br>');
  }

  const panel = setupVolumePanel(params, camera, canvas, {
    resources: () => app.resources,
    reset,
    rebuildGrid,
    worldChanged,
    applySolids,
  });
  const editor = setupYardEditor(params, camera, models, {
    canvas,
    wrap: canvasParent(canvas),
    host: $('scene-editor'),
    solids: () => {
      const r = app.resources;
      if (!r) return null;
      // The asset's colliders are the default scene's objects, one each and in order.
      const colliders = params.scene ? r.placed.colliders : r.placed.colliders.map((c, owner) => ({ ...c, owner }));
      return { fields: r.fields, colliders, current: !solidsJob && solidsCurrent(r) && !voxelized?.failed };
    },
    // The next displayed frame picks it up (syncScene).
    changed: () => undefined,
  });
  const input = bindCameraInput(
    canvas, camera, params, (x, z) => panel.moveSource(x, z),
    (e) => readout.claims(e.clientX, e.clientY) || editor.claims(e), () => editor.active,
  );
  const share = setupYardShare(params, camera, {
    resources: () => app.resources,
    reset,
    rebuildGrid,
    worldChanged,
    syncUi: () => {
      panel.syncUi();
      editor.sync();
    },
    models,
    problem: (s) => sceneProblem(s.scene, volumeGround(s.terrain, s.terrainRise, gridById(s.gridId)), gridById(s.gridId), models),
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
  panel.syncUi();

  // Not `beforeunload`, which also fires for navigations that then do not
  // happen; a persisted page may come back from the back/forward cache.
  window.addEventListener('pagehide', (e) => { if (!e.persisted) app.dispose(); });
  if (harness) {
    installVolumeHarness(app, params, camera, {
      applyPreset: panel.applyPreset, reset, rebuildGrid, applySolids,
      solidsPending: () => {
        if (app.resources) syncScene(app.resources);
        return solidsJob;
      },
      animateScene: (on) => { animateScene = on; },
      share,
      scales: scales.store,
      tool: tool.harness,
      importFile: editor.importFile,
    });
  }
  void app.start();
}

main();

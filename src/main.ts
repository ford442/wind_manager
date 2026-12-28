import { defaultParams, type Params } from './sim/params';
import { createFields, type Fields } from './sim/fields';
import { createDroplets, type Droplets } from './sim/droplets';
import { createTracerSystem, type TracerSystem } from './sim/tracers';
import { createSim, type Sim } from './sim/step';
import { createRenderer, type Renderer } from './render/overlays';
import {
  createFieldDiagnosticsBuffers,
  sampleFieldDiagnostics,
  type FieldDiagnosticsBuffers,
} from './render/fieldDiagnostics';
import { createEnvironmentRenderer, type EnvironmentRenderer } from './render/environment';
import { setupControls, syncControlsUI } from './ui/controls';
import { setupPresets } from './ui/presets';
import { setupAdvanced, syncAdvancedUI } from './ui/advanced';
import { canvasToWorld, setupEmitterInteraction } from './ui/emitter';
import { emitterKey } from './ui/emitterKeys';
import { registerOffline } from './pwa';
import { bindViewPrefControls, initViewPrefs, labelSliders, viewPrefs } from './ui/viewPrefs';
import { setupEmitterPanel, syncEmitterPanelUI } from './ui/emitterPanel';
import { setupSliceExtras, syncSliceExtrasUI } from './ui/sliceExtras';
import { setupBurst, syncBurstUI } from './ui/burst';
import { setupShare } from './ui/share';
import { setupHelp } from './ui/help';
import {
  GRID_KEYS,
  applySavedState,
  loadStateFromHash,
  parseSavedState,
  serializeState,
  shareableUrl,
  type ApplyStateResult,
  type SavedState,
} from './sim/state';
import { tickBurst, triggerBurst } from './sim/burst';
import { ReplayPlayer, ReplayRecorder, applyPatch, type ReplayEvent } from './sim/replay';
import { randomSeed, sanitizeSeed } from './sim/seed';
import { SLICE_TIERS, applySliceTier, sliceNeeds } from './sim/tiers';
import { bindTierMenu } from './gpu/tierMenu';
import { GpuApp, type FrameContext, type GpuAppState, type StepContext } from './gpu/app';
import type { Tier } from './gpu/tiers';
import { configureWebGPUCanvas, getWebGPUContext } from './gpu/canvas';
import { createCanvasSizer } from './gpu/canvasSize';
import { CountInterval } from './gpu/frameClock';
import { bindLoopControls, describeRenderScale, describeSpeed } from './gpu/loopControls';
import { readBufferOnce, textureToPngDataUrl } from './gpu/readback';
import { formatSpanTimes, spanPart } from './gpu/profiler';
import { bindGpuStatusPanel } from './gpu/statusPanel';
import { SLICE_VARIANT } from './solver/variant';
import { createInstruments, type Instruments } from './instruments/gpu';
import { DEFAULT_INSTRUMENT_SETTINGS, type InstrumentSettings, type ProbeKind, type RawRecord, isProbeKind } from './instruments/layout';
import { deriveDiagnostics } from './instruments/derive';
import { InstrumentLog, PROBE_QUANTITIES, primaryQuantity, probeKey, probeQuantities, isProbeQuantity } from './instruments/log';
import { instrumentsCpu } from './instruments/cpu';
import { fieldsToVtk, type FieldDump } from './analysis/vtk';
import { ambientHumidity } from './physics/params';
import { windVector } from './physics/wind';
import { LiveChart, PROBE_COLORS, SCENARIO_COLORS, alignTables, type ChartData, type LineSpec } from './tool/charts';
import { CanvasRecorder, composite, downloadBlob, downloadText, exportName, type CompositePanel } from './tool/capture';
import { renderDiagnosticTable } from './tool/diagTable';
import { ProbeSet, renderProbeChips, renderSliceMarkers } from './tool/probesUi';
import { setupWeatherImport } from './tool/weatherUi';
import { installSliceHarness, type SliceToolHarness } from './sliceHarness';
import { $, $button, $canvas, $input, $select, $table, findById, setText, setTextClass } from './ui/dom';

/**
 * The slice app (index.html): parameters and UI live here for the page's
 * lifetime; everything on the GPU is a `SliceGpu`, which `GpuApp` builds on
 * start and again on a new device after a loss.
 *
 * A second scenario (B) can run beside the first (A) on the same device:
 * its own fields, drops, sim, renderer and instruments, drawn into a second
 * canvas. The panel edits one scenario at a time (`params` holds the edited
 * one; the other waits in `stash`), and both restart together so their
 * clocks match.
 *
 * A simulation frame ({@link stepFrame}) steps the sim a fixed `dt × substeps`
 * and with it everything that belongs to the run: replay, bursts, instruments,
 * the environment's sway. So a run is a function of its seed, its settings and
 * the simulation frames at which they changed: what the replay links record
 * (src/sim/replay.ts). `GpuApp` runs as many as real time asks for; a displayed
 * frame ({@link drawFrame}) only shows the state they left.
 *
 * `?harness` renders offscreen without a frame loop and exposes
 * `window.__wmSlice` (src/sliceHarness.ts) for the check scripts.
 */

/** Simulation frames between two readbacks for the status panel. */
const DIAG_INTERVAL = 30;
/** Samples between two refreshes of the charts and the table. */
const TOOL_INTERVAL = 6;
/** Only the sim moves the picture: between its frames, redraw no faster than this (ms), for the panel's changes. */
const REDRAW_MS = 15;
const HARNESS = new URLSearchParams(location.search).has('harness');
initViewPrefs(HARNESS);
registerOffline(HARNESS);
const HARNESS_SIZE = { width: 1200, height: 400 };

export type ScenarioId = 'A' | 'B';

/** One scenario's GPU resources. */
export interface ScenarioGpu {
  drops: Droplets;
  tracers: TracerSystem;
  sim: Sim;
  renderer: Renderer;
  env: EnvironmentRenderer;
  diagnostics: FieldDiagnosticsBuffers;
  instruments: Instruments;
}

/** Every GPU resource of the slice on one device. */
export interface SliceGpu {
  device: GPUDevice;
  format: GPUTextureFormat;
  a: ScenarioGpu;
  b: ScenarioGpu | null;
  /** Where B draws: its canvas, or an offscreen texture in the harness. */
  targetB: { context: GPUCanvasContext | null; texture: GPUTexture | null };
}

async function buildScenarioGpu(device: GPUDevice, format: GPUTextureFormat, params: Params, label: string): Promise<ScenarioGpu> {
  const fields = createFields(device, params);
  const drops = createDroplets(device, params);
  const tracers = await createTracerSystem(device);
  const instruments = await createInstruments(device, SLICE_VARIANT, label);
  instruments.allocate(fields);
  const sim = await createSim(device, fields, drops, tracers, params, () => instruments.budget);
  instruments.setFields(fields, sim.params);
  const renderer = await createRenderer(device, format, fields, drops, tracers, params);
  const env = await createEnvironmentRenderer(device, format);
  const diagnostics = createFieldDiagnosticsBuffers(device, params.nx * params.ny);
  return { drops, tracers, sim, renderer, env, diagnostics, instruments };
}

function destroyScenarioGpu(g: ScenarioGpu): void {
  g.sim.getFields().destroy();
  g.drops.destroy();
  g.tracers.destroy();
  g.diagnostics.destroy();
  g.instruments.destroy();
}

const STATUS_TEXT: Record<GpuAppState, string> = {
  starting: 'initializing',
  running: 'running',
  idle: HARNESS ? 'harness' : 'paused (tab hidden)',
  recovering: 'recovering GPU…',
  stopped: 'stopped (GPU error)',
  failed: 'unavailable',
};

/** CPU-side state of a scenario: survives device rebuilds. */
class ScenarioState {
  readonly log: InstrumentLog;
  readonly recorder = new ReplayRecorder(GRID_KEYS);
  /** The state at the last reset: the start of the run a replay link reproduces. */
  base: SavedState | null = null;
  lastRaw: RawRecord | null = null;
  wasBursting = false;
  constructor(readonly id: ScenarioId, readonly color: string, froudeK: () => number) {
    this.log = new InstrumentLog(2, froudeK);
  }
}

function main(): void {
  const params: Params = defaultParams();
  const hashState = loadStateFromHash();
  let loadedFromHash = false;
  let hashError: string | null = null;
  let player: ReplayPlayer | null = null;
  if (hashState && 'state' in hashState) {
    // A replay link runs exactly what was recorded (see applySavedState).
    applySavedState(params, hashState.state, { exact: Boolean(hashState.state.replay) });
    loadedFromHash = true;
    if (hashState.state.replay?.events.length) player = new ReplayPlayer(hashState.state.replay);
  } else if (hashState && 'error' in hashState) {
    hashError = hashState.error;
  }

  const settings: InstrumentSettings = { ...DEFAULT_INSTRUMENT_SETTINGS };
  const scenarios: Record<ScenarioId, ScenarioState> = {
    A: new ScenarioState('A', SCENARIO_COLORS.A, () => settings.froudeK),
    B: new ScenarioState('B', SCENARIO_COLORS.B, () => settings.froudeK),
  };
  let compare = false;
  let editing: ScenarioId = 'A';
  /** The scenario the panel is not editing. */
  let stash: Params = structuredClone(params);
  const paramsOf = (id: ScenarioId): Params => (id === editing ? params : stash);
  const probes = new ProbeSet();

  const canvas = $canvas('c');
  const canvasB = $canvas('c-b');
  const wrapA = $('wrap-a');
  const wrapB = $('wrap-b');

  const app: GpuApp<SliceGpu> = new GpuApp<SliceGpu>({
    label: 'wind_manager',
    canvas,
    container: wrapA,
    offscreen: HARNESS ? HARNESS_SIZE : null,
    // Grid, droplet pool per GPU (src/sim/tiers.ts). The slice's shaders also
    // validate on a compatibility-mode device (OpenGL ES / D3D11 class GPUs).
    tiers: {
      page: 'slice',
      needs: sliceNeeds,
      apply: applyTier,
      compat: true,
    },
    spans: ['solver', 'render'],
    pixelSpans: ['render'],
    build: async (gpu, format) => {
      const a = await buildScenarioGpu(gpu.device, format, paramsOf('A'), 'A');
      const r: SliceGpu = { device: gpu.device, format, a, b: null, targetB: { context: null, texture: null } };
      if (compare) await attachB(r);
      return r;
    },
    destroy: (r) => {
      destroyScenarioGpu(r.a);
      if (r.b) destroyScenarioGpu(r.b);
      r.targetB.texture?.destroy();
    },
    // A new device starts from t = 0 with the current parameters.
    onReady: (r) => {
      bindSamples(r);
      syncAllUI();
      syncTierMenu();
      loopControls.sync();
      resetSim();
    },
    sim: {
      state: () => (params.paused ? 'paused' : 'running'),
      frameSeconds: () => params.dt * params.substeps,
      record: stepFrame,
      span: 'solver',
      prepareBenchmark: (r) => r.a.drops.fill(r.device.queue, paramsOf('A')),
    },
    frame: drawFrame,
    redrawMs: REDRAW_MS,
    onRenderScale: () => sizerB?.invalidate(),
    // A resized canvas would break the video.
    holdRenderScale: () => videoRecorder.recording,
    afterSubmit: (r) => {
      r.a.instruments.collect();
      r.b?.instruments.collect();
      afterSubmitCapture(r);
    },
    afterFrame: updateHud,
    onState: (state, message) => {
      showPanel(state, message);
      setText('status', STATUS_TEXT[state]);
      if (state === 'failed' || state === 'stopped') window.__wmSliceError = message;
    },
    onGpuError: () => {
      setText('nan-status', 'GPU error (see console)');
      setTextClass('nan-status', 'bad', true);
      return 'stop';
    },
  });
  const showPanel = bindGpuStatusPanel($('gpu-error'), app);
  const syncTierMenu = bindTierMenu($select('tier-select'), $('tier-status'), app, 'slice');
  const loopControls = bindLoopControls(
    { speed: $select('sim-speed'), step: $button('sim-step'), scale: $select('render-scale') }, app, pauseSim,
  );

  /** Both scenarios on the device's tier; the advanced panel's grid sliders stop at its largest grid. */
  function applyTier(tier: Tier): void {
    applySliceTier(params, tier);
    applySliceTier(stash, tier);
    $input('adv-nx').max = String(SLICE_TIERS[tier].maxNx);
    $input('adv-ny').max = String(SLICE_TIERS[tier].maxNy);
  }

  const gpuOf = (id: ScenarioId): ScenarioGpu | null => {
    const r = app.resources;
    if (!r) return null;
    return id === 'A' ? r.a : r.b;
  };
  const active = (): ScenarioId[] => (compare ? ['A', 'B'] : ['A']);

  // --- scenario B ----------------------------------------------------------------

  async function attachB(r: SliceGpu): Promise<void> {
    r.b = await buildScenarioGpu(r.device, r.format, paramsOf('B'), 'B');
    if (HARNESS) {
      r.targetB.texture = r.device.createTexture({
        label: 'scenario B offscreen',
        size: [HARNESS_SIZE.width, HARNESS_SIZE.height],
        format: r.format,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
    } else {
      r.targetB.context = getWebGPUContext(canvasB);
      configureWebGPUCanvas(r.targetB.context, r.device, r.format);
    }
  }

  const sizerB = HARNESS ? null : createCanvasSizer({
    container: wrapB,
    canvas: canvasB,
    scale: () => app.renderScale,
    maxTexture: () => app.gpu?.device.limits.maxTextureDimension2D,
  });

  async function setCompare(on: boolean): Promise<void> {
    if (on === compare) return;
    if (!on && editing === 'B') setEditing('A');
    if (on) {
      // B starts as a copy of A.
      stash = structuredClone(params);
      stash.paused = params.paused;
    }
    compare = on;
    wrapB.hidden = !on;
    $('canvases').classList.toggle('comparing', on);
    $button('edit-b').disabled = !on;
    $button('ab-copy').disabled = !on;
    $input('ab-toggle').checked = on;
    const r = app.resources;
    if (on && r && !r.b) {
      await attachB(r);
      bindSamples(r);
    } else if (!on && r?.b) {
      destroyScenarioGpu(r.b);
      r.b = null;
      r.targetB.texture?.destroy();
      r.targetB = { context: null, texture: null };
    }
    resetSim();
    renderMarkers();
    refreshTool();
  }

  function setEditing(id: ScenarioId): void {
    if (id === editing || (id === 'B' && !compare)) return;
    const paused = params.paused;
    const edited = structuredClone(params);
    Object.assign(params, structuredClone(stash));
    stash = edited;
    params.paused = paused;
    stash.paused = paused;
    editing = id;
    $button('edit-a').classList.toggle('active', id === 'A');
    $button('edit-b').classList.toggle('active', id === 'B');
    wrapA.classList.toggle('editing', id === 'A');
    wrapB.classList.toggle('editing', id === 'B');
    syncAllUI();
    share.notifyChange();
  }

  /** Copy the edited scenario's settings into the other one (same seed included), restart both. */
  function copyToOther(): void {
    stash = structuredClone(params);
    syncGrid(editing === 'A' ? 'B' : 'A', false);
    resetSim();
  }

  function syncAllUI(): void {
    syncControlsUI(params);
    syncAdvancedUI(params);
    syncEmitterPanelUI(params);
    syncBurstUI(params);
    syncSliceExtrasUI();
    syncSeedUI();
    renderMarkers();
  }

  // Clicking the other scenario's canvas edits that one; while placing a probe
  // the click places it instead of reaching the emitter interaction.
  for (const [wrap, id] of [[wrapA, 'A'], [wrapB, 'B']] as const) {
    wrap.addEventListener('pointerdown', (e) => {
      if (placing) {
        e.stopPropagation();
        e.preventDefault();
        const c = id === 'A' ? canvas : canvasB;
        const pos = canvasToWorld(e.clientX, e.clientY, c, paramsOf(id));
        probes.add(placing, pos.x, pos.y);
        setPlacing(null);
        return;
      }
      if (compare && id !== editing) setEditing(id);
    }, { capture: true });
  }

  // --- grid, reset ----------------------------------------------------------------

  /** Rebuild a scenario's grid buffers if its nx×ny changed (or `force`). */
  function syncGrid(id: ScenarioId, force: boolean): void {
    const r = app.resources;
    const g = gpuOf(id);
    if (!r || !g) return;
    const p = paramsOf(id);
    const fields = g.sim.getFields();
    if (!force && fields.n === p.nx * p.ny) return;
    fields.destroy();
    const next = createFields(r.device, p);
    g.instruments.setFields(next, g.sim.params);
    g.sim.setFields(next);
    g.renderer.rebuildBindGroups(next);
    g.diagnostics.resize(r.device, p.nx * p.ny);
  }

  /** Rebuild the edited scenario's grid if needed, then reset. No-op without a device. */
  function applySimulationChanges(result?: ApplyStateResult): void {
    if (!app.resources) return;
    syncGrid(editing, Boolean(result?.needsGridRebuild));
    resetSim();
    syncEmitterPanelUI(params);
    syncBurstUI(params);
    renderMarkers();
  }

  /** Restart every running scenario from t = 0 (they stay in step). */
  function resetSim(): void {
    const r = app.resources;
    // A reset after the replay started ends it: what follows is a new run.
    if (player?.begun) {
      player = null;
      setReplayStatus();
    }
    for (const id of active()) {
      const s = scenarios[id];
      const g = gpuOf(id);
      const p = paramsOf(id);
      s.log.clear();
      s.log.setProbes(probes.list);
      s.lastRaw = null;
      s.base = serializeState(p);
      s.recorder.restart(s.base);
      if (!g || !r) continue;
      g.sim.reset(p);
      g.env.reset();
      g.instruments.reset(r.device.queue);
    }
    refreshTool();
  }

  function pauseSim(): void {
    params.paused = true;
    stash.paused = true;
    $button('pause').textContent = 'Resume';
  }

  setupControls(params, {
    onReset: () => {
      stash.paused = params.paused;
      resetSim();
    },
    // Rewrite the mask in place (no reset): the next substep's boundary pass
    // clears velocity inside the new solids.
    onSolidObstacles: () => {
      const g = gpuOf(editing);
      const r = app.resources;
      if (g && r) g.sim.getFields().writeSolids(r.device.queue, params);
      share.notifyChange();
    },
  });
  const share = setupShare(params, {
    onApply: (result: ApplyStateResult) => applySimulationChanges(result),
    loadedFromHash,
    hashError,
    keepHash: player !== null,
  });
  setupPresets(params, {
    onApply: () => {
      applySimulationChanges();
      share.notifyChange();
    },
  });
  const advanced = setupAdvanced(params, {
    onPause: pauseSim,
    onApply: (result: ApplyStateResult) => {
      applySimulationChanges(result);
      share.notifyChange();
    },
  });
  setupEmitterPanel(params);
  // Terrain, sun and canopy changes reach the GPU at the next frame (Fields.sync).
  setupSliceExtras(params, () => {
    syncEmitterPanelUI(params);
    share.notifyChange();
  });
  /** A burst was triggered on the edited scenario: the replay log needs the frame. */
  const recordBurst = () => {
    const g = gpuOf(editing);
    if (g) scenarios[editing].recorder.burst(g.sim.frame);
  };
  setupBurst(params, recordBurst);
  setupHelp();
  for (const c of [canvas, canvasB]) {
    setupEmitterInteraction(c, params, () => {
      syncEmitterPanelUI(params);
      syncBurstUI(params);
      share.notifyChange();
    });
  }
  // Pause / resume applies to both scenarios.
  $button('pause').addEventListener('click', () => {
    stash.paused = params.paused;
  });

  // --- keyboard, palette, reduced motion ----------------------------------------

  const a11yStatus = findById('a11y-status', HTMLElement);
  const announce = (msg: string) => { if (a11yStatus) a11yStatus.textContent = msg; };
  for (const [c, id] of [[canvas, 'A'], [canvasB, 'B']] as const) {
    // Focusing the other scenario's canvas edits that one, as a click does.
    c.addEventListener('focus', () => { if (compare && id !== editing) setEditing(id); });
    c.addEventListener('keydown', (e) => {
      const msg = emitterKey(params, e);
      if (msg === null) return;
      e.preventDefault();
      syncEmitterPanelUI(params);
      syncBurstUI(params);
      share.notifyChange();
      announce(msg);
    });
  }
  labelSliders();
  bindViewPrefControls(
    findById('palette-select', HTMLSelectElement),
    findById('reduce-motion', HTMLInputElement),
    (reduce) => { if (reduce) pauseSim(); },
  );
  if (viewPrefs.reduceMotion && !HARNESS && !player) {
    pauseSim();
    announce('Paused because reduced motion is on. Press Resume to run the simulation.');
  }

  // --- frames ------------------------------------------------------------------

  /** One simulation frame of every running scenario. */
  function stepFrame(r: SliceGpu, s: StepContext): void {
    stepScenario(r, 'A', r.a, s.width, s.height, s);
    if (compare && r.b) {
      const { width, height } = r.targetB.texture ?? canvasB;
      stepScenario(r, 'B', r.b, width, height, s);
    }
  }

  function stepScenario(
    r: SliceGpu, id: ScenarioId, g: ScenarioGpu, canvasW: number, canvasH: number, f: StepContext,
  ): void {
    const p = paramsOf(id);
    // Startup benchmark frames (GpuApp) only cost what a frame costs: they
    // neither replay, record nor measure, and the run resets after them.
    if (!f.benchmark) {
      if (id === 'A' && player) {
        for (const ev of player.take(g.sim.frame)) applyReplayEvent(r, g, p, ev);
        if (player.remaining === 0) setReplayStatus();
      }
      scenarios[id].recorder.observe(g.sim.frame, serializeState(p));
      tickBurst(p, p.dt * p.substeps);
    }
    // One span over both scenarios.
    g.sim.step(p, f.enc, spanPart(f.timing, id === 'A', id === 'B' || !compare || !r.b));
    const fields = g.sim.getFields();
    if (!f.benchmark) {
      g.instruments.configure(instrumentSource(p), settings, probes.list);
      g.instruments.record(f.enc, fields, { time: g.sim.time, frame: g.sim.frame });
    }
    g.env.step(f.enc, p, fields, { simTime: g.sim.time, canvasW, canvasH }, p.dt * p.substeps);
  }

  /** Per scenario, its field + environment render pass. */
  function drawFrame(r: SliceGpu, f: FrameContext): void {
    sizerB?.apply();
    const t = r.targetB;
    const texB = compare && r.b ? t.texture ?? t.context?.getCurrentTexture() : undefined;
    drawScenario('A', r.a, f.view, f.width, f.height, f, !texB);
    if (r.b && texB) drawScenario('B', r.b, texB.createView(), texB.width, texB.height, f, true);
  }

  function drawScenario(
    id: ScenarioId, g: ScenarioGpu, view: GPUTextureView, width: number, height: number, f: FrameContext, last: boolean,
  ): void {
    const s = scenarios[id];
    const p = paramsOf(id);
    if (id === editing) {
      const bursting = p.burstRemaining > 0;
      if (bursting || s.wasBursting) syncBurstUI(p);
      s.wasBursting = bursting;
    }
    const fields = g.sim.getFields();
    g.renderer.rebuildBindGroups(fields);
    g.env.prepare(p, fields, { simTime: g.sim.time, canvasW: width, canvasH: height });
    const env = g.env;
    g.renderer.draw(
      f.enc, view, p, fields, width, height, g.sim.time,
      (pass) => env.draw(pass, p),
      spanPart(f.timing('render'), id === 'A', last),
    );
  }

  /** Fronts are measured from the first water emitter. */
  function instrumentSource(p: Params): [number, number, number] | null {
    const em = p.emitters.find((e) => e.type === 'water');
    return em ? [em.x, em.y, 0] : null;
  }

  function applyReplayEvent(r: SliceGpu, g: ScenarioGpu, p: Params, ev: ReplayEvent): void {
    if (ev.set) {
      const state = serializeState(p) as unknown as Record<string, unknown>;
      applyPatch(state, ev.set);
      const parsed = parseSavedState(state);
      if ('state' in parsed) {
        const solid = p.solidObstacles;
        applySavedState(p, parsed.state, { exact: true });
        if (p.solidObstacles !== solid) g.sim.getFields().writeSolids(r.device.queue, p);
        if (p === params) syncAllUI();
      }
    }
    if (ev.burst) triggerBurst(p);
  }

  function bindSamples(r: SliceGpu): void {
    const bind = (id: ScenarioId, g: ScenarioGpu | null) => {
      if (!g) return;
      g.instruments.onSample = (sample) => {
        const s = scenarios[id];
        const p = paramsOf(id);
        s.lastRaw = sample.raw;
        s.log.add(sample.time, sample.frame, deriveDiagnostics(sample.raw, {
          dim: 2,
          cellVolume: (p.domainW / p.nx) * (p.domainH / p.ny),
          columnArea: p.domainW / p.nx,
          tAmb: p.tAmb,
          rhAmb: p.rhAmb,
          froudeK: settings.froudeK,
        }));
      };
    };
    bind('A', r.a);
    bind('B', r.b);
  }

  let diagBusy = false;
  const diagDue = new CountInterval(DIAG_INTERVAL);
  const toolDue = new CountInterval(TOOL_INTERVAL);

  function updateHud(r: SliceGpu): void {
    const g = gpuOf(editing) ?? r.a;
    setText('fps', app.stats.fps.toFixed(0));
    setText('sim-time', `${g.sim.time.toFixed(1)} s`);
    setText('sim-rate', describeSpeed(app.clock, params.paused));
    setText('render-size', describeRenderScale(app));
    setText('gpu-time', formatSpanTimes(app.profiler));
    // Eager while paused: a single step shows its numbers at once.
    if (!diagBusy && diagDue.due(g.sim.frame, params.paused)) {
      diagBusy = true;
      runDiagnostics(r, g)
        // Released while it was read (page closed, device lost): nothing to report.
        .catch((error: unknown) => { if (app.resources === r) console.error('diagnostics failed', error); })
        .finally(() => { diagBusy = false; });
    }
    if (toolDue.due(scenarios[editing].log.store.length, params.paused)) refreshTool();
  }

  async function runDiagnostics(r: SliceGpu, g: ScenarioGpu): Promise<void> {
    const sample = await sampleFieldDiagnostics(
      r.device, g.diagnostics, g.sim.getFields(), g.drops, windVector(params).x,
    );
    const nanEl = $('nan-status');
    if (sample.hasNaN) {
      nanEl.textContent = 'NaN DETECTED';
      nanEl.classList.add('bad');
      advanced.notifyInstability('Non-finite field values detected.');
    } else {
      nanEl.textContent = 'fields finite';
      nanEl.classList.remove('bad');
      setText('t-range', `${sample.minTemperature.toFixed(2)} … ${sample.maxTemperature.toFixed(2)} °C`);
      setText('max-speed', `${Math.sqrt(sample.maxSpeedSquared).toFixed(2)} m/s`);
      setTextClass('max-speed', 'bad', sample.maxSpeedSquared > 3600);
      setText('max-divergence', `${sample.maxDivergence.toExponential(2)} /s`);
    }
    setText('emitted', sample.emitted.toLocaleString());
  }

  // --- measure & compare panel -------------------------------------------------

  const charts = {
    front: new LiveChart($('chart-front'), 'Cold-pool edge — and gust front, dashed — from the source', 'm'),
    speed: new LiveChart($('chart-speed'), 'Front speed — and k√(g′h), dashed', 'm/s'),
    probes: new LiveChart($('chart-probes'), 'Probes', ''),
    budget: new LiveChart($('chart-budget'), 'Water evaporated — and vapour excess, dashed', 'g/m'),
  };
  type ChartName = keyof typeof charts;
  const probeQuantity = $select('probe-quantity');
  for (const q of probeQuantities(2)) {
    const m = PROBE_QUANTITIES[q];
    probeQuantity.add(new Option(`Probes: ${m.label} (${m.unit})`, q));
  }
  probeQuantity.addEventListener('change', () => refreshTool());

  /** Two measures of each running scenario on one chart: solid and dashed, in the scenario's color. */
  function pairChart(chart: LiveChart, solid: string, dashed: string, solidName: string, dashedName: string): void {
    const ids = active();
    const lines: LineSpec[] = [];
    const tables: ChartData[] = [];
    for (const id of ids) {
      const st = scenarios[id].log.store;
      const pre = ids.length > 1 ? `${id} ` : '';
      lines.push({ label: `${pre}${solidName}`, color: scenarios[id].color });
      lines.push({ label: `${pre}${dashedName}`, color: scenarios[id].color, dash: true });
      tables.push([st.time, st.data(solid)!, st.data(dashed)!]);
    }
    chart.update(lines, alignTables(tables));
  }

  function refreshProbeChart(): void {
    const q = probeQuantity.value;
    if (!isProbeQuantity(q)) return;
    const ids = active();
    const shown = probes.list.slice(0, PROBE_COLORS.length);
    const lines: LineSpec[] = [];
    const tables: ChartData[] = [];
    for (const id of ids) {
      const st = scenarios[id].log.store;
      const cols = shown.map((p) => st.data(probeKey(p, q)) ?? []);
      shown.forEach((p, i) => lines.push({
        label: `${p.id.toUpperCase()}${ids.length > 1 ? ` ${id}` : ''}`,
        color: PROBE_COLORS[i]!,
        dash: id === 'B',
      }));
      tables.push([st.time, ...cols]);
    }
    charts.probes.update(lines, alignTables(tables), PROBE_QUANTITIES[q].unit);
  }

  function refreshTool(): void {
    pairChart(charts.front, 'cold_front_m', 'gust_front_m', 'cold-pool edge', 'gust front');
    pairChart(charts.speed, 'front_speed_m_s', 'theory_speed_m_s', 'measured', 'k√(g′h)');
    pairChart(charts.budget, 'evaporated_g_per_m', 'vapor_excess_g_per_m', 'evaporated', 'vapour excess');
    refreshProbeChart();
    renderDiagnosticTable($table('diag-table'), 2, active().map((id) => ({
      name: id, color: scenarios[id].color, log: scenarios[id].log, froudeK: settings.froudeK,
    })));
    const dropped = active().reduce((n, id) => n + (gpuOf(id)?.instruments.dropped ?? 0), 0);
    setText('inst-status', `${scenarios.A.log.store.length.toLocaleString()} samples` +
      (dropped ? ` · ${dropped} frames not sampled (readback busy)` : '') +
      ' · per metre of slice depth where marked /m · hover a row for its definition');
  }

  // Scenarios
  const abToggle = $input('ab-toggle');
  abToggle.addEventListener('change', () => void setCompare(abToggle.checked));
  $button('edit-a').addEventListener('click', () => setEditing('A'));
  $button('edit-b').addEventListener('click', () => setEditing('B'));
  $button('ab-copy').addEventListener('click', copyToOther);
  wrapA.classList.add('editing');

  // Probes
  let placing: ProbeKind | null = null;
  function setPlacing(kind: ProbeKind | null): void {
    placing = kind;
    $button('probe-place').classList.toggle('active', kind !== null);
    for (const w of [wrapA, wrapB]) w.classList.toggle('placing', kind !== null);
  }
  $button('probe-place').addEventListener('click', () => {
    const kind = $select('probe-kind').value;
    setPlacing(placing || !isProbeKind(kind) ? null : kind);
  });
  $button('probe-clear').addEventListener('click', () => probes.clear());
  function renderMarkers(): void {
    renderSliceMarkers(wrapA, probes.list, paramsOf('A').domainW, paramsOf('A').domainH);
    renderSliceMarkers(wrapB, probes.list, paramsOf('B').domainW, paramsOf('B').domainH);
    renderProbeChips($('probe-list'), probes, 2);
  }
  probes.onChange = () => {
    for (const id of active()) scenarios[id].log.setProbes(probes.list);
    // Show the new probe's headline quantity.
    const last = probes.list[probes.list.length - 1];
    if (last) probeQuantity.value = primaryQuantity(last);
    renderMarkers();
    refreshTool();
  };

  // Instrument settings
  const bindSetting = (id: string, key: keyof InstrumentSettings) => {
    const el = $input(id);
    el.value = String(settings[key]);
    el.addEventListener('change', () => {
      const v = Number(el.value);
      if (Number.isFinite(v) && v > 0) settings[key] = v;
      el.value = String(settings[key]);
      refreshTool();
    });
  };
  bindSetting('inst-dtv', 'coldDtv');
  bindSetting('inst-layer', 'layerH');
  bindSetting('inst-gust', 'frontSpeed');
  bindSetting('inst-k', 'froudeK');

  // Seed and replay
  function syncSeedUI(): void {
    const el = $input('seed');
    if (document.activeElement !== el) el.value = String(params.seed);
  }
  $input('seed').addEventListener('change', () => {
    params.seed = sanitizeSeed(Number($input('seed').value));
    syncSeedUI();
    resetSim();
    share.notifyChange();
  });
  $button('seed-new').addEventListener('click', () => {
    params.seed = randomSeed();
    syncSeedUI();
    resetSim();
    share.notifyChange();
  });

  function replayLink(id: ScenarioId = editing): string | null {
    const s = scenarios[id];
    const g = gpuOf(id);
    if (!s.base || !g) return null;
    return shareableUrl({ ...s.base, replay: s.recorder.log(g.sim.frame) });
  }
  function setReplayStatus(msg?: string): void {
    const text = msg ?? (player
      ? `Replaying ${player.log.events.length} recorded change(s) · ${player.remaining} to go`
      : '');
    setText('replay-status', text);
  }
  $button('replay-link').addEventListener('click', async () => {
    const url = replayLink();
    if (!url) return;
    const s = scenarios[editing];
    try {
      await navigator.clipboard.writeText(url);
      setReplayStatus(`Copied: seed ${params.seed}, ${s.recorder.count} change(s) over ${gpuOf(editing)?.sim.frame ?? 0} frames` +
        (s.recorder.truncated ? ' (log full: later changes are missing)' : ''));
    } catch {
      setReplayStatus('Clipboard unavailable: copy the link from the prompt.');
      window.prompt('Replay link', url);
    }
  });
  setReplayStatus();

  // Weather
  setupWeatherImport(
    { input: 'weather-place', button: 'weather-import', status: 'weather-status', windButton: 'weather-wind' },
    (tAmb, rhAmb) => {
      params.tAmb = tAmb;
      params.rhAmb = rhAmb;
      syncControlsUI(params);
      share.notifyChange();
    },
    (windSpeed, windFromDeg) => {
      params.windSpeed = windSpeed;
      params.windFromDeg = windFromDeg;
      syncControlsUI(params);
      share.notifyChange();
    },
  );

  // --- exports -------------------------------------------------------------------

  const compositeCanvas = document.createElement('canvas');
  const videoRecorder = new CanvasRecorder();
  let pendingPng = false;

  function exportStatus(msg: string, bad = false): void {
    setText('export-status', msg);
    setTextClass('export-status', 'bad', bad);
  }

  function compositePanels(): CompositePanel[] {
    return active().map((id) => {
      const c = id === 'A' ? canvas : canvasB;
      const p = paramsOf(id);
      return {
        source: c,
        label: compare ? `Scenario ${id}` : undefined,
        color: scenarios[id].color,
        marks: probes.list.map((pr) => ({
          x: (pr.x / p.domainW) * c.width,
          y: (1 - pr.y / p.domainH) * c.height,
          label: pr.id.toUpperCase(),
        })),
      };
    });
  }

  /** Runs right after the frame's submit, while the canvases still hold it. */
  function afterSubmitCapture(r: SliceGpu): void {
    if (!pendingPng && !videoRecorder.recording) return;
    const t = (gpuOf(editing) ?? r.a).sim.time;
    composite(compositeCanvas, compositePanels(), `wind_manager · t = ${t.toFixed(2)} s · seed ${params.seed}`);
    if (pendingPng) {
      pendingPng = false;
      compositeCanvas.toBlob((blob) => {
        if (blob) downloadBlob(blob, exportName(compare ? 'AB' : 'A', t, 'png'));
        exportStatus(blob ? 'PNG saved.' : 'PNG capture failed.', !blob);
      }, 'image/png');
    }
  }

  $button('export-csv').addEventListener('click', () => {
    for (const id of active()) {
      const s = scenarios[id];
      if (s.log.store.length === 0) continue;
      downloadText(s.log.store.toCsv(), exportName(`probes-${id}`, gpuOf(id)?.sim.time ?? 0, 'csv'));
    }
    exportStatus(`CSV: ${active().map((id) => `${id} ${scenarios[id].log.store.length} rows`).join(', ')}.`);
  });
  $button('export-png').addEventListener('click', () => {
    if (HARNESS) return;
    pendingPng = true;
    exportStatus(app.state === 'running' ? 'Capturing the next frame…' : 'The PNG is taken at the next rendered frame.');
  });
  $button('export-webm').addEventListener('click', async () => {
    const btn = $button('export-webm');
    if (videoRecorder.recording) {
      const blob = await videoRecorder.stop();
      btn.textContent = '● Record WebM';
      btn.classList.remove('active');
      downloadBlob(blob, exportName(compare ? 'AB' : 'A', gpuOf(editing)?.sim.time ?? 0, 'webm'));
      exportStatus(`WebM saved (${(blob.size / 1e6).toFixed(1)} MB).`);
      return;
    }
    try {
      composite(compositeCanvas, compositePanels());
      videoRecorder.start(compositeCanvas);
      btn.textContent = '■ Stop recording';
      btn.classList.add('active');
      exportStatus('Recording… (frames are captured as they render)');
    } catch (e) {
      exportStatus(e instanceof Error ? e.message : String(e), true);
    }
  });
  $button('export-vtk').addEventListener('click', async () => {
    try {
      const dump = await readFieldDump(editing);
      const bytes = fieldsToVtk(dump, `wind_manager slice scenario ${editing}`);
      downloadBlob(new Blob([bytes as BlobPart], { type: 'application/octet-stream' }), exportName(`fields-${editing}`, dump.time, 'vtk'));
      exportStatus(`VTK saved: ${dump.n[0]}×${dump.n[1]} cells, ${(bytes.length / 1e6).toFixed(1)} MB (ParaView: File → Open).`);
    } catch (e) {
      exportStatus(e instanceof Error ? e.message : String(e), true);
    }
  });

  /** Read the fields of a scenario back from the GPU. */
  async function readFieldDump(id: ScenarioId): Promise<FieldDump & { groundRow: Uint32Array }> {
    const r = app.resources;
    const g = gpuOf(id);
    if (!r || !g) throw new Error('No GPU fields to export yet.');
    const p = paramsOf(id);
    const f: Fields = g.sim.getFields();
    const n = f.n;
    const read = (b: GPUBuffer, bytes: number) => readBufferOnce(r.device, b, bytes);
    const [vel, T, q, pr, solid] = await Promise.all([
      read(f.vel0, n * 8), read(f.T0, n * 4), read(f.q0, n * 4), read(f.p0, n * 4), read(f.solid, f.solid.size),
    ]);
    const words = new Uint32Array(solid);
    return {
      dim: 2,
      n: [p.nx, p.ny, 1],
      h: [p.domainW / p.nx, p.domainH / p.ny, 1],
      vel: new Float32Array(vel),
      T: new Float32Array(T),
      q: new Float32Array(q),
      p: new Float32Array(pr),
      mask: words.subarray(0, n),
      groundRow: words.slice(2 * n + f.floorSlots, 2 * n + 2 * f.floorSlots),
      tAmb: p.tAmb,
      qAmb: ambientHumidity(p),
      time: g.sim.time,
    };
  }

  // --- harness -------------------------------------------------------------------

  const tool: SliceToolHarness = {
    setProbes: (defs) => probes.set(defs),
    async drain() {
      const r = app.resources;
      if (!r) return;
      await Promise.all([r.a.instruments.drain(), r.b?.instruments.drain()]);
      refreshTool();
    },
    csv: (id = 'A') => scenarios[id].log.store.toCsv(),
    columns: (id = 'A') => scenarios[id].log.store.columns().map((c) => c.key),
    chart(name: ChartName) {
      refreshTool();
      const c = charts[name];
      return { labels: c.labels, data: c.data.map((col) => Array.from(col, (v) => (v === undefined ? null : v))) };
    },
    setProbeQuantity(q) {
      probeQuantity.value = q;
      refreshTool();
    },
    compare: (on) => setCompare(on),
    edit: (id) => setEditing(id),
    replayLink: (id) => replayLink(id),
    latestRaw: (id = 'A') => scenarios[id].lastRaw,
    async cpuRecord(id = 'A') {
      const d = await readFieldDump(id);
      const p = paramsOf(id);
      return instrumentsCpu(
        { dim: 2, n: d.n, h: d.h, vel: d.vel, T: d.T, q: d.q, mask: d.mask, groundRow: d.groundRow, tAmb: d.tAmb, qAmb: d.qAmb, wind: windVector(p) },
        instrumentSource(p), settings, probes.list,
      );
    },
    async snapshotB() {
      const r = app.resources;
      if (!r?.targetB.texture) throw new Error('scenario B is not running');
      return textureToPngDataUrl(r.device, r.targetB.texture);
    },
    replayRemaining: () => player?.remaining ?? null,
    burst() {
      if (!triggerBurst(params)) return;
      recordBurst();
      syncBurstUI(params);
    },
  };

  // Not `beforeunload`, which also fires for navigations that then do not
  // happen; a persisted page may come back from the back/forward cache.
  window.addEventListener('pagehide', (e) => { if (!e.persisted) app.dispose(); });
  if (HARNESS) installSliceHarness(app, params, { applySimulationChanges, resetSim, tool });
  syncSeedUI();
  renderMarkers();
  refreshTool();
  void app.start();
}

main();

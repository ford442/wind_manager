import { defaultParams, type Params } from './sim/params';
import { setupControls, syncControlsUI } from './ui/controls';
import { setupPresets } from './ui/presets';
import { setupAdvanced, syncAdvancedUI } from './ui/advanced';
import { setupEmitterInteraction } from './ui/emitter';
import { emitterKey } from './ui/emitterKeys';
import { registerOffline } from './pwa';
import { bindViewPrefControls, initViewPrefs, labelSliders, viewPrefs } from './ui/viewPrefs';
import { setupEmitterPanel, syncEmitterPanelUI } from './ui/emitterPanel';
import { setupSliceExtras, syncSliceExtrasUI } from './ui/sliceExtras';
import { setupBurst, syncBurstUI } from './ui/burst';
import { setupShare } from './ui/share';
import { setupHelp } from './ui/help';
import { GRID_KEYS, applySavedState, loadStateFromHash, type ApplyStateResult, type SavedState } from './sim/state';
import { ReplayPlayer } from './sim/replay';
import { sliceNeeds } from './sim/tiers';
import { bindTierMenu } from './gpu/tierMenu';
import { GpuApp, type GpuAppState } from './gpu/app';
import { createCanvasSizer } from './gpu/canvasSize';
import { bindLoopControls } from './gpu/loopControls';
import { bindGpuStatusPanel } from './gpu/statusPanel';
import { installSliceHarness } from './sliceHarness';
import { setupSliceExports } from './slice/exports';
import { setupSliceEditor } from './slice/editor';
import { setupSliceReadout } from './slice/readout';
import { setupSliceScales } from './slice/scale';
import { createFrames } from './slice/frames';
import { buildScenarioGpu, destroySliceGpu, type SliceGpu, type TargetB } from './slice/gpu';
import { setupSlicePanel } from './slice/panel';
import { setupReplay } from './slice/replay';
import { createScenarios } from './slice/scenarios';
import { createSession } from './slice/session';
import { createToolHarness } from './slice/toolHarness';
import { $, $button, $canvas, $select, findById, setText, setTextClass } from './ui/dom';

/**
 * The slice app (index.html): parameters and UI live here for the page's
 * lifetime; everything on the GPU is a `SliceGpu`, which `GpuApp` builds on
 * start and again on a new device after a loss. This file wires the parts in
 * src/slice together:
 *
 * - session: the A/B state the CPU keeps
 * - scenarios: A/B on and off, which one is edited, grids, resets
 * - frames: what a simulation frame and a displayed frame do
 * - replay: replay links
 * - panel: the measure & compare panel
 * - editor: the scene editor (src/scene, shared with the yard)
 * - exports: CSV / PNG / WebM / VTK
 *
 * A run is a function of its seed, its settings and the simulation frames at
 * which they changed: what the replay links record (src/sim/replay.ts).
 * `GpuApp` runs as many simulation frames as real time asks for.
 *
 * `?harness` renders offscreen without a frame loop and exposes
 * `window.__wmSlice` (src/sliceHarness.ts) for the check scripts.
 */

/** Only the sim moves the picture: between its frames, redraw no faster than this (ms), for the panel's changes. */
const REDRAW_MS = 15;
const HARNESS = new URLSearchParams(location.search).has('harness');
initViewPrefs(HARNESS);
registerOffline(HARNESS);
const HARNESS_SIZE = { width: 1200, height: 400 };

const STATUS_TEXT: Record<GpuAppState, string> = {
  starting: 'initializing',
  running: 'running',
  idle: HARNESS ? 'harness' : 'paused (tab hidden)',
  recovering: 'recovering GPU…',
  stopped: 'stopped (GPU error)',
  failed: 'unavailable',
};

function main(): void {
  const params: Params = defaultParams();
  const hashState = loadStateFromHash();
  let loadedFromHash = false;
  let hashError: string | null = null;
  let player: ReplayPlayer<SavedState> | null = null;
  if (hashState && 'state' in hashState) {
    // A replay link runs exactly what was recorded (see applySavedState).
    applySavedState(params, hashState.state, { exact: Boolean(hashState.state.replay) });
    loadedFromHash = true;
    if (hashState.state.replay?.events.length) player = new ReplayPlayer(hashState.state.replay, GRID_KEYS);
  } else if (hashState && 'error' in hashState) {
    hashError = hashState.error;
  }

  const session = createSession(params, () => app.resources);
  // Read and change the range only through `scales`; the control reports to the share link.
  const scales = setupSliceScales(session, {
    legendHost: $('legend'),
    controlHost: $('scale-range'),
    changed: () => share.notifyChange(),
  });
  if (hashState && 'state' in hashState) scales.load(hashState.state.scales);

  const canvases = { A: $canvas('c'), B: $canvas('c-b') };
  const wraps = { A: $('wrap-a'), B: $('wrap-b') };
  const targetB: TargetB = HARNESS ? { offscreen: HARNESS_SIZE } : { canvas: canvases.B };

  const app: GpuApp<SliceGpu> = new GpuApp<SliceGpu>({
    label: 'wind_manager',
    canvas: canvases.A,
    container: wraps.A,
    offscreen: HARNESS ? HARNESS_SIZE : null,
    // Grid, droplet pool per GPU (src/sim/tiers.ts). The slice's shaders also
    // validate on a compatibility-mode device (OpenGL ES / D3D11 class GPUs).
    tiers: {
      page: 'slice',
      needs: sliceNeeds,
      apply: (tier) => scenarios.applyTier(tier),
      compat: true,
    },
    spans: ['solver', 'render'],
    pixelSpans: ['render'],
    build: async (gpu, format) => {
      const a = await buildScenarioGpu(gpu.device, format, session.paramsOf('A'), 'A');
      const r: SliceGpu = { device: gpu.device, format, a, b: null, targetB: { context: null, texture: null } };
      if (session.compare) await scenarios.attachB(r);
      return r;
    },
    destroy: destroySliceGpu,
    // A new device starts from t = 0 with the current parameters.
    onReady: (r) => {
      bindScenarios(r);
      syncAllUI();
      syncTierMenu();
      loopControls.sync();
      scenarios.resetSim();
    },
    sim: {
      state: () => (params.paused ? 'paused' : 'running'),
      frameSeconds: () => params.dt * params.substeps,
      record: (r, s) => frames.step(r, s),
      span: 'solver',
      prepareBenchmark: (r) => r.a.drops.fill(r.device.queue, session.paramsOf('A')),
    },
    frame: (r, f) => frames.draw(r, f),
    redrawMs: REDRAW_MS,
    onRenderScale: () => sizerB?.invalidate(),
    // A resized canvas would break the video.
    holdRenderScale: () => sliceExports.recording,
    afterSubmit: (r) => {
      r.a.instruments.collect();
      r.b?.instruments.collect();
      r.a.renderer.collect();
      r.b?.renderer.collect();
      readout.afterSubmit(r);
      sliceExports.capture();
    },
    afterFrame: (r) => {
      frames.updateHud(r);
      scales.sync();
      readout.sync();
    },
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
  const sizerB = HARNESS ? null : createCanvasSizer({
    container: wraps.B,
    canvas: canvases.B,
    scale: () => app.renderScale,
    maxTexture: () => app.gpu?.device.limits.maxTextureDimension2D,
  });

  function syncAllUI(): void {
    syncControlsUI(params);
    syncAdvancedUI(params);
    syncEmitterPanelUI(params);
    syncBurstUI(params);
    syncSliceExtrasUI();
    editor.sync();
    panel.syncSeed();
    panel.renderMarkers();
  }

  const replay = setupReplay(session, player, { syncAllUI });
  const scenarios = createScenarios(session, {
    resources: () => app.resources,
    target: targetB,
    wraps,
    replay,
    hooks: {
      syncAllUI,
      renderMarkers: () => {
        panel.renderMarkers();
        editor.sync();
      },
      refreshTool: () => panel.refresh(),
      bindSamples: (r) => bindScenarios(r),
      notifyShare: () => share.notifyChange(),
    },
  });
  const loopControls = bindLoopControls(
    { speed: $select('sim-speed'), step: $button('sim-step'), scale: $select('render-scale') }, app, scenarios.pauseSim,
  );

  setupControls(params, {
    onReset: () => {
      session.stash.paused = params.paused;
      scenarios.resetSim();
    },
    // Rewrite the mask in place (no reset): the next substep's boundary pass
    // clears velocity inside the new solids.
    onSolidObstacles: () => {
      const g = session.gpuOf(session.editing);
      const r = app.resources;
      if (g && r) g.sim.getFields().writeSolids(r.device.queue, params);
      share.notifyChange();
    },
  });
  const share = setupShare(params, {
    onApply: (result: ApplyStateResult) => scenarios.applySimulationChanges(result),
    loadedFromHash,
    hashNotes: (hashState && 'state' in hashState && hashState.notes) || [],
    hashError,
    keepHash: replay.playing,
    scales: { settings: session.scales, load: scales.load },
  });
  setupPresets(params, {
    onApply: () => {
      scenarios.applySimulationChanges();
      share.notifyChange();
    },
  });
  const advanced = setupAdvanced(params, {
    onPause: scenarios.pauseSim,
    onApply: (result: ApplyStateResult) => {
      scenarios.applySimulationChanges(result);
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
    const g = session.gpuOf(session.editing);
    if (g) session.scenarios[session.editing].recorder.burst(g.sim.frame);
  };
  setupBurst(params, recordBurst);
  setupHelp();
  const emittersChanged = () => {
    syncEmitterPanelUI(params);
    syncBurstUI(params);
    share.notifyChange();
  };
  const readout = setupSliceReadout(session, {
    canvases, wraps, panel: $('readout'), toggle: $button('read-toggle'),
  });
  for (const c of [canvases.A, canvases.B]) {
    setupEmitterInteraction(c, params, emittersChanged, () => readout.active || editor.active);
  }
  const editor = setupSliceEditor(session, {
    canvases, wraps, host: $('scene-editor'),
    onActive: (on) => { if (on) readout.exit(); },
    changed: () => share.notifyChange(),
  });
  // One mode at a time on the canvas (capture: before the readout's own listener).
  $button('read-toggle').addEventListener('click', () => editor.exit(), { capture: true });
  // Pause / resume applies to both scenarios.
  $button('pause').addEventListener('click', () => {
    session.stash.paused = params.paused;
  });

  // --- keyboard, palette, reduced motion ----------------------------------------

  const a11yStatus = findById('a11y-status', HTMLElement);
  const announce = (msg: string) => { if (a11yStatus) a11yStatus.textContent = msg; };
  for (const id of ['A', 'B'] as const) {
    // Focusing the other scenario's canvas edits that one, as a click does.
    canvases[id].addEventListener('focus', () => {
      if (session.compare && id !== session.editing) scenarios.setEditing(id);
    });
    canvases[id].addEventListener('keydown', (e) => {
      if (editor.active) {
        if (editor.key(e)) e.preventDefault();
        return;
      }
      const msg = emitterKey(params, e);
      if (msg === null) return;
      e.preventDefault();
      emittersChanged();
      announce(msg);
    });
  }
  labelSliders();
  bindViewPrefControls(
    findById('palette-select', HTMLSelectElement),
    findById('reduce-motion', HTMLInputElement),
    (reduce) => { if (reduce) scenarios.pauseSim(); },
  );
  if (viewPrefs.reduceMotion && !HARNESS && !replay.playing) {
    scenarios.pauseSim();
    announce('Paused because reduced motion is on. Press Resume to run the simulation.');
  }

  // --- frames, measure & compare, exports ------------------------------------------

  const frames = createFrames(session, app, {
    canvasB: canvases.B,
    sizerB,
    replay,
    scales,
    refreshTool: () => panel.refresh(),
    notifyInstability: (message) => advanced.notifyInstability(message),
  });
  const panel = setupSlicePanel(session, {
    canvases,
    wraps,
    scenarios,
    notifyShare: () => share.notifyChange(),
  });
  const sliceExports = setupSliceExports(session, app, { canvases, harness: HARNESS, scales });
  /** Route each scenario's GPU results (samples, extents, readings) to the page. */
  function bindScenarios(r: SliceGpu): void {
    frames.bindSamples(r);
    scales.bind(r);
    readout.bind(r);
  }

  // Not `beforeunload`, which also fires for navigations that then do not
  // happen; a persisted page may come back from the back/forward cache.
  window.addEventListener('pagehide', (e) => { if (!e.persisted) app.dispose(); });
  if (HARNESS) {
    installSliceHarness(app, params, {
      applySimulationChanges: scenarios.applySimulationChanges,
      resetSim: scenarios.resetSim,
      scales: scales.store,
      tool: createToolHarness({ session, app, scenarios, panel, replay, exports: sliceExports, recordBurst }),
    });
  }
  panel.syncSeed();
  panel.renderMarkers();
  panel.refresh();
  void app.start();
}

main();

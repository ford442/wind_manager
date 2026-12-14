import { defaultParams, type Params } from './sim/params';
import { createFields } from './sim/fields';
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
import { setupControls } from './ui/controls';
import { setupPresets } from './ui/presets';
import { setupAdvanced } from './ui/advanced';
import { setupEmitterInteraction } from './ui/emitter';
import { setupEmitterPanel, syncEmitterPanelUI } from './ui/emitterPanel';
import { setupSliceExtras } from './ui/sliceExtras';
import { setupBurst, syncBurstUI } from './ui/burst';
import { setupShare } from './ui/share';
import { setupHelp } from './ui/help';
import { applySavedState, loadStateFromHash, type ApplyStateResult } from './sim/state';
import { tickBurst } from './sim/burst';
import { requiredLimits } from './sim/limits';
import { GpuApp, type FrameContext, type GpuAppState } from './gpu/app';
import { formatSpanTimes } from './gpu/profiler';
import { bindGpuStatusPanel } from './gpu/statusPanel';
import { installSliceHarness } from './sliceHarness';
import { $, $button, setText, setTextClass } from './ui/dom';

/**
 * The slice app (index.html): parameters and UI live here for the page's
 * lifetime; everything on the GPU is a `SliceGpu`, which `GpuApp` builds on
 * start and again on a new device after a loss.
 *
 * `?harness` renders offscreen without a frame loop and exposes
 * `window.__wmSlice` (src/sliceHarness.ts) for scripts/parity.mjs.
 */

const DIAG_INTERVAL = 30;
const HARNESS = new URLSearchParams(location.search).has('harness');

/** Every GPU resource of the slice on one device. */
export interface SliceGpu {
  device: GPUDevice;
  drops: Droplets;
  tracers: TracerSystem;
  sim: Sim;
  renderer: Renderer;
  env: EnvironmentRenderer;
  diagnostics: FieldDiagnosticsBuffers;
}

async function buildSliceGpu(device: GPUDevice, format: GPUTextureFormat, params: Params): Promise<SliceGpu> {
  const fields = createFields(device, params);
  const drops = createDroplets(device, params);
  const tracers = await createTracerSystem(device);
  const sim = await createSim(device, fields, drops, tracers, params);
  const renderer = await createRenderer(device, format, fields, drops, tracers, params);
  const env = await createEnvironmentRenderer(device, format);
  const diagnostics = createFieldDiagnosticsBuffers(device, params.nx * params.ny);
  return { device, drops, tracers, sim, renderer, env, diagnostics };
}

function destroySliceGpu(r: SliceGpu): void {
  r.sim.getFields().destroy();
  r.drops.destroy();
  r.tracers.destroy();
  r.diagnostics.destroy();
}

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
  if (hashState && 'state' in hashState) {
    applySavedState(params, hashState.state);
    loadedFromHash = true;
  } else if (hashState && 'error' in hashState) {
    hashError = hashState.error;
  }

  const canvas = $<HTMLCanvasElement>('c');
  const app: GpuApp<SliceGpu> = new GpuApp<SliceGpu>({
    label: 'wind_manager',
    canvas,
    container: document.querySelector('.canvas-wrap') as HTMLElement,
    offscreen: HARNESS ? { width: 1200, height: 400 } : null,
    limits: () => requiredLimits(params),
    spans: ['solver', 'render'],
    build: (gpu, format) => buildSliceGpu(gpu.device, format, params),
    destroy: destroySliceGpu,
    // A new device starts from t = 0 with the current parameters.
    onReady: resetSim,
    frame: recordFrame,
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

  /** Rebuild the grid buffers if nx×ny changed, then reset. No-op without a device. */
  function applySimulationChanges(result?: ApplyStateResult): void {
    const r = app.resources;
    if (!r) return;
    const fields = r.sim.getFields();
    if (result?.needsGridRebuild || fields.n !== params.nx * params.ny) {
      fields.destroy();
      const next = createFields(r.device, params);
      r.sim.setFields(next);
      r.renderer.rebuildBindGroups(next);
      r.diagnostics.resize(r.device, params.nx * params.ny);
    }
    resetSim();
    syncEmitterPanelUI(params);
    syncBurstUI(params);
  }

  function resetSim(): void {
    const r = app.resources;
    r?.sim.reset(params);
    r?.env.reset();
  }

  function pauseSim(): void {
    params.paused = true;
    $button('pause').textContent = 'Resume';
  }

  setupControls(params, {
    onReset: resetSim,
    // Rewrite the mask in place (no reset): the next substep's boundary pass
    // clears velocity inside the new solids.
    onSolidObstacles: () => {
      const r = app.resources;
      r?.sim.getFields().writeSolids(r.device.queue, params);
      share.notifyChange();
    },
  });
  const share = setupShare(params, {
    onApply: (result: ApplyStateResult) => applySimulationChanges(result),
    loadedFromHash,
    hashError,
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
  setupBurst(params);
  setupHelp();
  setupEmitterInteraction(canvas, params, () => {
    syncEmitterPanelUI(params);
    syncBurstUI(params);
    share.notifyChange();
  });

  // --- frames ------------------------------------------------------------------

  let wasBursting = false;

  /**
   * One command buffer per frame: sim substeps (+ tracers), environment state
   * update, then the field + environment render pass. The environment binds
   * the post-step velocity buffer directly; nothing is mapped.
   */
  function recordFrame(r: SliceGpu, f: FrameContext): void {
    if (!params.paused) {
      tickBurst(params, f.dt);
      r.sim.step(params, f.enc, f.timing('solver'));
    }
    const bursting = params.burstRemaining > 0;
    if (bursting || wasBursting) syncBurstUI(params);
    wasBursting = bursting;

    const fields = r.sim.getFields();
    r.renderer.rebuildBindGroups(fields);
    r.env.update(f.enc, params, fields, r.sim.time, f.dt, f.width, f.height);
    const env = r.env;
    r.renderer.draw(
      f.enc, f.view, params, fields, f.width, f.height,
      (pass) => env.draw(pass, params),
      f.timing('render'),
    );
  }

  let diagBusy = false;

  function updateHud(r: SliceGpu): void {
    setText('fps', app.stats.fps.toFixed(0));
    setText('sim-time', `${r.sim.time.toFixed(1)} s`);
    setText('gpu-time', formatSpanTimes(app.profiler));
    if (r.sim.frame % DIAG_INTERVAL === 0 && !diagBusy && !params.paused) {
      diagBusy = true;
      runDiagnostics(r)
        .catch((error: unknown) => console.error('diagnostics failed', error))
        .finally(() => { diagBusy = false; });
    }
  }

  async function runDiagnostics(r: SliceGpu): Promise<void> {
    const sample = await sampleFieldDiagnostics(r.device, r.diagnostics, r.sim.getFields(), r.drops);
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

  window.addEventListener('beforeunload', () => app.dispose());
  if (HARNESS) installSliceHarness(app, params, { applySimulationChanges, resetSim });
  void app.start();
}

main();

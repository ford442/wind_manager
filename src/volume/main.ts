import { GpuLimitError, requestGpuDeviceWithLimits, type GpuContext, type NumericLimit } from '../gpu/device';
import { GpuApp, type FrameContext, type GpuAppState } from '../gpu/app';
import { formatSpanTimes } from '../gpu/profiler';
import { bindGpuStatusPanel } from '../gpu/statusPanel';
import { YardCamera } from './camera';
import { createVolumeFields, type VolumeFields } from './fields';
import {
  VOLUME_GRIDS, checkVolumeBuffers, formatBytes, gridById, largestVolumeBuffer, volumeBufferTable,
} from './grid';
import {
  MAX_EMITTERS, VOLUME_PRESETS, airEmitter, clampVolumeEmitter, defaultVolumeParams, waterEmitter, waterFlowGs,
  type VolumeEmitter, type VolumeParams,
} from './params';
import { createProbeBuffers, probeVolume, type ProbeBuffers, type VolumeProbe } from './probe';
import { createYardRenderer, viewports, type YardRenderer } from './scene';
import { createVolumeSim, type VolumeSim } from './step';
import { installVolumeHarness } from './harness';
import { formatPhysics, physicsRange } from '../ui/physicsRange';

/**
 * Yard volume app (volume.html). One canvas, one command buffer per frame:
 * solver substeps, tree-sway update, opaque yard pass, raymarch + side view.
 * Parameters, camera and UI live for the page's lifetime; the GPU side is a
 * `VolumeGpu` that `GpuApp` builds on start and again after a device loss.
 *
 * `?harness` renders into an offscreen texture, does not start the frame loop
 * and exposes `window.__wmVolume` (src/volume/harness.ts) for
 * scripts/volume-acceptance.mjs and scripts/parity.mjs.
 */

const $ = <T extends HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`#${id} missing`);
  return el as T;
};

/** Every GPU resource of the yard volume on one device. */
export interface VolumeGpu {
  device: GPUDevice;
  fields: VolumeFields;
  sim: VolumeSim;
  renderer: YardRenderer;
  probe: ProbeBuffers;
}

/** Limits the volume's shaders and buffers depend on (same policy as the slice). */
function volumeLimits(largest: number, maxDroplets: number): Record<NumericLimit, number> {
  return {
    // `update` (droplets.wgsl) binds 8 storage buffers; scene vertex/fragment stages bind 7.
    maxStorageBuffersPerShaderStage: 8,
    maxStorageBufferBindingSize: largest,
    maxBufferSize: largest,
    maxUniformBuffersPerShaderStage: 2,
    maxBindingsPerBindGroup: 11,
    maxComputeWorkgroupsPerDimension: Math.ceil(maxDroplets / 128),
    maxComputeInvocationsPerWorkgroup: 128,
    maxComputeWorkgroupSizeX: 128,
  };
}

/**
 * Ask for buffer limits that fit the largest offered grid, so the grid select
 * can switch without a new device; if the adapter cannot, settle for the
 * selected grid. Every buffer of the selected grid is checked before anything
 * is allocated.
 */
async function requestVolumeDevice(params: VolumeParams): Promise<GpuContext> {
  const largest = largestVolumeBuffer(params.maxDroplets);
  try {
    return await requestGpuDeviceWithLimits(volumeLimits(largest, params.maxDroplets), (limits) => {
      const problem = checkVolumeBuffers(volumeBufferTable(gridById(params.gridId), params.maxDroplets), limits);
      if (problem) throw new GpuLimitError(problem.limit, problem.row.bytes, problem.available);
    });
  } catch (e) {
    if (!(e instanceof GpuLimitError) || e.limit !== 'maxStorageBufferBindingSize' && e.limit !== 'maxBufferSize') throw e;
    const own = Math.max(...volumeBufferTable(gridById(params.gridId), params.maxDroplets).map((r) => r.bytes));
    if (own >= largest) throw e;
    return requestGpuDeviceWithLimits(volumeLimits(own, params.maxDroplets));
  }
}

async function buildVolumeGpu(device: GPUDevice, format: GPUTextureFormat, params: VolumeParams): Promise<VolumeGpu> {
  const fields = createVolumeFields(device, params);
  const sim = await createVolumeSim(device, fields);
  const renderer = await createYardRenderer(device, format);
  const probe = createProbeBuffers(device, fields, params.maxDroplets);
  return { device, fields, sim, renderer, probe };
}

function destroyVolumeGpu(r: VolumeGpu): void {
  r.fields.destroy();
  r.probe.destroy();
  r.renderer.destroy();
}

function main(): void {
  const harness = new URLSearchParams(location.search).has('harness');
  const params = defaultVolumeParams();
  const camera = new YardCamera();
  const canvas = $<HTMLCanvasElement>('c');

  const app: GpuApp<VolumeGpu> = new GpuApp<VolumeGpu>({
    label: 'wind_manager volume',
    canvas,
    container: canvas.parentElement as HTMLElement,
    offscreen: harness ? { width: 960, height: 600 } : null,
    limits: () => volumeLimits(largestVolumeBuffer(params.maxDroplets), params.maxDroplets),
    requestDevice: () => requestVolumeDevice(params),
    // GPU time of the solver substeps and of the scene. This is the number to
    // read for "interactive at the budget" on real hardware (frame ms alone
    // includes vsync waits).
    spans: ['solver', 'scene'],
    build: (gpu, format) => buildVolumeGpu(gpu.device, format, params),
    destroy: destroyVolumeGpu,
    onReady: () => {
      // A new device starts from t = 0 with the current parameters.
      probe = null;
      reset();
      renderBufferTable();
    },
    frame: recordFrame,
    afterFrame: afterFrame,
    onState: onAppState,
    onGpuError: (_kind, message) => {
      window.__wmVolumeError = message;
      return 'stop';
    },
  });
  const showPanel = bindGpuStatusPanel($('gpu-error'), app);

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
  }

  /** Reallocate the grid buffers for `params.gridId`; false (and nothing changed) if they do not fit. */
  function rebuildGrid(): boolean {
    const r = app.resources;
    if (!r) return true; // the next build uses the new grid
    const table = volumeBufferTable(gridById(params.gridId), params.maxDroplets);
    const problem = checkVolumeBuffers(table, r.device.limits);
    if (problem) {
      alert(`${problem.row.name} needs ${formatBytes(problem.row.bytes)}; this device allows ${formatBytes(problem.available)} (${problem.limit}).`);
      return false;
    }
    r.fields.destroy();
    r.probe.destroy();
    r.fields = createVolumeFields(r.device, params);
    r.probe = createProbeBuffers(r.device, r.fields, params.maxDroplets);
    r.sim.setFields(r.fields);
    reset();
    renderBufferTable();
    return true;
  }

  function writeSolids(): void {
    const r = app.resources;
    r?.fields.writeSolids(r.device.queue, params);
  }

  // --- Frame ----------------------------------------------------------------

  let probe: VolumeProbe | null = null;
  let probeBusy = false;
  let lastProbe = 0;

  /** Each frame advances `substeps × dt` of sim time; the scene animates by the same step. */
  function recordFrame(r: VolumeGpu, f: FrameContext): void {
    handleWalkKeys(f.dt);
    if (!params.paused) r.sim.step(params, f.enc, f.timing('solver'));
    r.renderer.draw({
      enc: f.enc, target: f.view, width: f.width, height: f.height, fields: r.fields, params, camera,
      time: r.sim.time, dt: params.paused ? 0 : params.substeps * params.dt, timing: f.timing('scene'),
    });
  }

  function afterFrame(r: VolumeGpu): void {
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
  }

  function renderHud(r: VolumeGpu): void {
    const g = r.fields.grid;
    const { fps, frameMs } = app.stats;
    const lines = [
      `${fps.toFixed(0)} fps · ${frameMs.toFixed(1)} ms/frame · t = ${r.sim.time.toFixed(1)} s`,
      `grid ${g.nx}×${g.ny}×${g.nz} · latent ${params.latentOn ? 'ON' : 'OFF'} · ${params.pressureCycles} V-cycles`,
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

  const keys = new Set<string>();
  window.addEventListener('keydown', (e) => {
    if ((e.target as HTMLElement).tagName === 'INPUT') return;
    keys.add(e.key.toLowerCase());
  });
  window.addEventListener('keyup', (e) => keys.delete(e.key.toLowerCase()));
  function handleWalkKeys(dt: number): void {
    if (camera.mode !== 'walk') return;
    const speed = 3 * dt;
    const f = (keys.has('w') || keys.has('arrowup') ? 1 : 0) - (keys.has('s') || keys.has('arrowdown') ? 1 : 0);
    const s = (keys.has('d') || keys.has('arrowright') ? 1 : 0) - (keys.has('a') || keys.has('arrowleft') ? 1 : 0);
    if (f || s) camera.move(f * speed, s * speed);
  }
  let drag: { x: number; y: number; pan: boolean } | null = null;
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('pointerdown', (e) => {
    canvas.setPointerCapture(e.pointerId);
    drag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey };
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x;
    const dy = e.clientY - drag.y;
    drag.x = e.clientX;
    drag.y = e.clientY;
    if (drag.pan) camera.pan(dx, dy);
    else camera.rotate(dx, dy);
  });
  canvas.addEventListener('pointerup', () => { drag = null; });
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    camera.zoom(e.deltaY);
  }, { passive: false });
  canvas.addEventListener('dblclick', (e) => {
    const vp = viewports(params, canvas.width, canvas.height).yard;
    const em = params.emitters[selected];
    if (!vp || !em) return;
    const rect = canvas.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const py = ((e.clientY - rect.top) / rect.height) * canvas.height;
    if (px < vp[0] || py < vp[1] || px > vp[0] + vp[2] || py > vp[1] + vp[3]) return;
    const ndcX = ((px - vp[0]) / vp[2]) * 2 - 1;
    const ndcY = 1 - ((py - vp[1]) / vp[3]) * 2;
    const ray = camera.ray(ndcX, ndcY, vp[2] / vp[3]);
    if (ray.d[1] >= -1e-3) return;
    const t = -ray.o[1] / ray.d[1];
    em.x = ray.o[0] + ray.d[0] * t;
    em.z = ray.o[2] + ray.d[2] * t;
    clampVolumeEmitter(em);
    params.sideZ = em.z;
    syncUi();
  });

  // --- Panel ------------------------------------------------------------------

  let selected = 0;
  const presetSel = $<HTMLSelectElement>('preset');
  for (const pr of VOLUME_PRESETS) presetSel.add(new Option(pr.label, pr.id));
  const gridSel = $<HTMLSelectElement>('grid');
  for (const g of VOLUME_GRIDS) gridSel.add(new Option(g.label, g.id));

  function applyPreset(id: string): void {
    VOLUME_PRESETS.find((p) => p.id === id)?.apply(params);
    selected = 0;
    reset();
    syncUi();
  }

  const bindCheck = (id: string, get: () => boolean, set: (v: boolean) => void) => {
    const el = $<HTMLInputElement>(id);
    el.addEventListener('change', () => { set(el.checked); syncUi(); });
    return () => { el.checked = get(); };
  };
  const bindRange = (id: string, get: () => number, set: (v: number) => void, fmt: (v: number) => string) => {
    const el = $<HTMLInputElement>(id);
    el.addEventListener('input', () => { set(Number(el.value)); syncUi(); });
    return () => { el.value = String(get()); $(`${id}-v`).textContent = fmt(get()); };
  };
  const bindSelect = <T extends string>(id: string, get: () => T, set: (v: T) => void) => {
    const el = $<HTMLSelectElement>(id);
    el.addEventListener('change', () => { set(el.value as T); syncUi(); });
    return () => { el.value = get(); };
  };

  const syncers = [
    bindCheck('latent', () => params.latentOn, (v) => { params.latentOn = v; }),
    bindCheck('solids', () => params.solidObstacles, (v) => {
      params.solidObstacles = v;
      writeSolids();
    }),
    bindRange(physicsRange($<HTMLInputElement>('tamb'), 'tAmb').id, () => params.tAmb,
      (v) => { params.tAmb = v; }, (v) => formatPhysics('tAmb', v)),
    bindRange(physicsRange($<HTMLInputElement>('rh'), 'rhAmb').id, () => params.rhAmb,
      (v) => { params.rhAmb = v; }, (v) => formatPhysics('rhAmb', v)),
    bindSelect('grid', () => params.gridId, (v) => {
      const prev = params.gridId;
      params.gridId = v;
      if (!rebuildGrid()) params.gridId = prev;
    }),
    bindSelect('view-mode', () => params.viewMode, (v) => { params.viewMode = v; }),
    bindSelect('camera-mode', () => camera.mode, (v) => { camera.mode = v; params.cameraMode = v; }),
    bindCheck('show-volume', () => params.showVolume, (v) => { params.showVolume = v; }),
    bindRange('contrast', () => params.volumeContrast, (v) => { params.volumeContrast = v; }, (v) => `${v}`),
    bindCheck('show-drops', () => params.showDroplets, (v) => { params.showDroplets = v; }),
    bindCheck('show-grass', () => params.showGrass, (v) => { params.showGrass = v; }),
    bindRange('side-z', () => params.sideZ, (v) => { params.sideZ = v; }, (v) => v.toFixed(2)),
    bindSelect('side-field', () => params.sideField, (v) => { params.sideField = v; }),
  ];

  $('load-preset').addEventListener('click', () => applyPreset(presetSel.value));
  $('reset').addEventListener('click', reset);
  $('pause').addEventListener('click', () => {
    params.paused = !params.paused;
    $('pause').textContent = params.paused ? 'Resume' : 'Pause';
  });
  $('add-water').addEventListener('click', () => addEmitter(waterEmitter(camera.target[0], camera.target[2])));
  $('add-air').addEventListener('click', () => addEmitter(airEmitter(camera.target[0], camera.target[2])));
  $('remove-emitter').addEventListener('click', () => {
    if (params.emitters.length === 0) return;
    params.emitters.splice(selected, 1);
    selected = Math.max(0, Math.min(selected, params.emitters.length - 1));
    syncUi();
  });
  $<HTMLSelectElement>('emitter-select').addEventListener('change', (e) => {
    selected = Number((e.target as HTMLSelectElement).value);
    syncUi();
  });

  function addEmitter(em: VolumeEmitter): void {
    if (params.emitters.length >= MAX_EMITTERS) return;
    clampVolumeEmitter(em);
    params.emitters.push(em);
    selected = params.emitters.length - 1;
    syncUi();
  }

  const EMITTER_FIELDS: [keyof VolumeEmitter, string, number, number, number][] = [
    ['x', 'x (m)', 0, 32, 0.1], ['z', 'z (m)', 0, 16, 0.1], ['y', 'height (m)', 0.1, 7, 0.05],
    ['size', 'nozzle radius (m)', 0.02, 1.5, 0.02], ['angleDeg', 'tilt from vertical (°)', 0, 180, 1],
    ['azimuthDeg', 'azimuth (°, 0 = +x)', -180, 180, 1], ['spreadDeg', 'cone half-angle (°)', 0, 60, 1],
    ['speed', 'speed (m/s)', 0, 30, 0.5], ['rate', 'parcels or impulses (/s)', 0, 150000, 1000],
    ['dropsPerParcel', 'drops per parcel', 1, 500, 1],
    ['rMinUm', 'smallest drop (µm)', 5, 2000, 5], ['rMaxUm', 'largest drop (µm)', 5, 2000, 5],
  ];
  function renderEmitterFields(): void {
    const sel = $<HTMLSelectElement>('emitter-select');
    sel.innerHTML = '';
    params.emitters.forEach((em, i) => sel.add(new Option(`${i + 1}: ${em.type === 'water' ? 'hose' : 'fan'}`, String(i))));
    sel.value = String(selected);
    const host = $('emitter-fields');
    host.innerHTML = '';
    const em = params.emitters[selected];
    if (!em) return;
    if (em.type === 'water') {
      const flow = document.createElement('div');
      flow.className = 'hint';
      flow.textContent = `Water flow ≈ ${waterFlowGs(em).toFixed(0)} g/s (${(waterFlowGs(em) * 0.06).toFixed(1)} L/min)`;
      host.append(flow);
    }
    for (const [key, label, min, max, step] of EMITTER_FIELDS) {
      if (em.type === 'air' && (key === 'dropsPerParcel' || key === 'rMinUm' || key === 'rMaxUm')) continue;
      const row = document.createElement('label');
      row.className = 'row';
      row.textContent = label;
      const input = document.createElement('input');
      input.type = 'number';
      Object.assign(input, { min, max, step, value: String(Number(em[key]).toFixed(step < 1 ? 2 : 0)) });
      input.addEventListener('change', () => {
        (em as unknown as Record<string, number>)[key] = Number(input.value);
        clampVolumeEmitter(em);
        if (key === 'z') params.sideZ = em.z;
        syncUi();
      });
      row.append(input);
      host.append(row);
    }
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

  window.addEventListener('beforeunload', () => app.dispose());
  if (harness) installVolumeHarness(app, params, { applyPreset, reset, rebuildGrid, writeSolids });
  void app.start();
}

main();

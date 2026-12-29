import { DIST_LABEL, DROP_SIZE_DISTS, clampDropSize, isDropSizeDist, sauterRadius } from '../physics/dropsize';
import { TERRAIN_KINDS, TERRAIN_LABEL, isTerrainKind } from '../sim/terrain';
import { buildPhysicsExtras } from '../ui/physicsExtras';
import { formatPhysics, physicsRange } from '../ui/physicsRange';
import { $, $input, $select, createEl } from '../ui/dom';
import type { YardCamera } from './camera';
import type { VolumeFields } from './fields';
import { formatBytes, volumeBufferTable } from './grid';
import { pointerLocked } from './input';
import {
  MAX_EMITTERS, VOLUME_PRESETS, airEmitter, clampVolumeEmitter, waterEmitter, waterFlowGs,
  isCameraMode, isQuality, isSideAxis, isSideField, isTonemapper, isViewMode,
  type NumericEmitterKey, type VolumeEmitter, type VolumeParams,
} from './params';
import { tierGrids } from './tiers';
import { VOLUME_DOMAIN } from './grid';
import type { Tier } from '../gpu/tiers';

/**
 * The yard's control panel: presets, the parameter controls, the source editor
 * and the GPU buffer table. `syncUi` writes the parameters back into the
 * controls after anything else changed them.
 */
export interface VolumePanel {
  syncUi: () => void;
  applyPreset: (id: string) => void;
  /** The grids the device's tier offers. */
  setTier: (tier: Tier) => void;
  renderBufferTable: () => void;
  /** Put the selected source on the ground at (x, z). */
  moveSource: (x: number, z: number) => void;
}

export function setupVolumePanel(
  params: VolumeParams,
  camera: YardCamera,
  canvas: HTMLCanvasElement,
  deps: {
    /** The current GPU set's buffers (null without a device). */
    resources: () => { device: GPUDevice; fields: VolumeFields } | null;
    reset: () => void;
    /** Reallocate for the selected grid and ground; false if they do not fit. */
    rebuildGrid: () => boolean;
    /** The buffers were built for another grid or ground than `params` asks for. */
    worldChanged: (f: VolumeFields) => boolean;
    applySolids: () => Promise<void>;
  },
): VolumePanel {
  let selected = 0;
  const presetSel = $select('preset');
  for (const pr of VOLUME_PRESETS) presetSel.add(new Option(pr.label, pr.id));
  const gridSel = $select('grid');
  for (const g of tierGrids(params.tier)) gridSel.add(new Option(g.label, g.id));

  function applyPreset(id: string): void {
    VOLUME_PRESETS.find((p) => p.id === id)?.apply(params);
    selected = 0;
    // A preset on other ground re-places the yard (rebuildGrid resets).
    const f = deps.resources()?.fields;
    if (!f || !deps.worldChanged(f) || !deps.rebuildGrid()) deps.reset();
    syncUi();
  }

  const terrainSel = $select('terrain');
  for (const k of TERRAIN_KINDS) terrainSel.add(new Option(TERRAIN_LABEL[k], k));
  /** Re-place the yard on the selected ground (re-voxelize, restart). */
  function changeTerrain(): void {
    const f = deps.resources()?.fields;
    if (f && deps.worldChanged(f)) deps.rebuildGrid();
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
      void deps.applySolids();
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
      if (!deps.rebuildGrid()) params.gridId = prev;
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
      if (v !== 'walk' && pointerLocked(canvas)) document.exitPointerLock();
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
    bindSelect('side-axis', isSideAxis, () => params.sideAxis, (v) => { params.sideAxis = v; }),
    // One slider for the slice's position, along whichever axis it cuts.
    () => {
      const el = $input('side-pos');
      const x = params.sideAxis === 'x';
      el.max = String(x ? VOLUME_DOMAIN.w : VOLUME_DOMAIN.d);
      $('side-pos-label').textContent = `Slice ${params.sideAxis} (m)`;
    },
    bindRange('side-pos', () => (params.sideAxis === 'x' ? params.sideX : params.sideZ), (v) => {
      if (params.sideAxis === 'x') params.sideX = v;
      else params.sideZ = v;
    }, (v) => v.toFixed(2)),
    bindSelect('side-field', isSideField, () => params.sideField, (v) => { params.sideField = v; }),
    bindCheck('slice-in-scene', () => params.sliceInScene, (v) => { params.sliceInScene = v; }),
    // Canopy and sun changes reach the GPU at the next frame (VolumeFields.sync).
    buildPhysicsExtras($('extended-physics'), params, 'volume'),
  ];

  $('load-preset').addEventListener('click', () => applyPreset(presetSel.value));
  $('reset').addEventListener('click', deps.reset);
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
        // The slice follows the source it cuts through.
        if (key === 'z') params.sideZ = em.z;
        if (key === 'x') params.sideX = em.x;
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
    const r = deps.resources();
    if (!r) return;
    const rows = volumeBufferTable(r.fields.grid, params.maxDroplets);
    const lim = r.device.limits.maxStorageBufferBindingSize;
    $('buffer-table').innerHTML = `<table>${rows.map((row) =>
      `<tr><td>${row.name}</td><td class="num${row.bytes > lim ? ' bad' : ''}">${formatBytes(row.bytes)}</td></tr>`).join('')}
      <tr><td>maxStorageBufferBindingSize</td><td class="num">${formatBytes(lim)}</td></tr></table>`;
  }

  function syncUi(): void {
    // A loaded configuration may have fewer sources than the selection.
    selected = Math.max(0, Math.min(selected, params.emitters.length - 1));
    for (const s of syncers) s();
    renderEmitterFields();
  }

  return {
    syncUi,
    applyPreset,
    setTier(tier) {
      gridSel.innerHTML = '';
      for (const g of tierGrids(tier)) gridSel.add(new Option(g.label, g.id));
    },
    renderBufferTable,
    moveSource(x, z) {
      const em = params.emitters[selected];
      if (!em) return;
      em.x = x;
      em.z = z;
      clampVolumeEmitter(em);
      params.sideZ = em.z;
      params.sideX = em.x;
      syncUi();
    },
  };
}

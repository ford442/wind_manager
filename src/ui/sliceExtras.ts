import type { Params } from '../sim/params';
import { clampAllEmitters } from '../sim/emitters';
import { TERRAIN_KINDS, TERRAIN_LABEL, TERRAIN_RISE_MAX, isTerrainKind } from '../sim/terrain';
import { $ } from './dom';
import { buildPhysicsExtras, rangeRow, selectRow, type ExtraRow } from './physicsExtras';

let syncExtras: () => void = () => {};

/** Re-read params into the section (after a preset or a loaded state). */
export function syncSliceExtrasUI(): void {
  syncExtras();
}

/**
 * The slice's "Extended physics" section: the shared term toggles plus the
 * slice's own terrain profile and sun angle.
 */
export function setupSliceExtras(params: Params, onChange: () => void): void {
  const sun = rangeRow('slice', 'Sun angle (from overhead)');
  Object.assign(sun.input, { min: '-80', max: '80', step: '1' });
  const fmtSun = (v: number) => (v === 0 ? 'overhead' : `${Math.abs(v).toFixed(0)}° ${v < 0 ? 'left' : 'right'}`);
  sun.input.addEventListener('input', () => {
    params.sunAngleDeg = Number(sun.input.value);
    sun.val.textContent = fmtSun(params.sunAngleDeg);
    onChange();
  });

  const terrain = selectRow('slice', 'Terrain');
  for (const k of TERRAIN_KINDS) terrain.select.add(new Option(TERRAIN_LABEL[k], k));
  const rise = rangeRow('slice', 'Terrain rise');
  Object.assign(rise.input, { min: '0.25', max: String(TERRAIN_RISE_MAX), step: '0.25' });
  const syncTerrain = () => {
    terrain.select.value = params.terrain;
    rise.input.value = String(params.terrainRise);
    rise.val.textContent = `${params.terrainRise.toFixed(2)} m`;
    rise.input.disabled = params.terrain === 'flat';
  };
  // The ground moved: nozzles below it are lifted onto it.
  const terrainChanged = () => {
    clampAllEmitters(params);
    syncTerrain();
    onChange();
  };
  terrain.select.addEventListener('change', () => {
    if (isTerrainKind(terrain.select.value)) params.terrain = terrain.select.value;
    terrainChanged();
  });
  rise.input.addEventListener('input', () => {
    params.terrainRise = Number(rise.input.value);
    terrainChanged();
  });
  const terrainNote = document.createElement('div');
  terrainNote.className = 'hint';
  terrainNote.style.cssText = 'font-size:11px;opacity:0.75;margin:0 0 8px';
  terrainNote.textContent = 'Heightfield ground, voxelized into the solid mask: cold air drains downhill (katabatic flow).';
  const terrainBox = document.createElement('div');
  terrainBox.append(terrain.row, rise.row, terrainNote);

  const extras: ExtraRow[] = [
    {
      group: 'surfaceEnergy', el: sun.row,
      sync: () => { sun.input.value = String(params.sunAngleDeg); sun.val.textContent = fmtSun(params.sunAngleDeg); },
    },
    { group: null, el: terrainBox, sync: syncTerrain },
  ];
  syncExtras = buildPhysicsExtras($('extended-physics'), params, 'slice', extras, onChange);
}

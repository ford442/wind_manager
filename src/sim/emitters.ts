import type { Params } from './params';
import { DROP_SIZE_DEFAULTS, type DropSizeDist } from '../physics/dropsize';
import { groundHeightAt, terrainRows } from './terrain';

export type EmitterType = 'water' | 'air';

export const MAX_EMITTERS = 8;

export interface Emitter {
  id: string;
  type: EmitterType;
  x: number;
  y: number;
  angleDeg: number;
  spreadDeg: number;
  speed: number;
  rate: number;
  rMinUm: number;
  rMaxUm: number;
  /** Drop-size distribution over [rMinUm, rMaxUm] (src/physics/dropsize.ts). */
  dist: DropSizeDist;
  /** Log-normal median / Rosin–Rammler characteristic radius (µm). */
  dScaleUm: number;
  /** Log-normal σ_g / Rosin–Rammler spread n. */
  dShape: number;
}

let nextId = 1;

export function createEmitter(
  type: EmitterType,
  x: number,
  y: number,
  partial?: Partial<Emitter>,
): Emitter {
  return {
    id: `em-${nextId++}`,
    type,
    x,
    y,
    angleDeg: 0,
    spreadDeg: type === 'water' ? 15 : 22,
    speed: type === 'water' ? 10 : 9,
    rate: type === 'water' ? 6000 : 5000,
    rMinUm: 50,
    rMaxUm: 800,
    dist: DROP_SIZE_DEFAULTS.dist,
    dScaleUm: DROP_SIZE_DEFAULTS.dScaleUm,
    dShape: DROP_SIZE_DEFAULTS.dShape,
    ...partial,
  };
}

export function defaultEmitters(domainW = 32): Emitter[] {
  return [createEmitter('water', domainW * 0.5, 0.3)];
}

export function getSelectedEmitter(p: Params): Emitter | null {
  if (!p.selectedEmitterId) return null;
  return p.emitters.find((e) => e.id === p.selectedEmitterId) ?? null;
}

export function selectEmitter(p: Params, id: string | null): void {
  p.selectedEmitterId = id;
}

export function addEmitter(
  p: Params,
  type: EmitterType,
  x: number,
  y: number,
): Emitter | null {
  if (p.emitters.length >= MAX_EMITTERS) return null;
  const em = createEmitter(type, x, y);
  clampEmitterPosition(em, p);
  p.emitters.push(em);
  p.selectedEmitterId = em.id;
  return em;
}

export function removeSelectedEmitter(p: Params): boolean {
  const id = p.selectedEmitterId;
  if (!id) return false;
  const i = p.emitters.findIndex((e) => e.id === id);
  if (i < 0) return false;
  p.emitters.splice(i, 1);
  p.selectedEmitterId = p.emitters[i]?.id ?? p.emitters[i - 1]?.id ?? null;
  return true;
}

export function findEmitterAt(p: Params, wx: number, wy: number, hit = 0.2): Emitter | null {
  let best: Emitter | null = null;
  let bestD = hit;
  for (const em of p.emitters) {
    const d = Math.hypot(wx - em.x, wy - em.y);
    if (d < bestD) {
      bestD = d;
      best = em;
    }
  }
  return best;
}

export const EMITTER_MARGIN = 0.12;

export function emitterPositionBounds(p: Params): {
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
} {
  const m = EMITTER_MARGIN;
  return { xMin: m, xMax: p.domainW - m, yMin: m, yMax: p.domainH - m };
}

/** Keep the nozzle in the domain and above the ground (terrain included). */
export function clampEmitterPosition(em: Emitter, p: Params, rows = terrainRows(p)): void {
  const { xMin, xMax, yMin, yMax } = emitterPositionBounds(p);
  em.x = Math.max(xMin, Math.min(xMax, em.x));
  const ground = groundHeightAt({ nx: p.nx, h: p.domainW / p.nx, terrain: rows }, em.x);
  em.y = Math.max(yMin + ground, Math.min(yMax, em.y));
}

/** Re-seat every emitter after the ground or domain changed. */
export function clampAllEmitters(p: Params): void {
  const rows = terrainRows(p);
  for (const em of p.emitters) clampEmitterPosition(em, p, rows);
}

export function emitDirection(em: Emitter): [number, number] {
  const a = (em.angleDeg * Math.PI) / 180;
  return [Math.sin(a), Math.cos(a)];
}

export function waterEmitters(p: Params): Emitter[] {
  return p.emitters.filter((e) => e.type === 'water');
}

export function airEmitters(p: Params): Emitter[] {
  return p.emitters.filter((e) => e.type === 'air');
}

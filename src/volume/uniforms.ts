import type { UniformWriter } from '../sim/uniformWriter';
import { DIST_CODE, truncationBounds } from '../physics/dropsize';
import { MAX_EMITTERS } from '../sim/emitters';
import { volumeGrid, volumeSpacing, type VolumeEmitter, type VolumeParams } from './params';
import { PHYSICS_EXT_LAYOUT, writePhysicsUniform } from '../physics/params';

/**
 * `Params` in dim3.wgsl — 96 bytes: the volume's 64-byte core, then the
 * extended-physics block both apps share (`PHYSICS_EXT_LAYOUT`).
 *
 * | Offset | Field         | Type  |
 * |-------:|---------------|-------|
 * |      0 | nx, ny, nz    | u32×3 |
 * |     12 | max_droplets  | u32   |
 * |     16 | h             | vec3f |
 * |     28 | dt            | f32   |
 * |     32 | t_amb, q_amb, latent_on, time | f32×4 |
 * |     48 | seed, emitter_count | u32×2 |
 * |     56 | relax, damp   | f32×2 |
 * |     64 | les_cs …      | `PHYSICS_EXT_LAYOUT` |
 */
export const VOL_PARAMS_LAYOUT = {
  nx: 0, ny: 4, nz: 8, maxDroplets: 12,
  h: 16, dt: 28,
  tAmb: 32, qAmb: 36, latentOn: 40, time: 44,
  seed: 48, emitterCount: 52, relax: 56, damp: 60,
  ...PHYSICS_EXT_LAYOUT,
  BYTE_LENGTH: PHYSICS_EXT_LAYOUT.END,
} as const;

/**
 * `Emitter` in dim3.wgsl — 80-byte stride.
 *
 * | Offset | Field | | Offset | Field |
 * |---:|---|---|---:|---|
 * | 0 | pos (vec3f) | | 32 | count (u32) |
 * | 12 | size | | 36 | kind (u32: 0 water, 1 air) |
 * | 16 | angle (rad) | | 40 | r_min (m) |
 * | 20 | azimuth (rad) | | 44 | r_max (m) |
 * | 24 | spread (rad) | | 48 | seed (u32) |
 * | 28 | speed | | 52 | mult (drops per parcel) |
 * | | | | 56 | dist (`DIST_CODE`) |
 * | | | | 60 | d_scale (m) |
 * | | | | 64 | d_shape |
 * | | | | 68, 72 | u_lo, u_hi (`truncationBounds`) |
 * | | | | 76 | slot (u32: pool slot of the row's first parcel) |
 */
export const VOL_EMITTER_LAYOUT = {
  pos: 0, size: 12, angle: 16, azimuth: 20, spread: 24, speed: 28,
  count: 32, kind: 36, rMin: 40, rMax: 44, seed: 48, mult: 52,
  dist: 56, dScale: 60, dShape: 64, uLo: 68, uHi: 72, slot: 76,
  STRIDE: 80,
} as const;

export const VOL_EMITTER_ARRAY_BYTES = MAX_EMITTERS * VOL_EMITTER_LAYOUT.STRIDE;

/** One substep's upload slot: params, then the emitter array (copied in the encoder). */
export const VOL_SUBSTEP_LAYOUT = {
  params: 0,
  emitters: 256,
  STRIDE: 256 + Math.ceil(VOL_EMITTER_ARRAY_BYTES / 256) * 256,
} as const;

export interface VolEmitterDispatch {
  emitter: VolumeEmitter;
  count: number;
  seed: number;
  /** Water: pool slot of this row's first parcel (parcel i lands in `slot + i`). */
  slot: number;
  /** Real drops per parcel (water: `dropsPerParcel / parcelScale`; air: 1). */
  mult: number;
  /** World height (m) of the nozzle (src/volume/terrain.ts `emitterWorldY`); default `emitter.y`. */
  y?: number;
}

const rad = (d: number) => (d * Math.PI) / 180;

export function packVolParams(
  w: UniformWriter, base: number, p: VolumeParams, time: number, seed: number, emitterCount: number,
): void {
  const L = VOL_PARAMS_LAYOUT;
  const g = volumeGrid(p);
  const h = volumeSpacing(p);
  w.u32(base + L.nx, g.nx);
  w.u32(base + L.ny, g.ny);
  w.u32(base + L.nz, g.nz);
  w.u32(base + L.maxDroplets, p.maxDroplets);
  w.f32(base + L.h, h[0]);
  w.f32(base + L.h + 4, h[1]);
  w.f32(base + L.h + 8, h[2]);
  writePhysicsUniform(w, base, L, p);
  w.f32(base + L.time, time);
  w.u32(base + L.seed, seed);
  w.u32(base + L.emitterCount, emitterCount);
}

export function packVolEmitter(w: UniformWriter, base: number, d: VolEmitterDispatch): void {
  const L = VOL_EMITTER_LAYOUT;
  const e = d.emitter;
  w.f32(base + L.pos, e.x);
  w.f32(base + L.pos + 4, d.y ?? e.y);
  w.f32(base + L.pos + 8, e.z);
  w.f32(base + L.size, e.size);
  w.f32(base + L.angle, rad(e.angleDeg));
  w.f32(base + L.azimuth, rad(e.azimuthDeg));
  w.f32(base + L.spread, rad(e.spreadDeg));
  w.f32(base + L.speed, e.speed);
  w.u32(base + L.count, d.count);
  w.u32(base + L.kind, e.type === 'air' ? 1 : 0);
  w.f32(base + L.rMin, e.rMinUm * 1e-6);
  w.f32(base + L.rMax, e.rMaxUm * 1e-6);
  w.u32(base + L.seed, d.seed);
  w.f32(base + L.mult, d.mult);
  const b = truncationBounds(e);
  w.u32(base + L.dist, DIST_CODE[e.dist]);
  w.f32(base + L.dScale, e.dScaleUm * 1e-6);
  w.f32(base + L.dShape, e.dShape);
  w.f32(base + L.uLo, b.uLo);
  w.f32(base + L.uHi, b.uHi);
  w.u32(base + L.slot, d.slot);
}

export function packVolSubstep(
  w: UniformWriter, slotBase: number, p: VolumeParams, time: number, seed: number,
  emitters: readonly VolEmitterDispatch[],
): void {
  const n = Math.min(emitters.length, MAX_EMITTERS);
  packVolParams(w, slotBase + VOL_SUBSTEP_LAYOUT.params, p, time, seed, n);
  for (let i = 0; i < n; i++) {
    packVolEmitter(w, slotBase + VOL_SUBSTEP_LAYOUT.emitters + i * VOL_EMITTER_LAYOUT.STRIDE, emitters[i]!);
  }
}

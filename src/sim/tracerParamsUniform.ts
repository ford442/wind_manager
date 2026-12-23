import type { UniformWriter } from './uniformWriter';

/**
 * GPU uniform `TracerParams`. Must match `struct TracerParams` in
 * `src/shaders/tracers.wgsl` (checked by test/render/uniforms.test.ts).
 * Keys are the WGSL field names in camelCase.
 */
export const TRACER_PARAMS_LAYOUT = {
  maxTracers: 0,
  spawnCount: 4,
  lifetime: 8,
  dt: 12,
  nx: 16,
  ny: 20,
  h: 24,
  domainW: 28,
  domainH: 32,
  seed: 36,
  margin: 40,
  slotBase: 44,
  BYTE_LENGTH: 48,
} as const;

export interface TracerParamsInput {
  maxTracers: number;
  spawnCount: number;
  lifetime: number;
  dt: number;
  nx: number;
  ny: number;
  /** Cell size (m). */
  h: number;
  domainW: number;
  domainH: number;
  seed: number;
  /** Spawn inset from the domain edges (m). */
  margin: number;
  /** Pool slot of this pass's first spawn. */
  slotBase: number;
}

/** Pack one `TracerParams` at byte offset `base` in `w`. */
export function packTracerParams(w: UniformWriter, base: number, v: TracerParamsInput): void {
  const L = TRACER_PARAMS_LAYOUT;
  w.u32(base + L.maxTracers, v.maxTracers);
  w.u32(base + L.spawnCount, v.spawnCount);
  w.f32(base + L.lifetime, v.lifetime);
  w.f32(base + L.dt, v.dt);
  w.u32(base + L.nx, v.nx);
  w.u32(base + L.ny, v.ny);
  w.f32(base + L.h, v.h);
  w.f32(base + L.domainW, v.domainW);
  w.f32(base + L.domainH, v.domainH);
  w.u32(base + L.seed, v.seed);
  w.f32(base + L.margin, v.margin);
  w.u32(base + L.slotBase, v.slotBase);
}

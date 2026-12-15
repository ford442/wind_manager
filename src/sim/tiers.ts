import type { AdapterCaps, Tier, TierNeeds } from '../gpu/tiers';
import type { Params } from './params';
import { DROPLET_STRIDE } from './droplets';
import { TRACER_POOL_CAP, TRACER_STRIDE } from './tracers';
import { PRESSURE_NODE_BYTES } from './pressure';

/**
 * The slice's quality tiers (src/gpu/tiers.ts chooses one per device): the
 * grid it starts with, the largest grid the advanced panel allows, and the
 * droplet pool. The physics is the same on every tier; a coarser grid has
 * larger cells (a 256 × 64 grid over 32 m × 8 m: 125 mm), and `update`
 * dispatches over the whole pool every substep, so a smaller pool is cheaper
 * (many emitters or long bursts then recycle the oldest drops sooner).
 *
 * `high` is the app as it always was; its limits fit WebGPU's guaranteed core
 * limits, so on any core adapter the tier is a matter of speed, not support.
 */
export interface SliceTier {
  /** Grid at start on this tier. */
  nx: number;
  ny: number;
  /** Largest grid the advanced panel allows. */
  maxNx: number;
  maxNy: number;
  maxDroplets: number;
}

export const SLICE_TIERS: Readonly<Record<Tier, SliceTier>> = {
  high: { nx: 512, ny: 128, maxNx: 512, maxNy: 256, maxDroplets: 200_000 },
  medium: { nx: 384, ny: 96, maxNx: 384, maxNy: 192, maxDroplets: 150_000 },
  low: { nx: 256, ny: 64, maxNx: 256, maxNy: 128, maxDroplets: 100_000 },
};

/**
 * Storage buffers the slice's render pipelines bind per stage (render.wgsl,
 * environment.wgsl). Core devices cover these with
 * `maxStorageBuffersPerShaderStage`; a compatibility-mode device (OpenGL ES /
 * D3D11 class) has separate, lower per-stage limits and must offer these.
 * Measured by validation on a compatibility device; `check:gpu` runs the
 * slice there.
 */
export const SLICE_VERTEX_STORAGE_BUFFERS = 4;
export const SLICE_FRAGMENT_STORAGE_BUFFERS = 6;

/** Largest single storage buffer the slice allocates on `tier`, in bytes. */
export function sliceLargestBuffer(tier: Tier): number {
  const t = SLICE_TIERS[tier];
  const droplets = t.maxDroplets * DROPLET_STRIDE;
  const tracers = TRACER_POOL_CAP * TRACER_STRIDE;
  // The multigrid graph is the largest per-cell field at the largest grid.
  const field = t.maxNx * t.maxNy * PRESSURE_NODE_BYTES;
  return Math.max(droplets, tracers, field);
}

/** Limits the slice's shaders and buffers depend on at `tier`. */
export function sliceNeeds(tier: Tier, caps?: Pick<AdapterCaps, 'featureLevel'>): TierNeeds {
  const bytes = sliceLargestBuffer(tier);
  const needs: TierNeeds = {
    // droplets.wgsl `update`: drops, vel, tf, qf, acc_qt, solid, acc_m, acc_wet.
    // This is the WebGPU default; keep it there (q/T scatter share one buffer
    // and wall wetness rides in acc_wet so the solid mask fits).
    maxStorageBuffersPerShaderStage: 8,
    maxStorageBufferBindingSize: bytes,
    maxBufferSize: bytes,
    // render.wgsl / sim shaders: Params + per-emitter uniforms.
    maxUniformBuffersPerShaderStage: 2,
    // Highest binding index used is 10 (emitter params in droplets.wgsl).
    maxBindingsPerBindGroup: 11,
    // `update` dispatch over the droplet pool with workgroup_size(128).
    maxComputeWorkgroupsPerDimension: Math.ceil(SLICE_TIERS[tier].maxDroplets / 128),
    maxComputeInvocationsPerWorkgroup: 128,
    maxComputeWorkgroupSizeX: 128,
  };
  if (caps?.featureLevel === 'compatibility') {
    needs.maxStorageBuffersInVertexStage = SLICE_VERTEX_STORAGE_BUFFERS;
    needs.maxStorageBuffersInFragmentStage = SLICE_FRAGMENT_STORAGE_BUFFERS;
  }
  return needs;
}

/**
 * Put `p` on `tier`: its droplet pool, and a grid within the tier's caps. A
 * grid at the previous tier's default follows the tier to its default; one
 * the user or a link chose is kept if it fits, else clamped.
 */
export function applySliceTier(p: Params, tier: Tier): void {
  const prev = SLICE_TIERS[p.tier];
  const next = SLICE_TIERS[tier];
  p.tier = tier;
  p.maxDroplets = next.maxDroplets;
  if (p.nx === prev.nx && p.ny === prev.ny) {
    p.nx = next.nx;
    p.ny = next.ny;
  } else {
    p.nx = Math.min(p.nx, next.maxNx);
    p.ny = Math.min(p.ny, next.maxNy);
  }
}

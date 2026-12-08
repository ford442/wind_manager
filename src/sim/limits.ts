import type { Params } from './params';
import { DROPLET_STRIDE } from './droplets';
import { TRACER_POOL_CAP, TRACER_STRIDE } from './tracers';
import { GRID_MAX_NX, GRID_MAX_NY } from './advanced';
import { PRESSURE_NODE_BYTES } from './pressure';
import type { NumericLimit } from '../gpu/device';

/** Largest single storage buffer the app allocates, in bytes. */
export function largestStorageBufferBytes(p: Params): number {
  const droplets = p.maxDroplets * DROPLET_STRIDE;
  const tracers = TRACER_POOL_CAP * TRACER_STRIDE;
  // The multigrid graph is the largest per-cell field at the maximum grid.
  const field = GRID_MAX_NX * GRID_MAX_NY * PRESSURE_NODE_BYTES;
  return Math.max(droplets, tracers, field);
}

/** Limits the shaders and buffer sizes in this app depend on. */
export function requiredLimits(p: Params): Record<NumericLimit, number> {
  const bytes = largestStorageBufferBytes(p);
  return {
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
    maxComputeWorkgroupsPerDimension: Math.ceil(p.maxDroplets / 128),
    maxComputeInvocationsPerWorkgroup: 128,
    maxComputeWorkgroupSizeX: 128,
  };
}

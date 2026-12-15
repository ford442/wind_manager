import type { Tier, TierNeeds } from '../gpu/tiers';
import { VOLUME_GRIDS, gridById, largestVolumeBuffer, type VolumeGrid } from './grid';
import type { Quality } from './yardUniform';
import type { VolumeParams } from './params';

/**
 * The yard volume's quality tiers (src/gpu/tiers.ts chooses one per device):
 * which grids the panel offers and which it starts on, the droplet pool, and
 * the renderer's quality (mist grid, ray-march steps, grass, leaves, tracers;
 * src/volume/yardUniform.ts QUALITY).
 *
 * A smaller pool keeps the water: each hose emits `parcelScale` × its parcel
 * rate, each parcel carrying `dropsPerParcel / parcelScale` drops, so a
 * parcel lives as long as on the high tier and the flow (g/s) is unchanged;
 * the spray is sampled by fewer, heavier parcels.
 *
 * `high` is the app as it always was.
 */
export interface VolumeTier {
  /** Grid ids the panel offers (the device is sized for the largest). */
  grids: readonly string[];
  /** Grid at start on this tier. */
  grid: string;
  maxDroplets: number;
  parcelScale: number;
  /** Renderer quality at start (the Light panel can change it). */
  quality: Quality;
}

export const VOLUME_TIERS: Readonly<Record<Tier, VolumeTier>> = {
  high: { grids: ['yard', 'fine', 'slab', 'coarse'], grid: 'yard', maxDroplets: 200_000, parcelScale: 1, quality: 'medium' },
  medium: { grids: ['yard', 'slab', 'coarse'], grid: 'yard', maxDroplets: 100_000, parcelScale: 0.5, quality: 'low' },
  low: { grids: ['coarse', 'yard'], grid: 'coarse', maxDroplets: 50_000, parcelScale: 0.25, quality: 'low' },
};

/** The grids offered on `tier`, in the order of VOLUME_GRIDS. */
export function tierGrids(tier: Tier): VolumeGrid[] {
  const ids = VOLUME_TIERS[tier].grids;
  return VOLUME_GRIDS.filter((g) => ids.includes(g.id));
}

/** Limits the volume's shaders and buffers depend on at `tier` (core devices only). */
export function volumeNeeds(tier: Tier): TierNeeds {
  const t = VOLUME_TIERS[tier];
  const largest = largestVolumeBuffer(t.maxDroplets, tierGrids(tier));
  return {
    // `update` (droplets.wgsl) binds 8 storage buffers; scene vertex/fragment stages bind 7.
    maxStorageBuffersPerShaderStage: 8,
    maxStorageBufferBindingSize: largest,
    maxBufferSize: largest,
    maxUniformBuffersPerShaderStage: 2,
    // The yard renderer's single group numbers its bindings up to 36 (yard_bind.wgsl).
    maxBindingsPerBindGroup: 40,
    maxComputeWorkgroupsPerDimension: Math.ceil(t.maxDroplets / 128),
    maxComputeInvocationsPerWorkgroup: 128,
    maxComputeWorkgroupSizeX: 128,
  };
}

/**
 * Put `p` on `tier`: pool and parcel scale; the tier's grid unless the current
 * one is offered there and was not just the previous tier's default; the
 * tier's render quality unless one was chosen.
 */
export function applyVolumeTier(p: VolumeParams, tier: Tier): void {
  const prev = VOLUME_TIERS[p.tier];
  const next = VOLUME_TIERS[tier];
  p.tier = tier;
  p.maxDroplets = next.maxDroplets;
  p.parcelScale = next.parcelScale;
  if (p.gridId === prev.grid || !next.grids.includes(gridById(p.gridId).id)) p.gridId = next.grid;
  if (p.quality === prev.quality) p.quality = next.quality;
}

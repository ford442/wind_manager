import type { Params } from './params';
import type { NumericLimit } from '../gpu/device';
import { sliceLargestBuffer, sliceNeeds } from './tiers';

/** Largest single storage buffer the app allocates, in bytes (at `p`'s tier). */
export function largestStorageBufferBytes(p: Params): number {
  return sliceLargestBuffer(p.tier);
}

/** Limits the shaders and buffers in this app depend on (at `p`'s tier, core device). */
export function requiredLimits(p: Params): Partial<Record<NumericLimit, number>> {
  return sliceNeeds(p.tier);
}

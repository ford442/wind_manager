/**
 * Run seeds. Every GPU random number (emitter directions, speeds, drop sizes,
 * nozzle jitter, canopy interception, coalescence, tracer spawns) is a hash of
 * a per-dispatch seed that the CPU counts up from the run's first seed; with
 * the pool slots fixed on the CPU too (`Emitter.slot`), a run is a pure
 * function of its seed, its parameters and the frames at which they changed.
 */

export const DEFAULT_SEED = 1;
export const MAX_SEED = 0xffffffff;

/**
 * First per-dispatch seed of a run with user seed `seed`. Seed 1 is the
 * counter the solver has always used (1, 2, 3 …), so runs with the default
 * seed are bit-identical to earlier revisions. Any other seed starts its
 * counter a golden-ratio stride away in the u32 ring, so two seeds never share
 * a shifted copy of one sequence (which consecutive starting points would).
 */
export function dispatchSeedBase(seed: number): number {
  return (1 + Math.imul((sanitizeSeed(seed) - 1) | 0, 0x9e3779b9)) >>> 0;
}

/** A user seed as an integer in [0, 2³² − 1] (non-numbers: the default). */
export function sanitizeSeed(v: unknown): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) return DEFAULT_SEED;
  return Math.max(0, Math.min(MAX_SEED, Math.floor(Math.abs(v))));
}

/** A fresh random seed for the "new seed" button (never 0, never the default). */
export function randomSeed(rand: () => number = Math.random): number {
  return 2 + Math.floor(rand() * (MAX_SEED - 2));
}

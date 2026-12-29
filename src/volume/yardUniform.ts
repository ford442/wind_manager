/**
 * The yard renderer's frame uniform (`YardU` in src/shaders/yard_common.wgsl),
 * its quality tiers and the sun / sky model. No GPU code: the tests load this
 * file on its own (test/volume/yardUniform.test.ts checks the offsets against
 * the WGSL struct).
 */

import { MAX_EMITTERS } from '../sim/emitters';

/** Byte offsets of `YardU` (752 bytes with 8 emitters). */
export const YARD_LAYOUT = {
  view_proj: 0, inv_view_proj: 64, prev_view_proj: 128,
  cam_pos: 192, time: 204, domain: 208, t_amb: 220, h: 224, dt: 236,
  n: 240, flags: 252, mist_n: 256, frame: 268,
  sun_dir: 272, exposure: 284, sun_color: 288, mist_gain: 300,
  sky_zenith: 304, haze_gain: 316, sky_horizon: 320, contrast: 332,
  ground_color: 336, n_blades: 348,
  screen: 352, yard_rect: 368, side_rect: 384, side: 400,
  counts: 416, post: 432, wind_vis: 448, march: 464, haze: 480, grass: 496,
  sun_view_proj: 512, shadow: 576, lod: 592,
  emitters: 608,
  range: 608 + MAX_EMITTERS * 16,
  BYTE_LENGTH: 608 + MAX_EMITTERS * 16 + 16,
} as const;

/** `YardU.flags` (yard_common.wgsl). */
export const YARD_FLAGS = {
  volume: 1, drops: 2, grass: 4, leaves: 8, thermal: 16, tracers: 32, dust: 64, shadow: 128, history: 256, cvd: 512,
  terrain: 1024, msaa: 2048, packed: 4096,
} as const;

export type Quality = 'low' | 'medium' | 'high';

export interface QualityTier {
  /** Mist grid = solver grid × this (the sun volume is half the mist grid). */
  mistScale: number;
  /** Mist march steps per half-res pixel, and steps per sun-volume ray. */
  marchSteps: number;
  sunSteps: number;
  /** Grass lattice spacing (m) and the radius of the blade patch around the view (m). */
  grassSpacing: number;
  grassRadius: number;
  leavesPerTree: number;
  tracers: number;
  dust: number;
  bloomLevels: number;
  /** Samples per pixel of the opaque pass: 4 (then resolved, `fs_resolve`) or 1 (no anti-aliasing). */
  samples: 1 | 4;
  /** Side of the sun's shadow map (texels), and its bilinear compare taps per lookup (`shadow_at`). */
  shadowSize: number;
  shadowTaps: 1 | 4 | 9;
  /** A blade is one triangle, not three segments, where that moves its outline by less than this (px). */
  bladeErrorPx: number;
}

/**
 * Quality tiers. `medium` is the default and the one the 60 fps budget is for
 * (96 × 24 × 48 solver grid at 1080p on a mid-range GPU; see the GPU budget
 * panel for the measured split).
 */
export const QUALITY: Readonly<Record<Quality, QualityTier>> = {
  low: {
    mistScale: 1, marchSteps: 40, sunSteps: 20, grassSpacing: 0.11, grassRadius: 14,
    leavesPerTree: 900, tracers: 6000, dust: 8000, bloomLevels: 4,
    samples: 1, shadowSize: 1024, shadowTaps: 1, bladeErrorPx: 2,
  },
  medium: {
    mistScale: 1.5, marchSteps: 64, sunSteps: 28, grassSpacing: 0.075, grassRadius: 18,
    leavesPerTree: 1800, tracers: 12000, dust: 16000, bloomLevels: 5,
    samples: 4, shadowSize: 2048, shadowTaps: 4, bladeErrorPx: 1,
  },
  high: {
    mistScale: 2, marchSteps: 96, sunSteps: 40, grassSpacing: 0.055, grassRadius: 22,
    leavesPerTree: 3000, tracers: 24000, dust: 32000, bloomLevels: 6,
    samples: 4, shadowSize: 3072, shadowTaps: 9, bladeErrorPx: 0.5,
  },
};

/** Mist grid for a solver grid at a tier: rounded, at least 8 cells per axis. */
export function mistDims(n: readonly [number, number, number], q: QualityTier): [number, number, number] {
  return [0, 1, 2].map((a) => Math.max(8, Math.round(n[a]! * q.mistScale))) as [number, number, number];
}

/** Lattice sites of the blade patch (the square around the view); the cull pass picks the blades to draw from them. */
export function bladeCount(q: QualityTier): number {
  const side = Math.ceil((2 * q.grassRadius) / q.grassSpacing);
  return side * side;
}

/** Items per workgroup of the cull passes (yard_cull.wgsl `CULL_GROUP`): one mask of 128 bits. */
export const CULL_GROUP = 128;
/** What the cull pass writes a visible list and draw arguments for, in list order (yard_cull.wgsl `LIST_*`). */
export const CULL_LISTS = ['grass', 'grass_far', 'leaves', 'drops'] as const;
export type CullList = (typeof CULL_LISTS)[number];
/** Bytes of one list's `drawIndirect` arguments. */
export const DRAW_ARGS_BYTES = 16;

/**
 * Sizes of the cull pass's buffers for `blades` lattice sites, `leaves` and
 * `drops`: workgroups per list and in all, and the entries of the visible
 * list. The two grass lists share the blades' entries, one from each end.
 */
export function cullSizes(blades: number, leaves: number, drops: number): { groups: Record<CullList, number>; total: number; entries: number } {
  const g = (n: number) => Math.ceil(n / CULL_GROUP);
  const groups = { grass: g(blades), grass_far: g(blades), leaves: g(leaves), drops: g(drops) };
  return { groups, total: 2 * groups.grass + groups.leaves + groups.drops, entries: blades + leaves + drops };
}

export type Vec3 = [number, number, number];

export interface SunSky {
  /** Unit vector toward the sun. */
  dir: Vec3;
  /** Sun irradiance / π (scene radiance units): white at noon, redder through more air. */
  color: Vec3;
  zenith: Vec3;
  horizon: Vec3;
}

/**
 * Sun direction and colour, sky gradient. Elevation and azimuth in degrees,
 * azimuth like the emitters' (0 = +x, 90 = +z). The sun is attenuated by a
 * Rayleigh-like optical depth per channel over the Kasten–Young air mass, so
 * a low sun is warm and dim; the sky darkens and warms at the horizon with it.
 */
export function sunSky(elevationDeg: number, azimuthDeg: number): SunSky {
  const el = (Math.max(-2, Math.min(90, elevationDeg)) * Math.PI) / 180;
  const az = (azimuthDeg * Math.PI) / 180;
  const ce = Math.cos(el);
  const dir: Vec3 = [ce * Math.cos(az), Math.sin(el), ce * Math.sin(az)];
  const elDeg = Math.max(0, elevationDeg);
  const airMass = 1 / (Math.sin(Math.max(el, 0)) + 0.50572 * (elDeg + 6.07995) ** -1.6364);
  const tau: Vec3 = [0.07, 0.13, 0.28];
  const day = Math.max(0, Math.min(1, (elevationDeg + 2) / 10));
  const color = tau.map((t) => 3.4 * Math.exp(-t * airMass) * day) as Vec3;
  const s = Math.max(0.05, Math.sin(Math.max(el, 0)));
  const warm = 1 - Math.min(1, s / 0.35);
  const zenith: Vec3 = [0.05 + 0.05 * s, 0.12 + 0.12 * s, 0.3 + 0.18 * s];
  const horizon: Vec3 = [
    (0.32 + 0.18 * warm) * (0.4 + 0.6 * day),
    (0.38 + 0.04 * warm) * (0.4 + 0.6 * day),
    (0.46 - 0.12 * warm) * (0.4 + 0.6 * day),
  ];
  return { dir, color, zenith, horizon };
}

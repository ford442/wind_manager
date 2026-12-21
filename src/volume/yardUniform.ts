/**
 * The yard renderer's frame uniform (`YardU` in src/shaders/yard_common.wgsl),
 * its quality tiers and the sun / sky model. No GPU code: the tests load this
 * file on its own (test/volume/yardUniform.test.ts checks the offsets against
 * the WGSL struct).
 */

import { MAX_EMITTERS } from '../sim/emitters';

/** Byte offsets of `YardU` (640 bytes with 8 emitters). */
export const YARD_LAYOUT = {
  view_proj: 0, inv_view_proj: 64, prev_view_proj: 128,
  cam_pos: 192, time: 204, domain: 208, t_amb: 220, h: 224, dt: 236,
  n: 240, flags: 252, mist_n: 256, frame: 268,
  sun_dir: 272, exposure: 284, sun_color: 288, mist_gain: 300,
  sky_zenith: 304, haze_gain: 316, sky_horizon: 320, contrast: 332,
  ground_color: 336, n_blades: 348,
  screen: 352, yard_rect: 368, side_rect: 384, side: 400,
  counts: 416, post: 432, wind_vis: 448, march: 464, haze: 480, grass: 496,
  emitters: 512,
  BYTE_LENGTH: 512 + MAX_EMITTERS * 16,
} as const;

/** `YardU.flags` (yard_common.wgsl). */
export const YARD_FLAGS = {
  volume: 1, drops: 2, grass: 4, leaves: 8, thermal: 16, tracers: 32, dust: 64, shadow: 128, history: 256, cvd: 512,
  terrain: 1024,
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
  },
  medium: {
    mistScale: 1.5, marchSteps: 64, sunSteps: 28, grassSpacing: 0.075, grassRadius: 18,
    leavesPerTree: 1800, tracers: 12000, dust: 16000, bloomLevels: 5,
  },
  high: {
    mistScale: 2, marchSteps: 96, sunSteps: 40, grassSpacing: 0.055, grassRadius: 22,
    leavesPerTree: 3000, tracers: 24000, dust: 32000, bloomLevels: 6,
  },
};

/** Mist grid for a solver grid at a tier: rounded, at least 8 cells per axis. */
export function mistDims(n: readonly [number, number, number], q: QualityTier): [number, number, number] {
  return [0, 1, 2].map((a) => Math.max(8, Math.round(n[a]! * q.mistScale))) as [number, number, number];
}

/** Instances the grass draw needs for a tier (the lattice square around the view). */
export function bladeCount(q: QualityTier): number {
  const side = Math.ceil((2 * q.grassRadius) / q.grassSpacing);
  return side * side;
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

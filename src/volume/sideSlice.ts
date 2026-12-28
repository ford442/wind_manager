/**
 * The yard's slice (side view and in-scene plane): where it cuts, what it
 * shows, and the mapping between canvas pixels and points on it. The shader
 * twin is `slice_world` / `fs_side` in src/shaders/yard_post.wgsl.
 */

import type { ScaleFieldId } from '../scale/fields';
import { VOLUME_DOMAIN } from './grid';
import type { VolumeParams } from './params';

/** `U.side.y`: the field codes of `side_value`. */
export const SIDE_FIELD_CODES: Readonly<Record<ScaleFieldId, number>> = {
  temp: 0, speed: 1, humidity: 2, tvirt: 3, vorticity: 4, pressure: 5,
};

/** Fields that need `bake_diag`'s derived textures. */
export const needsDiag = (f: ScaleFieldId): boolean => f === 'tvirt' || f === 'vorticity' || f === 'pressure';

type SliceChoice = Pick<VolumeParams, 'sideAxis' | 'sideZ' | 'sideX'>;

/** Metres across the slice (x for z = const, z for x = const); it is the domain's height tall. */
export const sliceWidth = (p: SliceChoice): number => (p.sideAxis === 'x' ? VOLUME_DOMAIN.d : VOLUME_DOMAIN.w);

/** Where it cuts (m along its normal). */
export const slicePosition = (p: SliceChoice): number => (p.sideAxis === 'x' ? p.sideX : p.sideZ);

/** The point `along` metres across the slice at height `y`. */
export function slicePoint(p: SliceChoice, along: number, y: number): { x: number; y: number; z: number } {
  return p.sideAxis === 'x' ? { x: p.sideX, y, z: along } : { x: along, y, z: p.sideZ };
}

/** A point on the slice as (across, height). */
export const sliceCoords = (p: SliceChoice, at: { x: number; y: number; z: number }): [number, number] =>
  [p.sideAxis === 'x' ? at.z : at.x, at.y];

export type Rect = readonly [x: number, y: number, w: number, h: number];

/** The part of the side view's viewport the slice is drawn in: letterboxed to its aspect. */
export function sliceBox(p: SliceChoice, [x, y, w, h]: Rect): Rect {
  const aspect = sliceWidth(p) / VOLUME_DOMAIN.h;
  if (w / h > aspect) return [x + (w - h * aspect) / 2, y, h * aspect, h];
  return [x, y + (h - w / aspect) / 2, w, w / aspect];
}

/**
 * The point under canvas pixel (px, py), or null outside the drawn slice.
 * With `clamp`, a pixel outside takes the nearest point of the slice (drags).
 */
export function pointAtPixel(
  p: SliceChoice, side: Rect, px: number, py: number, clamp = false,
): { x: number; y: number; z: number } | null {
  const [x, y, w, h] = sliceBox(p, side);
  let u = (px - x) / w;
  let v = 1 - (py - y) / h;
  if (!clamp && (u < 0 || u > 1 || v < 0 || v > 1)) return null;
  u = Math.min(1, Math.max(0, u));
  v = Math.min(1, Math.max(0, v));
  return slicePoint(p, u * sliceWidth(p), v * VOLUME_DOMAIN.h);
}

/** The canvas pixel of a point on the slice. */
export function pixelOfPoint(p: SliceChoice, side: Rect, at: { x: number; y: number; z: number }): [number, number] {
  const [x, y, w, h] = sliceBox(p, side);
  const [along, up] = sliceCoords(p, at);
  return [x + (along / sliceWidth(p)) * w, y + (1 - up / VOLUME_DOMAIN.h) * h];
}

/**
 * The sun's shadow map: which part of the world it covers. No GPU code
 * (test/volume/sunShadow.test.ts); the pass is in src/volume/scene.ts, the
 * lookup is `shadow_at` in src/shaders/vol_scene.wgsl.
 *
 * The map is an orthographic view along the sunlight, fitted to what casts a
 * shadow (houses, fence, trunks, crowns), not to what receives one: a point
 * outside the map has at most a gust-blown crown between it and the sun, and
 * one past its far plane is compared at that plane. So the map spends its
 * texels on the casters and shadows still reach as far over the lawn as a low
 * sun throws them.
 */

import type { Vec3 } from './yardUniform';
import type { YardScene } from './yardScene';

export interface Box { min: Vec3; max: Vec3 }

export interface SunView {
  /** World → clip (column-major): x, y in [-1, 1], z 0 nearest the sun, 1 farthest. */
  viewProj: Float32Array;
  /** World size (m) covered along the map's u and v. */
  extent: [number, number];
}

/** Room (m) around a crown for gusts and for leaves carried off their place. */
const CROWN_MARGIN = 0.9;
/** Metres a steady 1 m/s moves a crown, per windAmp and depth (yard_sim.wgsl `tree_sway_update`). */
const CROWN_SWAY = 1.15;
/** Room (m) around the meshes: a swaying trunk, and texels for the filter's edge. */
const MESH_MARGIN = 0.15;
/** Neither axis covers less than this share of the other, so texels stay near square. */
const MIN_ASPECT = 0.5;
/**
 * Depth (m) kept free before and behind the casters, for a crown blown farther
 * than its box. One past the near plane is drawn on it (vol_scene.wgsl
 * `sun_clip`); beside the map the shader reads the crowns' shadows from the
 * transmittance volume.
 */
const DEPTH_ROOM = 5;

/** What casts a shadow and stands still: a box per visible object. */
export function meshBoxes(yard: YardScene): Box[] {
  const boxes: Box[] = [];
  for (const o of yard.objects) {
    if (!o.visible) continue;
    const b: Box = { min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity] };
    for (const p of o.primitives) {
      for (let i = 0; i < p.positions.length; i++) {
        const a = i % 3;
        b.min[a] = Math.min(b.min[a]!, p.positions[i]!);
        b.max[a] = Math.max(b.max[a]!, p.positions[i]!);
      }
    }
    if (b.min[0] <= b.max[0]) boxes.push(grow(b, MESH_MARGIN));
  }
  return boxes;
}

/** A box per crown, from where it rests to where the ambient wind (x, z; m/s) holds it. */
export function crownBoxes(yard: YardScene, wind: { x: number; z: number }): Box[] {
  return yard.trees.map((t) => {
    const k = CROWN_SWAY * t.windAmp * t.depth;
    const [x, y, z] = t.crown;
    const to: Vec3 = [x + k * wind.x, y, z + k * wind.z];
    const box: Box = {
      min: [Math.min(x, to[0]), y, Math.min(z, to[2])],
      max: [Math.max(x, to[0]), y, Math.max(z, to[2])],
    };
    return grow(box, t.crownRadius + CROWN_MARGIN);
  });
}

const grow = (b: Box, m: number): Box => ({
  min: b.min.map((v) => v - m) as Vec3,
  max: b.max.map((v) => v + m) as Vec3,
});

/** The sun's view of `boxes`; `dir` is the unit vector toward the sun. */
export function sunView(dir: Vec3, boxes: readonly Box[]): SunView {
  // Light axes: w toward the sun, u level (any level axis under an overhead sun), v up the map.
  const w = dir;
  const len = Math.hypot(w[2], w[0]);
  const u: Vec3 = len > 1e-4 ? [w[2] / len, 0, -w[0] / len] : [1, 0, 0];
  const v: Vec3 = [w[1] * u[2] - w[2] * u[1], w[2] * u[0] - w[0] * u[2], w[0] * u[1] - w[1] * u[0]];
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (const b of boxes) {
    [u, v, w].forEach((axis, a) => {
      // The box's extremes along an axis: each coordinate from the end the axis points to.
      let min = 0, max = 0;
      for (let k = 0; k < 3; k++) {
        const p = axis[k]! * b.min[k]!, q = axis[k]! * b.max[k]!;
        min += Math.min(p, q);
        max += Math.max(p, q);
      }
      lo[a] = Math.min(lo[a]!, min);
      hi[a] = Math.max(hi[a]!, max);
    });
  }
  if (boxes.length === 0) { lo.fill(-1); hi.fill(1); }
  lo[2]! -= DEPTH_ROOM;
  hi[2]! += DEPTH_ROOM;
  const mid = lo.map((l, a) => (l + hi[a]!) / 2);
  const size = lo.map((l, a) => Math.max(1e-3, hi[a]! - l));
  const eu = Math.max(size[0]!, size[1]! * MIN_ASPECT);
  const ev = Math.max(size[1]!, size[0]! * MIN_ASPECT);
  const depth = size[2]!;
  const m = new Float32Array(16);
  for (let k = 0; k < 3; k++) {
    m[k * 4] = (2 / eu) * u[k]!;
    m[k * 4 + 1] = (2 / ev) * v[k]!;
    m[k * 4 + 2] = -w[k]! / depth;
  }
  m[12] = (-2 / eu) * mid[0]!;
  m[13] = (-2 / ev) * mid[1]!;
  m[14] = hi[2]! / depth;
  m[15] = 1;
  return { viewProj: m, extent: [eu, ev] };
}

import { describe, expect, it } from 'vitest';
import { casterBoxes, sunView, type Box } from '../../src/volume/sunShadow';
import { sunSky, type Vec3 } from '../../src/volume/yardUniform';
import type { YardScene } from '../../src/volume/yardScene';

const HOUSE: Box = { min: [3, 0, 2], max: [9, 4, 7] };
const FENCE: Box = { min: [0, 0, 15], max: [32, 1.8, 15.2] };
const CROWN: Box = { min: [24, 3, 6], max: [28, 7, 10] };
const YARD = [HOUSE, FENCE, CROWN];

const clip = (m: Float32Array, p: Vec3): Vec3 =>
  [0, 1, 2].map((r) => m[r]! * p[0] + m[4 + r]! * p[1] + m[8 + r]! * p[2] + m[12 + r]!) as Vec3;

const corners = (b: Box): Vec3[] =>
  Array.from({ length: 8 }, (_, i) => [0, 1, 2].map((a) => ((i >> a) & 1 ? b.max : b.min)[a]!) as Vec3);

describe("the sun's view", () => {
  // Low, everyday, high and straight overhead, all round the compass.
  for (const el of [3, 35, 80, 90]) {
    for (const az of [0, 60, 135, 270]) {
      it(`covers every caster at elevation ${el}, azimuth ${az}`, () => {
        const { viewProj } = sunView(sunSky(el, az).dir, YARD);
        const pts = YARD.flatMap(corners).map((p) => clip(viewProj, p));
        for (const [x, y, z] of pts) {
          expect(Math.abs(x)).toBeLessThanOrEqual(1 + 1e-5);
          expect(Math.abs(y)).toBeLessThanOrEqual(1 + 1e-5);
          expect(z).toBeGreaterThanOrEqual(-1e-5);
          expect(z).toBeLessThanOrEqual(1 + 1e-5);
        }
        // Depth spans the casters exactly.
        expect(Math.min(...pts.map((p) => p[2]))).toBeCloseTo(0, 4);
        expect(Math.max(...pts.map((p) => p[2]))).toBeCloseTo(1, 4);
      });
    }
  }

  it('keeps a point and what shades it in the same texel, the shaded one deeper', () => {
    const { dir } = sunSky(35, 60);
    const { viewProj } = sunView(dir, YARD);
    const caster: Vec3 = [26, 5, 8];
    const shaded = caster.map((c, a) => c - 3 * dir[a]!) as Vec3;
    const a = clip(viewProj, caster), b = clip(viewProj, shaded);
    expect(b[0]).toBeCloseTo(a[0], 5);
    expect(b[1]).toBeCloseTo(a[1], 5);
    expect(b[2]).toBeGreaterThan(a[2]);
  });

  it('reports the size its texels cover, neither side far longer than the other', () => {
    const { viewProj, extent } = sunView(sunSky(20, 0).dir, YARD);
    // One clip unit is half the extent.
    const row = (r: number) => Math.hypot(viewProj[r]!, viewProj[4 + r]!, viewProj[8 + r]!);
    expect(2 / row(0)).toBeCloseTo(extent[0], 3);
    expect(2 / row(1)).toBeCloseTo(extent[1], 3);
    expect(Math.min(...extent) / Math.max(...extent)).toBeGreaterThanOrEqual(0.5 - 1e-6);
  });

  it('is finite with nothing to cast a shadow', () => {
    for (const v of sunView(sunSky(35, 60).dir, []).viewProj) expect(Number.isFinite(v)).toBe(true);
  });
});

describe('casterBoxes', () => {
  const object = (visible: boolean, positions: number[]) =>
    ({ visible, primitives: [{ positions: new Float32Array(positions) }] });
  const yard = {
    objects: [
      object(true, [1, 0, 1, 2, 3, 1, 1, 0, 4]),
      object(false, [-50, 0, -50, 50, 9, 50, 0, 0, 0]), // an invisible collider casts none
      object(true, []),
    ],
    trees: [{ crown: [10, 4, 5], crownRadius: 1.5 }],
  } as unknown as YardScene;

  it('boxes what is drawn, with room for sway and loose leaves', () => {
    const boxes = casterBoxes(yard);
    expect(boxes).toHaveLength(2);
    const [mesh, crown] = boxes as [Box, Box];
    [1, 0, 1].forEach((v, a) => expect(mesh.min[a]).toBeLessThan(v));
    [2, 3, 4].forEach((v, a) => expect(mesh.max[a]).toBeGreaterThan(v));
    expect(mesh.max[0]).toBeLessThan(3);
    expect(crown.min[1]).toBeLessThan(4 - 1.5);
    expect(crown.max[0]).toBeGreaterThan(10 + 1.5);
  });
});

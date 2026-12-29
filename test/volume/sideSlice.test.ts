import { describe, expect, it } from 'vitest';
import { defaultVolumeParams } from '../../src/volume/params';
import {
  pixelOfPoint, pointAtPixel, sliceBox, sliceCoords, slicePoint, sliceWidth, type Rect,
} from '../../src/volume/sideSlice';

/** yard_post.wgsl `fs_side`: the slice coordinates (0–1, up positive) a pixel shows. */
function shaderUv([rx, ry, rw, rh]: Rect, aspect: number, px: number, py: number): [number, number] {
  let u = (px - rx) / rw;
  let v = 1 - (py - ry) / rh;
  const box = rw / rh;
  if (box > aspect) u = ((u - 0.5) * box) / aspect + 0.5;
  else v = ((v - 0.5) * aspect) / box + 0.5;
  return [u, v];
}

/** A wide strip (split view) and a tall viewport (side view alone). */
const VIEWS: Rect[] = [[0, 400, 960, 200], [0, 0, 600, 900]];

describe('the side view under the pointer', () => {
  it.each(['z', 'x'] as const)('is the point the shader draws there (slice at constant %s)', (axis) => {
    const p = { ...defaultVolumeParams(), sideAxis: axis, sideX: 12.5, sideZ: 6.25 };
    const aspect = sliceWidth(p) / 8;
    for (const view of VIEWS) {
      const [bx, by, bw, bh] = sliceBox(p, view);
      for (const [fx, fy] of [[0.1, 0.2], [0.5, 0.5], [0.93, 0.81]] as const) {
        const [px, py] = [bx + fx * bw, by + fy * bh];
        const at = pointAtPixel(p, view, px, py)!;
        const [u, v] = shaderUv(view, aspect, px, py);
        const [along, up] = sliceCoords(p, at);
        expect(along).toBeCloseTo(u * sliceWidth(p), 9);
        expect(up).toBeCloseTo(v * 8, 9);
        expect(axis === 'x' ? at.x : at.z).toBe(axis === 'x' ? 12.5 : 6.25);
        const back = pixelOfPoint(p, view, at);
        expect(back[0]).toBeCloseTo(px, 9);
        expect(back[1]).toBeCloseTo(py, 9);
      }
    }
  });

  it('is nothing in the margins, unless a drag asks for the nearest point', () => {
    const p = defaultVolumeParams();
    const view = VIEWS[0]!;
    const [bx] = sliceBox(p, view);
    expect(bx).toBeGreaterThan(0);
    expect(pointAtPixel(p, view, bx - 2, 500)).toBeNull();
    expect(pointAtPixel(p, view, bx - 2, 500, true)!.x).toBe(0);
  });

  it('cuts across the yard (32 m) or front to back (16 m)', () => {
    const p = defaultVolumeParams();
    expect(sliceWidth(p)).toBe(32);
    expect(sliceWidth({ ...p, sideAxis: 'x' })).toBe(16);
    expect(slicePoint({ ...p, sideAxis: 'x', sideX: 3 }, 5, 1)).toEqual({ x: 3, y: 1, z: 5 });
  });
});

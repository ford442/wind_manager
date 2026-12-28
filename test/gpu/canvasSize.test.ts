// Backing-store size: exact device pixels up to the density cap, the cap on
// both ways of measuring, the render scale and the device's texture limit.
import { describe, expect, it } from 'vitest';
import { MAX_DENSITY, backingSize } from '../../src/gpu/canvasSize';

const css = { cssWidth: 800, cssHeight: 200 };

describe('backingSize', () => {
  for (const density of [1, 2, 3, 3.5]) {
    const drawn = Math.min(density, MAX_DENSITY);
    it(`draws ${drawn} px per CSS px at density ${density}`, () => {
      const want = { width: 800 * drawn, height: 200 * drawn };
      expect(backingSize({ ...css, density })).toEqual(want);
      // The device-pixel box used to bypass the cap.
      const devicePixels = { width: 800 * density, height: 200 * density };
      expect(backingSize({ ...css, density, devicePixels })).toEqual(want);
    });
  }

  it('keeps the exact device pixels below the cap', () => {
    const devicePixels = { width: 1067, height: 267 }; // 800.25 × 200.25 CSS px at 4/3
    expect(backingSize({ cssWidth: 800.25, cssHeight: 200.25, density: 4 / 3, devicePixels })).toEqual(devicePixels);
  });

  it('applies the render scale to the capped size', () => {
    expect(backingSize({ ...css, density: 1, scale: 0.5 })).toEqual({ width: 400, height: 100 });
    expect(backingSize({ ...css, density: 5, scale: 0.5 })).toEqual({ width: 1000, height: 250 });
  });

  it('fits the texture limit and keeps the shape', () => {
    expect(backingSize({ cssWidth: 5000, cssHeight: 1000, density: 2 })).toEqual({ width: 8192, height: 1638 });
    expect(backingSize({ cssWidth: 3000, cssHeight: 600, density: 2, maxTexture: 4096 })).toEqual({ width: 4096, height: 819 });
  });

  it('is never empty', () => {
    expect(backingSize({ cssWidth: 0, cssHeight: 0, density: 2 })).toEqual({ width: 1, height: 1 });
  });
});

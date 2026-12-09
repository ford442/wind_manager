import { describe, expect, it } from 'vitest';
import { blueNoiseTexels, voidAndCluster } from '../../src/volume/blueNoise';

/** Variance of the 3×3 toroidal box average of a [0, 1) field: low for blue noise. */
function boxVariance(v: ArrayLike<number>, size: number): number {
  const out: number[] = [];
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let s = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) s += v[((y + dy + size) % size) * size + ((x + dx + size) % size)]!;
      }
      out.push(s / 9);
    }
  }
  const mean = out.reduce((a, b) => a + b, 0) / out.length;
  return out.reduce((a, b) => a + (b - mean) ** 2, 0) / out.length;
}

describe('void-and-cluster blue noise', () => {
  const size = 32;
  const rank = voidAndCluster(size);

  it('is a permutation of the ranks', () => {
    const seen = new Uint8Array(size * size);
    for (const r of rank) seen[r] = 1;
    expect(seen.every((s) => s === 1)).toBe(true);
  });

  it('has far less low-frequency energy than white noise', () => {
    const n = size * size;
    const blue = Array.from(rank, (r) => r / n);
    // White noise: a shuffled ramp with the same histogram (deterministic LCG).
    const white = Array.from({ length: n }, (_, i) => i / n);
    let s = 12345;
    for (let i = n - 1; i > 0; i--) {
      s = (s * 1103515245 + 12345) >>> 0;
      const j = s % (i + 1);
      [white[i], white[j]] = [white[j]!, white[i]!];
    }
    // A 3×3 box keeps only low frequencies: white noise keeps 1/9 of its
    // variance, blue noise much less.
    expect(boxVariance(blue, size)).toBeLessThan(boxVariance(white, size) * 0.25);
  });

  it('spreads every threshold level evenly (no two of the first 10% adjacent)', () => {
    const first = Math.floor(size * size * 0.1);
    for (let p = 0; p < size * size; p++) {
      if (rank[p]! >= first) continue;
      const x = p % size;
      const y = (p - x) / size;
      for (const [dx, dy] of [[1, 0], [0, 1]] as const) {
        const q = ((y + dy) % size) * size + ((x + dx) % size);
        expect(rank[q]! >= first).toBe(true);
      }
    }
  });

  it('packs to r8unorm texels covering the full range', () => {
    const t = blueNoiseTexels(16);
    expect(t.length).toBe(256);
    expect(Math.min(...t)).toBe(0);
    expect(Math.max(...t)).toBe(255);
  });
});

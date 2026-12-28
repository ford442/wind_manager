// The render-scale governor against simulated GPUs: it settles, and a steady
// load never makes it go back and forth.
import { describe, expect, it } from 'vitest';
import { GPU_BUDGET_MS, RENDER_SCALES, RenderScaleGovernor } from '../../src/gpu/renderScale';

/** `samples` profiler samples of a frame that costs `other` + `pixel` × scale² ms (± `noise`); the scales it took. */
function withTimestamps(g: RenderScaleGovernor, other: number, pixel: number, samples: number, noise = 0): number[] {
  const taken = [g.scale];
  for (let i = 0; i < samples; i++) {
    const n = 1 + noise * Math.sin(i * 12.9898);
    if (g.sample({ pixelMs: pixel * g.scale ** 2 * n, otherMs: other * n })) taken.push(g.scale);
  }
  return taken;
}

/** `seconds` of vsynced frames of the same load, seen only as intervals. */
function withIntervals(g: RenderScaleGovernor, cost: (scale: number) => number, seconds: number, hz = 60): number[] {
  const taken = [g.scale];
  for (let t = 0; t < seconds * 1000;) {
    const ms = Math.max(1, Math.ceil((cost(g.scale) * hz) / 1000 - 1e-9)) * (1000 / hz);
    t += ms;
    if (g.frame(ms)) taken.push(g.scale);
  }
  return taken;
}

const isSorted = (xs: readonly number[]) => xs.every((x, i) => i === 0 || x < xs[i - 1]!);

describe('RenderScaleGovernor with timestamps', () => {
  it('stays sharp within the budget', () => {
    expect(withTimestamps(new RenderScaleGovernor(), 5, 8, 500)).toEqual([1]);
  });

  it('settles on the sharpest scale that fits, without going back and forth', () => {
    for (const [other, pixel] of [[3, 16], [5, 14], [6, 25], [8, 30], [1, 60], [12, 9]] as const) {
      const g = new RenderScaleGovernor();
      const taken = withTimestamps(g, other, pixel, 2000, 0.03);
      expect(isSorted(taken), `${other} + ${pixel} ms: ${taken.join(' ')}`).toBe(true);
      const fits = other + pixel * g.scale ** 2 <= GPU_BUDGET_MS * 1.04;
      expect(fits || g.scale === RENDER_SCALES.at(-1) || pixel * g.scale ** 2 < other).toBe(true);
    }
  });

  it('goes straight to the scale that fits', () => {
    const g = new RenderScaleGovernor();
    expect(withTimestamps(g, 5, 36, 4)).toEqual([1, 0.5]);
  });

  it('does not blur the picture when the solver is what is slow', () => {
    expect(withTimestamps(new RenderScaleGovernor(), 40, 5, 500)).toEqual([1]);
  });

  it('sharpens again when the load goes away', () => {
    const g = new RenderScaleGovernor();
    withTimestamps(g, 5, 40, 200);
    expect(g.scale).toBeLessThan(0.7);
    withTimestamps(g, 5, 6, 200);
    expect(g.scale).toBe(1);
  });

  it('ignores a single slow sample', () => {
    const g = new RenderScaleGovernor();
    for (let i = 0; i < 100; i++) g.sample({ pixelMs: i % 10 === 0 ? 60 : 6, otherMs: 4 });
    expect(g.scale).toBe(1);
  });
});

describe('RenderScaleGovernor without timestamps', () => {
  it('lowers until frames are on time, then stays', () => {
    const g = new RenderScaleGovernor();
    const taken = withIntervals(g, (s) => 4 + 24 * s * s, 600);
    expect(4 + 24 * g.scale ** 2).toBeLessThan(1000 / 60);
    // At most one try at the next sharper scale, remembered as too slow.
    expect(taken.length).toBeLessThanOrEqual(6);
    const settled = g.scale;
    expect(withIntervals(g, (s) => 4 + 24 * s * s, 600)).toEqual([settled]);
  });

  it('goes back to full resolution when fewer pixels do not help', () => {
    const g = new RenderScaleGovernor();
    withIntervals(g, () => 45, 60);
    expect(g.scale).toBe(1);
    expect(withIntervals(g, () => 45, 600)).toEqual([1]);
  });

  it('leaves a 30 Hz display alone', () => {
    const g = new RenderScaleGovernor();
    withIntervals(g, () => 5, 60, 30);
    expect(withIntervals(g, () => 5, 600, 30)).toEqual([1]);
  });

  it('forgets what it learnt on reset', () => {
    const g = new RenderScaleGovernor();
    withIntervals(g, () => 45, 60);
    g.reset();
    withIntervals(g, (s) => 4 + 24 * s * s, 60);
    expect(g.scale).toBeLessThan(1);
  });
});

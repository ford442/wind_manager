import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { MAX_EMITTERS } from '../../src/sim/emitters';
import { wgslStructOffsets } from '../../src/gpu/wgslLayout';
import {
  CULL_GROUP, CULL_LISTS, QUALITY, YARD_LAYOUT, bladeCount, cullSizes, mistDims, sunSky,
} from '../../src/volume/yardUniform';

const shader = (name: string) => readFileSync(new URL(`../../src/shaders/${name}`, import.meta.url), 'utf8');
const common = shader('yard_common.wgsl');

describe('YardU layout', () => {
  it('matches the WGSL struct', () => {
    const wgsl = wgslStructOffsets(common, 'YardU', { MAX_EMITTERS });
    expect(YARD_LAYOUT).toEqual(wgsl);
  });

  it('flags match the WGSL constants', async () => {
    const { YARD_FLAGS } = await import('../../src/volume/yardUniform');
    const consts = Object.fromEntries([...common.matchAll(/const F_(\w+)\s*:\s*u32\s*=\s*(\d+)u/g)]
      .map((m) => [m[1]!.toLowerCase(), Number(m[2])]));
    expect(consts).toEqual(YARD_FLAGS);
  });
});

describe('wgslStructOffsets', () => {
  it('follows the alignment rules', () => {
    const src = `struct S {
  a : f32,
  b : vec3f,
  c : vec2f,
  d : mat4x4f,
  e : array<vec4f, 3>,
  f : u32,
}`;
    expect(wgslStructOffsets(src, 'S')).toEqual({ a: 0, b: 16, c: 32, d: 48, e: 112, f: 160, BYTE_LENGTH: 176 });
  });
});

describe('quality tiers', () => {
  it('scale the mist grid and the blade patch', () => {
    expect(mistDims([96, 24, 48], QUALITY.medium)).toEqual([144, 36, 72]);
    expect(mistDims([96, 24, 48], QUALITY.low)).toEqual([96, 24, 48]);
    expect(bladeCount(QUALITY.medium)).toBe(480 * 480);
    for (const q of Object.values(QUALITY)) expect(q.marchSteps).toBeGreaterThan(q.sunSteps);
  });

  it('low takes the cheap path through anti-aliasing, shadows and blades', () => {
    const { low, medium, high } = QUALITY;
    expect(low.samples).toBe(1);
    expect(low.shadowTaps).toBe(1);
    for (const [a, b] of [[low, medium], [medium, high]] as const) {
      expect(a.samples).toBeLessThanOrEqual(b.samples);
      expect(a.shadowSize).toBeLessThan(b.shadowSize);
      expect(a.shadowTaps).toBeLessThan(b.shadowTaps);
      // A blade may lose more of its curve.
      expect(a.bladeErrorPx).toBeGreaterThan(b.bladeErrorPx);
    }
  });
});

describe('cull lists', () => {
  const cull = shader('yard_cull.wgsl');

  it('match the WGSL constants', () => {
    expect(Number(/const CULL_GROUP : u32 = (\d+)u/.exec(cull)![1])).toBe(CULL_GROUP);
    const lists = [...cull.matchAll(/const LIST_(\w+) : u32 = (\d+)u/g)].map((m) => [m[1]!.toLowerCase(), Number(m[2])]);
    expect(lists).toEqual(CULL_LISTS.map((l, i) => [l, i]));
    for (const m of cull.matchAll(/@workgroup_size\((\d+)\)/g)) expect(Number(m[1])).toBe(CULL_GROUP);
  });

  it('cover every item with whole groups, and share the blades between the two grass lists', () => {
    const { groups, total, entries } = cullSizes(1000, 128, 129);
    expect(groups).toEqual({ grass: 8, grass_far: 8, leaves: 1, drops: 2 });
    expect(total).toBe(19);
    expect(entries).toBe(1000 + 128 + 129);
  });

  it('need no more than one dispatch per list, even at the high tier with every tree', () => {
    const { groups } = cullSizes(bladeCount(QUALITY.high), 16 * QUALITY.high.leavesPerTree, 200_000);
    for (const g of Object.values(groups)) expect(g).toBeLessThanOrEqual(65535);
  });
});

describe('sun and sky', () => {
  it('points the sun where elevation and azimuth say', () => {
    const s = sunSky(30, 90);
    expect(s.dir[0]).toBeCloseTo(0, 6);
    expect(s.dir[1]).toBeCloseTo(0.5, 6);
    expect(s.dir[2]).toBeCloseTo(Math.cos(Math.PI / 6), 6);
    expect(Math.hypot(...s.dir)).toBeCloseTo(1, 6);
  });

  it('reddens and dims a low sun', () => {
    const noon = sunSky(70, 0).color;
    const low = sunSky(5, 0).color;
    expect(low[0] / low[2]).toBeGreaterThan(noon[0] / noon[2] * 1.5);
    expect(low[1]).toBeLessThan(noon[1]);
    expect(sunSky(-5, 0).color).toEqual([0, 0, 0]);
  });
});

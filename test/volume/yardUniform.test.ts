import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { MAX_EMITTERS } from '../../src/sim/emitters';
import { wgslStructOffsets } from '../../src/gpu/wgslLayout';
import { QUALITY, YARD_LAYOUT, bladeCount, mistDims, sunSky } from '../../src/volume/yardUniform';

const common = readFileSync(new URL('../../src/shaders/yard_common.wgsl', import.meta.url), 'utf8');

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

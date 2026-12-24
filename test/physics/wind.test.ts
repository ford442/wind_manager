import { describe, expect, it } from 'vitest';
import {
  EDGE_KEEP, compassPoint, dampToward, edgeSponge, windField, windInflow, windVector,
} from '../../src/physics/wind';
import { clampPhysics, decodePhysics, physicsDefaults } from '../../src/physics/params';
import { packSimParams, SIM_PARAMS_LAYOUT } from '../../src/sim/simParamsUniform';
import { packVolParams, VOL_PARAMS_LAYOUT } from '../../src/volume/uniforms';
import { UniformWriter } from '../../src/sim/uniformWriter';
import { defaultParams } from '../../src/sim/params';
import { defaultVolumeParams, VOLUME_PRESETS } from '../../src/volume/params';
import { applyPreset, getPreset } from '../../src/sim/presets';

const from = (windFromDeg: number, windSpeed = 4) => windVector({ windSpeed, windFromDeg });

describe('windVector: "wind from" to solver velocity (x east, z south)', () => {
  it.each([
    ['N', 0, { x: 0, z: 4 }],
    ['E', 90, { x: -4, z: 0 }],
    ['S', 180, { x: 0, z: -4 }],
    ['W', 270, { x: 4, z: 0 }],
    ['N, as 360', 360, { x: 0, z: 4 }],
    ['W, as -90', -90, { x: 4, z: 0 }],
  ])('a wind from the %s', (_name, deg, want) => {
    // Exactly: a cardinal wind leaves no rounding residue on the other axis.
    expect(from(deg)).toEqual(want);
  });

  it('keeps the speed on a diagonal', () => {
    const w = from(225);
    expect(w.x).toBeCloseTo(4 / Math.SQRT2, 12);
    expect(w.z).toBeCloseTo(-4 / Math.SQRT2, 12);
  });

  it('is exactly zero when calm, whatever the direction', () => {
    for (const speed of [0, -1, Number.NaN]) {
      for (const deg of [0, 45, 270]) expect(from(deg, speed)).toEqual({ x: 0, z: 0 });
    }
    expect(windVector({ windSpeed: 3, windFromDeg: Number.NaN })).toEqual({ x: 0, z: 0 });
  });

  it('names directions', () => {
    expect([0, 90, 180, 247.5, 359].map(compassPoint)).toEqual(['N', 'E', 'S', 'WSW', 'N']);
  });
});

describe('open sides', () => {
  const n2 = [8, 4];
  const n3 = [8, 4, 6];
  const sides = (n: number[], w: number[]) => {
    const found = new Set<string>();
    for (let k = 0; k < (n[2] ?? 1); k++) {
      for (let j = 0; j < n[1]!; j++) {
        for (let i = 0; i < n[0]!; i++) {
          if (!windInflow([i, j, k], n, w)) continue;
          if (i === 0) found.add('-x');
          if (i === n[0]! - 1) found.add('+x');
          if (n[2] && k === 0) found.add('-z');
          if (n[2] && k === n[2] - 1) found.add('+z');
          // Nothing but side cells is ever prescribed.
          expect(i === 0 || i === n[0]! - 1 || (n.length === 3 && (k === 0 || k === n[2]! - 1))).toBe(true);
        }
      }
    }
    return [...found].sort();
  };

  it('prescribes the upwind side only', () => {
    expect(sides(n2, [3, 0])).toEqual(['-x']);
    expect(sides(n2, [-3, 0])).toEqual(['+x']);
  });

  it('follows the compass in the yard', () => {
    const inflow = (deg: number) => {
      const w = from(deg);
      // Middle cells of each side, so a corner does not count for two.
      const at = { '-x': [0, 1, 3], '+x': [7, 1, 3], '-z': [4, 1, 0], '+z': [4, 1, 5] };
      return Object.entries(at).filter(([, c]) => windInflow(c, n3, [w.x, 0, w.z])).map(([name]) => name);
    };
    expect(inflow(270)).toEqual(['-x']); // west side
    expect(inflow(90)).toEqual(['+x']);
    expect(inflow(0)).toEqual(['-z']); // the back fence is north
    expect(inflow(180)).toEqual(['+z']);
    expect(inflow(315)).toEqual(['-x', '-z']);
  });

  it('prescribes nothing when calm', () => {
    expect(sides(n2, [0, 0])).toEqual([]);
    expect(sides(n3, [0, 0, 0])).toEqual([]);
  });

  it('sponges only the departure from the wind, as before when calm', () => {
    for (const v of [-2, 0, 0.3, 5]) expect(edgeSponge(v, 0)).toBe(v * EDGE_KEEP);
    expect(edgeSponge(3, 3)).toBe(3);
    expect(edgeSponge(4, 3)).toBeCloseTo(3 + EDGE_KEEP, 12);
  });

  it('damps toward the wind, not toward rest', () => {
    expect(dampToward(3, 3, 0.02, 1 / 120)).toBe(3);
    expect(dampToward(2, 0, 0.02, 1 / 120)).toBe(2 * (1 - 0.02 / 120));
    expect(dampToward(5, 3, 0.12, 1)).toBeCloseTo(3 + 2 * 0.88, 12);
  });

  it('starts a windy run with the wind in every fluid cell', () => {
    const v = windField({ x: 2, z: -1 }, [0, 1, 0], 4);
    expect(Array.from(v)).toEqual([2, 0, -1, 0, 0, 0, 0, 0, 2, 0, -1, 0]);
    expect(Array.from(windField({ x: 2, z: -1 }, [0, 1], 2))).toEqual([2, 0, 0, 0]);
  });
});

describe('the wind as a parameter', () => {
  it('is calm by default, in both apps and their presets', () => {
    expect(defaultParams().windSpeed).toBe(0);
    const slice = { ...defaultParams(), windSpeed: 5 };
    applyPreset(slice, getPreset('house-spray')!);
    expect(slice.windSpeed).toBe(0);
    for (const preset of VOLUME_PRESETS) {
      const p = { ...defaultVolumeParams(), windSpeed: 5, windFromDeg: 10 };
      preset.apply(p);
      expect([p.windSpeed, p.windFromDeg], preset.id).toEqual([0, 270]);
    }
  });

  it('is calm in a saved state or link that predates it', () => {
    const old = decodePhysics({ tAmb: 31 }, 'slice');
    expect([old.windSpeed, old.windFromDeg]).toEqual([0, 270]);
  });

  it('wraps a direction out of range and clamps the speed', () => {
    const p = { ...physicsDefaults('slice'), windSpeed: 40, windFromDeg: -90 };
    clampPhysics(p, 'slice');
    expect([p.windSpeed, p.windFromDeg]).toEqual([10, 270]);
    p.windFromDeg = 725;
    clampPhysics(p, 'slice');
    expect(p.windFromDeg).toBe(5);
  });

  it('reaches both Params uniforms at the same offsets', () => {
    const wind = { windSpeed: 4, windFromDeg: 315 };
    const slice = new UniformWriter(SIM_PARAMS_LAYOUT.BYTE_LENGTH);
    packSimParams(slice, 0, { ...defaultParams(), ...wind }, 0, 0, 0);
    const vol = new UniformWriter(VOL_PARAMS_LAYOUT.BYTE_LENGTH);
    packVolParams(vol, 0, { ...defaultVolumeParams(), ...wind }, 0, 0, 0);
    expect([SIM_PARAMS_LAYOUT.windX, SIM_PARAMS_LAYOUT.windZ]).toEqual([VOL_PARAMS_LAYOUT.windX, VOL_PARAMS_LAYOUT.windZ]);
    for (const w of [slice, vol]) {
      const view = new DataView(w.buffer);
      expect(view.getFloat32(SIM_PARAMS_LAYOUT.windX, true)).toBeCloseTo(4 / Math.SQRT2, 6);
      expect(view.getFloat32(SIM_PARAMS_LAYOUT.windZ, true)).toBeCloseTo(4 / Math.SQRT2, 6);
    }
  });
});

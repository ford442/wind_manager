import { describe, expect, it } from 'vitest';
import {
  AutoRange, SCALE_FIELDS, ambientMark, assignScales, autoTarget, decodeExtent, formatNumber, niceTicks,
  parseScaleSettings, rangeProblem, resolveRange, savedScales, sliceOverlayField, type ScaleSettings,
} from '../../src/scale/fields';
import { buildLegend } from '../../src/scale/legend';
import { ScaleStore } from '../../src/scale/store';

/** common.wgsl `order_key`. */
function orderKey(v: number): number {
  const b = new Uint32Array(new Float32Array([v]).buffer)[0]!;
  return (b & 0x80000000 ? ~b : b | 0x80000000) >>> 0;
}
/** The two words the extent passes leave after `values`. */
const extentWords = (values: number[]) =>
  [Math.max(0, ...values.map((v) => ~orderKey(v) >>> 0)), Math.max(0, ...values.map(orderKey))];

describe('extent of a field', () => {
  it('decodes what the shaders reduce, negative and positive', () => {
    const e = decodeExtent(extentWords([0.25, -14.5, 3.75, 0, -0.125]))!;
    expect(e).toEqual({ min: -14.5, max: 3.75 });
    expect(decodeExtent(extentWords([2, 5]))).toEqual({ min: 2, max: 5 });
    expect(decodeExtent(extentWords([-2, -5]))).toEqual({ min: -5, max: -2 });
    expect(decodeExtent([0, 0])).toBeNull();
  });
});

describe('automatic range', () => {
  it('straddles zero symmetrically for differences from ambient, never narrower than the floor', () => {
    expect(autoTarget(SCALE_FIELDS.temp, { min: -12, max: 2 })).toEqual([-12, 12]);
    expect(autoTarget(SCALE_FIELDS.temp, { min: -0.01, max: 0 })).toEqual([-0.2, 0.2]);
    expect(autoTarget(SCALE_FIELDS.speed, { min: 0.4, max: 7 })).toEqual([0, 7]);
    expect(autoTarget(SCALE_FIELDS.humidity, { min: 18, max: 41 })).toEqual([18, 41]);
    expect(autoTarget(SCALE_FIELDS.humidity, { min: 100, max: 100 })).toEqual([99, 100]);
  });

  it('takes the first extent as it is, then widens quickly and narrows slowly, without flicker', () => {
    const auto = new AutoRange();
    expect(auto.range('speed', 0)).toBeNull();
    auto.setExtent('speed', { min: 0, max: 2 }, 0);
    expect(auto.range('speed', 0)).toEqual([0, 2]);
    auto.setExtent('speed', { min: 0, max: 6 }, 1);
    const wider = auto.range('speed', 1.25)![1];
    expect(wider).toBeGreaterThan(4);
    expect(wider).toBeLessThan(6);
    auto.setExtent('speed', { min: 0, max: 2 }, 10);
    const narrower = auto.range('speed', 10.25)![1];
    expect(narrower).toBeGreaterThan(5);
    // A tiny change of the data does not move the limits.
    auto.clear();
    auto.setExtent('speed', { min: 0, max: 4 }, 0);
    auto.setExtent('speed', { min: 0, max: 4.01 }, 1);
    expect(auto.range('speed', 2)).toEqual([0, 4]);
  });

  it('is the fixed range until data arrives', () => {
    const s: ScaleSettings = { temp: { mode: 'auto', lo: -3, hi: 3 } };
    expect(resolveRange(s, 'temp', new AutoRange(), 0)).toEqual({ lo: -3, hi: 3, mode: 'auto' });
    expect(resolveRange({}, 'speed', new AutoRange(), 0)).toEqual({ lo: 0, hi: 3, mode: 'fixed' });
  });

  it('is shared by every view of a field, so A and B stay comparable', () => {
    const store = new ScaleStore({ temp: { mode: 'auto', lo: -3, hi: 3 } }, () => 0);
    store.setExtent('A', 'temp', { min: -2, max: 0 });
    store.setExtent('B', 'temp', { min: -9, max: 1 });
    expect(store.range('temp')).toEqual({ lo: -2, hi: 2, mode: 'auto' });
    // Both reached the same entry: after the smoothing it holds their union.
    const later = new ScaleStore(store.settings, () => 0);
    later.setExtent('B', 'temp', { min: -9, max: 1 });
    later.setExtent('A', 'temp', { min: -2, max: 0 });
    expect(later.range('temp')).toEqual({ lo: -9, hi: 9, mode: 'auto' });
    expect(later.wantsExtent('temp')).toBe(true);
    expect(later.wantsExtent('speed')).toBe(false);
  });
});

describe('typed limits and saved settings', () => {
  it('refuses limits a ramp cannot take', () => {
    expect(rangeProblem(SCALE_FIELDS.temp, -15, 2)).toBeNull();
    expect(rangeProblem(SCALE_FIELDS.temp, 1, 2)).toMatch(/below zero/);
    expect(rangeProblem(SCALE_FIELDS.speed, 3, 3)).toMatch(/above the lower/);
    expect(rangeProblem(SCALE_FIELDS.speed, -1, 3)).toMatch(/within/);
    expect(rangeProblem(SCALE_FIELDS.speed, Number.NaN, 3)).toMatch(/number/);
  });

  it('reads untrusted settings, reporting what it changed', () => {
    const notes: string[] = [];
    const got = parseScaleSettings(
      {
        temp: { mode: 'typed', lo: -15, hi: 2 },
        speed: { mode: 'typed', lo: 5, hi: 1 },
        humidity: { mode: 'sideways' },
        nonsense: { mode: 'auto' },
      },
      (m) => notes.push(m),
    );
    expect(got).toEqual({ temp: { mode: 'typed', lo: -15, hi: 2 }, speed: { mode: 'typed', lo: 0, hi: 3 } });
    expect(notes).toHaveLength(2);
    expect(parseScaleSettings('x')).toEqual({});
  });

  it('saves only what is not fixed, and loads in place', () => {
    const s: ScaleSettings = { temp: { mode: 'fixed', lo: -3, hi: 3 }, speed: { mode: 'auto', lo: 0, hi: 3 } };
    expect(savedScales(s)).toEqual({ speed: { mode: 'auto', lo: 0, hi: 3 } });
    expect(savedScales({})).toBeUndefined();
    const target: ScaleSettings = { pressure: { mode: 'auto', lo: -1, hi: 1 } };
    const same = target;
    assignScales(target, savedScales(s));
    expect(same).toEqual({ speed: { mode: 'auto', lo: 0, hi: 3 } });
    assignScales(target, undefined);
    expect(same).toEqual({});
  });
});

describe('legend', () => {
  const sea = { tAmb: 30, rhAmb: 20, windSpeed: 0 };

  it('names the field, unit, limits and ambient, for the eye and for screen readers', () => {
    const m = buildLegend('temp', { lo: -3, hi: 3, mode: 'fixed' }, false, ambientMark('temp', sea));
    expect(m.title).toBe('Temperature − ambient (K)');
    expect(m.note).toBe('fixed range');
    expect(m.ticks[0]!.label).toBe('≤ −3.0');
    expect(m.ticks.at(-1)!.label).toBe('≥ +3.0');
    expect(m.ambientAt).toBeCloseTo(0.5);
    expect(m.description).toContain('Temperature minus ambient in K, from −3.0 to +3.0');
    expect(m.description).toContain('ambient 30.0 °C marked at 0.0');
  });

  it('marks ambient where it falls, or says it is off the scale', () => {
    const lop = buildLegend('temp', { lo: -15, hi: 3, mode: 'typed' }, true, ambientMark('temp', sea));
    expect(lop.ambientAt).toBeCloseTo(15 / 18);
    const rh = buildLegend('humidity', { lo: 40, hi: 90, mode: 'typed' }, false, ambientMark('humidity', sea));
    expect(rh.ambientAt).toBeNull();
    expect(rh.description).toContain('off the scale');
  });

  it('drops the ≤ and ≥ where no value can lie beyond', () => {
    const m = buildLegend('humidity', { lo: 0, hi: 100, mode: 'fixed' }, false, ambientMark('humidity', sea));
    expect([m.ticks[0]!.label, m.ticks.at(-1)!.label]).toEqual(['0', '100']);
  });

  it('formats numbers with a true minus and picks round ticks', () => {
    expect(formatNumber(-1.5, 1)).toBe('−1.5');
    expect(formatNumber(-0.0001, 2)).toBe('0.00');
    expect(niceTicks(0, 3)).toEqual([0, 1, 2, 3]);
  });

  it('knows the slice overlays without a scale', () => {
    expect(sliceOverlayField(0)).toBeNull();
    expect(sliceOverlayField(4)).toBeNull();
    expect(sliceOverlayField(7)).toBe('pressure');
  });
});

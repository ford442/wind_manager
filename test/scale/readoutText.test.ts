import { describe, expect, it } from 'vitest';
import { describeReading, describeWind2d, describeWind3d } from '../../src/scale/readoutText';
import type { ProbeReading } from '../../src/instruments/layout';

const reading = (over: Partial<ProbeReading> = {}): ProbeReading =>
  ({ u: 1, v: -1, w: 0, speed: Math.SQRT2, T: 26.5, q: 0.01, rh: 47.4, inSolid: false, ...over });

describe('readout words', () => {
  it('slice wind: speed and where it blows in the picture', () => {
    expect(describeWind2d(1, 0)).toEqual({ shown: '1.00 m/s → 0°', spoken: '1.00 metres per second toward the right' });
    expect(describeWind2d(0, -2).spoken).toBe('2.00 metres per second downward');
    expect(describeWind2d(0.001, 0).shown).toBe('calm');
  });

  it('yard wind: where it comes from, clockwise from north, and up or down', () => {
    // x is east, z south: air moving +x comes from the west.
    expect(describeWind3d(2, 0, 0).shown).toBe('2.00 m/s from 270°, up 0.00 m/s');
    expect(describeWind3d(0, -0.5, 1).spoken)
      .toBe('1.00 metres per second from the north, down 0.50 metres per second');
    expect(describeWind3d(0, 1, 0).shown).toBe('up 1.00 m/s');
  });

  it('a reading with its difference from ambient, as text and as a sentence', () => {
    const t = describeReading(reading(), 30, 2);
    expect(t.temperature).toBe('26.50 °C');
    expect(t.anomaly).toBe('−3.50 K');
    expect(t.humidity).toBe('47 %');
    expect(t.spoken).toContain('3.50 degrees below ambient');
    expect(describeReading(reading({ T: 30 }), 30, 3).spoken).toContain('at ambient');
  });

  it('says when the point is inside a solid', () => {
    const t = describeReading(reading({ inSolid: true }), 30, 2);
    expect(t.wind).toBe('inside a solid');
    expect(t.temperature).toBe('—');
    expect(t.spoken).toBe('inside a solid object');
  });
});

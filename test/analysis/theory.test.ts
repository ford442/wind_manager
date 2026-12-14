import { describe, expect, it } from 'vitest';
import {
  FROUDE_BENJAMIN,
  FROUDE_DEEP,
  densityCurrentSpeed,
  latentHeat,
  reducedGravity,
  slope,
  virtualTemperature,
  wetBulb,
} from '../../src/analysis/theory';
import { PHYS } from '../../src/physics/constants';
import { qSat } from '../../src/physics/params';

describe('wetBulb', () => {
  it('matches psychrometric tables within a few tenths of a kelvin', () => {
    // Sea level (psychrometric charts): 30 °C / 20 % → 15.9 °C; 25 °C / 50 % → 18.0 °C;
    // 35 °C / 10 % → 16.1 °C. Within 0.5 K.
    expect(wetBulb(30, 20)).toBeCloseTo(15.9, 0);
    expect(wetBulb(25, 50)).toBeCloseTo(18.0, 0);
    expect(wetBulb(35, 10)).toBeCloseTo(16.1, 0);
  });
  it('is the air temperature at saturation and solves the energy balance', () => {
    expect(wetBulb(20, 100)).toBeCloseTo(20, 6);
    const tw = wetBulb(32, 18);
    const q = 0.18 * qSat(32);
    expect(PHYS.CP_AIR * (32 - tw)).toBeCloseTo(PHYS.L_VAP * (qSat(tw) - q), 3);
  });
});

describe('density current', () => {
  it('is k √(g′h), zero without a pool', () => {
    expect(densityCurrentSpeed(0.1, 0.4, 1)).toBeCloseTo(0.2, 12);
    expect(densityCurrentSpeed(0, 1, 0.7)).toBe(0);
    expect(densityCurrentSpeed(-0.1, 1, 0.7)).toBe(0);
    expect(FROUDE_BENJAMIN).toBeLessThan(FROUDE_DEEP);
  });
  it('takes g′ from the virtual-temperature deficit', () => {
    const tv = virtualTemperature(30, 0.005);
    expect(tv).toBeCloseTo(303.15 * (1 + 0.61 * 0.005), 9);
    expect(reducedGravity(3, 300)).toBeCloseTo(0.0981, 9);
  });
  it('prices evaporation at L_v', () => {
    expect(latentHeat(2)).toBe(2 * PHYS.L_VAP);
  });
});

describe('slope', () => {
  const t = Array.from({ length: 121 }, (_, i) => i / 60);
  it('is exact on a line', () => {
    expect(slope(t, t.map((x) => 3 - 2 * x), 1)).toBeCloseTo(-2, 9);
  });
  it('fits only the trailing window', () => {
    // A front that stalls at t = 1 s: over the last second it does not move.
    expect(slope(t, t.map((x) => Math.min(x, 1)), 0.9)).toBeCloseTo(0, 9);
  });
  it('waits for enough samples and finite values', () => {
    expect(slope([0, 0.1], [0, 1], 1)).toBeNull();
    expect(slope(t.slice(0, 10), t.slice(0, 10), 1)).toBeNull(); // spans 0.15 s of a 1 s window
    const y: (number | null)[] = t.map((x) => x);
    y[y.length - 2] = null;
    expect(slope(t, y, 1)).toBeNull();
  });
});

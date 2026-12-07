import { describe, expect, it } from 'vitest';
import { cellSize, defaultParams, qAmb, qSat } from '../../src/sim/params';

describe('qSat (saturation specific humidity, kg/kg)', () => {
  it('matches textbook values at sea-level pressure', () => {
    expect(qSat(0)).toBeCloseTo(0.00376, 4); // ≈ 3.8 g/kg
    expect(qSat(20)).toBeCloseTo(0.01445, 4); // ≈ 14.4 g/kg
    expect(qSat(30)).toBeCloseTo(0.02643, 4); // ≈ 26.4 g/kg
  });

  it('is zero at and below the formula cut-off', () => {
    expect(qSat(-243)).toBe(0);
    expect(qSat(-300)).toBe(0);
  });

  it('increases monotonically with temperature', () => {
    let prev = qSat(-40);
    for (let t = -39; t <= 45; t++) {
      const q = qSat(t);
      expect(q).toBeGreaterThan(prev);
      prev = q;
    }
  });
});

describe('defaultParams', () => {
  it('describes the documented 32 m × 8 m yard slice', () => {
    const p = defaultParams();
    expect(p.domainW).toBe(32);
    expect(p.domainH).toBe(8);
    expect(p.nx % 8).toBe(0);
    expect(p.ny % 8).toBe(0);
    expect(p.emitters).toHaveLength(1);
    expect(p.selectedEmitterId).toBe(p.emitters[0]?.id);
  });

  it('returns an independent object each call', () => {
    const a = defaultParams();
    const b = defaultParams();
    a.tAmb = 5;
    a.emitters.length = 0;
    expect(b.tAmb).toBe(30);
    expect(b.emitters).toHaveLength(1);
  });
});

describe('derived quantities', () => {
  it('cellSize is domain width over cell count', () => {
    const p = defaultParams();
    expect(cellSize(p)).toBe(p.domainW / p.nx);
  });

  it('qAmb scales qSat by relative humidity', () => {
    const p = defaultParams();
    p.tAmb = 25;
    p.rhAmb = 50;
    expect(qAmb(p)).toBeCloseTo(0.5 * qSat(25), 12);
    p.rhAmb = 0;
    expect(qAmb(p)).toBe(0);
  });
});

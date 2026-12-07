import { describe, expect, it } from 'vitest';
import { MAX_EMITTERS, emitterPositionBounds } from '../../src/sim/emitters';
import { defaultParams } from '../../src/sim/params';
import { SIM_PRESETS, applyPreset, getPreset, presetHint } from '../../src/sim/presets';

describe('SIM_PRESETS', () => {
  it('have unique ids and at least one emitter each', () => {
    const ids = SIM_PRESETS.map((p) => p.id);
    expect(new Set(ids).size).toBe(ids.length);
    for (const preset of SIM_PRESETS) {
      expect(preset.emitters.length, preset.id).toBeGreaterThan(0);
      expect(preset.emitters.length, preset.id).toBeLessThanOrEqual(MAX_EMITTERS);
    }
  });

  it('getPreset finds by id and returns undefined otherwise', () => {
    expect(getPreset('default')?.id).toBe('default');
    expect(getPreset('no-such-preset')).toBeUndefined();
  });
});

describe.each(SIM_PRESETS.map((p) => [p.id, p] as const))('applyPreset %s', (_id, preset) => {
  it('clamps every emitter into the domain and selects one of them', () => {
    const p = defaultParams();
    applyPreset(p, preset);
    const { xMin, xMax, yMin, yMax } = emitterPositionBounds(p);
    expect(p.emitters).toHaveLength(preset.emitters.length);
    for (const em of p.emitters) {
      expect(em.x).toBeGreaterThanOrEqual(xMin);
      expect(em.x).toBeLessThanOrEqual(xMax);
      expect(em.y).toBeGreaterThanOrEqual(yMin);
      expect(em.y).toBeLessThanOrEqual(yMax);
    }
    expect(p.emitters.map((e) => e.id)).toContain(p.selectedEmitterId);
  });

  it('does not depend on the previous state', () => {
    const dirty = defaultParams();
    Object.assign(dirty, { tAmb: -5, rhAmb: 99, latentOn: false, damp: 0.1 });
    const clean = defaultParams();
    applyPreset(dirty, preset);
    applyPreset(clean, preset);
    const strip = (x: typeof dirty) => ({ ...x, emitters: x.emitters.map(({ id: _id, ...e }) => e), selectedEmitterId: null });
    expect(strip(dirty)).toEqual(strip(clean));
  });
});

describe('applyPreset', () => {
  it('clamps an emitter placed outside the domain', () => {
    const p = defaultParams();
    applyPreset(p, { id: 't', label: 't', hint: '', patch: {}, emitters: [{ type: 'water', x: 1e6, y: -1e6 }] });
    const { xMax, yMin } = emitterPositionBounds(p);
    expect(p.emitters[0]).toMatchObject({ x: xMax, y: yMin });
  });

  it('applies the patch on top of the defaults', () => {
    const p = defaultParams();
    p.tAmb = 5;
    applyPreset(p, { id: 't', label: 't', hint: '', patch: { rhAmb: 70 }, emitters: [{ type: 'air', y: 1 }] });
    expect(p.rhAmb).toBe(70);
    expect(p.tAmb).toBe(defaultParams().tAmb);
  });

  it('honours selectedEmitter and falls back to the first emitter', () => {
    const def = { type: 'water', y: 1 } as const;
    const p = defaultParams();
    applyPreset(p, { id: 't', label: 't', hint: '', patch: {}, emitters: [def, def], selectedEmitter: 1 });
    expect(p.selectedEmitterId).toBe(p.emitters[1]?.id);
    applyPreset(p, { id: 't', label: 't', hint: '', patch: {}, emitters: [def, def], selectedEmitter: 9 });
    expect(p.selectedEmitterId).toBe(p.emitters[0]?.id);
  });
});

describe('presetHint', () => {
  it('appends the hero-tree distance for the tree-shake preset only', () => {
    const p = defaultParams();
    const tree = getPreset('tree-shake');
    const plain = getPreset('default');
    if (!tree || !plain) throw new Error('presets missing');
    expect(presetHint(tree, p)).toMatch(/^.+ \(hero tree ~\d+ ft downwind\)$/);
    expect(presetHint(plain, p)).toBe(plain.hint);
  });
});

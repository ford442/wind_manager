// Keyboard control of the slice's emitters (src/ui/emitterKeys.ts): every
// pointer edit is reachable from the keyboard, inside the same bounds.
import { describe, expect, it } from 'vitest';
import { defaultParams } from '../../src/sim/params';
import { MAX_EMITTERS, emitterPositionBounds, getSelectedEmitter } from '../../src/sim/emitters';
import { KEY_STEP_FAST_M, KEY_STEP_M, KEY_TILT_DEG, emitterKey } from '../../src/ui/emitterKeys';

const press = (p: ReturnType<typeof defaultParams>, key: string, shiftKey = false) => emitterKey(p, { key, shiftKey });

describe('emitterKey', () => {
  it('arrows move the selected emitter (selecting the first if none is)', () => {
    const p = defaultParams();
    p.selectedEmitterId = null;
    const em = p.emitters[0]!;
    const { x, y } = em;
    expect(press(p, 'ArrowRight')).toMatch(/^Water spray 1 of 1 at x/);
    expect(p.selectedEmitterId).toBe(em.id);
    expect(em.x).toBeCloseTo(x + KEY_STEP_M, 9);
    press(p, 'ArrowUp', true);
    expect(em.y).toBeCloseTo(y + KEY_STEP_FAST_M, 9);
  });

  it('stays inside the domain and above the ground', () => {
    const p = defaultParams();
    const em = p.emitters[0]!;
    for (let i = 0; i < 400; i++) press(p, 'ArrowLeft', true);
    for (let i = 0; i < 400; i++) press(p, 'ArrowDown', true);
    const b = emitterPositionBounds(p);
    expect(em.x).toBeCloseTo(b.xMin, 9);
    expect(em.y).toBeGreaterThanOrEqual(b.yMin);
  });

  it('[ and ] tilt within ±45°', () => {
    const p = defaultParams();
    const em = p.emitters[0]!;
    em.angleDeg = 0;
    press(p, ']');
    expect(em.angleDeg).toBe(KEY_TILT_DEG);
    for (let i = 0; i < 20; i++) press(p, '[', true);
    expect(em.angleDeg).toBe(-45);
  });

  it('W / A add emitters up to the limit, N / P cycle, Delete removes', () => {
    const p = defaultParams();
    expect(press(p, 'a')).toMatch(/^Air stream 2 of 2 added/);
    expect(getSelectedEmitter(p)?.type).toBe('air');
    while (p.emitters.length < MAX_EMITTERS) press(p, 'w');
    expect(press(p, 'W')).toMatch(/in use/);
    expect(p.emitters).toHaveLength(MAX_EMITTERS);
    p.selectedEmitterId = p.emitters[0]!.id;
    press(p, 'n');
    expect(p.selectedEmitterId).toBe(p.emitters[1]!.id);
    press(p, 'p');
    press(p, 'p');
    expect(p.selectedEmitterId).toBe(p.emitters[MAX_EMITTERS - 1]!.id);
    expect(press(p, 'Delete')).toMatch(/removed$/);
    expect(p.emitters).toHaveLength(MAX_EMITTERS - 1);
  });

  it('Escape clears the selection; other keys and modified keys are not ours', () => {
    const p = defaultParams();
    p.selectedEmitterId = p.emitters[0]!.id;
    expect(press(p, 'Escape')).toBe('Selection cleared');
    expect(p.selectedEmitterId).toBeNull();
    expect(press(p, 'Escape')).toBeNull();
    expect(press(p, 'x')).toBeNull();
    expect(press(p, ' ')).toBeNull();
    expect(emitterKey(p, { key: 'a', ctrlKey: true })).toBeNull();
  });

  it('with no emitters, says how to add one', () => {
    const p = defaultParams();
    p.emitters = [];
    p.selectedEmitterId = null;
    expect(press(p, 'ArrowLeft')).toMatch(/press W or A/);
    expect(press(p, 'n')).toMatch(/press W or A/);
  });
});

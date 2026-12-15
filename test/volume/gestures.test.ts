// The yard camera's pointer gestures (src/volume/gestures.ts): one pointer
// orbits or pans, two pinch and pan, quick double taps stand in for dblclick.
import { describe, expect, it } from 'vitest';
import { DOUBLE_TAP_MS, PINCH_ZOOM_UNITS, PointerGestures, TAP_MS } from '../../src/volume/gestures';

describe('PointerGestures', () => {
  it('one pointer orbits by the pixels moved', () => {
    const g = new PointerGestures();
    g.down(1, 100, 100, 0);
    expect(g.move(1, 110, 95)).toEqual({ kind: 'rotate', dx: 10, dy: -5 });
    expect(g.move(1, 112, 95)).toEqual({ kind: 'rotate', dx: 2, dy: 0 });
  });

  it('right button / Shift pans', () => {
    const g = new PointerGestures();
    g.down(1, 0, 0, 0, true);
    expect(g.move(1, 4, 3)).toEqual({ kind: 'pan', dx: 4, dy: 3 });
  });

  it('ignores pointers it never saw go down', () => {
    expect(new PointerGestures().move(7, 1, 1)).toBeNull();
  });

  it('two pointers: spreading zooms in (negative wheel units), the midpoint pans', () => {
    const g = new PointerGestures();
    g.down(1, 100, 100, 0);
    g.down(2, 200, 100, 10);
    const step = g.move(2, 300, 100);
    expect(step?.kind).toBe('pinch');
    if (step?.kind !== 'pinch') return;
    // Distance 100 → 200: one halving of the camera distance.
    expect(step.zoom).toBeCloseTo(PINCH_ZOOM_UNITS * Math.log(0.5), 9);
    expect(step.dx).toBe(50);
    expect(step.dy).toBe(0);
    // Both fingers sliding down 40 px together: a pan, and no net zoom.
    const a = g.move(1, 100, 140), b = g.move(2, 300, 140);
    if (a?.kind !== 'pinch' || b?.kind !== 'pinch') throw new Error('expected pinch steps');
    expect(a.dy + b.dy).toBe(40);
    expect(Math.abs(a.zoom + b.zoom)).toBeLessThan(1e-9);
  });

  it('after a pinch the remaining finger orbits again, from where it is', () => {
    const g = new PointerGestures();
    g.down(1, 0, 0, 0);
    g.down(2, 50, 0, 0);
    g.move(1, 10, 0);
    expect(g.up(2, 50)).toBeNull();
    expect(g.count).toBe(1);
    expect(g.move(1, 15, 2)).toEqual({ kind: 'rotate', dx: 5, dy: 2 });
  });

  it('two quick taps at one place make a double tap', () => {
    const g = new PointerGestures();
    g.down(1, 50, 50, 0);
    expect(g.up(1, 80)).toBe('tap');
    g.down(2, 53, 48, 150);
    expect(g.up(2, 200)).toBe('double-tap');
    // A third tap starts over.
    g.down(3, 53, 48, 260);
    expect(g.up(3, 300)).toBe('tap');
  });

  it('slow, far apart, dragged, long-pressed or cancelled taps are not double taps', () => {
    const slow = new PointerGestures();
    slow.down(1, 0, 0, 0); slow.up(1, 50);
    slow.down(1, 0, 0, 50 + DOUBLE_TAP_MS); expect(slow.up(1, 100 + DOUBLE_TAP_MS)).toBe('tap');

    const far = new PointerGestures();
    far.down(1, 0, 0, 0); far.up(1, 50);
    far.down(1, 200, 0, 100); expect(far.up(1, 150)).toBe('tap');

    const dragged = new PointerGestures();
    dragged.down(1, 0, 0, 0); dragged.up(1, 50);
    dragged.down(1, 0, 0, 100); dragged.move(1, 30, 0); expect(dragged.up(1, 150)).toBeNull();

    const held = new PointerGestures();
    held.down(1, 0, 0, 0); expect(held.up(1, TAP_MS + 1)).toBeNull();

    const cancelled = new PointerGestures();
    cancelled.down(1, 0, 0, 0); cancelled.up(1, 50);
    cancelled.down(1, 0, 0, 100); expect(cancelled.up(1, 150, true)).toBeNull();
  });

  it('a pinch is never a tap', () => {
    const g = new PointerGestures();
    g.down(1, 0, 0, 0);
    g.down(2, 30, 0, 10);
    expect(g.up(2, 50)).toBeNull();
    expect(g.up(1, 60)).toBeNull();
  });
});

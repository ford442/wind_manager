/**
 * Pointer gestures for the yard camera, kept free of the DOM so they can be
 * tested: one pointer drags (orbit, or pan with the right button / Shift),
 * two pointers pinch (zoom) and drag together (pan), and a quick double tap
 * on a touch screen stands in for the mouse's double-click.
 */

export type GestureStep =
  /** One pointer moved: orbit (first person: look) by these pixels. */
  | { kind: 'rotate'; dx: number; dy: number }
  /** One pointer moved with pan held: pan by these pixels. */
  | { kind: 'pan'; dx: number; dy: number }
  /**
   * Two pointers moved: their midpoint by (dx, dy) pixels, and `zoom` in the
   * camera's wheel units (positive = out, as a wheel turned toward the user).
   */
  | { kind: 'pinch'; dx: number; dy: number; zoom: number };

interface Point { x: number; y: number }

/** A tap moves less than this (px) and lasts less than TAP_MS. */
export const TAP_SLOP = 12;
export const TAP_MS = 300;
/** Two taps this close in time (ms) and space (px) make a double tap. */
export const DOUBLE_TAP_MS = 400;
export const DOUBLE_TAP_DIST = 40;
/** Wheel units per e-fold of pinch distance (camera.zoom multiplies dist by exp(delta / 1000)). */
export const PINCH_ZOOM_UNITS = 1000;

export class PointerGestures {
  private readonly points = new Map<number, Point>();
  private pan = false;
  private down0: (Point & { t: number }) | null = null;
  private moved = false;
  private lastTap: (Point & { t: number }) | null = null;

  /** Pointers currently down. */
  get count(): number {
    return this.points.size;
  }

  /** A pointer went down at (x, y) (client px); `pan` = right button or Shift. */
  down(id: number, x: number, y: number, t: number, pan = false): void {
    this.points.set(id, { x, y });
    if (this.points.size === 1) {
      this.pan = pan;
      this.down0 = { x, y, t };
      this.moved = false;
    } else {
      // A second finger: not a tap, and not a double tap with the last one.
      this.moved = true;
      this.lastTap = null;
    }
  }

  /** A pointer moved: what the camera should do, or null. */
  move(id: number, x: number, y: number): GestureStep | null {
    const p = this.points.get(id);
    if (!p) return null;
    if (this.points.size === 1) {
      const dx = x - p.x, dy = y - p.y;
      p.x = x;
      p.y = y;
      if (this.down0 && Math.hypot(x - this.down0.x, y - this.down0.y) > TAP_SLOP) this.moved = true;
      return { kind: this.pan ? 'pan' : 'rotate', dx, dy };
    }
    // Two (or more) pointers: the first two down steer.
    const [a, b] = [...this.points.keys()];
    if (id !== a && id !== b) return null;
    const pa = this.points.get(a!)!, pb = this.points.get(b!)!;
    const before = { mx: (pa.x + pb.x) / 2, my: (pa.y + pb.y) / 2, d: Math.hypot(pa.x - pb.x, pa.y - pb.y) };
    p.x = x;
    p.y = y;
    const after = { mx: (pa.x + pb.x) / 2, my: (pa.y + pb.y) / 2, d: Math.hypot(pa.x - pb.x, pa.y - pb.y) };
    const zoom = before.d > 1 && after.d > 1 ? PINCH_ZOOM_UNITS * Math.log(before.d / after.d) : 0;
    return { kind: 'pinch', dx: after.mx - before.mx, dy: after.my - before.my, zoom };
  }

  /**
   * A pointer lifted (or was cancelled). Returns 'double-tap' when this ends
   * the second quick tap at about the same place, 'tap' for a single one.
   */
  up(id: number, t: number, cancelled = false): 'tap' | 'double-tap' | null {
    const p = this.points.get(id);
    if (!p) return null;
    this.points.delete(id);
    if (this.points.size > 0 || cancelled || this.moved || !this.down0 || t - this.down0.t > TAP_MS) {
      if (this.points.size === 0) this.down0 = null;
      return null;
    }
    const tap = { x: p.x, y: p.y, t };
    this.down0 = null;
    const last = this.lastTap;
    if (last && t - last.t < DOUBLE_TAP_MS && Math.hypot(tap.x - last.x, tap.y - last.y) < DOUBLE_TAP_DIST) {
      this.lastTap = null;
      return 'double-tap';
    }
    this.lastTap = tap;
    return 'tap';
  }

  /** Forget every pointer (blur, pointer lock). */
  reset(): void {
    this.points.clear();
    this.down0 = null;
    this.lastTap = null;
  }
}

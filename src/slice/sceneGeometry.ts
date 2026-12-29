import { roundLength, type BoxObject, type SceneObject } from '../scene/objects';
import { SOLID_GEOMETRY } from '../render/sceneData';
import { cellSize, type Params } from '../sim/params';
import { SLICE_EDGE_CELLS, SLICE_TOP_CELLS, type SolidBox } from '../sim/solids';

/** Where the slice's objects are on the canvas, for pointing at them and drawing their outlines (metres). */
export interface Rect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

/** The part of an object that is resized: exactly the cells it makes solid, or a tree's whole height. */
export function bodyRect(b: SolidBox): Rect {
  if (b.kind !== 'tree') return { x0: b.x0, y0: b.base, x1: b.x1, y1: b.top };
  const r = Math.max(0.3 * b.object.h, (b.x1 - b.x0) / 2);
  return { x0: b.cx - r, y0: b.base, x1: b.cx + r, y1: b.base + b.object.h };
}

/** Where a pointer finds it: the body, with a house's roof. */
export function hitRect(b: SolidBox): Rect {
  const r = bodyRect(b);
  if (b.roofH <= 0) return r;
  return { x0: b.cx - b.roofHalf, y0: r.y0, x1: b.cx + b.roofHalf, y1: r.y1 + b.roofH };
}

const area = (r: Rect) => (r.x1 - r.x0) * (r.y1 - r.y0);

/** The object at (x, y), within `tol` metres: the smallest of those there, so a wall in front of a tree can be reached. */
export function objectAt(boxes: readonly SolidBox[], x: number, y: number, tol: number): number | null {
  let best: { id: number; area: number } | null = null;
  for (const b of boxes) {
    if (!b.inside) continue;
    const r = hitRect(b);
    if (x < r.x0 - tol || x > r.x1 + tol || y < r.y0 - tol || y > r.y1 + tol) continue;
    const a = area(r);
    if (!best || a <= best.area) best = { id: b.id, area: a };
  }
  return best?.id ?? null;
}

export type Handle = 'left' | 'right' | 'top' | 'bottom';

/** The resize handles an object has. */
export function handlesOf(b: SolidBox): { handle: Handle; x: number; y: number }[] {
  const r = bodyRect(b);
  const mx = (r.x0 + r.x1) / 2;
  const my = (r.y0 + r.y1) / 2;
  const top = { handle: 'top', x: mx, y: r.y1 } as const;
  if (b.kind === 'tree') return [top];
  return [
    { handle: 'left', x: r.x0, y: my }, { handle: 'right', x: r.x1, y: my }, top,
    ...(b.object.y > 0 ? [{ handle: 'bottom', x: mx, y: r.y0 } as const] : []),
  ];
}

/**
 * The handle of `b` a pointer at (x, y) takes, within `mx` × `my` m of it. From
 * inside the object that is at most a quarter of its size, so that a finger on a
 * low or narrow object still moves it.
 */
export function handleNear(b: SolidBox, x: number, y: number, mx: number, my: number): Handle | null {
  const r = bodyRect(b);
  const inside = x > r.x0 && x < r.x1 && y > r.y0 && y < r.y1;
  let best: { handle: Handle; d: number } | null = null;
  for (const h of handlesOf(b)) {
    const across = h.handle === 'left' || h.handle === 'right';
    const inward = across ? Math.abs(x - h.x) / (r.x1 - r.x0) : Math.abs(y - h.y) / (r.y1 - r.y0);
    if (inside && inward > 0.25) continue;
    const d = Math.hypot((x - h.x) / mx, (y - h.y) / my);
    if (d <= 1 && (!best || d < best.d)) best = { handle: h.handle, d };
  }
  return best?.handle ?? null;
}

/** Drags and keys move in steps of this (m). */
export const SNAP = 0.05;
export const snap = (v: number): number => roundLength(Math.round(v / SNAP) * SNAP);

/**
 * `o` with `handle` dragged to (x, y), the opposite side staying where it is.
 * `ground` is the height the object stands on.
 */
export function resized(o: BoxObject, handle: Handle, x: number, y: number, ground: number): Partial<BoxObject> {
  switch (handle) {
    case 'left': {
      const right = o.x + o.w / 2;
      const left = Math.min(snap(x), right - SNAP);
      return { x: (left + right) / 2, w: right - left };
    }
    case 'right': {
      const left = o.x - o.w / 2;
      const right = Math.max(snap(x), left + SNAP);
      return { x: (left + right) / 2, w: right - left };
    }
    case 'top':
      return { h: Math.max(SNAP, snap(y - ground - o.y)) };
    case 'bottom': {
      const top = o.y + o.h;
      const base = Math.max(0, Math.min(snap(y - ground), top - SNAP));
      return { y: base, h: top - base };
    }
  }
}

/**
 * `o` within the part of the domain that can be solid: two cells clear of the
 * open sides, three rows of the top (`solidBoxes` leaves those cells open
 * whatever is drawn there); a house with its roof. Heights are above the ground
 * and fitted as on flat ground: an object dragged over a hill keeps its own,
 * and is cut only where it stands too high.
 */
export function fitSlice(p: Params, o: SceneObject): SceneObject {
  if (o.kind === 'model') return o;
  const h = cellSize(p);
  // Rounded inwards, so the rounding of a stored length cannot reach over the edge.
  const lo = Math.ceil(SLICE_EDGE_CELLS * h * 1e4) / 1e4;
  const hi = Math.floor((p.domainW - SLICE_EDGE_CELLS * h) * 1e4) / 1e4;
  const ceiling = Math.floor((p.domainH - SLICE_TOP_CELLS * h) * 1e4) / 1e4;
  const house = o.kind === 'house';
  const eave = house ? SOLID_GEOMETRY.roofOverhang : 0;
  const tall = house ? 1 + SOLID_GEOMETRY.roofHeightFrac : 1;
  const w = Math.min(o.w, hi - lo - 2 * eave);
  const half = w / 2 + eave;
  const y = Math.min(o.y, Math.max(0, ceiling - h));
  return {
    ...o, w, y,
    x: Math.max(lo + half, Math.min(hi - half, o.x)),
    // A tree may be taller than the open top allows a wall to be: only its trunk is solid.
    h: o.kind === 'tree' ? o.h : Math.min(o.h, Math.floor(((ceiling - y) / tall) * 1e4) / 1e4),
  };
}

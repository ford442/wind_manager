import { SIZE_LIMITS, roundLength, type BoxObject } from '../scene/objects';

/**
 * The wall brush: a stroke paints square tiles, and when it ends the tiles
 * become as few blocks as cover them. Blocks are ordinary objects of the scene,
 * so a painted wall can be moved, saved and undone like any other.
 */
export interface Tile {
  readonly i: number;
  readonly j: number;
}

export const BRUSH_SIZE = { min: 0.15, max: 1, step: 0.05, default: 0.25 } as const;

/** Narrowest tile that is still a wall on a grid of cells `h`: two cells, so no corner is a single cell. */
export const minBrush = (h: number): number => Math.max(BRUSH_SIZE.min, 2 * h);

const tileOf = (x: number, y: number, size: number): Tile => ({ i: Math.floor(x / size), j: Math.max(0, Math.floor(y / size)) });

/**
 * The tiles from (x0, y0) to (x1, y1), each sharing a side with the next: a
 * diagonal stroke leaves no corner gaps for the wind to slip through.
 */
export function tilesAlong(x0: number, y0: number, x1: number, y1: number, size: number): Tile[] {
  const a = tileOf(x0, y0, size);
  const b = tileOf(x1, y1, size);
  const out: Tile[] = [a];
  let { i, j } = a;
  const di = Math.sign(b.i - a.i);
  const dj = Math.sign(b.j - a.j);
  const n = Math.abs(b.i - a.i) + Math.abs(b.j - a.j);
  const [ni, nj] = [Math.abs(b.i - a.i), Math.abs(b.j - a.j)];
  let [si, sj] = [0, 0];
  for (let s = 0; s < n; s++) {
    // Step along the axis that lags behind the straight line.
    if (sj >= nj || (si < ni && (si + 1) * nj <= (sj + 1) * ni)) {
      i += di;
      si++;
    } else {
      j += dj;
      sj++;
    }
    out.push({ i, j });
  }
  return out;
}

interface TileRect { i0: number; i1: number; j0: number; j1: number }

/** Greedy cover of `tiles` by rectangles that grow along `first`, then across it. */
function cover(tiles: ReadonlySet<string>, first: 'i' | 'j'): TileRect[] {
  const key = (u: number, v: number) => (first === 'i' ? `${u},${v}` : `${v},${u}`);
  // u along the first axis, v across it.
  const list = [...tiles].map((t) => {
    const [i, j] = t.split(',').map(Number) as [number, number];
    return first === 'i' ? { u: i, v: j } : { u: j, v: i };
  }).sort((a, b) => a.v - b.v || a.u - b.u);
  const left = new Set(tiles);
  const out: TileRect[] = [];
  for (const { u, v } of list) {
    if (!left.has(key(u, v))) continue;
    let u1 = u + 1;
    while (left.has(key(u1, v))) u1++;
    let v1 = v + 1;
    const whole = (row: number) => {
      for (let q = u; q < u1; q++) if (!left.has(key(q, row))) return false;
      return true;
    };
    while (whole(v1)) v1++;
    for (let r = v; r < v1; r++) for (let q = u; q < u1; q++) left.delete(key(q, r));
    out.push(first === 'i' ? { i0: u, i1: u1, j0: v, j1: v1 } : { i0: v, i1: v1, j0: u, j1: u1 });
  }
  return out;
}

/** `r` cut where it is larger than a block may be. */
function pieces(r: TileRect, size: number): TileRect[] {
  const [wide, high] = [SIZE_LIMITS.block.w[1], SIZE_LIMITS.block.h[1]].map((m) => Math.max(1, Math.floor(m / size))) as [number, number];
  const out: TileRect[] = [];
  for (let j0 = r.j0; j0 < r.j1; j0 += high) {
    for (let i0 = r.i0; i0 < r.i1; i0 += wide) out.push({ i0, i1: Math.min(r.i1, i0 + wide), j0, j1: Math.min(r.j1, j0 + high) });
  }
  return out;
}

/**
 * The fewest blocks (of two greedy covers) for a stroke's tiles. `ground` gives
 * the highest ground (m) between two x: a block that reaches it stands on it.
 */
export function strokeBlocks(tiles: readonly Tile[], size: number, ground: (x0: number, x1: number) => number): BoxObject[] {
  const set = new Set(tiles.map((t) => `${t.i},${t.j}`));
  const rows = cover(set, 'i');
  const columns = cover(set, 'j');
  const best = (columns.length <= rows.length ? columns : rows).flatMap((r) => pieces(r, size));
  return best.flatMap((r): BoxObject[] => {
    const [x0, x1] = [r.i0 * size, r.i1 * size];
    const floor = ground(x0, x1);
    const top = r.j1 * size - floor;
    // Painted under the ground: nothing to add there.
    if (top <= 0) return [];
    const base = Math.max(0, r.j0 * size - floor);
    const y = base < size / 2 ? 0 : base;
    return [{
      kind: 'block', x: roundLength((x0 + x1) / 2), z: 0, yaw: 0, w: roundLength(x1 - x0), h: roundLength(top - y), d: 1,
      y: roundLength(y), style: 0,
    }];
  });
}

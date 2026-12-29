import { describe, expect, it } from 'vitest';
import { newObject } from '../../src/scene/defaults';
import { normalizeObject, type BoxObject } from '../../src/scene/objects';
import { cellSize, defaultParams, type Params } from '../../src/sim/params';
import { rasterizeSolids, sliceSceneNotes, solidBoxes, SLICE_EDGE_CELLS, SLICE_TOP_CELLS } from '../../src/sim/solids';
import { bodyRect, fitSlice, handleNear, handlesOf, objectAt, resized } from '../../src/slice/sceneGeometry';
import { minBrush, strokeBlocks, tilesAlong, type Tile } from '../../src/slice/wallBrush';

const withScene = (scene: BoxObject[] | null): Params => Object.assign(defaultParams(), { scene });
const block = (x: number, w: number, h: number, y = 0): BoxObject => ({ ...newObject('block', 'slice', x, 0), w, h, y });

describe('pointing at slice objects', () => {
  it('finds the smallest object there, and nothing in the open air', () => {
    const p = withScene([block(10, 4, 3), block(10, 1, 1), newObject('house', 'slice', 20, 0)]);
    const boxes = solidBoxes(p);
    expect(objectAt(boxes, 10, 0.5, 0.05)).toBe(1);
    expect(objectAt(boxes, 11.5, 2.5, 0.05)).toBe(0);
    expect(objectAt(boxes, 20, 1.3, 0.05)).toBe(2); // its roof
    expect(objectAt(boxes, 15, 5, 0.05)).toBeNull();
  });

  it('moves a small object by its middle, however wide the pointer reaches', () => {
    const low = solidBoxes(withScene([block(10, 2, 0.8)]))[0]!;
    const finger = [0.6, 0.6] as const;
    expect(handleNear(low, 10, 0.4, ...finger)).toBeNull();
    expect(handleNear(low, 10, 0.75, ...finger)).toBe('top');
    expect(handleNear(low, 10, 1.2, ...finger)).toBe('top');
    expect(handleNear(low, 11.3, 0.4, ...finger)).toBe('right');
    const thin = solidBoxes(withScene([block(10, 0.25, 3)]))[0]!;
    expect(handleNear(thin, 10, 1.5, ...finger)).toBeNull();
    expect(handleNear(thin, 9.8, 1.5, ...finger)).toBe('left');
  });

  it('resizes by a handle with the opposite side in place', () => {
    const o = block(10, 2, 2, 1);
    expect(resized(o, 'right', 12.02, 0, 0)).toEqual({ x: 10.5, w: 3 });
    expect(resized(o, 'left', 8.5, 0, 0)).toEqual({ x: 9.75, w: 2.5 });
    expect(resized(o, 'top', 0, 4, 0.5)).toEqual({ h: 2.5 });
    expect(resized(o, 'bottom', 0, 0.2, 0)).toEqual({ y: 0.2, h: 2.8 });
    // Past the other side: as thin as a step, not turned inside out.
    expect(resized(o, 'left', 30, 0, 0).w).toBeCloseTo(0.05, 10);
    expect(handlesOf(solidBoxes(withScene([o]))[0]!).map((h) => h.handle)).toEqual(['left', 'right', 'top', 'bottom']);
    expect(handlesOf(solidBoxes(withScene([newObject('tree', 'slice', 9, 0)]))[0]!).map((h) => h.handle)).toEqual(['top']);
  });

  it('outlines exactly the cells that are solid', () => {
    const p = withScene([block(10.03, 1.97, 1.02, 0.7)]);
    const { mask, nx, h } = rasterizeSolids(p);
    const r = bodyRect(solidBoxes(p)[0]!);
    const cells = [...mask].flatMap((m, c) => (m ? [[c % nx, Math.floor(c / nx)] as const] : []));
    expect(Math.min(...cells.map((c) => c[0])) * h).toBeCloseTo(r.x0, 10);
    expect((Math.max(...cells.map((c) => c[0])) + 1) * h).toBeCloseTo(r.x1, 10);
    expect(Math.min(...cells.map((c) => c[1])) * h).toBeCloseTo(r.y0, 10);
    expect((Math.max(...cells.map((c) => c[1])) + 1) * h).toBeCloseTo(r.y1, 10);
  });
});

describe('fitSlice', () => {
  it('keeps every cell of an object two cells from the sides and three rows from the top', () => {
    const p = withScene(null);
    const h = cellSize(p);
    let seed = 5;
    const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    for (let n = 0; n < 300; n++) {
      const o = normalizeObject(fitSlice(p, normalizeObject(block(rnd() * 50 - 9, rnd() * 36, rnd() * 9, rnd() * 9)))) as BoxObject;
      expect(normalizeObject(fitSlice(p, o))).toEqual(o);
      const { mask, nx, ny, boxes } = rasterizeSolids(withScene([o]));
      expect(boxes[0]!.inside).toBe(true);
      // Nothing was cut off by the edge: the drawn size is the solid size, to the cell.
      expect(Math.abs(boxes[0]!.x1 - boxes[0]!.x0 - Math.max(h, o.w))).toBeLessThanOrEqual(h * 1.001);
      let outside = 0;
      for (let c = 0; c < mask.length; c++) {
        if (!mask[c]) continue;
        const [i, j] = [c % nx, Math.floor(c / nx)];
        if (i < SLICE_EDGE_CELLS || i >= nx - SLICE_EDGE_CELLS || j >= ny - SLICE_TOP_CELLS) outside++;
      }
      expect(outside).toBe(0);
    }
  });
});

describe('fitSlice of a house', () => {
  it('leaves room for its roof', () => {
    const p = withScene(null);
    const house = { ...newObject('house', 'slice', 0, 0), w: 2, h: 6 };
    const b = solidBoxes(withScene([normalizeObject(fitSlice(p, house)) as BoxObject]))[0]!;
    const h = cellSize(p);
    expect(b.cx - b.roofHalf).toBeGreaterThanOrEqual(SLICE_EDGE_CELLS * h - h / 2);
    expect(b.top + b.roofH).toBeLessThanOrEqual(p.domainH - SLICE_TOP_CELLS * h + h);
  });

  it('keeps the height of an object that is dragged over a hill', () => {
    const p = Object.assign(withScene(null), { terrain: 'hill', terrainRise: 3 });
    const o = block(4, 2, 6);
    expect(fitSlice(p, { ...o, x: 16 })).toMatchObject({ h: 6 });
    // It is cut there, and the panel says so; on flat ground it is whole again.
    for (const kind of ['block', 'house'] as const) {
      const high = withScene([normalizeObject(fitSlice(p, { ...o, kind, x: 16 })) as BoxObject]);
      expect(sliceSceneNotes(Object.assign({ ...high }, { terrain: 'hill', terrainRise: 3 }))).toEqual([expect.stringMatching(/ 1 reaches the top of the domain: what is above 7\.\d m does not/)]);
      expect(sliceSceneNotes(high)).toEqual([]);
    }
  });
});

describe('the wall brush', () => {
  it('cuts a wall taller than a block may be into several', () => {
    const blocks = strokeBlocks(tilesAlong(10, 0.05, 10, 7.7, 0.25), 0.25, () => 0).map((b) => normalizeObject(b) as BoxObject);
    expect(blocks.map((b) => [b.y, b.h])).toEqual([[0, 7], [7, 0.75]]);
  });

  const key = (t: Tile) => `${t.i},${t.j}`;
  /** Tiles a list of blocks covers. */
  const covered = (blocks: BoxObject[], size: number) => blocks.flatMap((b) => {
    const out: string[] = [];
    const [i0, i1] = [Math.round((b.x - b.w / 2) / size), Math.round((b.x + b.w / 2) / size)];
    const [j0, j1] = [Math.round(b.y / size), Math.round((b.y + b.h) / size)];
    for (let i = i0; i < i1; i++) for (let j = j0; j < j1; j++) out.push(`${i},${j}`);
    return out;
  });

  it('leaves no corner gap on any slope', () => {
    for (const [x1, y1] of [[4, 0.3], [4, 4], [0.2, 5], [-3, 2.7], [-5, 0]] as const) {
      const tiles = tilesAlong(6, 1, 6 + x1, 1 + y1, 0.25);
      tiles.slice(1).forEach((t, k) => {
        const u = tiles[k]!;
        expect(Math.abs(t.i - u.i) + Math.abs(t.j - u.j)).toBe(1);
      });
      expect(tiles.at(-1)).toEqual({ i: Math.floor((6 + x1) / 0.25), j: Math.floor((1 + y1) / 0.25) });
    }
  });

  it('turns a stroke into blocks that cover its tiles once each, and only those', () => {
    const size = 0.25;
    const strokes = [
      tilesAlong(5, 0.1, 5, 3, size), // a wall
      [...tilesAlong(5, 0.1, 5, 2, size), ...tilesAlong(5, 2, 8, 2, size), ...tilesAlong(8, 2, 8, 0.1, size)], // an arch
      tilesAlong(3, 1, 9, 4, size),
      [...tilesAlong(3, 1, 9, 4, size), ...tilesAlong(3, 4, 9, 1, size)],
    ];
    for (const s of strokes) {
      const got = covered(strokeBlocks(s, size, () => 0), size);
      expect(got.sort()).toEqual([...new Set(s.map(key))].sort());
    }
    expect(strokeBlocks(strokes[0]!, size, () => 0)).toHaveLength(1);
    expect(strokeBlocks(strokes[1]!, size, () => 0)).toHaveLength(3);
  });

  it('paints a wall without a hole in the solid mask, on every tier\'s cells', () => {
    for (const nx of [256, 512]) {
      const p = Object.assign(withScene(null), { nx, ny: nx / 4 });
      const size = Math.max(0.15, minBrush(cellSize(p)));
      const blocks = strokeBlocks(tilesAlong(10, 0.05, 14, 4, size), size, () => 0);
      const { mask } = rasterizeSolids(Object.assign(withScene(blocks.map((b) => normalizeObject(b) as BoxObject)), { nx, ny: nx / 4 }));
      // From the far left, the air under the stroke's top end is not reachable at a height below it…
      const seen = new Uint8Array(mask.length);
      const h = cellSize(p);
      const at = (x: number, y: number) => Math.floor(y / h) * nx + Math.floor(x / h);
      const queue = [at(5, 0.2)];
      const lid = Math.floor(3.5 / h);
      while (queue.length) {
        const c = queue.pop()!;
        const [i, j] = [c % nx, Math.floor(c / nx)];
        if (seen[c] || mask[c] || j >= lid) continue;
        seen[c] = 1;
        if (i > 0) queue.push(c - 1);
        if (i < nx - 1) queue.push(c + 1);
        if (j > 0) queue.push(c - nx);
        queue.push(c + nx);
      }
      expect(seen[at(18, 0.2)]).toBe(0);
    }
  });

  it('stands on the ground and skips what is under it', () => {
    const tiles = tilesAlong(5, 0.1, 5, 1.9, 0.25);
    const [b] = strokeBlocks(tiles, 0.25, () => 0.6);
    expect(b).toMatchObject({ y: 0 });
    expect(b!.h).toBeCloseTo(1.4, 10);
    expect(strokeBlocks(tiles, 0.25, () => 5)).toEqual([]);
  });
});

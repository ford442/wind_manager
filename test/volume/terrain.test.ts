import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { parseGlb } from '../../src/gltf/gltf';
import { writeGlb } from '../../src/gltf/writer';
import { TERRAIN_KINDS, terrainHeight, type TerrainKind } from '../../src/sim/terrain';
import { DEFAULT_VOLUME_GRID, VOLUME_DOMAIN, VOLUME_GRIDS, gridById, spacing } from '../../src/volume/grid';
import {
  MAX_COLLIDERS, VOL_TERRAIN_ID, VOL_TERRAIN_MASK, clampTerrainRise, emitterWorldY, groundAt, groundCellRows,
  groundNormal, groundRowLimit, isGroundMask, minGroundUnder, placeYard, volumeGround, voxelizeGroundCpu,
} from '../../src/volume/terrain';
import { EDGE_CLEAR, countSolid, voxelizeCpu } from '../../src/volume/voxelize';
import { interpretYard, primitiveTriangles, type YardScene } from '../../src/volume/yardScene';

const committed = readFileSync(new URL('../../public/models/yard.glb', import.meta.url));
const loadYard = (): YardScene => interpretYard(parseGlb(new Uint8Array(committed).buffer));
const grid = gridById(DEFAULT_VOLUME_GRID);
const hilly: readonly [TerrainKind, number][] = [['slope', 2], ['hill', 2.5], ['valley', 1.5], ['slope', 3], ['hill', 0.75]];

/** Lowest vertex y of a set of primitives over x in [x0, x1]. */
const minY = (prims: YardScene['objects'][number]['primitives']) =>
  Math.min(...prims.flatMap((p) => Array.from({ length: p.positions.length / 3 }, (_, v) => p.positions[v * 3 + 1]!)));

describe('volumeGround', () => {
  it('is flat (all zero, rise 0) for the flat profile or no rise, whatever rise it was given', () => {
    for (const g of [volumeGround('flat', 2, grid), volumeGround('hill', 0, grid)]) {
      expect(g.flat).toBe(true);
      expect(g.kind).toBe('flat');
      expect(g.rise).toBe(0);
      expect(g.heights.every((y) => y === 0)).toBe(true);
    }
  });

  it('samples the slice\'s profile across the yard length at column centres, the same along z', () => {
    for (const [kind, rise] of hilly) {
      const g = volumeGround(kind, rise, grid);
      expect(g.flat).toBe(false);
      expect(g.heights.length).toBe(grid.nx * grid.nz);
      for (let i = 0; i < grid.nx; i += 7) {
        const want = Math.fround(terrainHeight(kind, rise, VOLUME_DOMAIN.w, (i + 0.5) * g.h[0]));
        for (let k = 0; k < grid.nz; k += 5) expect(g.heights[k * grid.nx + i]).toBe(want);
      }
    }
  });

  it('clamps the rise to the slice\'s range', () => {
    expect(clampTerrainRise(99)).toBe(3);
    expect(clampTerrainRise(-1)).toBe(0);
    expect(clampTerrainRise(Number.NaN)).toBe(0);
    expect(volumeGround('slope', 99, grid).rise).toBe(3);
  });

  it('puts the ground id above every collider id', () => {
    expect(VOL_TERRAIN_ID).toBeGreaterThanOrEqual(MAX_COLLIDERS);
    expect(VOL_TERRAIN_MASK).toBe(VOL_TERRAIN_ID + 1);
    expect(isGroundMask(VOL_TERRAIN_MASK)).toBe(true);
    expect(isGroundMask(MAX_COLLIDERS)).toBe(false);
  });
});

describe('groundAt / groundNormal', () => {
  it('passes through the column heights and is linear between them', () => {
    const g = volumeGround('hill', 2.5, grid);
    const hx = g.h[0];
    for (const i of [3, 40, 47, 80]) {
      const z = 7.3;
      expect(groundAt(g, (i + 0.5) * hx, z)).toBeCloseTo(g.heights[i]!, 6);
      const mid = groundAt(g, (i + 1) * hx, z);
      expect(mid).toBeCloseTo((g.heights[i]! + g.heights[i + 1]!) / 2, 6);
    }
    // Level along z (the profile is extruded), and level beyond the outermost centres.
    expect(groundAt(g, 13.1, 0.01)).toBeCloseTo(groundAt(g, 13.1, VOLUME_DOMAIN.d - 0.01), 6);
    expect(groundAt(g, -50, 5)).toBe(groundAt(g, 0, 5));
    expect(groundAt(g, VOLUME_DOMAIN.w + 50, 5)).toBe(groundAt(g, VOLUME_DOMAIN.w, 5));
    expect(groundAt(g, -50, 5)).toBeCloseTo(0, 6);
  });

  it('is 0 everywhere on flat ground', () => {
    const g = volumeGround('flat', 0, grid);
    expect(groundAt(g, 12.3, 4.5)).toBe(0);
    expect(groundNormal(g, 10, 10)).toEqual([0, 1, 0]);
  });

  it('agrees with the slice\'s profile to within the chord error of one column', () => {
    for (const [kind, rise] of hilly) {
      const g = volumeGround(kind, rise, grid);
      for (let x = 0.1; x < VOLUME_DOMAIN.w; x += 0.37) {
        expect(Math.abs(groundAt(g, x, 5) - terrainHeight(kind, rise, VOLUME_DOMAIN.w, x))).toBeLessThan(0.03);
      }
    }
  });

  it('tilts the normal away from the uphill side', () => {
    const g = volumeGround('slope', 2, grid);
    const n = groundNormal(g, grid.nx >> 1, 5);
    expect(n[0]).toBeLessThan(0); // rising toward +x
    expect(n[1]).toBeGreaterThan(0.95);
    expect(n[2]).toBeCloseTo(0, 10);
    expect(Math.hypot(...n)).toBeCloseTo(1, 10);
  });
});

describe('the ground mask (CPU twin of voxelize_terrain)', () => {
  it('marks a cell iff its centre is at or below the column height, in f32', () => {
    for (const id of ['yard', 'coarse', 'fine'] as const) {
      const gd = gridById(id);
      for (const [kind, rise] of hilly) {
        const g = volumeGround(kind, rise, gd);
        for (let i = 0; i < gd.nx; i += 3) {
          const rows = groundCellRows(g, i, 0);
          const top = g.heights[i]!;
          const hy = Math.fround(g.h[1]);
          if (rows > 0) expect(Math.fround((rows - 0.5) * hy)).toBeLessThanOrEqual(top);
          if (rows < groundRowLimit(g)) expect(Math.fround((rows + 0.5) * hy)).toBeGreaterThan(top);
          // The staircase's top is within half a cell of the column height.
          expect(Math.abs(rows * g.h[1] - top)).toBeLessThanOrEqual(g.h[1] / 2 + 1e-6);
        }
      }
    }
  });

  it('fills whole columns from the floor, the same at every z, and wins over colliders', () => {
    const g = volumeGround('hill', 2.5, grid);
    const mask = new Uint32Array(grid.nx * grid.ny * grid.nz);
    const i = grid.nx >> 1;
    const rows = groundCellRows(g, i, 0);
    expect(rows).toBeGreaterThan(5);
    mask[(4 * grid.ny + 1) * grid.nx + i] = 3; // a collider cell inside the hill
    voxelizeGroundCpu(g, mask);
    const at = (ii: number, j: number, k: number) => mask[(k * grid.ny + j) * grid.nx + ii];
    for (const k of [0, 4, grid.nz - 1]) {
      for (let j = 0; j < rows; j++) expect(at(i, j, k)).toBe(VOL_TERRAIN_MASK);
      expect(at(i, rows, k)).toBe(0);
    }
    // Level ends: the ground reaches the side edges (no open-edge clearing for terrain).
    expect(at(0, 0, 5)).toBe(groundCellRows(g, 0, 5) > 0 ? VOL_TERRAIN_MASK : 0);
  });

  it('never fills the top rows (EDGE_CLEAR + 1 stay air)', () => {
    const gd = { nx: 4, ny: 6, nz: 2 };
    const g = { ...volumeGround('slope', 3, gd), heights: new Float32Array(8).fill(100) };
    expect(groundCellRows(g, 0, 0)).toBe(gd.ny - EDGE_CLEAR - 1);
  });

  it('leaves the mask alone on flat ground', () => {
    const mask = new Uint32Array(grid.nx * grid.ny * grid.nz);
    voxelizeGroundCpu(volumeGround('flat', 0, grid), mask);
    expect(countSolid(mask)).toBe(0);
  });
});

describe('emitterWorldY', () => {
  it('is the emitter\'s own y on flat ground', () => {
    const g = volumeGround('flat', 0, grid);
    expect(emitterWorldY(g, { x: 5, y: 1.234, z: 3 })).toBe(1.234);
  });

  it('measures y above the drawn ground, at least 5 cm above the column\'s ground cells, a metre under the top', () => {
    const g = volumeGround('hill', 2.5, grid);
    const x = 16, z = 8;
    expect(emitterWorldY(g, { x, y: 1.5, z })).toBeCloseTo(groundAt(g, x, z) + 1.5, 6);
    const i = Math.floor(x / g.h[0]);
    const k = Math.floor(z / g.h[2]);
    expect(emitterWorldY(g, { x, y: 0, z })).toBeGreaterThanOrEqual(groundCellRows(g, i, k) * g.h[1] + 0.05 - 1e-9);
    expect(emitterWorldY(g, { x, y: 50, z })).toBe(VOLUME_DOMAIN.h - 1);
  });
});

describe('minGroundUnder', () => {
  it('finds the lowest ground under a rectangle, including a valley floor between its edges', () => {
    const g = volumeGround('valley', 1.5, grid);
    const c = VOLUME_DOMAIN.w / 2;
    const m = minGroundUnder(g, { x0: c - 3, x1: c + 3, z0: 2, z1: 4 });
    let brute = Infinity;
    for (let x = c - 3; x <= c + 3; x += 0.01) brute = Math.min(brute, groundAt(g, x, 3));
    expect(m).toBeCloseTo(brute, 5);
    expect(m).toBeLessThan(groundAt(g, c - 3, 3));
  });
});

describe('placeYard', () => {
  it('returns the yard unchanged on flat ground', () => {
    const yard = loadYard();
    expect(placeYard(yard, volumeGround('flat', 0, grid))).toBe(yard);
  });

  for (const [kind, rise] of hilly) {
    describe(`${kind} ${rise}`, () => {
      const yard = loadYard();
      const g = volumeGround(kind, rise, grid);
      const placed = placeYard(yard, g);
      const snap = VOLUME_DOMAIN.h / grid.ny;

      it('keeps every object, tree and collider, in mask-id order', () => {
        expect(placed.objects.map((o) => o.name)).toEqual(yard.objects.map((o) => o.name));
        expect(placed.trees.map((t) => t.name)).toEqual(yard.trees.map((t) => t.name));
        expect(placed.colliders.map((c) => c.name)).toEqual(yard.colliders.map((c) => c.name));
      });

      it('raises rigid objects by a whole default-grid row, no higher than the ground under them', () => {
        yard.objects.forEach((o, oi) => {
          if (o.ground === 'follow') return;
          const dy = minY(placed.objects[oi]!.primitives) - minY(o.primitives);
          expect(dy).toBeGreaterThanOrEqual(0);
          expect(Math.abs(dy / snap - Math.round(dy / snap))).toBeLessThan(1e-4);
          if (!o.sway && o.kind !== 'collider') {
            // Not floating: the base is within one row of the lowest ground under the object.
            const ps = o.primitives.flatMap((p) => Array.from({ length: p.positions.length / 3 }, (_, v) => [p.positions[v * 3]!, p.positions[v * 3 + 2]!] as const));
            const xs = ps.map((p) => p[0]);
            const zs = ps.map((p) => p[1]);
            const low = minGroundUnder(g, { x0: Math.min(...xs), x1: Math.max(...xs), z0: Math.min(...zs), z1: Math.max(...zs) });
            expect(dy).toBeLessThanOrEqual(low + 1e-6);
            expect(dy).toBeGreaterThan(low - snap - 1e-6);
          }
        });
      });

      it('moves a tree\'s trunk, collider, crown and sway band together', () => {
        placed.trees.forEach((t, ti) => {
          const lift = t.crown[1] - yard.trees[ti]!.crown[1];
          expect(t.base - yard.trees[ti]!.base).toBeCloseTo(lift, 6);
          const trunk = placed.objects.find((o) => o.sway?.tree === ti)!;
          const before = yard.objects.find((o) => o.sway?.tree === ti)!;
          expect(trunk.sway!.from - before.sway!.from).toBeCloseTo(lift, 6);
          expect(minY(trunk.primitives) - minY(before.primitives)).toBeCloseTo(lift, 5);
          const col = placed.objects.find((o) => o.name === `${t.name}_collider`)!;
          const col0 = yard.objects.find((o) => o.name === `${t.name}_collider`)!;
          expect(minY(col.primitives) - minY(col0.primitives)).toBeCloseTo(lift, 5);
        });
      });

      it('drapes the fence over the drawn ground: each vertex rises by the ground under it', () => {
        const cuts = Array.from({ length: grid.nx }, (_, i) => (i + 0.5) * g.h[0]);
        for (const name of ['fence_back', 'fence_back_posts']) {
          const o = placed.objects.find((x) => x.name === name)!;
          const src = yard.objects.find((x) => x.name === name)!;
          expect(o.ground).toBe('follow');
          const lo = minY(src.primitives);
          let foot = Infinity;
          for (const p of o.primitives) {
            const P = (v: number) => [p.positions[v * 3]!, p.positions[v * 3 + 1]!, p.positions[v * 3 + 2]!] as const;
            for (let v = 0; v < p.positions.length / 3; v++) {
              const [x, y, z] = P(v);
              foot = Math.min(foot, y - groundAt(g, x, z));
            }
            // No triangle straddles a column-centre plane, where the drawn surface bends:
            // within a triangle the ground is linear, so the fence follows it exactly.
            for (let t = 0; t < p.indices.length; t += 3) {
              const xs = [0, 1, 2].map((n) => P(p.indices[t + n]!)[0]);
              const a = Math.min(...xs), b = Math.max(...xs);
              expect(cuts.some((c) => c > a + 1e-4 && c < b - 1e-4)).toBe(false);
            }
          }
          // Its feet are where they were above flat ground, now above the drawn ground.
          expect(foot).toBeCloseTo(lo, 4);
        }
      });

      it('rebuilds the colliders from the placed objects', () => {
        placed.colliders.forEach((c) => {
          const o = placed.objects.find((x) => x.name === c.name)!;
          expect(Array.from(c.triangles)).toEqual(Array.from(primitiveTriangles(o.primitives)));
        });
      });

      it('voxelizes houses and trunks on top of the ground, not inside it', () => {
        const h = spacing(grid);
        const mask = voxelizeCpu(placed.colliders.slice(0, 8), grid, h);
        const houses = countSolid(mask);
        voxelizeGroundCpu(g, mask);
        let aboveGround = 0;
        for (let k = 0; k < grid.nz; k++) {
          for (let i = 0; i < grid.nx; i++) {
            for (let j = 0; j < grid.ny; j++) {
              const m = mask[(k * grid.ny + j) * grid.nx + i]!;
              if (m > 0 && !isGroundMask(m)) aboveGround++;
            }
          }
        }
        // Up to the rows a rigid object is dug into the uphill side, the houses stand above the ground.
        expect(aboveGround).toBeGreaterThan(houses * 0.6);
      });
    });
  }
});

describe('extras.wind.ground', () => {
  const glb = (ground: unknown) => writeGlb({
    generator: 't', materials: [{ name: 'm', baseColor: [1, 1, 1, 1] }],
    meshes: [{ name: 'm', primitives: [{ positions: [0, 0, 0, 1, 0, 0, 0, 1, 0], indices: [0, 1, 2], material: 0 }] }],
    nodes: [{ name: 'x', mesh: 0, extras: { wind: { kind: 'fence', ...(ground === undefined ? {} : { ground }) } } }],
    roots: [0],
  });

  it('defaults to rigid and parses "follow"', () => {
    expect(interpretYard(parseGlb(glb(undefined).buffer)).objects[0]!.ground).toBe('rigid');
    expect(interpretYard(parseGlb(glb('follow').buffer)).objects[0]!.ground).toBe('follow');
  });

  it('rejects anything else', () => {
    expect(() => interpretYard(parseGlb(glb('drape').buffer))).toThrow(/ground must be/);
  });
});

describe('every grid and profile', () => {
  it('keeps profile heights below the open top on every grid', () => {
    for (const gd of VOLUME_GRIDS) {
      for (const kind of TERRAIN_KINDS) {
        const g = volumeGround(kind, 3, gd);
        const top = Math.max(...g.heights);
        expect(top).toBeLessThan(VOLUME_DOMAIN.h - 2);
      }
    }
  });
});

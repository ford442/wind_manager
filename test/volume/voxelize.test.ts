import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { parseGlb } from '../../src/gltf/gltf';
import { gridById, spacing } from '../../src/volume/grid';
import {
  EDGE_CLEAR, SUB, countSolid, crossingRow, latticeColliders, triangleTouchesCell, voxelizable, voxelizeCpu,
  type ColliderObject, type GridDims,
} from '../../src/volume/voxelize';
import { interpretYard, packYardMeshes, primitiveTriangles, MESH_VERTEX_BYTES, OBJECT_FLOATS } from '../../src/volume/yardScene';
import { writeGlb } from '../../src/gltf/writer';
import { buildYardGlb } from '../../tools/yardAsset';

/** Closed axis-aligned box as 12 outward triangles. */
function boxTris(lo: number[], hi: number[]): Float32Array {
  const [x0, y0, z0] = lo as [number, number, number];
  const [x1, y1, z1] = hi as [number, number, number];
  const q = (a: number[], b: number[], c: number[], d: number[]) => [...a, ...b, ...c, ...a, ...c, ...d];
  return Float32Array.from([
    ...q([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]),
    ...q([x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]),
    ...q([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]),
    ...q([x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]),
    ...q([x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [x1, y0, z0]),
    ...q([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]),
  ]);
}

const G: GridDims = { nx: 20, ny: 12, nz: 20 };
const H: [number, number, number] = [1, 1, 1];
const idx = (i: number, j: number, k: number) => (k * G.ny + j) * G.nx + i;

describe('voxelizeCpu: volume mode', () => {
  it('marks exactly the cells whose centres are inside a closed box', () => {
    const mask = voxelizeCpu([{ name: 'b', mode: 'volume', triangles: boxTris([4.2, 0, 5.1], [8.7, 3.4, 9.9]) }], G, H);
    // Centres (i + 0.5): x in 4.5..8.5 → i 4..8; y 0.5..2.5 → j 0..2; z 5.5..9.5 → k 5..9.
    expect(countSolid(mask)).toBe(5 * 3 * 5);
    expect(mask[idx(4, 0, 5)]).toBe(1);
    expect(mask[idx(8, 2, 9)]).toBe(1);
    expect(mask[idx(3, 0, 5)]).toBe(0);
    expect(mask[idx(4, 3, 5)]).toBe(0);
  });

  it('counts a shared edge once: two boxes side by side fill without gaps or holes', () => {
    // Faces of the two boxes meet at x = 7, and both diagonals of the top faces cross column centres' rows.
    const objs: ColliderObject[] = [
      { name: 'a', mode: 'volume', triangles: boxTris([4, 0, 4], [7, 2, 8]) },
      { name: 'b', mode: 'volume', triangles: boxTris([7, 0, 4], [10, 2, 8]) },
    ];
    const mask = voxelizeCpu(objs, G, H);
    expect(countSolid(mask)).toBe(6 * 2 * 4);
    expect(mask[idx(6, 0, 4)]).toBe(1);
    expect(mask[idx(7, 0, 4)]).toBe(2);
  });

  it('keeps the open sides and the top rows fluid', () => {
    const mask = voxelizeCpu([{ name: 'all', mode: 'volume', triangles: boxTris([0, 0, 0], [20, 12, 20]) }], G, H);
    expect(mask[idx(EDGE_CLEAR - 1, 0, 10)]).toBe(0);
    expect(mask[idx(EDGE_CLEAR, 0, 10)]).toBe(1);
    expect(mask[idx(10, G.ny - EDGE_CLEAR - 1, 10)]).toBe(0);
    expect(mask[idx(10, G.ny - EDGE_CLEAR - 2, 10)]).toBe(1);
    let expected = 0;
    for (let k = 0; k < G.nz; k++) for (let j = 0; j < G.ny; j++) for (let i = 0; i < G.nx; i++) if (voxelizable(G, i, j, k)) expected++;
    expect(countSolid(mask)).toBe(expected);
  });

  it('lets the larger collider id win where two overlap', () => {
    const objs: ColliderObject[] = [
      { name: 'a', mode: 'volume', triangles: boxTris([4, 0, 4], [9, 3, 9]) },
      { name: 'b', mode: 'volume', triangles: boxTris([6, 0, 6], [12, 3, 12]) },
    ];
    const mask = voxelizeCpu(objs, G, H);
    expect(mask[idx(7, 1, 7)]).toBe(2);
    expect(mask[idx(5, 1, 5)]).toBe(1);
  });

  it('finds the row a sloped triangle is crossed below', () => {
    const at = (v: number[]) => v.map((m) => m * SUB);
    const tri = at([0, 0, 0, 4, 4, 0, 0, 0, 4]); // y = x over the triangle
    // At x = 1.5 it is crossed at y = 1.5, the centre of row 1: that centre is not above it.
    expect(crossingRow(tri, 1.5 * SUB, SUB, 12)).toBe(2);
    expect(crossingRow(tri, 1.25 * SUB, SUB, 12)).toBe(1);
    expect(crossingRow(tri, 3.5 * SUB, 3.5 * SUB, 12)).toBeNull();
    expect(crossingRow(at([0, 0, 0, 0, 1, 0, 1, 1, 0]), 0.2 * SUB, 0, 12)).toBeNull(); // vertical
    // Above the grid's top row: no cell of the column is above it.
    expect(crossingRow(at([0, 90, 0, 4, 90, 0, 0, 90, 4]), SUB, SUB, 12)).toBe(12);
  });
});

describe('voxelizeCpu: surface mode', () => {
  it('keeps a board thinner than a cell as one solid layer', () => {
    const board: ColliderObject = { name: 'f', mode: 'surface', triangles: boxTris([4.2, 0, 6.58], [15.6, 1.8, 6.62]) };
    const mask = voxelizeCpu([board], G, H);
    const layer = Array.from({ length: G.nz }, (_, k) => mask[idx(8, 0, k)]);
    expect(layer.filter(Boolean)).toHaveLength(1);
    expect(mask[idx(8, 0, 6)]).toBe(1);
    // x 4.2..15.6 touches cells 4..15; y 0..1.8 cells 0..1.
    expect(countSolid(mask)).toBe(12 * 2);
    // As a volume, the same board holds no cell centre.
    expect(countSolid(voxelizeCpu([{ ...board, mode: 'volume' }], G, H))).toBe(0);
  });

  it('separating-axis test: touching counts, a gap does not, a diagonal is checked on its edges', () => {
    const tri = (z: number) => [0, 0, z, 4 * SUB, 0, z, 0, 4 * SUB, z]; // x + y ≤ 4 at height z
    expect(triangleTouchesCell(tri(10), 0, 0, 0)).toBe(true);
    expect(triangleTouchesCell(tri(SUB), 0, 0, 0)).toBe(true);
    expect(triangleTouchesCell(tri(SUB), 0, 0, 1)).toBe(true);
    expect(triangleTouchesCell(tri(SUB + 1), 0, 0, 0)).toBe(false);
    // Beyond the hypotenuse, overlapping the triangle's bounding box only; then touching it with a corner.
    expect(triangleTouchesCell(tri(10), 3, 3, 0)).toBe(false);
    expect(triangleTouchesCell(tri(10), 2, 2, 0)).toBe(true);
  });
});

describe('latticeColliders', () => {
  const tri: ColliderObject = { name: 'b', mode: 'surface', triangles: Float32Array.from([5, 0, 5, 6, 0, 5, 5, 1, 5]) };

  it('puts volume triangles first, tags them with their collider and tables each collider', () => {
    const objs: ColliderObject[] = [tri, { name: 'a', mode: 'volume', triangles: boxTris([4, 0, 4], [6, 1, 6]) }];
    const p = latticeColliders(objs, G, H);
    // Of the box's 12 triangles the 4 horizontal ones can be crossed by a vertical ray.
    expect([p.triangles, p.volumeTriangles]).toEqual([5, 4]);
    expect(Array.from(p.objects)).toEqual([4, 1, 1, 0, 0, 4, 0, 0]);
    expect(p.vertices[3]).toBe(1);
    expect(Array.from(p.vertices.slice(4 * 12))).toEqual([5, 0, 5, 0, 6, 0, 5, 0, 5, 1, 5, 0].map((v) => v * SUB));
  });

  it('drops detail between the cell centres of a volume', () => {
    const pebble: ColliderObject = { name: 'p', mode: 'volume', triangles: boxTris([4.6, 0, 4.6], [5.4, 3, 5.4]) };
    expect(latticeColliders([pebble], G, H).triangles).toBe(0);
  });

  it('refuses what the shader\'s integers cannot hold, and too much work, by name', () => {
    const long = (x: number) => ({ ...tri, triangles: Float32Array.from([0, 0, 0, x, 0, 0, 0, 1, 0]) });
    expect(() => latticeColliders([long(65)], G, H)).toThrow(/b has a triangle longer than 64 m/);
    expect(() => latticeColliders([long(1e30)], G, H)).toThrow(/b has a vertex far outside/);
    expect(() => latticeColliders([long(NaN)], G, H)).toThrow(/b has a vertex far outside/);
    const many = new Float32Array(9 * 20_000);
    for (let t = 0; t < 20_000; t++) many.set([0, 1, 0, 60, 1, 0, 0, 1, 60], t * 9);
    expect(() => latticeColliders([{ name: 'm', mode: 'volume', triangles: many }], { nx: 200, ny: 12, nz: 200 }, H)).toThrow(/too detailed/);
  });
});

describe('the yard asset (public/models/yard.glb)', () => {
  const committed = readFileSync(new URL('../../public/models/yard.glb', import.meta.url));
  const yard = interpretYard(parseGlb(new Uint8Array(committed).buffer));
  const grid = gridById('yard');
  const h = spacing(grid);

  it('is what tools/yardAsset.ts builds from the layout (run `npm run build:yard` after a layout change)', () => {
    expect(Buffer.compare(Buffer.from(buildYardGlb()), committed)).toBe(0);
  });

  it('has the layout\'s houses, trees and fence, in mask-id order', () => {
    expect(yard.trees.map((t) => t.name)).toEqual(['tree_0', 'tree_1', 'tree_2', 'tree_3', 'tree_4']);
    expect(yard.colliders.map((c) => c.name)).toEqual([
      'house_0', 'house_1', 'house_2',
      'tree_0_collider', 'tree_1_collider', 'tree_2_collider', 'tree_3_collider', 'tree_4_collider',
      'fence_back',
    ]);
    expect(yard.colliders.at(-1)?.mode).toBe('surface');
    expect(yard.objects.find((o) => o.name === 'tree_4_trunk')?.sway?.tree).toBe(4);
    expect(yard.objects.filter((o) => !o.visible).map((o) => o.kind)).toEqual(Array(5).fill('collider'));
  });

  it('voxelizes houses and trunks into the mask the hand-coded boxes made (153 cells on the default grid)', () => {
    const mask = voxelizeCpu(yard.colliders.slice(0, 8), grid, h);
    expect(countSolid(mask)).toBe(153);
    // house_0: cells i 25..27, k 8..12, body rows 0..2 (top 1 m), and a two-row roof.
    const at = (i: number, j: number, k: number) => mask[(k * grid.ny + j) * grid.nx + i];
    expect(at(25, 0, 8)).toBe(1);
    expect(at(27, 2, 12)).toBe(1);
    expect(at(28, 0, 8)).toBe(0);
    expect(at(26, 4, 10)).toBe(1); // under the ridge
    expect(at(25, 4, 10)).toBe(0); // above the eave line at the wall
  });

  it('adds the back fence as one layer of cells', () => {
    const all = voxelizeCpu(yard.colliders, grid, h);
    const houses = voxelizeCpu(yard.colliders.slice(0, 8), grid, h);
    const fence = countSolid(all) - countSolid(houses);
    // z = 1.2 m is cell k = 3; 1.8 m tall is rows 0..5; x 1.4..30.6 m is columns 4..91.
    expect(fence).toBe(6 * 88);
    expect(all[(3 * grid.ny + 0) * grid.nx + 50]).toBe(9);
  });

  it('packs the visible meshes into one vertex/index buffer with a row per primitive', () => {
    const packed = packYardMeshes(yard.objects);
    const visible = yard.objects.filter((o) => o.visible);
    const rows = visible.reduce((s, o) => s + o.primitives.length, 0);
    expect(packed.table.length).toBe(rows * OBJECT_FLOATS);
    expect(packed.vertices.byteLength).toBe(packed.vertexCount * MESH_VERTEX_BYTES);
    expect(Math.max(...packed.indices)).toBe(packed.vertexCount - 1);
    // Trunk rows carry their tree index; others -1.
    const swayTrees = new Set<number>();
    for (let r = 0; r < rows; r++) swayTrees.add(packed.table[r * OBJECT_FLOATS + 4]!);
    expect([...swayTrees].sort()).toEqual([-1, 0, 1, 2, 3, 4]);
  });

  it('triangles of a node are its primitives\' indexed vertices', () => {
    const house = yard.objects[0]!;
    const tris = primitiveTriangles(house.primitives);
    expect(tris.length).toBe(house.primitives.reduce((s, p) => s + p.indices.length * 3, 0));
  });

  it('rejects a sway that names a tree the asset does not have', () => {
    const bad = writeGlb({
      generator: 't', materials: [{ name: 'm', baseColor: [1, 1, 1, 1] }],
      meshes: [{ name: 'm', primitives: [{ positions: [0, 0, 0, 1, 0, 0, 0, 1, 0], indices: [0, 1, 2], material: 0 }] }],
      nodes: [{ name: 'x', mesh: 0, extras: { wind: { sway: { tree: 'nope', from: 0, to: 1 } } } }],
      roots: [0],
    });
    expect(() => interpretYard(parseGlb(bad.buffer))).toThrow(/unknown tree/);
  });
});

import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { parseGlb } from '../../src/gltf/gltf';
import { EXAMPLE_SCENES, defaultYardScene, newObject } from '../../src/scene/defaults';
import { BOX_KINDS, normalizeObject, type BoxObject, type ModelObject, type Scene, type SceneObject } from '../../src/scene/objects';
import { VOLUME_DOMAIN, VOLUME_GRIDS, gridById, spacing, type VolumeGrid } from '../../src/volume/grid';
import { ModelStore, meshSolidity, readModel, type StoredModel } from '../../src/volume/models';
import {
  fitYard, importScale, missingKey, missingModels, objectBox, rayBox, sceneProblem, sceneYard, solidCeiling, yardSceneNotes,
} from '../../src/volume/sceneYard';
import { placeYard, volumeGround } from '../../src/volume/terrain';
import { EDGE_CLEAR, countSolid, voxelizeCpu } from '../../src/volume/voxelize';
import { interpretYard, type YardScene } from '../../src/volume/yardScene';
import type { TerrainKind } from '../../src/sim/terrain';
import { boxesGlb, shedGlb } from '../meshes';

const asset = interpretYard(parseGlb(new Uint8Array(readFileSync(new URL('../../public/models/yard.glb', import.meta.url))).buffer));
const none = new ModelStore();
const TERRAINS: [TerrainKind, number][] = [['flat', 0], ['slope', 1.5], ['valley', 3]];
const flat = (g: VolumeGrid) => volumeGround('flat', 0, g);
const place = (scene: Scene, g: VolumeGrid, models = none, ground = flat(g)): YardScene => placeYard(sceneYard(scene, spacing(g), models), ground);
const maskOf = (y: YardScene, g: VolumeGrid) => voxelizeCpu(y.colliders, g, spacing(g));

function store(...files: Uint8Array<ArrayBuffer>[]): { models: ModelStore; objects: ModelObject[] } {
  const models = new ModelStore();
  const objects = files.map((bytes, i): ModelObject => {
    const m = readModel(bytes, `file ${i}.glb`);
    models.add(m);
    return { kind: 'model', x: 16, z: 8, yaw: 0, model: m.id, name: m.name, scale: 1, size: m.size, solid: m.solid };
  });
  return { models, objects };
}

describe('the default scene as a list', () => {
  it('voxelizes to the asset\'s mask on every grid and terrain, once an edit has written it out', () => {
    // On cells larger than the default grid's a trunk takes one of them, where the asset's can fall between the centres.
    const scene = defaultYardScene().map(normalizeObject);
    for (const grid of VOLUME_GRIDS) {
      for (const [kind, rise] of TERRAINS) {
        const ground = volumeGround(kind, rise, grid);
        const list = place(scene, grid, none, ground);
        const file = placeYard(asset, ground);
        expect(list.colliders.map((c) => c.name)).toEqual(file.colliders.map((c) => c.name.replace('fence_back', 'fence_0')));
        expect(list.colliders.map((c) => c.owner)).toEqual(scene.map((_, i) => i));
        const trunk = (id: number) => grid.id !== 'yard' && grid.id !== 'fine' && scene[id - 1]?.kind === 'tree';
        const [a, b] = [maskOf(list, grid), maskOf(file, grid)];
        let differ = 0;
        a.forEach((v, i) => { if (v !== b[i] && !trunk(v) && !trunk(b[i]!)) differ++; });
        expect(differ, `${grid.id} ${kind}`).toBe(0);
        if (grid.id === 'yard' || grid.id === 'fine') list.trees.forEach((t, i) => {
          const u = file.trees[i]!;
          for (const k of [0, 1, 2]) expect(t.crown[k]).toBeCloseTo(u.crown[k]!, 3);
          expect(t.base).toBeCloseTo(u.base, 3);
        });
      }
    }
  });
});

describe('meshes of scene objects', () => {
  it('are closed where they are voxelized by their inside, also turned and draped over the ground', () => {
    const grid = gridById('yard');
    for (const [kind, rise] of TERRAINS) {
      const ground = volumeGround(kind, rise, grid);
      for (const k of BOX_KINDS) {
        // (At quarter turns a house's gables meet its floor and eaves in the middle of an edge.)
        for (const yaw of k === 'house' ? [17.3, 45, 291] : [0, 17.3, 90]) {
          const o = { ...newObject(k, 'yard', 14.1, 8.2), yaw };
          for (const part of place([o], grid, none, ground).objects) {
            if (part.solid === 'volume') expect(meshSolidity(part.primitives).closed, `${part.name} at ${yaw}° on ${kind}`).toBe(true);
          }
        }
      }
    }
  });

  it('never leak a column of solid cells up to the sky, wherever they stand and however they are turned', () => {
    let seed = 3;
    const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    for (const id of ['yard', 'fine']) {
      const grid = gridById(id);
      const top = (grid.ny - EDGE_CLEAR - 2) * grid.nx;
      for (let n = 0; n < 60; n++) {
        const scene = [6, 13, 20, 26].map((x, i) => {
          const kind = (['house', 'house', 'wall', 'block'] as const)[i]!;
          return normalizeObject({ ...newObject(kind, 'yard', x + rnd(), 5 + 6 * rnd()), yaw: n % 4 ? rnd() * 360 : 90 * i, w: 1 + 2 * rnd(), d: 1 + 2 * rnd(), h: 1.5 });
        });
        const mask = maskOf(place(scene, grid, none, n % 2 ? volumeGround('valley', 2, grid) : flat(grid)), grid);
        for (let k = 0; k < grid.nz; k++) {
          const row = mask.subarray(k * grid.ny * grid.nx + top, k * grid.ny * grid.nx + top + grid.nx);
          expect(row.some(Boolean), JSON.stringify(scene)).toBe(false);
        }
        expect(new Set(mask).size).toBe(5);
      }
    }
  });

  it('stand on the ground: walls follow it, houses and trees are lifted whole', () => {
    const grid = gridById('yard');
    const ground = volumeGround('slope', 3, grid);
    const wall = { ...newObject('wall', 'yard', 16, 8), w: 14 };
    const house = newObject('house', 'yard', 24, 5);
    const yard = place([wall, house], grid, none, ground);
    const heights = (owner: number, x0: number, x1: number) => yard.objects.filter((o) => o.owner === owner && o.visible)
      .flatMap((o) => o.primitives.flatMap((p) => Array.from({ length: p.positions.length / 3 }, (_, v) => p.positions.slice(v * 3, v * 3 + 3))))
      .filter((v) => v[0]! >= x0 && v[0]! <= x1).map((v) => v[1]!);
    // The wall's top is its height above the ground at both ends.
    const box = objectBox(wall, ground);
    expect(box.y1 - box.y0).toBeGreaterThan(wall.h + 0.5);
    const [west, east] = [Math.max(...heights(0, 9, 9.3)), Math.max(...heights(0, 22.7, 23))];
    expect(Math.abs(west - east)).toBeGreaterThan(0.5);
    // Every part of the house moved by the same amount.
    const before = place([wall, house], grid).objects.filter((o) => o.owner === 1);
    const lifts = yard.objects.filter((o) => o.owner === 1).map((o, i) =>
      o.primitives[0]!.positions[1]! - before[i]!.primitives[0]!.positions[1]!);
    for (const l of lifts) expect(l).toBeCloseTo(lifts[0]!, 5);
    expect(lifts[0]).not.toBe(0);
  });

  it('block the wind where they stand: no way through a wall at any angle, on any grid', () => {
    for (const grid of VOLUME_GRIDS.filter((g) => g.id !== 'slab')) {
      const h = spacing(grid);
      for (const kind of ['wall', 'fence'] as const) {
        for (const yaw of [0, 30, 45, 71.5, 90]) {
          // A closed square of four turned walls: flood the air inside it.
          const a = (yaw * Math.PI) / 180;
          const side = (n: number): BoxObject => {
            const t = a + (n * Math.PI) / 2;
            return { ...newObject(kind, 'yard', 16 + 3 * Math.sin(t), 8 + 3 * Math.cos(t)), w: 6.6, h: 2.5, yaw: yaw + 90 * n };
          };
          const mask = maskOf(place([0, 1, 2, 3].map(side).map(normalizeObject), grid), grid);
          const seen = new Uint8Array(mask.length);
          const row = 1;
          const at = (i: number, k: number) => (k * grid.ny + row) * grid.nx + i;
          const start = [Math.floor(16 / h[0]), Math.floor(8 / h[2])] as const;
          expect(mask[at(...start)]).toBe(0);
          const queue = [start as readonly [number, number]];
          let escaped = false;
          while (queue.length) {
            const [i, k] = queue.pop()!;
            if (i < 0 || k < 0 || i >= grid.nx || k >= grid.nz) { escaped = true; break; }
            if (seen[at(i, k)] || mask[at(i, k)]) continue;
            seen[at(i, k)] = 1;
            queue.push([i + 1, k], [i - 1, k], [i, k + 1], [i, k - 1]);
          }
          expect(escaped, `${kind} at ${yaw}° on ${grid.id}`).toBe(false);
        }
      }
    }
  });

  it('counts trees up to the renderer\'s limit and keeps each with its object', () => {
    const scene: SceneObject[] = Array.from({ length: 16 }, (_, i) => newObject('tree', 'yard', 4 + 1.5 * i, 8));
    scene.splice(3, 0, newObject('house', 'yard', 6, 4));
    const yard = place(scene, gridById('yard'));
    expect(yard.trees).toHaveLength(16);
    expect(yard.trees.map((t) => t.owner)).toEqual(scene.flatMap((o, i) => (o.kind === 'tree' ? [i] : [])));
    for (const o of yard.objects) if (o.sway) expect(yard.trees[o.sway.tree]!.owner).toBe(o.owner);
  });
});

describe('example scenes', () => {
  it('are inside the yard on the main grids and voxelize every object', () => {
    for (const s of EXAMPLE_SCENES) {
      for (const id of ['yard', 'fine', 'coarse']) {
        const grid = gridById(id);
        const scene = s.yard.map(normalizeObject);
        const yard = place(scene, grid);
        const notes = yardSceneNotes(scene, grid, spacing(grid), none, { mask: maskOf(yard, grid), colliders: yard.colliders });
        expect(notes.filter((n) => !/thinner than a cell/.test(n)), `${s.id} on ${id}`).toEqual([]);
        if (id === 'yard') scene.forEach((o) => expect(normalizeObject(fitYard(o, grid))).toEqual(o));
      }
    }
  });
});

describe('fitYard', () => {
  it('puts any object three cells clear of the open sides and under the open rows, and leaves one that fits alone', () => {
    let seed = 7;
    const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    for (const grid of VOLUME_GRIDS) {
      const h = spacing(grid);
      for (let n = 0; n < 300; n++) {
        const kind = BOX_KINDS[n % BOX_KINDS.length]!;
        const raw: SceneObject = n % 7 === 6
          ? { kind: 'model', x: rnd() * 60 - 14, z: rnd() * 40 - 12, yaw: rnd() * 360, model: '1-0123456789abcdef', name: 'm', scale: rnd() * 20, size: [rnd() * 9, rnd() * 9, rnd() * 9], solid: [] }
          : { kind, x: rnd() * 60 - 14, z: rnd() * 40 - 12, yaw: n % 3 ? rnd() * 360 : 90 * (n % 4), w: rnd() * 34, h: rnd() * 9, d: rnd() * 34, y: rnd() * 8, style: 0 };
        const o = normalizeObject(fitYard(normalizeObject(raw), grid));
        const b = objectBox(o, flat(grid));
        const a = (o.yaw * Math.PI) / 180;
        const hx = Math.abs(Math.cos(a)) * b.hw + Math.abs(Math.sin(a)) * b.hd;
        const hz = Math.abs(Math.sin(a)) * b.hw + Math.abs(Math.cos(a)) * b.hd;
        if (o.kind === 'tree') continue; // its box is the crown's; the trunk is what is solid
        const clear = (v: number, half: number, cell: number, length: number) => {
          // A house or board has a smallest size: on the 2 m deep cells of the slab grid it may not fit at all.
          if (2 * half > length - 2 * EDGE_CLEAR * cell) return;
          expect(v - half, JSON.stringify([grid.id, raw, o])).toBeGreaterThanOrEqual(EDGE_CLEAR * cell - 1e-9);
          expect(v + half).toBeLessThanOrEqual(length - EDGE_CLEAR * cell + 1e-9);
        };
        clear(o.x, hx, h[0], VOLUME_DOMAIN.w);
        clear(o.z, hz, h[2], VOLUME_DOMAIN.d);
        expect(b.y1).toBeLessThanOrEqual(Math.max(solidCeiling(grid), 0) + 1e-3);
        expect(normalizeObject(fitYard(o, grid))).toEqual(o);
      }
    }
  });
});

describe('imported models', () => {
  it('are told apart by file, not by name, when they are missing', () => {
    const [a, b] = [1, 2].map((s) => readModel(boxesGlb([{ name: 'box', lo: [0, 0, 0], hi: [s, s, s] }]), 'same.glb')) as [StoredModel, StoredModel];
    const scene = [a, b].map((m, i): SceneObject => ({
      kind: 'model', x: 8 + 8 * i, z: 8, yaw: 0, model: m.id, name: m.name, scale: 1, size: m.size, solid: m.solid,
    }));
    const models = new ModelStore();
    expect(missingModels(scene, models)).toEqual(['same.glb']);
    const both = missingKey(scene, models);
    models.add(a);
    expect(missingModels(scene, models)).toEqual(['same.glb']);
    expect(missingKey(scene, models)).not.toBe(both);
  });

  it('are refused when the grid cannot tell all their parts apart', () => {
    const m = readModel(boxesGlb(Array.from({ length: 128 }, (_, i) => ({ name: `p${i}`, lo: [i, 0, 0], hi: [i + 1, 1, 1] }))), 'many.glb');
    const models = new ModelStore();
    models.add(m);
    const one = (z: number): SceneObject => ({ kind: 'model', x: 16, z, yaw: 0, model: m.id, name: m.name, scale: 0.1, size: m.size, solid: m.solid });
    const grid = gridById('yard');
    expect(sceneProblem([one(5)], flat(grid), grid, models)).toBeNull();
    expect(sceneProblem([one(5), one(10)], flat(grid), grid, models)).toMatch(/256 solid parts; the grid tells 254 apart/);
    expect(sceneProblem(null, flat(grid), grid, models)).toBeNull();
  });

  it('fit the yard however large their units are', () => {
    const o = normalizeObject({ kind: 'model', x: 16, z: 8, yaw: 0, model: '1-0123456789abcdef', name: 'm', scale: 1, size: [500_000, 1000, 1000], solid: [] });
    const w = 500_000 * (normalizeObject(fitYard(o, gridById('yard'))) as { scale: number }).scale;
    expect(w).toBeGreaterThan(29);
    expect(w).toBeLessThanOrEqual(30);
  });

  it('stand where the scene puts them, turned and scaled about the middle of their foot', () => {
    const { models, objects: [o] } = store(boxesGlb([{ name: 'slab', lo: [100, 7, 50], hi: [104, 9, 51] }]));
    const yard = place([{ ...o!, x: 10, z: 6, yaw: 90, scale: 0.5 }], gridById('yard'), models);
    const p = yard.objects[0]!.primitives[0]!.positions;
    const range = (a: number) => {
      const v = [...p].filter((_, i) => i % 3 === a);
      return [Math.min(...v), Math.max(...v)];
    };
    expect(range(0)).toEqual([9.75, 10.25]);
    expect(range(1)).toEqual([0, 1]);
    expect(range(2)).toEqual([5, 7]);
  });

  it('hold the wind out: thin walls as sheets, a thick block by its inside, unticked parts not at all', () => {
    const grid = gridById('yard');
    const { models, objects: [o] } = store(shedGlb());
    const yard = place([o!], grid, models);
    expect(yard.objects.map((p) => p.solid)).toEqual(['surface', 'surface', 'surface', 'surface', 'volume']);
    const mask = maskOf(yard, grid);
    // The middle of the shed is air with a wall on every side.
    const h = spacing(grid);
    const cell = (x: number, z: number) => mask[(Math.floor(z / h[2]) * grid.ny + 1) * grid.nx + Math.floor(x / h[0])]!;
    const [cx, cz] = [16 - 1, 8]; // the shed is the west 3 m of 5
    expect(cell(cx, cz)).toBe(0);
    for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1]] as const) {
      expect([0, 0.33, 0.66, 1, 1.33, 1.6].some((r) => cell(cx + dx * r, cz + dz * r) !== 0)).toBe(true);
    }
    const open = place([{ ...o!, solid: [4] }], grid, models);
    expect(open.colliders.map((c) => c.name)).toEqual(['model_0_block']);
    expect(countSolid(maskOf(open, grid))).toBeLessThan(countSolid(mask));
  });

  it('are lifted as one on terrain, trees and all', () => {
    const grid = gridById('yard');
    const ground = volumeGround('slope', 3, grid);
    const { models, objects: [o] } = store(boxesGlb([
      { name: 'a', lo: [0, 0, 0], hi: [1, 1, 1] }, { name: 'b', lo: [8, 0, 0], hi: [9, 1, 1] },
    ]));
    const yard = place([o!], grid, models, ground);
    const foot = (i: number) => Math.min(...[...yard.objects[i]!.primitives[0]!.positions].filter((_, k) => k % 3 === 1));
    expect(foot(0)).toBeCloseTo(foot(1), 6);
    expect(foot(0)).toBeCloseTo(objectBox(o!, ground).y0, 5);
    expect(foot(0)).toBeGreaterThan(0);
  });

  it('that are missing leave a gap and a note', () => {
    const { objects: [o] } = store(shedGlb());
    const scene = [newObject('house', 'yard', 6, 6), o!];
    const grid = gridById('yard');
    const yard = place(scene, grid);
    expect(yard.colliders).toHaveLength(1);
    expect(missingModels(scene, none)).toEqual(['file 0.glb']);
    expect(yardSceneNotes(scene, grid, spacing(grid), none, null).join()).toMatch(/Model 1 \(file 0\.glb\) is missing: a link does not carry/);
  });
});

describe('yardSceneNotes', () => {
  const grid = gridById('yard');
  const notes = (scene: Scene, g = grid) => {
    const y = place(scene, g);
    return yardSceneNotes(scene, g, spacing(g), none, { mask: maskOf(y, g), colliders: y.colliders });
  };
  it('names what is thinner than a cell, and only that', () => {
    const wall = newObject('wall', 'yard', 16, 8);
    expect(notes([{ ...wall, d: 0.4 }])).toEqual([]);
    expect(notes([{ ...wall, d: 0.2 }])).toEqual([expect.stringMatching(/^Wall 1 is 20 cm thick, thinner than a cell \(33 cm\): it may not block/)]);
    // The finer grid resolves it better, the same wall is still thinner than its cells.
    expect(notes([{ ...wall, d: 0.3 }], gridById('fine'))).toEqual([]);
    expect(notes([{ ...wall, d: 0.3 }])).toHaveLength(1);
    expect(notes([{ ...newObject('block', 'yard', 16, 8), h: 0.1 }])).toEqual([expect.stringMatching(/10 cm high, less than a cell/)]);
  });
  it('says when an object marks no cell of its own, or reaches into the open edge', () => {
    const block = newObject('block', 'yard', 16, 8);
    // The later object wins every cell of a smaller one inside it.
    expect(notes([{ ...block, w: 1, d: 1, h: 0.8 }, { ...block, w: 3, d: 3, h: 2 }]).join()).toMatch(/Block 1 blocks no cell of its own/);
    expect(notes([{ ...block, x: 1.2 }]).join()).toMatch(/Block 1 reaches within 3 cells of an open side/);
  });
});

describe('pointing at an object', () => {
  it('hits its turned box from any side, and misses beside it', () => {
    const wall = { ...newObject('wall', 'yard', 16, 8), w: 6, d: 0.4, yaw: 45 };
    const b = objectBox(wall, flat(gridById('yard')));
    // Straight down onto a point of the wall: x and −z grow together at 45° (yaw is counter-clockwise from above).
    const down = (x: number, z: number) => rayBox({ o: [x, 10, z], d: [0, -1, 0] }, b);
    expect(down(18, 6)).toBeCloseTo(8, 6);
    expect(down(18, 10)).toBeNull();
    expect(rayBox({ o: [16, 1, 20], d: [0, 0, -1] }, b)).toBeCloseTo(12 - 0.2 * Math.SQRT2, 6);
    expect(rayBox({ o: [16, 1, 20], d: [0, 0, 1] }, b)).toBeNull();
    expect(rayBox({ o: [16, 2.1, 20], d: [0, 0, -1] }, b)).toBeNull();
    expect(rayBox({ o: [16, 2.1, 20], d: [0, 0, -1] }, b, 0.2)).not.toBeNull();
  });
});

describe('importScale', () => {
  const grid = gridById('yard');
  it('keeps metres, and scales only what is out of all proportion', () => {
    expect(importScale([5, 3, 4], grid)).toBe(1);
    const big = importScale([4000, 2500, 3000], grid); // millimetres
    expect(4000 * big).toBeLessThanOrEqual(12);
    expect(4000 * big).toBeGreaterThan(5);
    expect(0.05 * importScale([0.05, 0.02, 0.01], grid)).toBeCloseTo(3, 0);
  });
});

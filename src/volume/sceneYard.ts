import type { GltfPrimitive } from '../gltf/gltf';
import {
  SIZE_LIMITS, footprintHalf, normalizeObject, objectName, objectSize, type ModelObject, type Scene, type SceneObject,
} from '../scene/objects';
import { shortLength, thinNote, type ThinObject } from '../scene/notes';
import { SOLID_GEOMETRY } from '../render/sceneData';
import { VOLUME_DOMAIN, spacing, type VolumeGrid } from './grid';
import { groundRange, placeYard, snapBase, type VolumeGround } from './terrain';
import { EDGE_CLEAR, MAX_COLLIDERS, latticeColliders, type ColliderObject, type GridDims } from './voxelize';
import { YARD_MATERIALS, boxMode, turner, yardModel, type MeshBuilder } from './yardModel';
import { partMode, type ModelStore } from './models';
import { MAX_TREES, primitiveTriangles, type YardObject, type YardScene, type YardTree } from './yardScene';

/**
 * An edited scene (src/scene/objects.ts) as a {@link YardScene}: the same thing
 * the yard asset gives, so placing it on terrain, drawing and voxelizing it are
 * the asset's code. Each part knows its scene object (`owner`).
 */

export type Cell = readonly [number, number, number];

const primitive = (m: MeshBuilder): GltfPrimitive => {
  const { name, baseColor, roughness } = YARD_MATERIALS[m.material];
  return {
    positions: Float32Array.from(m.positions), normals: Float32Array.from(m.normals), indices: Uint32Array.from(m.indices),
    color: [...baseColor], roughness, materialName: name,
  };
};

/** A model's parts and trees where the scene puts them. */
function placedModel(o: ModelObject, owner: number, name: string, cell: Cell, models: ModelStore, firstTree: number): {
  objects: YardObject[]; trees: YardTree[];
} | null {
  const model = models.get(o.model);
  if (!model) return null;
  const turn = turner(o.yaw);
  const s = o.scale;
  const point = (x: number, y: number, z: number): [number, number, number] => {
    const [px, pz] = turn(x * s, z * s);
    return [o.x + px, y * s, o.z + pz];
  };
  const solid = new Set(o.solid);
  const room = Math.max(0, MAX_TREES - firstTree);
  const objects = model.parts.map((p, i): YardObject => {
    const { sway } = p.object;
    return {
      name: `${name}_${p.name}`,
      kind: p.object.kind,
      visible: p.object.visible,
      solid: solid.has(i) ? partMode(p, s, Math.max(cell[0], cell[1], cell[2])) : null,
      sway: sway && sway.tree < room ? { tree: firstTree + sway.tree, from: sway.from * s, to: sway.to * s } : null,
      ground: 'rigid',
      owner,
      primitives: p.object.primitives.map((q) => {
        const positions = new Float32Array(q.positions.length);
        const normals = new Float32Array(q.normals.length);
        for (let v = 0; v < positions.length; v += 3) {
          positions.set(point(q.positions[v]!, q.positions[v + 1]!, q.positions[v + 2]!), v);
          const [nx, nz] = turn(q.normals[v]!, q.normals[v + 2]!);
          normals.set([nx, q.normals[v + 1]!, nz], v);
        }
        return { ...q, positions, normals };
      }),
    };
  });
  const trees = model.trees.slice(0, room).map((t): YardTree => ({
    ...t, name: `${name}_${t.name}`, owner, crown: point(...t.crown),
    crownRadius: t.crownRadius * s, height: t.height * s, trunkRadius: t.trunkRadius * s, base: 0,
  }));
  return { objects, trees };
}

/** The yard of `scene` on flat ground, solid as fits cells of size `cell`; models that are not in the store are left out. */
export function sceneYard(scene: Scene, cell: Cell, models: ModelStore): YardScene {
  const objects: YardObject[] = [];
  const trees: YardTree[] = [];
  const nth = new Map<string, number>();
  scene.forEach((o, owner) => {
    const i = nth.get(o.kind) ?? 0;
    nth.set(o.kind, i + 1);
    const name = `${o.kind}_${i}`;
    if (o.kind === 'model') {
      const placed = placedModel(o, owner, name, cell, models, trees.length);
      if (placed) {
        objects.push(...placed.objects);
        trees.push(...placed.trees);
      }
      return;
    }
    const { crown, parts } = yardModel(o, cell);
    let tree = -1;
    if (crown && trees.length < MAX_TREES) {
      const { position, ...rest } = crown;
      tree = trees.push({ name, crown: position, ...rest, base: 0, owner }) - 1;
    }
    for (const p of parts) {
      objects.push({
        name: name + p.suffix, kind: p.kind, visible: p.visible, solid: p.solid,
        primitives: p.meshes.map(primitive),
        sway: p.sway && tree >= 0 ? { tree, ...p.sway } : null,
        ground: p.follow ? 'follow' : 'rigid', owner,
      });
    }
  });
  const colliders = objects.filter((o) => o.solid).map((o): ColliderObject =>
    ({ name: o.name, mode: o.solid!, triangles: primitiveTriangles(o.primitives), owner: o.owner }));
  return { objects, trees, colliders, warnings: [] };
}

/** Why the grid cannot take the yard's solids, in words; null when it can. */
export function colliderProblem(colliders: readonly ColliderObject[], g: GridDims, cell: Cell): string | null {
  if (colliders.length > MAX_COLLIDERS) {
    return `The scene has ${colliders.length} solid parts; the grid tells ${MAX_COLLIDERS} apart. Make fewer parts of the model solid.`;
  }
  try {
    latticeColliders(colliders, g, cell);
    return null;
  } catch (e) {
    return `${e instanceof Error ? e.message.replace(/^voxelize: /, '') : String(e)}. Make fewer parts of the model solid.`;
  }
}

/** {@link colliderProblem} of a whole scene on `ground`; the grid always takes one without imports. */
export function sceneProblem(scene: Scene | null, ground: VolumeGround, g: VolumeGrid, models: ModelStore): string | null {
  if (!scene?.some((o) => o.kind === 'model')) return null;
  return colliderProblem(placeYard(sceneYard(scene, spacing(g), models), ground).colliders, g, spacing(g));
}

// --- Fitting an object into the yard --------------------------------------------------

/** Height (m) solids may reach: the rows above it stay open. */
export const solidCeiling = (g: GridDims): number => ((g.ny - EDGE_CLEAR - 1) / g.ny) * VOLUME_DOMAIN.h;

/** `o` with its whole footprint (a house with its roof) three cells clear of the open sides, shrunk when it is too long, and under the open top. */
export function fitYard(o: SceneObject, g: GridDims): SceneObject {
  const margin = [(EDGE_CLEAR / g.nx) * VOLUME_DOMAIN.w, (EDGE_CLEAR / g.nz) * VOLUME_DOMAIN.d] as const;
  // Rounded inwards by a stored length's step, so rounding cannot reach over the edge.
  const step = 2e-4;
  const lo = [margin[0] + step, margin[1] + step] as const;
  const hi = [VOLUME_DOMAIN.w - margin[0] - step, VOLUME_DOMAIN.d - margin[1] - step] as const;
  const room = [hi[0] - lo[0], hi[1] - lo[1]] as const;
  const top = solidCeiling(g);
  // The roof's overhang on both sides, and how much taller it makes a house.
  const eaves = o.kind === 'house' ? 2 * SOLID_GEOMETRY.roofOverhang : 0;
  const tall = o.kind === 'house' ? 1 + SOLID_GEOMETRY.roofHeightFrac : 1;
  let next = o;
  if (o.kind === 'model') {
    const [hx, hz] = footprintHalf(o);
    const over = Math.max((2 * hx) / room[0], (2 * hz) / room[1], objectSize(o).h / top);
    // A little under, for the scale's rounding.
    if (over > 1) next = { ...o, scale: (o.scale / over) * (1 - 1e-5) };
  } else if (o.kind !== 'tree') {
    const turn = turner(o.yaw);
    const [c, s] = turn(1, 0).map(Math.abs) as [number, number];
    const within = (a: number, b: number, other: number) => Math.min(
      a > 1e-9 ? (room[0] - b * other) / a : Infinity, b > 1e-9 ? (room[1] - a * other) / b : Infinity,
    );
    // The depth leaves room for the narrowest width there is.
    const d = Math.min(o.d, within(s, c, SIZE_LIMITS[o.kind].w[0] + eaves));
    const w = Math.max(0, Math.min(o.w, within(c, s, d) - eaves));
    const y = Math.min(o.y, Math.max(0, top - 0.05));
    next = { ...o, w, d, y, h: Math.min(o.h, (top - y) / tall) };
  }
  // Its place depends on the size it will be stored with.
  next = normalizeObject(next);
  const [hx, hz] = footprintHalf(next.kind === 'house' ? { ...next, w: next.w + eaves } : next);
  const clamp = (v: number, half: number, a: 0 | 1) =>
    (2 * half > room[a] ? (lo[a] + hi[a]) / 2 : Math.max(lo[a] + half, Math.min(hi[a] - half, v)));
  return { ...next, x: clamp(next.x, hx, 0), z: clamp(next.z, hz, 1) };
}

// --- Where an object is, for pointing at it -----------------------------------------------

/** An object's box: centre and half sizes in its own turned frame, and its height range on the ground. */
export interface ObjectBox { x: number; z: number; yaw: number; hw: number; hd: number; y0: number; y1: number }

export function objectBox(o: SceneObject, g: VolumeGround): ObjectBox {
  const { w, h, d } = objectSize(o);
  const [hx, hz] = footprintHalf(o);
  const [low, high] = groundRange(g, { x0: o.x - hx, x1: o.x + hx, z0: o.z - hz, z1: o.z + hz });
  const at = { x: o.x, z: o.z, yaw: o.yaw };
  if (o.kind === 'wall' || o.kind === 'fence') return { ...at, hw: w / 2, hd: d / 2, y0: low, y1: high + h };
  // Everything else is raised whole (src/volume/terrain.ts `placeYard`).
  const y0 = snapBase(low);
  if (o.kind === 'model') return { ...at, hw: w / 2, hd: d / 2, y0, y1: y0 + h };
  if (o.kind === 'tree') return { ...at, hw: 0.22 * h, hd: 0.22 * h, y0, y1: y0 + 0.94 * h };
  const roof = o.kind === 'house' ? o.h * SOLID_GEOMETRY.roofHeightFrac : 0;
  return { ...at, hw: w / 2, hd: d / 2, y0: y0 + o.y, y1: y0 + o.y + h + roof };
}

/** Distance along the ray to `b` (grown by `grow` m), or null when it misses. */
export function rayBox(ray: { o: readonly number[]; d: readonly number[] }, b: ObjectBox, grow = 0): number | null {
  const turn = turner(-b.yaw);
  const [ox, oz] = turn(ray.o[0]! - b.x, ray.o[2]! - b.z);
  const [dx, dz] = turn(ray.d[0]!, ray.d[2]!);
  let [near, far] = [0, Infinity];
  for (const [p, v, lo, hi] of [
    [ox, dx, -b.hw - grow, b.hw + grow], [ray.o[1]!, ray.d[1]!, b.y0 - grow, b.y1 + grow], [oz, dz, -b.hd - grow, b.hd + grow],
  ] as const) {
    if (Math.abs(v) < 1e-12) {
      if (p < lo || p > hi) return null;
      continue;
    }
    const [a, c] = [(lo - p) / v, (hi - p) / v];
    near = Math.max(near, Math.min(a, c));
    far = Math.min(far, Math.max(a, c));
  }
  return near <= far ? near : null;
}

// --- What the grid makes of it ----------------------------------------------------------

/**
 * What the user should know about `scene` on this grid: objects that block the
 * wind otherwise than drawn. `mask` and `colliders` are the voxelized yard (null
 * while it is being voxelized, or with the obstacles off).
 */
export function yardSceneNotes(
  scene: Scene, g: GridDims, cell: Cell, models: ModelStore,
  solids: { mask: Uint32Array; colliders: readonly ColliderObject[] } | null,
): string[] {
  const notes: string[] = [];
  const thinObjects: ThinObject[] = [];
  const widest = Math.max(cell[0], cell[2]);
  const cells = new Map<number, number>();
  if (solids) {
    for (const m of solids.mask) {
      const owner = m === 0 ? undefined : solids.colliders[m - 1]?.owner;
      if (owner !== undefined) cells.set(owner, (cells.get(owner) ?? 0) + 1);
    }
  }
  const [mx, mz] = [EDGE_CLEAR * cell[0], EDGE_CLEAR * cell[2]];
  scene.forEach((o, i) => {
    const name = objectName(scene, i);
    const model = o.kind === 'model' ? models.get(o.model) : undefined;
    if (o.kind === 'model' && !model) {
      notes.push(`${name} is missing: a link does not carry imported models. Drop the file on the yard to put it back.`);
      return;
    }
    if (model) {
      for (const w of model.warnings) notes.push(`${name}: ${w}.`);
      if (o.kind === 'model' && o.solid.length === 0) {
        notes.push(`${name}: no part is solid, so the wind passes through it.`);
        return;
      }
    }
    if (solids && !cells.get(i)) {
      notes.push(`${name} blocks no cell of its own (${shortLength(widest)} cells): it is too small, inside another object, or in the open edge.`);
      return;
    }
    if (o.kind === 'model') {
      const thin = model!.parts.filter((p, k) => o.solid.includes(k) && partMode(p, o.scale, widest) === 'surface').length;
      if (thin) {
        notes.push(`${name}: ${thin} solid part(s) are thinner than a cell (${shortLength(widest)}) or open: they may not block the wind as drawn.`
          + ' The grid makes them one cell thick.');
      }
    } else if (o.kind === 'tree' ? o.w < widest : boxMode(o.w, o.h, o.d, cell) === 'surface') {
      const thin = Math.min(o.w, o.d);
      if (thin < widest) thinObjects.push({ name, size: thin });
      else notes.push(`${name} is ${shortLength(o.h)} high, less than a cell (${shortLength(cell[1])}): it may not block the wind as drawn.`);
    }
    const [hx, hz] = footprintHalf(o);
    const eps = 1e-3;
    if (o.x - hx < mx - eps || o.x + hx > VOLUME_DOMAIN.w - mx + eps || o.z - hz < mz - eps || o.z + hz > VOLUME_DOMAIN.d - mz + eps) {
      notes.push(`${name} reaches within ${EDGE_CLEAR} cells of an open side on this grid: that part does not block the wind.`);
    }
  });
  const thin = thinNote(thinObjects, widest);
  return thin ? [thin, ...notes] : notes;
}

/** The models `scene` needs that are not in the store, by file name. */
export function missingModels(scene: Scene | null, models: ModelStore): string[] {
  return [...new Set(missing(scene, models).map((o) => o.name))];
}

/** Which models are missing, for telling two states of the store apart (two files may share a name). */
export const missingKey = (scene: Scene | null, models: ModelStore): string => missing(scene, models).map((o) => o.model).join();

const missing = (scene: Scene | null, models: ModelStore): ModelObject[] =>
  (scene ?? []).filter((o): o is ModelObject => o.kind === 'model' && !models.get(o.model));

/** How large to make a new import: as saved (glTF is in metres), or scaled to fit the yard when that is out of all proportion. */
export function importScale(size: readonly [number, number, number], g: GridDims): number {
  const cell = VOLUME_DOMAIN.w / g.nx;
  const room = Math.min(VOLUME_DOMAIN.d - 2 * EDGE_CLEAR * (VOLUME_DOMAIN.d / g.nz), 12);
  const most = Math.max(size[0] / room, size[2] / room, size[1] / (solidCeiling(g) * 0.9));
  const largest = Math.max(...size);
  // Too large for the yard, or lost in it: two significant digits, rounded down.
  const down = (v: number) => {
    const p = 10 ** (Math.floor(Math.log10(v)) - 1);
    return Math.floor(v / p) * p;
  };
  if (most > 1) return down(1 / most);
  if (largest < cell) return down(3 / largest);
  return 1;
}

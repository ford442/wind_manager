import { GltfError, loadGltf, type GltfPrimitive, type GltfScene } from '../gltf/gltf';
import { MAX_COLLIDERS, type ColliderObject, type SolidMode } from './voxelize';

/**
 * The yard as the asset describes it (`public/models/yard.glb`, built by
 * `npm run build:yard` from the shared layout, editable in any glTF editor).
 *
 * Each node may carry `extras.wind`:
 *
 * ```json
 * { "wind": {
 *     "kind": "house" | "fence" | "trunk" | "post" | "collider" | …,   (free text, for the HUD)
 *     "solid": "volume" | "surface",   voxelized into the solver's mask (see voxelize.ts)
 *     "visible": false,                not drawn (an invisible collider); default true
 *     "ground": "follow",              on terrain, draped over the ground (a fence) instead of
 *                                     raised whole to the lowest ground under it (src/volume/terrain.ts)
 *     "sway": { "tree": "tree_4", "from": 2.6, "to": 3.74 },
 *                                     vertices between heights `from` and `to` follow that tree's sway
 *     "tree": { "height": 5.2, "depth": 1, "crownRadius": 1.14, "trunkTau": 2.6,
 *               "foliageTau": 0.72, "windAmp": 1.55, "phase": 2.7, "trunkRadius": 0.11 }
 *                                     a tree whose crown (leaves, drawn procedurally) is centred on this node
 * } }
 * ```
 *
 * Nodes without `extras.wind` are drawn and are not solid.
 */

export interface YardObject {
  name: string;
  kind: string;
  visible: boolean;
  solid: SolidMode | null;
  primitives: GltfPrimitive[];
  /** Index into `trees` and the height band that sways with it. */
  sway: { tree: number; from: number; to: number } | null;
  /** On terrain: raised whole ('rigid') or draped over the ground ('follow'). */
  ground: 'rigid' | 'follow';
  /** The scene object it is part of (src/volume/sceneYard.ts): parts of one object are raised together. */
  owner?: number;
}

export interface YardTree {
  name: string;
  /** Crown centre (m). */
  crown: [number, number, number];
  crownRadius: number;
  height: number;
  depth: number;
  trunkTau: number;
  foliageTau: number;
  windAmp: number;
  phase: number;
  trunkRadius: number;
  /** Height (m) the tree was raised to stand on terrain (src/volume/terrain.ts `placeYard`); 0 as authored. */
  base: number;
  /** The scene object it is part of, as {@link YardObject.owner}. */
  owner?: number;
}

export interface YardScene {
  objects: YardObject[];
  trees: YardTree[];
  /** Solid objects in mask-id order (id = index), with their world triangles. */
  colliders: ColliderObject[];
  warnings: string[];
}

/** The yard asset served with the app (public/models/yard.glb). */
export const YARD_ASSET = 'models/yard.glb';

/** Fetch and interpret a yard asset (GLB or glTF with its buffers). */
export async function loadYard(url: string, fetchFn: typeof fetch = fetch): Promise<YardScene> {
  return interpretYard(await loadGltf(url, fetchFn));
}

/** Trees the renderer sizes its buffers for (tree state, leaves). */
export const MAX_TREES = 16;

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);

function num(o: Record<string, unknown>, key: string, where: string, fallback?: number): number {
  const v = o[key];
  if (v === undefined && fallback !== undefined) return fallback;
  if (typeof v !== 'number' || !Number.isFinite(v)) throw new GltfError(`${where}: extras.wind.${key} must be a number`);
  return v;
}

/** World-space triangles of a node's primitives, 9 floats each. */
export function primitiveTriangles(prims: readonly GltfPrimitive[]): Float32Array<ArrayBuffer> {
  const total = prims.reduce((s, p) => s + p.indices.length, 0);
  const out = new Float32Array(total * 3);
  let o = 0;
  for (const p of prims) {
    for (const i of p.indices) {
      out[o++] = p.positions[i * 3]!;
      out[o++] = p.positions[i * 3 + 1]!;
      out[o++] = p.positions[i * 3 + 2]!;
    }
  }
  return out;
}

export function interpretYard(scene: GltfScene): YardScene {
  const trees: YardTree[] = [];
  const treeIndex = new Map<string, number>();
  for (const n of scene.nodes) {
    const wind = isRecord(n.extras) && isRecord(n.extras.wind) ? n.extras.wind : null;
    if (!wind || wind.tree === undefined) continue;
    if (!isRecord(wind.tree)) throw new GltfError(`${n.name}: extras.wind.tree must be an object`);
    const t = wind.tree;
    const where = `${n.name} tree`;
    if (trees.length >= MAX_TREES) throw new GltfError(`more than ${MAX_TREES} trees`);
    treeIndex.set(n.name, trees.length);
    trees.push({
      name: n.name,
      crown: [...n.position],
      crownRadius: num(t, 'crownRadius', where),
      height: num(t, 'height', where),
      depth: num(t, 'depth', where, 1),
      trunkTau: num(t, 'trunkTau', where, 1.5),
      foliageTau: num(t, 'foliageTau', where, 0.5),
      windAmp: num(t, 'windAmp', where, 1),
      phase: num(t, 'phase', where, 0),
      trunkRadius: num(t, 'trunkRadius', where, 0.1),
      base: 0,
    });
  }

  const objects: YardObject[] = [];
  const colliders: ColliderObject[] = [];
  for (const n of scene.nodes) {
    if (n.primitives.length === 0) continue;
    const wind = isRecord(n.extras) && isRecord(n.extras.wind) ? n.extras.wind : {};
    const solid = wind.solid;
    if (solid !== undefined && solid !== 'volume' && solid !== 'surface') {
      throw new GltfError(`${n.name}: extras.wind.solid must be "volume" or "surface"`);
    }
    let sway: YardObject['sway'] = null;
    if (wind.sway !== undefined) {
      if (!isRecord(wind.sway) || typeof wind.sway.tree !== 'string') {
        throw new GltfError(`${n.name}: extras.wind.sway must be { tree: "<tree node name>", from, to }`);
      }
      const ti = treeIndex.get(wind.sway.tree);
      if (ti === undefined) throw new GltfError(`${n.name}: sway refers to unknown tree "${wind.sway.tree}"`);
      sway = { tree: ti, from: num(wind.sway, 'from', n.name), to: num(wind.sway, 'to', n.name) };
    }
    if (wind.ground !== undefined && wind.ground !== 'follow' && wind.ground !== 'rigid') {
      throw new GltfError(`${n.name}: extras.wind.ground must be "follow" or "rigid"`);
    }
    const obj: YardObject = {
      name: n.name,
      kind: typeof wind.kind === 'string' ? wind.kind : 'prop',
      visible: wind.visible !== false,
      solid: (solid as SolidMode | undefined) ?? null,
      primitives: n.primitives,
      sway,
      ground: wind.ground === 'follow' ? 'follow' : 'rigid',
    };
    objects.push(obj);
    if (obj.solid) colliders.push({ name: n.name, mode: obj.solid, triangles: primitiveTriangles(n.primitives) });
  }
  if (colliders.length > MAX_COLLIDERS) throw new GltfError(`more than ${MAX_COLLIDERS} solid nodes`);
  return { objects, trees, colliders, warnings: [...scene.warnings] };
}

/** Floats per object in the renderer's object table (two vec4f). */
export const OBJECT_FLOATS = 8;
/** Bytes per vertex of the mesh buffer: position (3 f32), normal (3 f32), object index (u32). */
export const MESH_VERTEX_BYTES = 28;

/**
 * One vertex + index buffer for every visible object (one draw call), and the
 * per-object table the vertex shader reads:
 * `a = (r, g, b, roughness)`, `b = (sway tree or -1, sway from, sway to, kind code)`.
 */
export function packYardMeshes(objects: readonly YardObject[]): {
  vertices: ArrayBuffer; indices: Uint32Array<ArrayBuffer>; table: Float32Array<ArrayBuffer>; vertexCount: number;
} {
  const visible = objects.filter((o) => o.visible);
  const vertexCount = visible.reduce((s, o) => s + o.primitives.reduce((t, p) => t + p.positions.length / 3, 0), 0);
  const indexCount = visible.reduce((s, o) => s + o.primitives.reduce((t, p) => t + p.indices.length, 0), 0);
  const vertices = new ArrayBuffer(Math.max(1, vertexCount) * MESH_VERTEX_BYTES);
  const f = new Float32Array(vertices);
  const u = new Uint32Array(vertices);
  const indices = new Uint32Array(Math.max(3, indexCount));
  // One table row per primitive: each has its own material colour.
  const rows: number[] = [];
  let v = 0;
  let ix = 0;
  for (const o of visible) {
    for (const p of o.primitives) {
      const row = rows.length / OBJECT_FLOATS;
      rows.push(
        p.color[0], p.color[1], p.color[2], p.roughness,
        o.sway ? o.sway.tree : -1, o.sway?.from ?? 0, o.sway?.to ?? 0, primitiveKind(o.kind, p.materialName),
      );
      const n = p.positions.length / 3;
      for (let k = 0; k < n; k++) {
        const base = (v + k) * (MESH_VERTEX_BYTES / 4);
        f.set(p.positions.subarray(k * 3, k * 3 + 3), base);
        f.set(p.normals.subarray(k * 3, k * 3 + 3), base + 3);
        u[base + 6] = row;
      }
      for (const i of p.indices) indices[ix++] = v + i;
      v += n;
    }
  }
  return { vertices, indices, table: Float32Array.from(rows.length ? rows : new Array<number>(OBJECT_FLOATS).fill(0)), vertexCount };
}

/** Shading hint for the mesh shader (procedural detail by kind): 0 plain, 1 siding, 2 roof, 3 boards, 4 bark. */
export function kindCode(kind: string): number {
  return ({ house: 1, roof: 2, fence: 3, post: 3, trunk: 4 } as Record<string, number>)[kind] ?? 0;
}

/** A primitive whose material is named "roof…" is shaded as a roof whatever its node's kind. */
export function primitiveKind(kind: string, materialName: string): number {
  return /roof/i.test(materialName) ? kindCode('roof') : kindCode(kind);
}

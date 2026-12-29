import { GltfError, parseGltfFile, type GltfLimits, type GltfPrimitive } from '../gltf/gltf';
import { MAX_MODEL_PARTS, cleanName, isModelId } from '../scene/objects';
import { interpretYard, type YardObject, type YardTree } from './yardScene';
import type { SolidMode } from './voxelize';

/**
 * Imported models: the geometry of the files dropped on the yard, kept for the
 * life of the page. A scene refers to one by {@link modelId}, a hash of the
 * file, so the same file dropped again fills in a scene that misses it.
 *
 * The files are untrusted. {@link readModel} bounds their size before anything
 * is parsed and lets the glTF reader bound the rest; it throws a
 * {@link GltfError} the user can read, and touches nothing.
 */

/** Largest file (bytes): a page of buildings is far smaller, and textures are not read anyway. */
export const MAX_MODEL_BYTES = 16 * 1024 * 1024;
export const MODEL_LIMITS: GltfLimits = { nodes: 5000, parts: MAX_MODEL_PARTS, triangles: 100_000, vertices: 300_000 };

export interface ModelPart {
  readonly name: string;
  readonly object: YardObject;
  readonly triangles: number;
  /** Every edge is shared by exactly two triangles: it has an inside. */
  readonly closed: boolean;
  /** How thick (m, at scale 1) a closed part is: see {@link meshSolidity}. */
  readonly thickness: number;
}

export interface StoredModel {
  readonly id: string;
  readonly name: string;
  readonly bytes: Uint8Array<ArrayBuffer>;
  /** Positions relative to the middle of the model's foot. */
  readonly parts: readonly ModelPart[];
  readonly trees: readonly YardTree[];
  /** Size (m) at scale 1. */
  readonly size: readonly [number, number, number];
  readonly triangles: number;
  /** Parts that start out solid: those the file tags as such (extras.wind), or else all. */
  readonly solid: readonly number[];
  readonly warnings: readonly string[];
}

const hex = (v: number) => (v >>> 0).toString(16).padStart(8, '0');

/** A file's identity: its length and a 64-bit hash (two FNV-1a variants; not a security measure). */
export function modelId(bytes: Uint8Array): string {
  let a = 0x811c9dc5;
  let b = 0x9e3779b9;
  for (const v of bytes) {
    a = Math.imul(a ^ v, 0x01000193);
    b = Math.imul(b ^ v, 0x85ebca6b);
    b ^= b >>> 15;
  }
  return `${bytes.length.toString(36)}-${hex(a)}${hex(b)}`;
}

/**
 * Whether a triangle mesh is closed and consistently wound, and how thick it
 * is: the shortest side of its bounding box when it fills at least half of that
 * (a block), else 2 × volume / surface (the thickness of a sheet or a shell).
 */
export function meshSolidity(prims: readonly GltfPrimitive[]): { closed: boolean; thickness: number } {
  // Vertices are welded by position: a flat-shaded mesh repeats them per face.
  const ids = new Map<string, number>();
  // Uses of each edge, 1 for one way and OTHER_WAY for the other: a closed mesh
  // has one of each. Coincident faces do not: the parity test would cancel them.
  const OTHER_WAY = 2 ** 26;
  const edges = new Map<number, number>();
  let volume = 0;
  let area = 0;
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (const p of prims) {
    const P = p.positions;
    const weld = Array.from({ length: P.length / 3 }, (_, v) => {
      const key = `${P[v * 3]! + 0},${P[v * 3 + 1]! + 0},${P[v * 3 + 2]! + 0}`;
      let id = ids.get(key);
      if (id === undefined) ids.set(key, (id = ids.size));
      return id;
    });
    for (let t = 0; t < p.indices.length; t += 3) {
      const [i, j, k] = [p.indices[t]!, p.indices[t + 1]!, p.indices[t + 2]!];
      const [a, b, c] = [weld[i]!, weld[j]!, weld[k]!];
      if (a === b || b === c || c === a) continue;
      for (const [u, v] of [[a, b], [b, c], [c, a]] as const) {
        const [from, to, d] = u < v ? [u, v, 1] : [v, u, OTHER_WAY];
        const key = from * 2 ** 26 + to;
        edges.set(key, (edges.get(key) ?? 0) + d);
      }
      const at = (q: number) => [P[q * 3]!, P[q * 3 + 1]!, P[q * 3 + 2]!] as const;
      const [A, B, C] = [at(i), at(j), at(k)];
      for (const p of [A, B, C]) {
        for (const c of [0, 1, 2] as const) {
          lo[c] = Math.min(lo[c]!, p[c]);
          hi[c] = Math.max(hi[c]!, p[c]);
        }
      }
      const u = [B[0] - A[0], B[1] - A[1], B[2] - A[2]] as const;
      const v = [C[0] - A[0], C[1] - A[1], C[2] - A[2]] as const;
      const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]] as const;
      area += Math.hypot(...n) / 2;
      volume += (A[0] * n[0] + A[1] * n[1] + A[2] * n[2]) / 6;
    }
  }
  const closed = edges.size > 0 && [...edges.values()].every((d) => d === 1 + OTHER_WAY);
  if (!closed || !(area > 0)) return { closed, thickness: 0 };
  const side = [0, 1, 2].map((c) => hi[c]! - lo[c]!);
  const block = 2 * Math.abs(volume) >= side[0]! * side[1]! * side[2]!;
  return { closed, thickness: block ? Math.min(...side) : (2 * Math.abs(volume)) / area };
}

/** Read a dropped or embedded file. Throws a {@link GltfError}. */
export function readModel(bytes: Uint8Array<ArrayBuffer>, fileName: string): StoredModel {
  if (bytes.byteLength === 0) throw new GltfError('the file is empty');
  if (bytes.byteLength > MAX_MODEL_BYTES) {
    throw new GltfError(`the file is ${(bytes.byteLength / 2 ** 20).toFixed(1)} MB; at most ${MAX_MODEL_BYTES / 2 ** 20} MB can be imported`);
  }
  // The reader wants a whole buffer.
  const data = bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength ? bytes.buffer : bytes.slice().buffer;
  const scene = parseGltfFile(data, MODEL_LIMITS);
  const yard = interpretYard(scene);
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (const o of yard.objects) {
    for (const p of o.primitives) {
      // Only what a triangle uses: stray vertices do not count.
      for (const i of p.indices) {
        for (let a = 0; a < 3; a++) {
          const v = p.positions[i * 3 + a]!;
          lo[a] = Math.min(lo[a]!, v);
          hi[a] = Math.max(hi[a]!, v);
        }
      }
    }
  }
  if (!(lo[0]! <= hi[0]!)) throw new GltfError('the model has no triangles');
  const size = [0, 1, 2].map((a) => hi[a]! - lo[a]!) as [number, number, number];
  if (Math.max(...size) > 1e6) throw new GltfError('the model is more than 1000 km across');
  if (Math.max(...size) <= 0) throw new GltfError('the model has no size');
  const pivot = [(lo[0]! + hi[0]!) / 2, lo[1]!, (lo[2]! + hi[2]!) / 2] as const;

  const parts = yard.objects.map((o): ModelPart => {
    const primitives = o.primitives.map((p) => {
      const positions = Float32Array.from(p.positions, (v, i) => v - pivot[i % 3]!);
      return { ...p, positions };
    });
    return {
      name: cleanName(o.name),
      object: { ...o, primitives, sway: o.sway && { ...o.sway, from: o.sway.from - pivot[1], to: o.sway.to - pivot[1] } },
      triangles: primitives.reduce((n, p) => n + p.indices.length / 3, 0),
      ...meshSolidity(primitives),
    };
  });
  const tagged = parts.flatMap((p, i) => (p.object.solid ? [i] : []));
  return {
    id: modelId(bytes),
    name: cleanName(fileName),
    bytes,
    parts,
    trees: yard.trees.map((t) => ({
      ...t, crown: [t.crown[0] - pivot[0], t.crown[1] - pivot[1], t.crown[2] - pivot[2]],
    })),
    size,
    triangles: parts.reduce((n, p) => n + p.triangles, 0),
    solid: tagged.length ? tagged : parts.map((_, i) => i),
    warnings: yard.warnings,
  };
}

/**
 * How a part blocks the wind on cells `cell` (m) wide at `scale`: as the file
 * says; or by its inside when it is closed and as thick as a cell; or else by its
 * surface, so thin walls and open sheets hold.
 */
export function partMode(p: ModelPart, scale: number, cell: number): SolidMode {
  return p.object.solid ?? (p.closed && p.thickness * scale >= cell ? 'volume' : 'surface');
}

/** The models of this page, by id. */
export class ModelStore {
  private readonly models = new Map<string, StoredModel>();

  get(id: string): StoredModel | undefined {
    return this.models.get(id);
  }

  add(model: StoredModel): void {
    this.models.set(model.id, model);
  }

  remove(id: string): void {
    this.models.delete(id);
  }
}

// --- In a saved file ------------------------------------------------------------------

/** A model inside an exported JSON file (never in a link). */
export interface SavedModel {
  id: string;
  name: string;
  /** The file, base64. */
  data: string;
}

export function saveModel(m: StoredModel): SavedModel {
  let text = '';
  // In pieces: the argument list of one call is limited.
  for (let i = 0; i < m.bytes.length; i += 0x8000) text += String.fromCharCode(...m.bytes.subarray(i, i + 0x8000));
  return { id: m.id, name: m.name, data: btoa(text) };
}

/** Read back a {@link SavedModel} (as untrusted as any file). Throws a {@link GltfError}. */
export function loadSavedModel(raw: unknown): StoredModel {
  const m = raw as Partial<SavedModel> | null;
  if (typeof m !== 'object' || m === null || !isModelId(m.id) || typeof m.data !== 'string') throw new GltfError('not a saved model');
  if (m.data.length > (MAX_MODEL_BYTES * 4) / 3 + 4) throw new GltfError('the saved model is too large');
  let text: string;
  try {
    text = atob(m.data);
  } catch {
    throw new GltfError('the saved model is not valid base64');
  }
  const model = readModel(Uint8Array.from(text, (c) => c.charCodeAt(0)), cleanName(m.name));
  if (model.id !== m.id) throw new GltfError('the saved model is damaged: it is not the file the scene was made with');
  return model;
}

/**
 * The scene as data: one list of objects that both apps turn into solid cells
 * and pictures. The slice rasterizes it (src/sim/solids.ts); the yard builds
 * meshes from it and voxelizes those (src/volume/sceneYard.ts).
 *
 * Metres. `x` runs along the yard and `z` across it from the back fence; both
 * give the centre of an object's footprint. Heights are above the ground under
 * the object, so terrain can change without editing the scene. `w` × `h` × `d`
 * is the size along the object's own x, up and z axes, and `yaw` turns it about
 * the vertical (degrees, counter-clockwise seen from above). The slice is a
 * section along x: it reads `x`, `w`, `y` and `h` only.
 *
 * Lists are immutable: an edit makes a new array, which is how the rest of the
 * code notices one. `null` in the parameters stands for the built-in layout
 * (src/scene/defaults.ts), which in the slice follows the domain size.
 *
 * Every value is rounded ({@link normalizeObject}) when it enters a scene, so
 * what is saved is what was simulated.
 */
export const BOX_KINDS = ['house', 'wall', 'fence', 'tree', 'block'] as const;
export type BoxKind = (typeof BOX_KINDS)[number];
export type ObjectKind = BoxKind | 'model';

interface Placement {
  readonly x: number;
  readonly z: number;
  readonly yaw: number;
}

export interface BoxObject extends Placement {
  readonly kind: BoxKind;
  /** House: walls. Wall / fence: length (yard) or thickness (slice). Tree: trunk diameter. */
  readonly w: number;
  /** House: to the eaves (the roof is on top). Tree: whole tree. */
  readonly h: number;
  readonly d: number;
  /** Underside above the ground: blocks only (0 for every other kind). */
  readonly y: number;
  /** Which of the built-in looks: house colours, tree shape and sway. */
  readonly style: number;
}

/**
 * An imported model (yard only). The scene holds its placement; the geometry
 * lives in the page's model store (src/volume/models.ts) under `model`, a hash
 * of the file, and may be missing (a share link never carries it).
 */
export interface ModelObject extends Placement {
  readonly kind: 'model';
  readonly model: string;
  /** File name, to say which model is missing. */
  readonly name: string;
  readonly scale: number;
  /** Size (m) at scale 1. */
  readonly size: readonly [number, number, number];
  /** Parts of the file that block the wind, by index. */
  readonly solid: readonly number[];
}

export type SceneObject = BoxObject | ModelObject;
export type Scene = readonly SceneObject[];

/**
 * Objects a scene may hold. `MAX_SOLIDS` in common.wgsl (each slice object is
 * one solid id) and the size of every per-object table in the slice.
 */
export const MAX_OBJECTS = 64;
/** Trees a yard scene may hold (the renderer's tree tables, `MAX_TREES` in yard_common.wgsl). */
export const MAX_YARD_TREES = 16;
/** Imported models a yard scene may hold. */
export const MAX_MODELS = 4;
/** Parts of one model that can be told apart (solid or not). */
export const MAX_MODEL_PARTS = 200;
export const MODEL_SCALE = { min: 0.001, max: 1000 } as const;

export const KIND_LABEL: Readonly<Record<ObjectKind, string>> = {
  house: 'House', wall: 'Wall', fence: 'Fence', tree: 'Tree', block: 'Block', model: 'Model',
};

/** Sizes (m) an object may have; also the range of the panel's number fields. */
export const SIZE_LIMITS: Readonly<Record<BoxKind, Readonly<Record<'w' | 'h' | 'd', readonly [number, number]>>>> = {
  house: { w: [0.3, 12], h: [0.3, 6], d: [0.3, 12] },
  wall: { w: [0.05, 32], h: [0.1, 7], d: [0.05, 32] },
  // Boards: thinner than the finest cell, so they are always voxelized as a sheet.
  fence: { w: [0.02, 32], h: [0.1, 4], d: [0.02, 0.12] },
  tree: { w: [0.04, 1.5], h: [0.5, 7.5], d: [0.04, 1.5] },
  block: { w: [0.05, 32], h: [0.05, 7], d: [0.05, 32] },
};
/** Highest underside of a block. */
export const MAX_BASE = 7;
/** Number of looks per kind (`LAYOUT.houses` / `LAYOUT.trees`; 1: only one). */
export const STYLES: Readonly<Record<BoxKind, number>> = { house: 3, wall: 1, fence: 1, tree: 5, block: 1 };

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
/** Lengths are kept to a tenth of a millimetre: short in a link, far below any cell. */
export const roundLength = (v: number): number => Math.round(v * 1e4) / 1e4 + 0;
/** Degrees in [0, 360), to a tenth. */
export function roundYaw(v: number): number {
  const t = Math.round((((v % 360) + 360) % 360) * 10) / 10;
  return t >= 360 ? 0 : t + 0;
}

/** Farthest a centre may be from the origin: anything past it is a broken file. */
const MAX_POSITION = 200;

/** `o` with every value rounded and in range. Idempotent: a normalized object is its own fixed point. */
export function normalizeObject(o: SceneObject): SceneObject {
  const at = {
    x: roundLength(clamp(o.x, -MAX_POSITION, MAX_POSITION)),
    z: roundLength(clamp(o.z, -MAX_POSITION, MAX_POSITION)),
    yaw: roundYaw(o.yaw),
  };
  if (o.kind === 'model') {
    return {
      kind: 'model', ...at,
      model: o.model, name: o.name,
      scale: Number(clamp(o.scale, MODEL_SCALE.min, MODEL_SCALE.max).toPrecision(6)),
      size: o.size,
      solid: o.solid,
    };
  }
  const L = SIZE_LIMITS[o.kind];
  const size = (k: 'w' | 'h' | 'd') => roundLength(clamp(o[k], L[k][0], L[k][1]));
  const w = size('w');
  return {
    kind: o.kind, ...at,
    w,
    h: size('h'),
    // A trunk is round.
    d: o.kind === 'tree' ? w : size('d'),
    y: o.kind === 'block' ? roundLength(clamp(o.y, 0, MAX_BASE)) : 0,
    style: clamp(Math.round(o.style), 0, STYLES[o.kind] - 1),
  };
}

export function objectSize(o: SceneObject): { w: number; h: number; d: number } {
  if (o.kind !== 'model') return o;
  return { w: o.size[0] * o.scale, h: o.size[1] * o.scale, d: o.size[2] * o.scale };
}

/** Half extents along x and z of the turned footprint's bounding box. */
export function footprintHalf(o: SceneObject): [number, number] {
  const { w, d } = objectSize(o);
  const a = (o.yaw * Math.PI) / 180;
  // Exact at quarter turns, so a wall turned by 90° is as thin as it was.
  const quarter = o.yaw % 90 === 0;
  const c = quarter ? Math.abs(Math.round(Math.cos(a))) : Math.abs(Math.cos(a));
  const s = quarter ? Math.abs(Math.round(Math.sin(a))) : Math.abs(Math.sin(a));
  return [(c * w + s * d) / 2, (s * w + c * d) / 2];
}

/** "House 2": the object's kind and its number among those of its kind. */
export function objectName(scene: Scene, index: number): string {
  const o = scene[index];
  if (!o) return 'Nothing';
  const nth = scene.slice(0, index + 1).filter((p) => p.kind === o.kind).length;
  const label = `${KIND_LABEL[o.kind]} ${nth}`;
  return o.kind === 'model' ? `${label} (${o.name})` : label;
}

// --- Untrusted JSON ---------------------------------------------------------------

export interface ParsedScene {
  /** null: the built-in layout. */
  scene: Scene | null;
  /** What was dropped or changed, for the user. */
  notes: string[];
}

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);
const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const isBoxKind = (v: unknown): v is BoxKind => (BOX_KINDS as readonly unknown[]).includes(v);

/** A file name for display: no control characters, not too long. */
export function cleanName(v: unknown): string {
  // eslint-disable-next-line no-control-regex
  const s = typeof v === 'string' ? v.replace(/[\u0000-\u001f\u007f\u202a-\u202e\u2066-\u2069]/g, '').trim().slice(0, 80) : '';
  return s || 'model.glb';
}

/** A model's id: what src/volume/models.ts `modelId` makes. */
export const isModelId = (v: unknown): v is string => typeof v === 'string' && /^[0-9a-z]{1,12}-[0-9a-f]{16}$/.test(v);

function parseObject(raw: unknown): SceneObject | null {
  if (!isRecord(raw)) return null;
  const { x, z = 0, yaw = 0 } = raw;
  if (!finite(x) || !finite(z) || !finite(yaw)) return null;
  if (raw.kind === 'model') {
    const { size, solid, scale } = raw;
    if (!isModelId(raw.model) || !finite(scale) || !Array.isArray(size) || size.length !== 3) return null;
    if (!size.every((s) => finite(s) && s >= 0 && s <= 1e6)) return null;
    const parts = Array.isArray(solid)
      ? [...new Set(solid.filter((i): i is number => Number.isInteger(i) && i >= 0 && i < MAX_MODEL_PARTS))].sort((a, b) => a - b)
      : [];
    return normalizeObject({
      kind: 'model', x, z, yaw, model: raw.model, name: cleanName(raw.name), scale,
      size: size as unknown as [number, number, number], solid: parts,
    });
  }
  if (!isBoxKind(raw.kind)) return null;
  const { w, h, d = 1, y = 0, style = 0 } = raw;
  if (!finite(w) || !finite(h) || !finite(d) || !finite(y) || !finite(style)) return null;
  return normalizeObject({ kind: raw.kind, x, z, yaw, w, h, d, y, style });
}

/**
 * The `scene` of a saved state or link. Absent (links made before scenes) or
 * null is the built-in layout; an entry that is not an object of the scene is
 * dropped with a note, never guessed at.
 */
export function parseScene(raw: unknown, app: 'slice' | 'yard'): ParsedScene {
  const notes: string[] = [];
  if (raw === undefined || raw === null) return { scene: null, notes };
  if (!Array.isArray(raw)) return { scene: null, notes: ['The saved scene is not a list: the default scene was loaded.'] };
  const out: SceneObject[] = [];
  const count = { bad: 0, over: 0 };
  let trees = 0;
  let models = 0;
  for (const item of raw as unknown[]) {
    if (out.length >= MAX_OBJECTS) {
      count.over++;
      continue;
    }
    const o = parseObject(item);
    if (!o || (o.kind === 'model' && app === 'slice')) {
      count.bad++;
      continue;
    }
    if (app === 'yard' && o.kind === 'tree' && ++trees > MAX_YARD_TREES) {
      count.over++;
      continue;
    }
    if (o.kind === 'model' && ++models > MAX_MODELS) {
      count.over++;
      continue;
    }
    out.push(o);
  }
  if (count.bad) notes.push(`${count.bad} scene object(s) could not be read and were left out.`);
  if (count.over) notes.push(`${count.over} scene object(s) over the limit were left out.`);
  return { scene: out, notes };
}

const keys = new WeakMap<Scene, string>();

/** A string that is equal for equal scenes (cached per list: lists are immutable). */
export function sceneKey(scene: Scene | null): string {
  if (!scene) return '';
  let key = keys.get(scene);
  if (key === undefined) {
    key = JSON.stringify(scene);
    keys.set(scene, key);
  }
  return key;
}

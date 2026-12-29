/**
 * Minimal glTF 2.0 reader: what the yard needs and nothing else.
 *
 * Reads `.glb` (binary container) and `.gltf` (JSON with `data:` or relative
 * buffer URIs), walks the default scene's node tree, and returns every mesh
 * primitive as world-space triangles (positions, normals, indices) with its
 * material's base colour and roughness, plus every node's world matrix and
 * `extras`. Supported: TRIANGLES primitives (mode 4, the default), FLOAT
 * positions / normals with or without `byteStride`, UNSIGNED_BYTE / SHORT / INT
 * indices, `matrix` or TRS nodes, and KHR_mesh_quantization. Not supported
 * (rejected or skipped with a reason): sparse accessors, other primitive modes,
 * compressed meshes, textures, skins, morph targets, animation. No dependency:
 * the format is small enough to read here.
 *
 * A file the user drops on the page is untrusted ({@link parseGltfFile}): every
 * index, offset and count is checked before it is used, the work is bounded by
 * {@link GltfLimits}, nothing is ever fetched, and whatever is wrong with it
 * is a {@link GltfError} that says so.
 */

export class GltfError extends Error {
  constructor(message: string) {
    super(`glTF: ${message}`);
    this.name = 'GltfError';
  }
}

/** What a file may ask for; past any of these it is refused. */
export interface GltfLimits {
  /** Nodes in the scene. */
  nodes: number;
  /** Nodes with a mesh. */
  parts: number;
  /** Triangles and vertices drawn (a mesh used by two nodes counts twice). */
  triangles: number;
  vertices: number;
}
/** For files served with the app: only a guard against a damaged one. */
const OWN_FILES: GltfLimits = { nodes: 100_000, parts: 10_000, triangles: 5_000_000, vertices: 10_000_000 };

/** Column-major 4×4 (glTF and WGSL layout). */
export type Mat4 = Float64Array;

export interface GltfPrimitive {
  /** World-space positions, xyz per vertex. */
  positions: Float32Array;
  /** World-space unit normals, xyz per vertex (computed when the file has none). */
  normals: Float32Array;
  /** Triangle list, counter-clockwise seen from outside (re-wound under a mirroring transform). */
  indices: Uint32Array;
  /** Material base colour (linear RGBA) and roughness. */
  color: [number, number, number, number];
  roughness: number;
  materialName: string;
}

export interface GltfNodeInfo {
  index: number;
  name: string;
  /** World matrix in the default scene. */
  world: Mat4;
  /** World-space translation (the matrix's last column). */
  position: [number, number, number];
  extras: unknown;
  /** Primitives of this node's mesh in world space; empty for a node without a mesh. */
  primitives: GltfPrimitive[];
}

export interface GltfScene {
  /** Every node reachable from the default scene, depth first, parents before children. */
  nodes: GltfNodeInfo[];
  /** Messages about content that was skipped (unsupported modes). */
  warnings: string[];
}

// --- JSON shape (only the fields read here) -------------------------------------

interface JAccessor {
  bufferView?: number; byteOffset?: number; componentType: number; count: number; type: string;
  normalized?: boolean; sparse?: unknown;
}
interface JBufferView { buffer: number; byteOffset?: number; byteLength: number; byteStride?: number }
interface JPrimitive { attributes: Record<string, number>; indices?: number; material?: number; mode?: number }
interface JMesh { name?: string; primitives: JPrimitive[] }
interface JNode {
  name?: string; mesh?: number; children?: number[]; matrix?: number[];
  translation?: number[]; rotation?: number[]; scale?: number[]; extras?: unknown;
}
interface JMaterial {
  name?: string;
  pbrMetallicRoughness?: { baseColorFactor?: number[]; roughnessFactor?: number };
}
export interface GltfJson {
  asset: { version: string };
  scene?: number;
  scenes?: { nodes?: number[] }[];
  nodes?: JNode[];
  meshes?: JMesh[];
  materials?: JMaterial[];
  accessors?: JAccessor[];
  bufferViews?: JBufferView[];
  buffers?: { uri?: string; byteLength: number }[];
  textures?: unknown[];
  skins?: unknown[];
  animations?: unknown[];
  extensionsUsed?: string[];
  extensionsRequired?: string[];
}

const GLB_MAGIC = 0x46546c67; // 'glTF'
const CHUNK_JSON = 0x4e4f534a; // 'JSON'
const CHUNK_BIN = 0x004e4942; // 'BIN\0'

const COMPONENT_BYTES: Record<number, number> = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 };
const TYPE_SIZE: Record<string, number> = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };

// --- Checks ----------------------------------------------------------------------------
// The types above are what a valid file has. An imported one is only trusted to
// be JSON: whatever is read from it goes through these first.

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);

/** Lists {@link objects} has been through: a file may refer to a long one from every primitive. */
const checkedLists = new WeakSet<object>();

/** An array of objects at the top level (absent: empty). */
function objects<T>(v: T[] | undefined, what: string): T[] {
  if (v === undefined) return [];
  if (typeof v === 'object' && v !== null && checkedLists.has(v)) return v;
  if (!Array.isArray(v) || !v.every(isRecord)) throw new GltfError(`"${what}" is not a list of objects`);
  checkedLists.add(v);
  return v;
}

/** A whole number ≥ 0 (absent: `fallback`). */
function whole(v: number | undefined, what: string, fallback?: number): number {
  const n: unknown = v ?? fallback;
  if (typeof n !== 'number' || !Number.isSafeInteger(n) || n < 0) throw new GltfError(`${what} is not a whole number`);
  return n;
}

/** Finite numbers, `length` of them. */
function numbers(v: unknown, length: number, what: string): number[] {
  if (!Array.isArray(v) || v.length !== length || !v.every((x) => typeof x === 'number' && Number.isFinite(x))) {
    throw new GltfError(`${what} must have ${length} elements, all numbers`);
  }
  return v as number[];
}

const label = (v: unknown, fallback: string): string => (typeof v === 'string' && v ? v.slice(0, 80) : fallback);

function parseJson(bytes: Uint8Array): GltfJson {
  let json: unknown;
  try {
    json = JSON.parse(new TextDecoder().decode(bytes));
  } catch {
    throw new GltfError('the JSON part cannot be read (damaged file?)');
  }
  if (!isRecord(json)) throw new GltfError('the JSON part is not an object');
  return json as unknown as GltfJson;
}

/** Required extensions that change nothing read here (looks, textures, lights) or that are read. */
const HARMLESS_EXTENSION = /^(KHR_mesh_quantization$|KHR_materials_|KHR_texture_|EXT_texture_|MSFT_texture_|KHR_lights_|KHR_xmp)/;

/** Split a GLB container into its JSON and (optional) binary chunk. */
export function readGlb(data: ArrayBuffer): { json: GltfJson; bin: ArrayBuffer | null } {
  const dv = new DataView(data);
  if (data.byteLength < 20 || dv.getUint32(0, true) !== GLB_MAGIC) throw new GltfError('not a GLB file (bad magic)');
  const version = dv.getUint32(4, true);
  if (version !== 2) throw new GltfError(`GLB version ${version}; only 2 is supported`);
  const length = dv.getUint32(8, true);
  if (length > data.byteLength) throw new GltfError('GLB length exceeds the data');
  let json: GltfJson | null = null;
  let bin: ArrayBuffer | null = null;
  for (let off = 12; off + 8 <= length;) {
    const len = dv.getUint32(off, true);
    const type = dv.getUint32(off + 4, true);
    const start = off + 8;
    if (start + len > length) throw new GltfError('GLB chunk runs past the end');
    if (type === CHUNK_JSON) json = parseJson(new Uint8Array(data, start, len));
    else if (type === CHUNK_BIN && !bin) bin = data.slice(start, start + len);
    off = start + len + ((4 - (len % 4)) % 4);
  }
  if (!json) throw new GltfError('GLB has no JSON chunk');
  return { json, bin };
}

/** Decode a base64 `data:` URI. */
function decodeDataUri(uri: string): ArrayBuffer {
  const comma = uri.indexOf(',');
  if (comma < 0 || !uri.slice(0, comma).endsWith(';base64')) throw new GltfError('only base64 data: URIs are supported');
  let text: string;
  try {
    text = atob(uri.slice(comma + 1));
  } catch {
    throw new GltfError('a data: URI is not valid base64');
  }
  return Uint8Array.from(text, (c) => c.charCodeAt(0)).buffer;
}

/**
 * Load a `.glb` or `.gltf` from a URL. Relative buffer URIs are resolved
 * against `url` and fetched with `fetchFn`.
 */
export async function loadGltf(url: string, fetchFn: typeof fetch = fetch): Promise<GltfScene> {
  const res = await fetchFn(url);
  if (!res.ok) throw new GltfError(`${url}: HTTP ${res.status}`);
  const data = await res.arrayBuffer();
  if (data.byteLength >= 4 && new DataView(data).getUint32(0, true) === GLB_MAGIC) {
    const { json, bin } = readGlb(data);
    return parseGltf(json, await resolveBuffers(json, bin, url, fetchFn));
  }
  const json = parseJson(new Uint8Array(data));
  return parseGltf(json, await resolveBuffers(json, null, url, fetchFn));
}

async function resolveBuffers(json: GltfJson, bin: ArrayBuffer | null, base: string, fetchFn: typeof fetch): Promise<ArrayBuffer[]> {
  return Promise.all(objects(json.buffers, 'buffers').map(async (b, i) => {
    if (b.uri === undefined) {
      if (i !== 0 || !bin) throw new GltfError(`buffer ${i} has no uri and there is no GLB binary chunk`);
      return bin;
    }
    if (b.uri.startsWith('data:')) return decodeDataUri(b.uri);
    const page = (globalThis as { location?: { href: string } }).location?.href ?? 'http://localhost/';
    const res = await fetchFn(new URL(b.uri, new URL(base, page)).href);
    if (!res.ok) throw new GltfError(`buffer ${b.uri}: HTTP ${res.status}`);
    return res.arrayBuffer();
  }));
}

/** Buffers that are in the file itself: a reference to any other is refused, never followed. */
function embeddedBuffers(json: GltfJson, bin: ArrayBuffer | null): ArrayBuffer[] {
  return objects(json.buffers, 'buffers').map((b, i) => {
    if (b.uri === undefined) {
      if (i !== 0 || !bin) throw new GltfError(`buffer ${i} has no uri and there is no GLB binary chunk`);
      return bin;
    }
    if (typeof b.uri === 'string' && b.uri.startsWith('data:')) return decodeDataUri(b.uri);
    throw new GltfError(`buffer ${i} references an external file (${label(b.uri, '?')}): export the model as one .glb file`);
  });
}

/** Parse a GLB held in memory (embedded or `data:` buffers only). */
export function parseGlb(data: ArrayBuffer, limits: GltfLimits = OWN_FILES): GltfScene {
  const { json, bin } = readGlb(data);
  return parseGltf(json, embeddedBuffers(json, bin), limits);
}

/** Parse a file from the user, `.glb` or self-contained `.gltf`, within `limits`. Throws only {@link GltfError}. */
export function parseGltfFile(data: ArrayBuffer, limits: GltfLimits): GltfScene {
  try {
    if (data.byteLength >= 4 && new DataView(data).getUint32(0, true) === GLB_MAGIC) return parseGlb(data, limits);
    // JSON starts with "{", after a byte-order mark and spaces at most.
    const head = new TextDecoder().decode(new Uint8Array(data, 0, Math.min(64, data.byteLength))).trimStart();
    if (!head.startsWith('{')) throw new GltfError('not a .glb or .gltf file');
    const json = parseJson(new Uint8Array(data));
    return parseGltf(json, embeddedBuffers(json, null), limits);
  } catch (e) {
    if (e instanceof GltfError) throw e;
    // Malformed in a way no check above names.
    throw new GltfError(`the file cannot be read (${e instanceof Error ? e.message : String(e)})`);
  }
}

// --- Matrices ---------------------------------------------------------------------

export function identity(): Mat4 {
  const m = new Float64Array(16);
  m[0] = m[5] = m[10] = m[15] = 1;
  return m;
}

export function mat4Mul(a: Mat4, b: Mat4): Mat4 {
  const o = new Float64Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + r]! * b[c * 4 + k]!;
      o[c * 4 + r] = s;
    }
  }
  return o;
}

/** T · R · S from glTF `translation`, `rotation` (unit quaternion xyzw) and `scale`. */
export function trs(t: readonly number[] = [0, 0, 0], q: readonly number[] = [0, 0, 0, 1], s: readonly number[] = [1, 1, 1]): Mat4 {
  const [x, y, z, w] = [q[0] ?? 0, q[1] ?? 0, q[2] ?? 0, q[3] ?? 1];
  const [sx, sy, sz] = [s[0] ?? 1, s[1] ?? 1, s[2] ?? 1];
  const m = new Float64Array(16);
  m[0] = (1 - 2 * (y * y + z * z)) * sx;
  m[1] = 2 * (x * y + z * w) * sx;
  m[2] = 2 * (x * z - y * w) * sx;
  m[4] = 2 * (x * y - z * w) * sy;
  m[5] = (1 - 2 * (x * x + z * z)) * sy;
  m[6] = 2 * (y * z + x * w) * sy;
  m[8] = 2 * (x * z + y * w) * sz;
  m[9] = 2 * (y * z - x * w) * sz;
  m[10] = (1 - 2 * (x * x + y * y)) * sz;
  m[12] = t[0] ?? 0;
  m[13] = t[1] ?? 0;
  m[14] = t[2] ?? 0;
  m[15] = 1;
  return m;
}

/** Inverse-transpose of the upper 3×3 (normal matrix) and its determinant sign. */
function normalMatrix(m: Mat4): { n: number[]; det: number } {
  const a = m[0]!, b = m[4]!, c = m[8]!;
  const d = m[1]!, e = m[5]!, f = m[9]!;
  const g = m[2]!, h = m[6]!, i = m[10]!;
  const det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  const s = det !== 0 ? 1 / det : 0;
  // Cofactor matrix / det = inverse transpose; stored row-major r0, r1, r2.
  const n = [
    (e * i - f * h) * s, -(d * i - f * g) * s, (d * h - e * g) * s,
    -(b * i - c * h) * s, (a * i - c * g) * s, -(a * h - b * g) * s,
    (b * f - c * e) * s, -(a * f - c * d) * s, (a * e - b * d) * s,
  ];
  return { n, det };
}

// --- Parsing ------------------------------------------------------------------------

/** Divisors of normalized integer components (glTF 2.0, KHR_mesh_quantization). */
const NORMALIZED: Record<number, number> = { 5120: 127, 5121: 255, 5122: 32767, 5123: 65535 };

/** Read accessor `index` as float components (`size` per element), at most `max` elements. */
function readAccessor(
  json: GltfJson, buffers: ArrayBuffer[], index: number, max: number,
): { data: Float64Array; size: number; count: number; componentType: number } {
  const acc = objects(json.accessors, 'accessors')[index];
  if (!acc) throw new GltfError(`accessor ${index} does not exist`);
  if (acc.sparse) throw new GltfError(`accessor ${index} is sparse; sparse accessors are not supported`);
  const size = TYPE_SIZE[acc.type];
  const bytes = COMPONENT_BYTES[acc.componentType];
  if (!size || !bytes) throw new GltfError(`accessor ${index} has an unsupported type ${acc.type}/${acc.componentType}`);
  const count = whole(acc.count, `accessor ${index}: count`);
  // Before anything is allocated for it.
  if (count > max) throw new GltfError(`accessor ${index} has ${count.toLocaleString('en')} elements; at most ${max.toLocaleString('en')} are read`);
  const { componentType } = acc;
  const out = (n: number) => new Float64Array(n * size);
  if (acc.bufferView === undefined) return { data: out(count), size, count, componentType }; // all zeros per spec
  const view = objects(json.bufferViews, 'bufferViews')[acc.bufferView];
  if (!view) throw new GltfError(`bufferView ${acc.bufferView} does not exist`);
  const buf = buffers[view.buffer];
  if (!buf) throw new GltfError(`buffer ${view.buffer} does not exist`);
  const where = `bufferView ${acc.bufferView}`;
  const stride = whole(view.byteStride, `${where}: byteStride`, size * bytes);
  if (stride < size * bytes) throw new GltfError(`${where}: byteStride ${stride} is smaller than an element`);
  const start = whole(view.byteOffset, `${where}: byteOffset`, 0);
  const length = whole(view.byteLength, `${where}: byteLength`);
  const base = start + whole(acc.byteOffset, `accessor ${index}: byteOffset`, 0);
  const last = base + (count - 1) * stride + size * bytes;
  if (count > 0 && (last > start + length || last > buf.byteLength)) {
    throw new GltfError(`accessor ${index} reads past the end of its bufferView`);
  }
  const dv = new DataView(buf);
  const read = (o: number): number => {
    switch (componentType) {
      case 5126: return dv.getFloat32(o, true);
      case 5125: return dv.getUint32(o, true);
      case 5123: return dv.getUint16(o, true);
      case 5122: return dv.getInt16(o, true);
      case 5121: return dv.getUint8(o);
      default: return dv.getInt8(o);
    }
  };
  const div = acc.normalized ? NORMALIZED[componentType] : undefined;
  const data = out(count);
  for (let e = 0; e < count; e++) {
    for (let c = 0; c < size; c++) {
      const v = read(base + e * stride + c * bytes);
      data[e * size + c] = div === undefined ? v : Math.max(-1, v / div);
    }
  }
  return { data, size, count, componentType };
}

/** (x, y, z) at length 1; up where it has no direction: bad shading is all a bad normal does. */
function unitNormal(x: number, y: number, z: number): [number, number, number] {
  const l = Math.hypot(x, y, z);
  return l > 0 && Number.isFinite(l) ? [x / l, y / l, z / l] : [0, 1, 0];
}

/** What is left of the limits as the scene is read. */
interface Budget { triangles: number; vertices: number }

function readPrimitive(
  json: GltfJson, buffers: ArrayBuffer[], p: JPrimitive, world: Mat4, where: string, budget: Budget,
): GltfPrimitive {
  if (!isRecord(p.attributes)) throw new GltfError(`${where} has no attributes`);
  const posIndex = p.attributes.POSITION;
  if (posIndex === undefined) throw new GltfError(`${where} has no POSITION attribute`);
  const pos = readAccessor(json, buffers, posIndex, budget.vertices);
  if (pos.size !== 3) throw new GltfError(`${where}: POSITION must be VEC3`);
  const nv = pos.count;
  budget.vertices -= nv;
  let indices: Uint32Array;
  if (p.indices !== undefined) {
    const ix = readAccessor(json, buffers, p.indices, budget.triangles * 3 + 2);
    if (ix.size !== 1) throw new GltfError(`${where}: indices must be SCALAR`);
    if (![5121, 5123, 5125].includes(ix.componentType)) throw new GltfError(`${where}: indices must be unsigned integers`);
    indices = Uint32Array.from(ix.data);
  } else {
    indices = Uint32Array.from({ length: nv }, (_, i) => i);
  }
  if (indices.length % 3 !== 0) throw new GltfError(`${where}: index count ${indices.length} is not a multiple of 3`);
  budget.triangles -= indices.length / 3;
  if (budget.triangles < 0) throw new GltfError('the model has too many triangles');
  for (const i of indices) if (i >= nv) throw new GltfError(`${where}: index ${i} out of range (${nv} vertices)`);

  const positions = new Float32Array(nv * 3);
  for (let v = 0; v < nv; v++) {
    const x = pos.data[v * 3]!, y = pos.data[v * 3 + 1]!, z = pos.data[v * 3 + 2]!;
    for (let r = 0; r < 3; r++) {
      positions[v * 3 + r] = world[r]! * x + world[4 + r]! * y + world[8 + r]! * z + world[12 + r]!;
      if (!Number.isFinite(positions[v * 3 + r]!)) throw new GltfError(`${where}: vertex ${v} has no finite position`);
    }
  }
  const { n, det } = normalMatrix(world);
  if (det < 0) {
    // A mirroring transform turns counter-clockwise faces clockwise: re-wind them.
    for (let t = 0; t < indices.length; t += 3) {
      const b = indices[t + 1]!;
      indices[t + 1] = indices[t + 2]!;
      indices[t + 2] = b;
    }
  }
  const normals = new Float32Array(nv * 3);
  const nrmIndex = p.attributes.NORMAL;
  if (nrmIndex !== undefined) {
    const nrm = readAccessor(json, buffers, nrmIndex, nv);
    if (nrm.size !== 3 || nrm.count !== nv) throw new GltfError(`${where}: NORMAL must be VEC3 with one per vertex`);
    for (let v = 0; v < nv; v++) {
      const x = nrm.data[v * 3]!, y = nrm.data[v * 3 + 1]!, z = nrm.data[v * 3 + 2]!;
      const w = [n[0]! * x + n[1]! * y + n[2]! * z, n[3]! * x + n[4]! * y + n[5]! * z, n[6]! * x + n[7]! * y + n[8]! * z];
      normals.set(unitNormal(w[0]!, w[1]!, w[2]!), v * 3);
    }
  } else {
    // Area-weighted vertex normals from the (world-space, re-wound) faces.
    const acc = new Float64Array(nv * 3);
    for (let t = 0; t < indices.length; t += 3) {
      const [a, b, c] = [indices[t]!, indices[t + 1]!, indices[t + 2]!];
      const e1 = [0, 1, 2].map((k) => positions[b * 3 + k]! - positions[a * 3 + k]!);
      const e2 = [0, 1, 2].map((k) => positions[c * 3 + k]! - positions[a * 3 + k]!);
      const fn = [e1[1]! * e2[2]! - e1[2]! * e2[1]!, e1[2]! * e2[0]! - e1[0]! * e2[2]!, e1[0]! * e2[1]! - e1[1]! * e2[0]!];
      for (const v of [a, b, c]) for (let k = 0; k < 3; k++) acc[v * 3 + k]! += fn[k]!;
    }
    for (let v = 0; v < nv; v++) {
      normals.set(unitNormal(acc[v * 3]!, acc[v * 3 + 1]!, acc[v * 3 + 2]!), v * 3);
    }
  }

  const mat = p.material !== undefined ? objects(json.materials, 'materials')[p.material] : undefined;
  if (p.material !== undefined && !mat) throw new GltfError(`${where}: material ${p.material} does not exist`);
  const pbr = isRecord(mat?.pbrMetallicRoughness) ? mat.pbrMetallicRoughness : undefined;
  const bc: unknown = pbr?.baseColorFactor;
  const unit = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : 1);
  const channel = (i: number) => unit(Array.isArray(bc) ? (bc as unknown[])[i] : undefined);
  return {
    positions,
    normals,
    indices,
    color: [channel(0), channel(1), channel(2), channel(3)],
    roughness: unit(pbr?.roughnessFactor),
    materialName: label(mat?.name, ''),
  };
}

/** Warnings listed one by one; the rest are only counted. */
const MAX_WARNINGS = 12;

/** Walk the default scene (or scene 0) and return its nodes in world space, within `limits`. */
export function parseGltf(json: GltfJson, buffers: ArrayBuffer[], limits: GltfLimits = OWN_FILES): GltfScene {
  const version: unknown = isRecord(json.asset) ? json.asset.version : undefined;
  if (typeof version !== 'string' || !version.startsWith('2.')) throw new GltfError(`unsupported asset version ${label(version, 'undefined')}`);
  const required: unknown = json.extensionsRequired ?? [];
  for (const e of Array.isArray(required) ? (required as unknown[]) : []) {
    if (typeof e !== 'string' || !HARMLESS_EXTENSION.test(e)) {
      throw new GltfError(`the file needs the extension ${label(e, '?')}, which is not supported: export it without compression`);
    }
  }
  const jsonNodes = objects(json.nodes, 'nodes');
  const meshes = objects(json.meshes, 'meshes');
  const scenes = json.scenes === undefined ? undefined : objects(json.scenes, 'scenes');
  const roots = scenes ? scenes[whole(json.scene, 'scene', 0)]?.nodes ?? [] : jsonNodes.map((_, i) => i);
  if (!Array.isArray(roots)) throw new GltfError('the scene\'s nodes are not a list');

  const nodes: GltfNodeInfo[] = [];
  const found: string[] = [];
  if (json.textures?.length) found.push('textures are not drawn: every part has its material\'s plain colour');
  if (json.skins?.length || json.animations?.length) found.push('skins and animations are not read: the model stands as it was saved');
  const seen = new Set<number>();
  const budget: Budget = { triangles: limits.triangles, vertices: limits.vertices };
  let parts = 0;

  // Depth first, parents before children, without recursion: a chain of nodes may be long.
  const open: { index: number; parent: Mat4 }[] = [];
  const enter = (list: readonly number[], parent: Mat4) => {
    for (let i = list.length - 1; i >= 0; i--) open.push({ index: list[i]!, parent });
  };
  enter(roots, identity());
  for (let next = open.pop(); next; next = open.pop()) {
    const { index, parent } = next;
    const node = jsonNodes[index];
    if (!node) throw new GltfError(`node ${index} does not exist`);
    if (seen.has(index)) throw new GltfError(`node ${index} appears twice in the scene (cycle or shared child)`);
    seen.add(index);
    if (seen.size > limits.nodes) throw new GltfError(`the model has more than ${limits.nodes.toLocaleString('en')} nodes`);
    const at = `node ${index}`;
    const local = node.matrix
      ? Float64Array.from(numbers(node.matrix, 16, `${at}: matrix`))
      : trs(
        node.translation && numbers(node.translation, 3, `${at}: translation`),
        node.rotation && numbers(node.rotation, 4, `${at}: rotation`),
        node.scale && numbers(node.scale, 3, `${at}: scale`),
      );
    const world = mat4Mul(parent, local);
    if (!world.every(Number.isFinite)) throw new GltfError(`${at} is placed out of range`);
    const name = label(node.name, `node${index}`);
    const primitives: GltfPrimitive[] = [];
    if (node.mesh !== undefined) {
      const mesh = meshes[node.mesh];
      if (!mesh) throw new GltfError(`node ${name}: mesh ${node.mesh} does not exist`);
      if (++parts > limits.parts) throw new GltfError(`the model has more than ${limits.parts.toLocaleString('en')} parts (nodes with a mesh)`);
      objects(mesh.primitives, 'primitives').forEach((p, pi) => {
        const where = `mesh ${label(mesh.name, String(node.mesh))} primitive ${pi}`;
        if ((p.mode ?? 4) !== 4) {
          found.push(`${where}: mode ${p.mode} skipped (only TRIANGLES are read)`);
          return;
        }
        primitives.push(readPrimitive(json, buffers, p, world, where, budget));
      });
    }
    nodes.push({
      index, name, world, extras: node.extras,
      position: [world[12]!, world[13]!, world[14]!],
      primitives,
    });
    if (node.children !== undefined) {
      if (!Array.isArray(node.children)) throw new GltfError(`${at}: children is not a list`);
      enter(node.children, world);
    }
  }
  const warnings = found.slice(0, MAX_WARNINGS);
  if (found.length > MAX_WARNINGS) warnings.push(`…and ${found.length - MAX_WARNINGS} more`);
  return { nodes, warnings };
}

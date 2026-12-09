/**
 * Minimal glTF 2.0 reader: what the yard needs and nothing else.
 *
 * Reads `.glb` (binary container) and `.gltf` (JSON with `data:` or relative
 * buffer URIs), walks the default scene's node tree, and returns every mesh
 * primitive as world-space triangles (positions, normals, indices) with its
 * material's base colour and roughness, plus every node's world matrix and
 * `extras`. Supported: TRIANGLES primitives (mode 4, the default), FLOAT
 * positions / normals with or without `byteStride`, UNSIGNED_BYTE / SHORT / INT
 * indices, `matrix` or TRS nodes. Not supported (rejected or skipped with a
 * reason): sparse accessors, other primitive modes, textures, skins, morph
 * targets, animation. No dependency: the format is small enough to read here.
 */

export class GltfError extends Error {
  constructor(message: string) {
    super(`glTF: ${message}`);
    this.name = 'GltfError';
  }
}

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
}

const GLB_MAGIC = 0x46546c67; // 'glTF'
const CHUNK_JSON = 0x4e4f534a; // 'JSON'
const CHUNK_BIN = 0x004e4942; // 'BIN\0'

const COMPONENT_BYTES: Record<number, number> = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 };
const TYPE_SIZE: Record<string, number> = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };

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
    if (type === CHUNK_JSON) json = JSON.parse(new TextDecoder().decode(new Uint8Array(data, start, len))) as GltfJson;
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
  const bytes = Uint8Array.from(atob(uri.slice(comma + 1)), (c) => c.charCodeAt(0));
  return bytes.buffer;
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
  const json = JSON.parse(new TextDecoder().decode(data)) as GltfJson;
  return parseGltf(json, await resolveBuffers(json, null, url, fetchFn));
}

async function resolveBuffers(json: GltfJson, bin: ArrayBuffer | null, base: string, fetchFn: typeof fetch): Promise<ArrayBuffer[]> {
  return Promise.all((json.buffers ?? []).map(async (b, i) => {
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

/** Parse a GLB held in memory (embedded or `data:` buffers only). */
export function parseGlb(data: ArrayBuffer): GltfScene {
  const { json, bin } = readGlb(data);
  const buffers = (json.buffers ?? []).map((b, i) => {
    if (b.uri === undefined) {
      if (i !== 0 || !bin) throw new GltfError(`buffer ${i} has no uri and there is no GLB binary chunk`);
      return bin;
    }
    if (b.uri.startsWith('data:')) return decodeDataUri(b.uri);
    throw new GltfError(`buffer ${i} references an external file (${b.uri}); use loadGltf`);
  });
  return parseGltf(json, buffers);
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

/** Read accessor `index` as float components (`size` per element). */
function readAccessor(json: GltfJson, buffers: ArrayBuffer[], index: number): { data: Float64Array; size: number; count: number } {
  const acc = json.accessors?.[index];
  if (!acc) throw new GltfError(`accessor ${index} does not exist`);
  if (acc.sparse) throw new GltfError(`accessor ${index} is sparse; sparse accessors are not supported`);
  const size = TYPE_SIZE[acc.type];
  const bytes = COMPONENT_BYTES[acc.componentType];
  if (!size || !bytes) throw new GltfError(`accessor ${index} has an unsupported type ${acc.type}/${acc.componentType}`);
  const out = new Float64Array(acc.count * size);
  if (acc.bufferView === undefined) return { data: out, size, count: acc.count }; // all zeros per spec
  const view = json.bufferViews?.[acc.bufferView];
  if (!view) throw new GltfError(`bufferView ${acc.bufferView} does not exist`);
  const buf = buffers[view.buffer];
  if (!buf) throw new GltfError(`buffer ${view.buffer} does not exist`);
  const stride = view.byteStride ?? size * bytes;
  const base = (view.byteOffset ?? 0) + (acc.byteOffset ?? 0);
  const last = base + (acc.count - 1) * stride + size * bytes;
  if (acc.count > 0 && (last > (view.byteOffset ?? 0) + view.byteLength || last > buf.byteLength)) {
    throw new GltfError(`accessor ${index} reads past the end of its bufferView`);
  }
  const dv = new DataView(buf);
  const read = (o: number): number => {
    switch (acc.componentType) {
      case 5126: return dv.getFloat32(o, true);
      case 5125: return dv.getUint32(o, true);
      case 5123: return dv.getUint16(o, true);
      case 5122: return dv.getInt16(o, true);
      case 5121: return dv.getUint8(o);
      default: return dv.getInt8(o);
    }
  };
  for (let e = 0; e < acc.count; e++) {
    for (let c = 0; c < size; c++) out[e * size + c] = read(base + e * stride + c * bytes);
  }
  return { data: out, size, count: acc.count };
}

function readPrimitive(
  json: GltfJson, buffers: ArrayBuffer[], p: JPrimitive, world: Mat4, where: string,
): GltfPrimitive {
  const posIndex = p.attributes.POSITION;
  if (posIndex === undefined) throw new GltfError(`${where} has no POSITION attribute`);
  const pos = readAccessor(json, buffers, posIndex);
  if (pos.size !== 3) throw new GltfError(`${where}: POSITION must be VEC3`);
  const nv = pos.count;
  let indices: Uint32Array;
  if (p.indices !== undefined) {
    const ix = readAccessor(json, buffers, p.indices);
    if (ix.size !== 1) throw new GltfError(`${where}: indices must be SCALAR`);
    indices = Uint32Array.from(ix.data);
  } else {
    indices = Uint32Array.from({ length: nv }, (_, i) => i);
  }
  if (indices.length % 3 !== 0) throw new GltfError(`${where}: index count ${indices.length} is not a multiple of 3`);
  for (const i of indices) if (i >= nv) throw new GltfError(`${where}: index ${i} out of range (${nv} vertices)`);

  const positions = new Float32Array(nv * 3);
  for (let v = 0; v < nv; v++) {
    const x = pos.data[v * 3]!, y = pos.data[v * 3 + 1]!, z = pos.data[v * 3 + 2]!;
    for (let r = 0; r < 3; r++) {
      positions[v * 3 + r] = world[r]! * x + world[4 + r]! * y + world[8 + r]! * z + world[12 + r]!;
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
    const nrm = readAccessor(json, buffers, nrmIndex);
    if (nrm.size !== 3 || nrm.count !== nv) throw new GltfError(`${where}: NORMAL must be VEC3 with one per vertex`);
    for (let v = 0; v < nv; v++) {
      const x = nrm.data[v * 3]!, y = nrm.data[v * 3 + 1]!, z = nrm.data[v * 3 + 2]!;
      const w = [n[0]! * x + n[1]! * y + n[2]! * z, n[3]! * x + n[4]! * y + n[5]! * z, n[6]! * x + n[7]! * y + n[8]! * z];
      const l = Math.hypot(w[0]!, w[1]!, w[2]!) || 1;
      normals.set([w[0]! / l, w[1]! / l, w[2]! / l], v * 3);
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
      const l = Math.hypot(acc[v * 3]!, acc[v * 3 + 1]!, acc[v * 3 + 2]!) || 1;
      normals.set([acc[v * 3]! / l, acc[v * 3 + 1]! / l, acc[v * 3 + 2]! / l], v * 3);
    }
  }

  const mat = p.material !== undefined ? json.materials?.[p.material] : undefined;
  if (p.material !== undefined && !mat) throw new GltfError(`${where}: material ${p.material} does not exist`);
  const bc = mat?.pbrMetallicRoughness?.baseColorFactor ?? [1, 1, 1, 1];
  return {
    positions,
    normals,
    indices,
    color: [bc[0] ?? 1, bc[1] ?? 1, bc[2] ?? 1, bc[3] ?? 1],
    roughness: mat?.pbrMetallicRoughness?.roughnessFactor ?? 1,
    materialName: mat?.name ?? '',
  };
}

/** Walk the default scene (or scene 0) and return its nodes in world space. */
export function parseGltf(json: GltfJson, buffers: ArrayBuffer[]): GltfScene {
  if (!json.asset?.version?.startsWith('2.')) throw new GltfError(`unsupported asset version ${json.asset?.version}`);
  const sceneIndex = json.scene ?? 0;
  const roots = json.scenes?.[sceneIndex]?.nodes ?? (json.scenes ? [] : (json.nodes ?? []).map((_, i) => i));
  const nodes: GltfNodeInfo[] = [];
  const warnings: string[] = [];
  const seen = new Set<number>();

  const visit = (index: number, parent: Mat4): void => {
    const node = json.nodes?.[index];
    if (!node) throw new GltfError(`node ${index} does not exist`);
    if (seen.has(index)) throw new GltfError(`node ${index} appears twice in the scene (cycle or shared child)`);
    seen.add(index);
    let local: Mat4;
    if (node.matrix) {
      if (node.matrix.length !== 16) throw new GltfError(`node ${index}: matrix must have 16 elements`);
      local = Float64Array.from(node.matrix);
    } else {
      local = trs(node.translation, node.rotation, node.scale);
    }
    const world = mat4Mul(parent, local);
    const name = node.name ?? `node${index}`;
    const primitives: GltfPrimitive[] = [];
    if (node.mesh !== undefined) {
      const mesh = json.meshes?.[node.mesh];
      if (!mesh) throw new GltfError(`node ${name}: mesh ${node.mesh} does not exist`);
      mesh.primitives.forEach((p, pi) => {
        const where = `mesh ${mesh.name ?? node.mesh} primitive ${pi}`;
        if ((p.mode ?? 4) !== 4) {
          warnings.push(`${where}: mode ${p.mode} skipped (only TRIANGLES are read)`);
          return;
        }
        primitives.push(readPrimitive(json, buffers, p, world, where));
      });
    }
    nodes.push({
      index, name, world, extras: node.extras,
      position: [world[12]!, world[13]!, world[14]!],
      primitives,
    });
    for (const c of node.children ?? []) visit(c, world);
  };
  for (const r of roots) visit(r, identity());
  return { nodes, warnings };
}

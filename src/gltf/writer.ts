import type { GltfJson } from './gltf';

/**
 * Minimal GLB writer for the yard asset builder (`npm run build:yard`) and
 * the tests: indexed TRIANGLES with POSITION + NORMAL, base-colour materials,
 * a node tree with TRS and `extras`. The output is a valid glTF 2.0 binary any
 * editor opens (Blender, three.js editor, glTF viewers).
 */

export interface WriterMaterial {
  name: string;
  /** Linear RGBA. */
  baseColor: readonly [number, number, number, number];
  roughness?: number;
}

export interface WriterPrimitive {
  positions: readonly number[];
  normals?: readonly number[];
  indices: readonly number[];
  material: number;
}

export interface WriterMesh {
  name: string;
  primitives: readonly WriterPrimitive[];
}

export interface WriterNode {
  name: string;
  mesh?: number;
  translation?: readonly [number, number, number];
  rotation?: readonly [number, number, number, number];
  scale?: readonly [number, number, number];
  children?: readonly number[];
  extras?: unknown;
}

export interface WriterDocument {
  generator: string;
  materials: readonly WriterMaterial[];
  meshes: readonly WriterMesh[];
  nodes: readonly WriterNode[];
  /** Root nodes of the (single) scene. */
  roots: readonly number[];
}

const pad4 = (n: number) => (4 - (n % 4)) % 4;

/** Encode a document as GLB bytes (JSON chunk + one BIN chunk). */
export function writeGlb(doc: WriterDocument): Uint8Array<ArrayBuffer> {
  const chunks: Uint8Array[] = [];
  let binLength = 0;
  const bufferViews: NonNullable<GltfJson['bufferViews']> = [];
  const accessors: Record<string, unknown>[] = [];

  const addView = (bytes: Uint8Array, target: number): number => {
    const offset = binLength;
    chunks.push(bytes);
    binLength += bytes.byteLength;
    const p = pad4(bytes.byteLength);
    if (p) {
      chunks.push(new Uint8Array(p));
      binLength += p;
    }
    bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: bytes.byteLength, ...({ target } as object) });
    return bufferViews.length - 1;
  };
  const addVec3 = (values: readonly number[], withBounds: boolean): number => {
    const f = Float32Array.from(values);
    const view = addView(new Uint8Array(f.buffer), 34962);
    const acc: Record<string, unknown> = { bufferView: view, componentType: 5126, count: f.length / 3, type: 'VEC3' };
    if (withBounds) {
      const min = [Infinity, Infinity, Infinity];
      const max = [-Infinity, -Infinity, -Infinity];
      for (let i = 0; i < f.length; i++) {
        min[i % 3] = Math.min(min[i % 3]!, f[i]!);
        max[i % 3] = Math.max(max[i % 3]!, f[i]!);
      }
      acc.min = min;
      acc.max = max;
    }
    accessors.push(acc);
    return accessors.length - 1;
  };
  const addIndices = (values: readonly number[], vertexCount: number): number => {
    const wide = vertexCount > 65535;
    const arr = wide ? Uint32Array.from(values) : Uint16Array.from(values);
    const view = addView(new Uint8Array(arr.buffer), 34963);
    accessors.push({ bufferView: view, componentType: wide ? 5125 : 5123, count: arr.length, type: 'SCALAR' });
    return accessors.length - 1;
  };

  const meshes = doc.meshes.map((m) => ({
    name: m.name,
    primitives: m.primitives.map((p) => {
      if (p.positions.length % 3 || p.indices.length % 3) throw new Error(`mesh ${m.name}: bad array lengths`);
      const attributes: Record<string, number> = { POSITION: addVec3(p.positions, true) };
      if (p.normals) attributes.NORMAL = addVec3(p.normals, false);
      return { attributes, indices: addIndices(p.indices, p.positions.length / 3), material: p.material, mode: 4 };
    }),
  }));

  const json = {
    asset: { version: '2.0', generator: doc.generator },
    scene: 0,
    scenes: [{ nodes: [...doc.roots] }],
    nodes: doc.nodes.map((n) => ({
      name: n.name,
      ...(n.mesh !== undefined && { mesh: n.mesh }),
      ...(n.translation && { translation: [...n.translation] }),
      ...(n.rotation && { rotation: [...n.rotation] }),
      ...(n.scale && { scale: [...n.scale] }),
      ...(n.children?.length && { children: [...n.children] }),
      ...(n.extras !== undefined && { extras: n.extras }),
    })),
    meshes,
    materials: doc.materials.map((m) => ({
      name: m.name,
      pbrMetallicRoughness: { baseColorFactor: [...m.baseColor], metallicFactor: 0, roughnessFactor: m.roughness ?? 0.9 },
    })),
    accessors,
    bufferViews,
    buffers: [{ byteLength: binLength }],
  };

  const jsonBytes = new TextEncoder().encode(JSON.stringify(json));
  const jsonPad = pad4(jsonBytes.byteLength);
  const total = 12 + 8 + jsonBytes.byteLength + jsonPad + 8 + binLength;
  const out = new Uint8Array(total);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, 0x46546c67, true);
  dv.setUint32(4, 2, true);
  dv.setUint32(8, total, true);
  dv.setUint32(12, jsonBytes.byteLength + jsonPad, true);
  dv.setUint32(16, 0x4e4f534a, true);
  out.set(jsonBytes, 20);
  out.fill(0x20, 20 + jsonBytes.byteLength, 20 + jsonBytes.byteLength + jsonPad);
  let off = 20 + jsonBytes.byteLength + jsonPad;
  dv.setUint32(off, binLength, true);
  dv.setUint32(off + 4, 0x004e4942, true);
  off += 8;
  for (const c of chunks) {
    out.set(c, off);
    off += c.byteLength;
  }
  return out;
}

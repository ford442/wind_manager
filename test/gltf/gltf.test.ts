import { describe, expect, it, vi } from 'vitest';
import { GltfError, parseGlb, parseGltf, parseGltfFile, readGlb, trs, type GltfJson, type GltfLimits } from '../../src/gltf/gltf';
import { writeGlb, type WriterDocument } from '../../src/gltf/writer';
import { at } from '../helpers';

/** Unit cube centred on the origin, 6 quads, outward normals. */
function cube(): { positions: number[]; normals: number[]; indices: number[] } {
  const positions: number[] = [];
  const normals: number[] = [];
  const indices: number[] = [];
  const faces: [number[], number[][]][] = [
    [[1, 0, 0], [[0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5]]],
    [[-1, 0, 0], [[-0.5, -0.5, -0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, 0.5, -0.5]]],
    [[0, 1, 0], [[-0.5, 0.5, -0.5], [-0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, -0.5]]],
    [[0, -1, 0], [[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, -0.5, 0.5]]],
    [[0, 0, 1], [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]]],
    [[0, 0, -1], [[-0.5, -0.5, -0.5], [-0.5, 0.5, -0.5], [0.5, 0.5, -0.5], [0.5, -0.5, -0.5]]],
  ];
  for (const [n, quad] of faces) {
    const base = positions.length / 3;
    for (const p of quad) {
      positions.push(...p);
      normals.push(...n);
    }
    indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }
  return { positions, normals, indices };
}

const doc = (patch: Partial<WriterDocument> = {}): WriterDocument => ({
  generator: 'test',
  materials: [{ name: 'red', baseColor: [1, 0, 0, 1], roughness: 0.4 }],
  meshes: [{ name: 'cube', primitives: [{ ...cube(), material: 0 }] }],
  nodes: [{ name: 'box', mesh: 0, translation: [10, 2, 3], extras: { wind: { solid: 'volume' } } }],
  roots: [0],
  ...patch,
});

/** Signed volume of a closed triangle mesh (positive when wound outward). */
function signedVolume(pos: Float32Array, idx: Uint32Array): number {
  let v = 0;
  for (let t = 0; t < idx.length; t += 3) {
    const [a, b, c] = [idx[t]!, idx[t + 1]!, idx[t + 2]!].map((i) => [pos[i * 3]!, pos[i * 3 + 1]!, pos[i * 3 + 2]!]) as [number[], number[], number[]];
    v += (a[0]! * (b[1]! * c[2]! - b[2]! * c[1]!) - a[1]! * (b[0]! * c[2]! - b[2]! * c[0]!) + a[2]! * (b[0]! * c[1]! - b[1]! * c[0]!)) / 6;
  }
  return v;
}

describe('GLB writer → reader', () => {
  it('round-trips a node with a mesh, material and extras', () => {
    const scene = parseGlb(writeGlb(doc()).buffer);
    expect(scene.nodes).toHaveLength(1);
    const n = at(scene.nodes, 0);
    expect(n.name).toBe('box');
    expect(n.extras).toEqual({ wind: { solid: 'volume' } });
    expect(n.position).toEqual([10, 2, 3]);
    const p = at(n.primitives, 0);
    expect(p.indices.length).toBe(36);
    expect(p.color).toEqual([1, 0, 0, 1]);
    expect(p.roughness).toBeCloseTo(0.4, 6);
    expect(p.materialName).toBe('red');
    // Positions are in world space.
    const xs = Array.from(p.positions).filter((_, i) => i % 3 === 0);
    expect(Math.min(...xs)).toBeCloseTo(9.5, 6);
    expect(Math.max(...xs)).toBeCloseTo(10.5, 6);
    expect(signedVolume(p.positions, p.indices)).toBeCloseTo(1, 6);
  });

  it('pads both chunks to four bytes and records the total length', () => {
    const bytes = writeGlb(doc());
    const dv = new DataView(bytes.buffer);
    expect(dv.getUint32(8, true)).toBe(bytes.byteLength);
    expect(dv.getUint32(12, true) % 4).toBe(0);
    const { json, bin } = readGlb(bytes.buffer);
    expect(json.asset.version).toBe('2.0');
    expect(bin?.byteLength).toBe(json.buffers?.[0]?.byteLength);
  });

  it('composes parent and child transforms (T · R · S)', () => {
    const q = [0, Math.sin(Math.PI / 4), 0, Math.cos(Math.PI / 4)] as const; // 90° about +y
    const scene = parseGlb(writeGlb(doc({
      nodes: [
        { name: 'parent', translation: [5, 0, 0], rotation: q, children: [1] },
        { name: 'child', mesh: 0, translation: [1, 0, 0], scale: [2, 2, 2] },
      ],
    })).buffer);
    const child = scene.nodes.find((n) => n.name === 'child')!;
    // +x rotated 90° about +y is -z: the child sits at (5, 0, -1).
    expect(child.position[0]).toBeCloseTo(5, 6);
    expect(child.position[2]).toBeCloseTo(-1, 6);
    const p = at(child.primitives, 0);
    expect(signedVolume(p.positions, p.indices)).toBeCloseTo(8, 5);
    // Normals stay unit length and rotate with the node.
    expect(Math.hypot(at(p.normals, 0), at(p.normals, 1), at(p.normals, 2))).toBeCloseTo(1, 6);
    expect(at(p.normals, 2)).toBeCloseTo(-1, 6); // the +x face now faces -z
  });

  it('re-winds triangles under a mirroring transform', () => {
    const scene = parseGlb(writeGlb(doc({ nodes: [{ name: 'm', mesh: 0, scale: [-1, 1, 1] }] })).buffer);
    const p = at(at(scene.nodes, 0).primitives, 0);
    expect(signedVolume(p.positions, p.indices)).toBeCloseTo(1, 6);
    // The +x face's normal is now -x.
    expect(at(p.normals, 0)).toBeCloseTo(-1, 6);
  });

  it('computes area-weighted normals when the file has none', () => {
    const { positions, indices } = cube();
    const scene = parseGlb(writeGlb(doc({ meshes: [{ name: 'c', primitives: [{ positions, indices, material: 0 }] }] })).buffer);
    const p = at(at(scene.nodes, 0).primitives, 0);
    // Shared corners are not shared here (each face has its own vertices): flat normals.
    expect([at(p.normals, 0), at(p.normals, 1), at(p.normals, 2)].map((v) => Math.round(v))).toEqual([1, 0, 0]);
  });
});

describe('.gltf JSON', () => {
  it('reads data: URI buffers, matrices, and skips non-triangle primitives', () => {
    const pos = new Float32Array([0, 0, 0, 1, 0, 0, 0, 0, 1]);
    const b64 = btoa(String.fromCharCode(...new Uint8Array(pos.buffer)));
    const json: GltfJson = {
      asset: { version: '2.0' },
      scenes: [{ nodes: [0] }],
      nodes: [{ name: 'tri', mesh: 0, matrix: Array.from(trs([0, 1, 0])) }],
      meshes: [{ primitives: [{ attributes: { POSITION: 0 } }, { attributes: { POSITION: 0 }, mode: 1 }] }],
      accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' }],
      bufferViews: [{ buffer: 0, byteLength: 36 }],
      buffers: [{ uri: `data:application/octet-stream;base64,${b64}`, byteLength: 36 }],
    };
    const scene = parseGltf(json, [pos.buffer]);
    const p = at(at(scene.nodes, 0).primitives, 0);
    expect(Array.from(p.indices)).toEqual([0, 1, 2]);
    expect(at(p.positions, 1)).toBe(1);
    expect(scene.warnings[0]).toMatch(/mode 1 skipped/);
    // Counter-clockwise seen from +y? (0,0,0) → (1,0,0) → (0,0,1) faces -y.
    expect(at(p.normals, 1)).toBeCloseTo(-1, 6);
  });

  it('honours byteStride (interleaved attributes)', () => {
    const inter = new Float32Array([0, 0, 0, 9, 1, 0, 0, 9, 0, 1, 0, 9]);
    const json: GltfJson = {
      asset: { version: '2.0' },
      nodes: [{ mesh: 0 }],
      meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }],
      accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' }],
      bufferViews: [{ buffer: 0, byteLength: 48, byteStride: 16 }],
      buffers: [{ byteLength: 48 }],
    };
    const p = at(at(parseGltf(json, [inter.buffer]).nodes, 0).primitives, 0);
    expect(Array.from(p.positions)).toEqual([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  });

  it('rejects what it cannot read, with a reason', () => {
    expect(() => readGlb(new ArrayBuffer(24))).toThrow(GltfError);
    expect(() => parseGltf({ asset: { version: '1.0' } }, [])).toThrow(/version/);
    const json: GltfJson = {
      asset: { version: '2.0' },
      nodes: [{ mesh: 0 }],
      meshes: [{ primitives: [{ attributes: { POSITION: 0 }, indices: 1 }] }],
      accessors: [
        { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' },
        { bufferView: 0, componentType: 5125, count: 3, type: 'SCALAR', byteOffset: 0 },
      ],
      bufferViews: [{ buffer: 0, byteLength: 36 }],
      buffers: [{ byteLength: 36 }],
    };
    // Index values read from float bits are huge: out of range.
    expect(() => parseGltf(json, [new Float32Array(9).fill(1).buffer])).toThrow(/out of range/);
    json.accessors![0]!.sparse = {};
    expect(() => parseGltf(json, [new ArrayBuffer(36)])).toThrow(/sparse/);
  });
});

describe('files from the user', () => {
  const limits: GltfLimits = { nodes: 10, parts: 3, triangles: 100, vertices: 300 };
  /** One triangle in a self-contained .gltf, with `patch` over it. */
  const file = (patch: Partial<Record<keyof GltfJson, unknown>> = {}): ArrayBuffer => {
    const pos = new Float32Array([0, 0, 0, 1, 0, 0, 0, 0, 1]);
    return new TextEncoder().encode(JSON.stringify({
      asset: { version: '2.0' },
      scenes: [{ nodes: [0] }],
      nodes: [{ name: 'tri', mesh: 0 }],
      meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }],
      accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' }],
      bufferViews: [{ buffer: 0, byteLength: 36 }],
      buffers: [{ uri: `data:application/octet-stream;base64,${btoa(String.fromCharCode(...new Uint8Array(pos.buffer)))}`, byteLength: 36 }],
      ...patch,
    })).buffer;
  };
  const refuse = (patch: Partial<Record<keyof GltfJson, unknown>>, why: RegExp) => {
    expect(() => parseGltfFile(file(patch), limits)).toThrow(GltfError);
    expect(() => parseGltfFile(file(patch), limits)).toThrow(why);
  };
  const acc = { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' };

  it('reads a .glb and a self-contained .gltf', () => {
    expect(parseGltfFile(file(), limits).nodes[0]?.primitives[0]?.indices).toHaveLength(3);
    expect(parseGltfFile(writeGlb(doc()).buffer, limits).nodes).toHaveLength(1);
  });

  it('never fetches what a file points to', () => {
    const fetched = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('no'));
    for (const uri of ['mesh.bin', 'https://example.com/mesh.bin', '//example.com/x', 'file:///etc/passwd', 'data:text/plain,abc']) {
      refuse({ buffers: [{ uri, byteLength: 36 }] }, /references an external file|only base64/);
    }
    expect(fetched).not.toHaveBeenCalled();
    fetched.mockRestore();
  });

  it('checks every index, offset and count before it uses it', () => {
    refuse({ accessors: [{ ...acc, count: 4 }] }, /reads past the end/);
    refuse({ accessors: [{ ...acc, byteOffset: 4 }] }, /reads past the end/);
    refuse({ accessors: [{ ...acc, count: -3 }] }, /not a whole number/);
    refuse({ accessors: [{ ...acc, count: 2 ** 40 }] }, /at most 300 are read/);
    refuse({ bufferViews: [{ buffer: 0, byteLength: 36, byteStride: 4 }] }, /byteStride 4 is smaller/);
    refuse({ bufferViews: [{ buffer: 0, byteOffset: -8, byteLength: 44 }] }, /not a whole number/);
    refuse({ bufferViews: [{ buffer: 7, byteLength: 36 }] }, /buffer 7 does not exist/);
    refuse({ meshes: [] }, /mesh 0 does not exist/);
    refuse({ meshes: [{ primitives: [{ attributes: { POSITION: 0 }, indices: 9 }] }] }, /accessor 9 does not exist/);
    refuse({ nodes: 'none' }, /not a list/);
    refuse({ nodes: [{ mesh: 0, matrix: [1, 2, 3] }] }, /matrix must have 16/);
    refuse({ nodes: [{ mesh: 0, scale: [1e300, 1e300, 1] }] }, /no finite position|out of range/);
    refuse({ nodes: [{ children: [1] }, { children: [0] }] }, /appears twice/);
  });

  it('points a normal without a direction up', () => {
    const data = new Float32Array([0, 0, 0, 1, 0, 0, 0, 0, 1, NaN, 0, 0, 0, 0, 0, 0, 0, 2]);
    const s = parseGltf({
      asset: { version: '2.0' }, nodes: [{ mesh: 0 }], meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1 } }] }],
      accessors: [acc, { ...acc, byteOffset: 36 }].map((a) => ({ ...a, type: 'VEC3' as const })),
      bufferViews: [{ buffer: 0, byteLength: 72 }], buffers: [{ byteLength: 72 }],
    }, [data.buffer]);
    expect(Array.from(at(at(s.nodes, 0).primitives, 0).normals)).toEqual([0, 1, 0, 0, 1, 0, 0, 0, 1]);
  });

  it('goes through a long list once, not once for every primitive that refers to it', () => {
    const n = 50;
    const accessors = Array.from({ length: n }, () => ({ ...acc, type: 'VEC3' as const }));
    let scans = 0;
    const every = accessors.every.bind(accessors);
    accessors.every = ((f: Parameters<typeof every>[0]) => {
      scans++;
      return every(f);
    }) as typeof accessors.every;
    const s = parseGltf({
      asset: { version: '2.0' }, nodes: [{ mesh: 0 }], accessors,
      meshes: [{ primitives: accessors.map((_, i) => ({ attributes: { POSITION: i } })) }],
      bufferViews: [{ buffer: 0, byteLength: 36 }], buffers: [{ byteLength: 36 }],
    }, [new Float32Array([0, 0, 0, 1, 0, 0, 0, 0, 1]).buffer]);
    expect(at(s.nodes, 0).primitives).toHaveLength(n);
    expect(scans).toBeLessThanOrEqual(1);
  });

  it('stops at its limits', () => {
    const tri = { mesh: 0 };
    refuse({ scenes: [{ nodes: [0, 1, 2, 3] }], nodes: [tri, tri, tri, tri] }, /more than 3 parts/);
    refuse({ scenes: [{ nodes: Array.from({ length: 11 }, (_, i) => i) }], nodes: Array(11).fill({}) }, /more than 10 nodes/);
    refuse({ meshes: [{ primitives: Array(101).fill({ attributes: { POSITION: 0 } }) }] }, /at most|too many/);
  });

  it('refuses compressed geometry by name, and lists what it leaves out', () => {
    refuse({ extensionsRequired: ['KHR_draco_mesh_compression'] }, /KHR_draco_mesh_compression, which is not supported/);
    const lines = { attributes: { POSITION: 0 }, mode: 1 };
    const s = parseGltfFile(file({
      extensionsRequired: ['KHR_materials_unlit'], textures: [{}], skins: [{}],
      meshes: [{ primitives: [{ attributes: { POSITION: 0 } }, ...Array<unknown>(20).fill(lines)] }],
    }), limits);
    expect(s.warnings[0]).toMatch(/textures are not drawn/);
    expect(s.warnings[1]).toMatch(/skins and animations/);
    expect(s.warnings).toHaveLength(13);
    expect(s.warnings.at(-1)).toBe('…and 10 more');
  });

  it('reads quantized positions', () => {
    const q = new Int16Array([0, 0, 0, 0, 32767, 0, 0, 0, 0, 0, -32767, 0]);
    const s = parseGltf({
      asset: { version: '2.0' }, nodes: [{ mesh: 0, scale: [2, 2, 2] }], extensionsRequired: ['KHR_mesh_quantization'],
      meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }],
      accessors: [{ bufferView: 0, componentType: 5122, normalized: true, count: 3, type: 'VEC3' }],
      bufferViews: [{ buffer: 0, byteLength: 24, byteStride: 8 }], buffers: [{ byteLength: 24 }],
    }, [q.buffer]);
    expect(Array.from(at(at(s.nodes, 0).primitives, 0).positions)).toEqual([0, 0, 0, 2, 0, 0, 0, 0, -2]);
  });
});

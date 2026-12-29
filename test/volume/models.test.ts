import { describe, expect, it } from 'vitest';
import { GltfError } from '../../src/gltf/gltf';
import { isModelId } from '../../src/scene/objects';
import {
  MAX_MODEL_BYTES, MODEL_LIMITS, ModelStore, loadSavedModel, meshSolidity, modelId, partMode, readModel, saveModel,
} from '../../src/volume/models';
import { boxMesh, boxesGlb, shedGlb } from '../meshes';

const bytesOf = (text: string) => new TextEncoder().encode(text);

describe('readModel', () => {
  it('gives parts relative to the middle of the model\'s foot, all solid when the file tags none', () => {
    const m = readModel(shedGlb(), 'shed.glb');
    expect(m.parts.map((p) => p.name)).toEqual(['wall west', 'wall east', 'wall north', 'wall south', 'block']);
    expect(m.size.map((v) => Number(v.toFixed(4)))).toEqual([5, 2, 3]);
    expect(m.solid).toEqual([0, 1, 2, 3, 4]);
    expect(m.triangles).toBe(60);
    const p = m.parts[0]!.object.primitives[0]!.positions;
    expect(Math.min(...[...p].filter((_, i) => i % 3 === 0))).toBeCloseTo(-2.5, 4);
    expect(m.parts.map((q) => q.closed)).toEqual(Array(5).fill(true));
    expect(m.parts[0]!.thickness).toBeCloseTo(0.05, 4);
    expect(m.parts[4]!.thickness).toBeCloseTo(1, 4);
  });

  it('honours the solid tags of a file that has them', () => {
    const m = readModel(boxesGlb([
      { name: 'shell', lo: [0, 0, 0], hi: [2, 2, 2] },
      { name: 'collider', lo: [0, 0, 0], hi: [2, 2, 2], extras: { wind: { solid: 'volume', visible: false } } },
    ]), 'm.glb');
    expect(m.solid).toEqual([1]);
    expect(partMode(m.parts[1]!, 1, 5)).toBe('volume');
  });

  it('does not take doubled faces for a closed part: the parity test would find it empty', () => {
    const box = boxMesh([0, 0, 0], [1, 1, 1]);
    const twice = { meshes: [{ name: 'a', primitives: [{ ...box, material: 0 }, { ...box, material: 0 }] }] };
    const m = readModel(boxesGlb([{ name: 'a', lo: [0, 0, 0], hi: [1, 1, 1] }], twice), 'twice.glb');
    expect(m.parts[0]!.closed).toBe(false);
    expect(partMode(m.parts[0]!, 1, 1 / 3)).toBe('surface');
  });

  it('voxelizes a part by its inside only when it is closed and thick enough at its scale', () => {
    const m = readModel(shedGlb(), 'shed.glb');
    expect(partMode(m.parts[4]!, 1, 1 / 3)).toBe('volume');
    expect(partMode(m.parts[4]!, 0.3, 1 / 3)).toBe('surface');
    expect(partMode(m.parts[0]!, 1, 1 / 3)).toBe('surface');
    expect(partMode(m.parts[0]!, 10, 1 / 3)).toBe('volume');
  });

  it('knows an open or inside-out mesh from a closed one', () => {
    const box = boxMesh([0, 0, 0], [1, 1, 1]);
    const prim = (indices: number[]) => [{
      positions: Float32Array.from(box.positions), normals: Float32Array.from(box.normals), indices: Uint32Array.from(indices),
      color: [1, 1, 1, 1] as [number, number, number, number], roughness: 1, materialName: '',
    }];
    expect(meshSolidity(prim(box.indices)).closed).toBe(true);
    expect(meshSolidity(prim(box.indices.slice(3))).closed).toBe(false);
    const flipped = [...box.indices];
    [flipped[1], flipped[2]] = [flipped[2]!, flipped[1]!];
    expect(meshSolidity(prim(flipped)).closed).toBe(false);
    expect(meshSolidity([]).closed).toBe(false);
    // A closed shell: a box with a smaller one cut out of it is as thick as its wall.
    const inner = boxMesh([0.1, 0.1, 0.1], [0.9, 0.9, 0.9]);
    const hollow = [...prim(box.indices), ...prim([]).map((p) => ({ ...p, positions: Float32Array.from(inner.positions), indices: Uint32Array.from(inner.indices).reverse() }))];
    expect(meshSolidity(hollow)).toMatchObject({ closed: true });
    expect(meshSolidity(hollow).thickness).toBeCloseTo(0.1, 1);
  });
});

describe('a file that cannot be used', () => {
  const refuse = (bytes: Uint8Array<ArrayBuffer>, why: RegExp) => {
    let error: unknown;
    try {
      readModel(bytes, 'x.glb');
    } catch (e) {
      error = e;
    }
    expect(error).toBeInstanceOf(GltfError);
    expect((error as Error).message).toMatch(why);
  };

  it('is refused by size before it is read', () => {
    refuse(new Uint8Array(MAX_MODEL_BYTES + 1), /16\.0 MB; at most 16 MB/);
    refuse(new Uint8Array(0), /empty/);
  });
  it('is refused when it is something else', () => {
    refuse(bytesOf('PK\u0003\u0004 not a model'), /not a \.glb or \.gltf file/);
    refuse(bytesOf('{"asset":{"version":"2.0"}}'), /no triangles/);
    refuse(bytesOf('{"asset":'), /JSON/);
  });
  it('is refused when it has too many triangles or parts', () => {
    const box = boxMesh([0, 0, 0], [1, 1, 1]);
    const many = { positions: box.positions, indices: Array.from({ length: Math.ceil((MODEL_LIMITS.triangles + 1) / 12) }, () => box.indices).flat(), material: 0 };
    refuse(boxesGlb([{ name: 'a', lo: [0, 0, 0], hi: [1, 1, 1] }], { meshes: [{ name: 'a', primitives: [many] }] }), /has 300,024 elements|too many triangles/);
    refuse(boxesGlb(Array.from({ length: MODEL_LIMITS.parts + 1 }, (_, i) => ({ name: `p${i}`, lo: [i, 0, 0], hi: [i + 1, 1, 1] }))), /more than 200 parts/);
  });
  it('is refused when it is flat to a point or out of all bounds', () => {
    refuse(boxesGlb([{ name: 'a', lo: [1, 1, 1], hi: [1, 1, 1] }]), /no size/);
    refuse(boxesGlb([{ name: 'a', lo: [0, 0, 0], hi: [1e8, 1, 1] }]), /km across/);
  });
  it('never breaks the page, wherever it is cut or damaged', () => {
    const good = shedGlb();
    let refused = 0;
    let seed = 9;
    const rnd = (n: number) => (seed = (seed * 16807) % 2147483647) % n;
    for (let n = 0; n < 600; n++) {
      const bad = n % 3 === 0 ? good.slice(0, rnd(good.length)) : good.slice();
      // Mostly in the JSON, where every number is an index, an offset or a count.
      if (n % 3) for (let k = 0; k <= n % 5; k++) bad[rnd(n % 2 ? 2600 : bad.length)] = n % 4 ? 48 + rnd(10) : rnd(256);
      try {
        readModel(bad, 'x.glb');
      } catch (e) {
        expect(e).toBeInstanceOf(GltfError);
        refused++;
      }
    }
    expect(refused).toBeGreaterThan(200);
  });
});

describe('model ids', () => {
  it('are the scene\'s kind of id, and tell files apart', () => {
    const a = shedGlb();
    const b = a.slice();
    b[b.length - 1]! ^= 1;
    expect(isModelId(modelId(a))).toBe(true);
    expect(isModelId(modelId(new Uint8Array(0)))).toBe(true);
    expect(modelId(a)).toBe(modelId(shedGlb()));
    expect(modelId(a)).not.toBe(modelId(b));
  });
});

describe('saved models', () => {
  it('come back from a JSON file as they were', () => {
    const m = readModel(shedGlb(), 'shed.glb');
    const back = loadSavedModel(JSON.parse(JSON.stringify(saveModel(m))));
    expect(back.id).toBe(m.id);
    expect(back.bytes).toEqual(m.bytes);
    expect(back).toEqual(m);
    const store = new ModelStore();
    store.add(back);
    expect(store.get(m.id)).toBe(back);
  });
  it('are refused when they were changed, or are not models', () => {
    const s = saveModel(readModel(shedGlb(), 'shed.glb'));
    const other = saveModel(readModel(boxesGlb([{ name: 'a', lo: [0, 0, 0], hi: [1, 1, 1] }]), 'a.glb'));
    expect(() => loadSavedModel({ ...s, data: other.data })).toThrow(/not the file the scene was made with/);
    expect(() => loadSavedModel({ ...s, data: '%%%' })).toThrow(/base64/);
    for (const bad of [null, 5, {}, { ...s, id: 'x' }, { ...s, data: 7 }]) expect(() => loadSavedModel(bad)).toThrow(/not a saved model/);
  });
});

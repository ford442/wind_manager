import { writeGlb, type WriterDocument } from '../src/gltf/writer';

/** A closed box from `lo` to `hi`: 6 quads, outward normals. */
export function boxMesh(lo: readonly number[], hi: readonly number[]): { positions: number[]; normals: number[]; indices: number[] } {
  const out = { positions: [] as number[], normals: [] as number[], indices: [] as number[] };
  const pick = (c: readonly number[]) => c.map((v, a) => (v ? hi[a]! : lo[a]!));
  const faces: [number[], number[][]][] = [
    [[1, 0, 0], [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]]],
    [[-1, 0, 0], [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]]],
    [[0, 1, 0], [[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]]],
    [[0, -1, 0], [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]]],
    [[0, 0, 1], [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]],
    [[0, 0, -1], [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]]],
  ];
  for (const [n, quad] of faces) {
    const b = out.positions.length / 3;
    for (const p of quad) {
      out.positions.push(...pick(p));
      out.normals.push(...n);
    }
    out.indices.push(b, b + 1, b + 2, b, b + 2, b + 3);
  }
  return out;
}

interface Part { name: string; lo: readonly number[]; hi: readonly number[]; extras?: unknown }

/** A .glb of boxes, one node each. */
export function boxesGlb(parts: readonly Part[], more: Partial<WriterDocument> = {}): Uint8Array<ArrayBuffer> {
  return writeGlb({
    generator: 'test',
    materials: [{ name: 'plain', baseColor: [0.5, 0.5, 0.5, 1] }],
    meshes: parts.map((p) => ({ name: p.name, primitives: [{ ...boxMesh(p.lo, p.hi), material: 0 }] })),
    nodes: parts.map((p, mesh) => ({ name: p.name, mesh, ...(p.extras !== undefined && { extras: p.extras }) })),
    roots: parts.map((_, i) => i),
    ...more,
  });
}

/** A shed: four 5 cm walls, a floor slab, and a solid 1 m block beside it. Off the origin, as real files are. */
export const shedGlb = (): Uint8Array<ArrayBuffer> => boxesGlb([
  { name: 'wall west', lo: [100, 0, 50], hi: [100.05, 2, 53] },
  { name: 'wall east', lo: [102.95, 0, 50], hi: [103, 2, 53] },
  { name: 'wall north', lo: [100, 0, 50], hi: [103, 2, 50.05] },
  { name: 'wall south', lo: [100, 0, 52.95], hi: [103, 2, 53] },
  { name: 'block', lo: [104, 0, 51], hi: [105, 1, 52] },
]);

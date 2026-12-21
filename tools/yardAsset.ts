import { LAYOUT, SOLID_GEOMETRY } from '../src/render/sceneData';
import { VOLUME_DOMAIN, gridById, spacing } from '../src/volume/grid';
import { writeGlb, type WriterDocument, type WriterMaterial, type WriterMesh, type WriterNode } from '../src/gltf/writer';

/**
 * Builds `public/models/yard.glb` from the shared backyard layout
 * (`src/render/sceneData.ts`): `npm run build:yard`. The app loads only the
 * asset; this is how the first one was made, and a test checks the committed
 * file is what this builds, so the two cannot drift silently. Edit the layout
 * and rebuild, or edit the asset in any glTF editor and drop this script.
 *
 * Coordinates: metres, x along the yard, y up, z across from the back fence
 * (the volume's frame). Houses are snapped to the default grid's ⅓ m cells
 * so the mask the voxelizer makes from them is the one the hand-coded boxes
 * made; trunks have a round visual mesh and an invisible cell-sized collider.
 */

const [HX, HY, HZ] = spacing(gridById('yard'));
const NX = Math.round(VOLUME_DOMAIN.w / HX);
const NY = Math.round(VOLUME_DOMAIN.h / HY);
const NZ = Math.round(VOLUME_DOMAIN.d / HZ);
const EDGE = 3;

type V3 = [number, number, number];

/** Flat-shaded mesh builder: every face gets its own vertices and normal. */
class MeshBuilder {
  positions: number[] = [];
  normals: number[] = [];
  indices: number[] = [];

  /** Planar convex polygon, counter-clockwise seen from outside. */
  poly(pts: readonly V3[]): this {
    const [a, b, c] = pts as [V3, V3, V3];
    const e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    const e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    const n = [e1[1]! * e2[2]! - e1[2]! * e2[1]!, e1[2]! * e2[0]! - e1[0]! * e2[2]!, e1[0]! * e2[1]! - e1[1]! * e2[0]!];
    const l = Math.hypot(n[0]!, n[1]!, n[2]!) || 1;
    const base = this.positions.length / 3;
    for (const p of pts) {
      this.positions.push(...p);
      this.normals.push(n[0]! / l, n[1]! / l, n[2]! / l);
    }
    for (let i = 1; i + 1 < pts.length; i++) this.indices.push(base, base + i, base + i + 1);
    return this;
  }

  /** Axis-aligned box, outward faces. */
  box(lo: V3, hi: V3): this {
    const [x0, y0, z0] = lo;
    const [x1, y1, z1] = hi;
    return this
      .poly([[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]]) // -x
      .poly([[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]]) // +x
      .poly([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]]) // -y
      .poly([[x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]]) // +y
      .poly([[x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [x1, y0, z0]]) // -z
      .poly([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]); // +z
  }

  /** Tapered n-gon prism around the y axis at (x, z), with caps. */
  column(x: number, z: number, y0: number, y1: number, r0: number, r1: number, sides = 8): this {
    const ring = (y: number, r: number) => Array.from({ length: sides }, (_, s) => {
      const a = (s / sides) * Math.PI * 2;
      return [x + r * Math.cos(a), y, z + r * Math.sin(a)] as V3;
    });
    const lo = ring(y0, r0);
    const hi = ring(y1, r1);
    for (let s = 0; s < sides; s++) {
      const t = (s + 1) % sides;
      this.poly([lo[s]!, hi[s]!, hi[t]!, lo[t]!]);
    }
    this.poly([...lo]);
    this.poly([...hi].reverse());
    return this;
  }

  prim(material: number) {
    return { positions: this.positions, normals: this.normals, indices: this.indices, material };
  }
}

const snap = (v: number, h: number, n: number) => Math.max(EDGE, Math.min(n - EDGE, Math.round(v / h)));

export function yardDocument(): WriterDocument {
  const materials: WriterMaterial[] = [
    { name: 'siding blue-grey', baseColor: [0.36, 0.42, 0.48, 1], roughness: 0.85 },
    { name: 'siding sand', baseColor: [0.5, 0.42, 0.31, 1], roughness: 0.85 },
    { name: 'siding white', baseColor: [0.58, 0.57, 0.53, 1], roughness: 0.8 },
    { name: 'roof shingle', baseColor: [0.07, 0.07, 0.08, 1], roughness: 0.75 },
    { name: 'roof terracotta', baseColor: [0.26, 0.09, 0.05, 1], roughness: 0.7 },
    { name: 'bark', baseColor: [0.11, 0.075, 0.05, 1], roughness: 0.95 },
    { name: 'fence wood', baseColor: [0.29, 0.2, 0.12, 1], roughness: 0.9 },
    { name: 'collider', baseColor: [1, 0, 1, 1], roughness: 1 },
  ];
  const M = { siding: [0, 1, 2], roof: [3, 4, 3], bark: 5, fence: 6, collider: 7 };
  const meshes: WriterMesh[] = [];
  const nodes: WriterNode[] = [];
  const roots: number[] = [];
  const add = (node: WriterNode, mesh?: WriterMesh): void => {
    if (mesh) {
      meshes.push(mesh);
      node = { ...node, mesh: meshes.length - 1 };
    }
    nodes.push(node);
    roots.push(nodes.length - 1);
  };

  const { w: W, h: H, d: D } = VOLUME_DOMAIN;
  const maxJ = NY - EDGE - 1;

  // Houses: body + gable roof along z, one closed mesh (walls and roof are two
  // primitives of it). Snapped to the default grid exactly as the old boxes were.
  LAYOUT.houses.forEach((hd, idx) => {
    const cx = hd.xFrac * W;
    const cz = hd.zFrac * D;
    const i0 = snap(cx - (hd.wFrac * W) / 2, HX, NX);
    const i1 = Math.max(i0 + 1, snap(cx + (hd.wFrac * W) / 2, HX, NX));
    const k0 = snap(cz - (hd.dFrac * D) / 2, HZ, NZ);
    const k1 = Math.max(k0 + 1, snap(cz + (hd.dFrac * D) / 2, HZ, NZ));
    const j1 = Math.max(1, Math.min(maxJ, Math.round((hd.hFrac * H) / HY)));
    const [x0, x1, z0, z1, top] = [i0 * HX, i1 * HX, k0 * HZ, k1 * HZ, j1 * HY];
    const mid = (x0 + x1) / 2;
    const ov = SOLID_GEOMETRY.roofOverhang;
    const roofH = top * SOLID_GEOMETRY.roofHeightFrac;
    const apex = top + roofH;
    const [xl, xr] = [x0 - ov, x1 + ov];
    const walls = new MeshBuilder()
      .poly([[x0, 0, z0], [x1, 0, z0], [x1, 0, z1], [x0, 0, z1]]) // floor
      .poly([[x0, 0, z0], [x0, 0, z1], [x0, top, z1], [x0, top, z0]]) // -x wall
      .poly([[x1, 0, z0], [x1, top, z0], [x1, top, z1], [x1, 0, z1]]) // +x wall
      .poly([[x0, 0, z0], [x0, top, z0], [x1, top, z0], [x1, 0, z0]]) // -z wall
      .poly([[x0, 0, z1], [x1, 0, z1], [x1, top, z1], [x0, top, z1]]) // +z wall
      .poly([[xl, top, z0], [mid, apex, z0], [xr, top, z0]]) // gable -z
      .poly([[xl, top, z1], [xr, top, z1], [mid, apex, z1]]); // gable +z
    const roof = new MeshBuilder()
      .poly([[xl, top, z0], [xl, top, z1], [mid, apex, z1], [mid, apex, z0]]) // left slope
      .poly([[xr, top, z0], [mid, apex, z0], [mid, apex, z1], [xr, top, z1]]) // right slope
      .poly([[xl, top, z0], [x0, top, z0], [x0, top, z1], [xl, top, z1]]) // eave underside -x
      .poly([[x1, top, z0], [xr, top, z0], [xr, top, z1], [x1, top, z1]]); // eave underside +x
    add(
      { name: `house_${idx}`, extras: { wind: { kind: 'house', solid: 'volume' } } },
      { name: `house_${idx}`, primitives: [walls.prim(M.siding[idx % 3]!), roof.prim(M.roof[idx % 3]!)] },
    );
  });

  // Trees: a crown node (procedural leaves), a round trunk that sways above
  // its solid part, and an invisible cell-sized collider for that part.
  LAYOUT.trees.forEach((td, idx) => {
    const size = td.height * td.depth;
    const x = td.xFrac * W;
    const z = td.zFrac * D;
    const crownY = size * 0.72;
    const crownRadius = 0.22 * size;
    const w = SOLID_GEOMETRY.trunkWidth;
    const width = (td.depth > 0.85 ? w.near : td.depth > 0.7 ? w.mid : w.far) * td.depth;
    const trunkRadius = Math.max(0.06, width * 0.8);
    const name = `tree_${idx}`;
    add({
      name,
      translation: [x, crownY, z],
      extras: {
        wind: {
          kind: 'crown',
          tree: {
            height: td.height, depth: td.depth, crownRadius, trunkTau: td.trunkTau, foliageTau: td.foliageTau,
            windAmp: td.windAmp, phase: td.phase, trunkRadius,
          },
        },
      },
    });
    // Collider: the trunk's solid part, one cell column as the old mask had it.
    const cellsX = Math.max(1, Math.round(width / HX));
    const cellsZ = Math.max(1, Math.round(width / HZ));
    const i0 = Math.max(EDGE, Math.min(NX - EDGE - cellsX, Math.round(x / HX - cellsX / 2)));
    const k0 = Math.max(EDGE, Math.min(NZ - EDGE - cellsZ, Math.round(z / HZ - cellsZ / 2)));
    const j1 = Math.max(1, Math.min(maxJ, Math.round((size * SOLID_GEOMETRY.trunkSolidFrac) / HY)));
    const solidTop = j1 * HY;
    add(
      { name: `${name}_collider`, extras: { wind: { kind: 'collider', solid: 'volume', visible: false } } },
      {
        name: `${name}_collider`,
        primitives: [new MeshBuilder().box([i0 * HX, 0, k0 * HZ], [(i0 + cellsX) * HX, solidTop, (k0 + cellsZ) * HZ]).prim(M.collider)],
      },
    );
    // Visual trunk, centred on the collider column, up into the crown.
    const tx = (i0 + cellsX / 2) * HX;
    const tz = (k0 + cellsZ / 2) * HZ;
    add(
      { name: `${name}_trunk`, extras: { wind: { kind: 'trunk', sway: { tree: name, from: solidTop, to: crownY + crownRadius * 0.5 } } } },
      {
        name: `${name}_trunk`,
        primitives: [new MeshBuilder().column(tx, tz, 0, crownY + crownRadius * 0.5, trunkRadius * 1.25, trunkRadius * 0.55).prim(M.bark)],
      },
    );
  });

  // Back fence: 1.8 m boards along z = 1.2 m, thinner than a cell (surface
  // voxelization keeps it one cell thick), and posts that are only drawn.
  // On terrain both are draped over the ground (src/volume/terrain.ts).
  const fz = 1.2;
  const fx0 = 1.4;
  const fx1 = W - 1.4;
  const boards = new MeshBuilder().box([fx0, 0, fz - 0.025], [fx1, 1.8, fz + 0.025]);
  add(
    { name: 'fence_back', extras: { wind: { kind: 'fence', solid: 'surface', ground: 'follow' } } },
    { name: 'fence_back', primitives: [boards.prim(M.fence)] },
  );
  const posts = new MeshBuilder();
  const nPosts = Math.round((fx1 - fx0) / 2.4);
  for (let p = 0; p <= nPosts; p++) {
    const px = fx0 + ((fx1 - fx0) * p) / nPosts;
    posts.box([px - 0.05, 0, fz + 0.025], [px + 0.05, 1.9, fz + 0.125]);
  }
  posts.box([fx0, 1.45, fz + 0.025], [fx1, 1.53, fz + 0.085]); // rail
  posts.box([fx0, 0.25, fz + 0.025], [fx1, 0.33, fz + 0.085]); // rail
  add({ name: 'fence_back_posts', extras: { wind: { kind: 'post', ground: 'follow' } } }, { name: 'fence_back_posts', primitives: [posts.prim(M.fence)] });

  return { generator: 'wind_manager tools/yardAsset.ts', materials, meshes, nodes, roots };
}

/** The asset's bytes (deterministic: the same layout always gives the same file). */
export function buildYardGlb(): Uint8Array<ArrayBuffer> {
  return writeGlb(yardDocument());
}

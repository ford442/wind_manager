import { LAYOUT, SOLID_GEOMETRY } from '../render/sceneData';
import type { BoxObject } from '../scene/objects';
import { DEFAULT_VOLUME_GRID, VOLUME_DOMAIN, gridById, spacing } from './grid';
import { EDGE_CLEAR, type SolidMode } from './voxelize';

/**
 * The yard's houses, walls, fences, trees and blocks as meshes: one builder
 * for the asset (tools/yardAsset.ts writes `public/models/yard.glb` with it)
 * and for an edited scene (src/volume/sceneYard.ts).
 *
 * Coordinates: metres, x along the yard, y up, z across from the back fence
 * (the volume's frame), on flat ground. Trunks have a round visual mesh and an
 * invisible collider of whole cells of the default grid; everything else is
 * voxelized from the mesh that is drawn.
 */

type V3 = [number, number, number];

interface Material {
  readonly name: string;
  readonly baseColor: readonly [number, number, number, number];
  readonly roughness: number;
}

export const YARD_MATERIALS = {
  sidingBlue: { name: 'siding blue-grey', baseColor: [0.36, 0.42, 0.48, 1], roughness: 0.85 },
  sidingSand: { name: 'siding sand', baseColor: [0.5, 0.42, 0.31, 1], roughness: 0.85 },
  sidingWhite: { name: 'siding white', baseColor: [0.58, 0.57, 0.53, 1], roughness: 0.8 },
  shingle: { name: 'roof shingle', baseColor: [0.07, 0.07, 0.08, 1], roughness: 0.75 },
  terracotta: { name: 'roof terracotta', baseColor: [0.26, 0.09, 0.05, 1], roughness: 0.7 },
  bark: { name: 'bark', baseColor: [0.11, 0.075, 0.05, 1], roughness: 0.95 },
  fence: { name: 'fence wood', baseColor: [0.29, 0.2, 0.12, 1], roughness: 0.9 },
  collider: { name: 'collider', baseColor: [1, 0, 1, 1], roughness: 1 },
  wall: { name: 'masonry', baseColor: [0.42, 0.36, 0.3, 1], roughness: 0.92 },
  block: { name: 'concrete', baseColor: [0.4, 0.41, 0.42, 1], roughness: 0.88 },
} as const satisfies Record<string, Material>;
export type YardMaterial = keyof typeof YARD_MATERIALS;

const SIDING: readonly YardMaterial[] = ['sidingBlue', 'sidingSand', 'sidingWhite'];
const ROOF: readonly YardMaterial[] = ['shingle', 'terracotta', 'shingle'];

/** Flat-shaded mesh builder: every face gets its own vertices and normal. */
export class MeshBuilder {
  positions: number[] = [];
  normals: number[] = [];
  indices: number[] = [];

  constructor(readonly material: YardMaterial) {}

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

  /** Turned about the vertical through (x, z). */
  turned(yaw: number, x: number, z: number): this {
    if (yaw === 0) return this;
    const turn = turner(yaw);
    for (let i = 0; i < this.positions.length; i += 3) {
      const [px, pz] = turn(this.positions[i]! - x, this.positions[i + 2]! - z);
      this.positions[i] = x + px;
      this.positions[i + 2] = z + pz;
      const [nx, nz] = turn(this.normals[i]!, this.normals[i + 2]!);
      this.normals[i] = nx;
      this.normals[i + 2] = nz;
    }
    return this;
  }
}

/** Turns (x, z) by `yaw` degrees, counter-clockwise seen from above; exact at quarter turns. */
export function turner(yaw: number): (x: number, z: number) => [number, number] {
  const a = (yaw * Math.PI) / 180;
  const quarter = yaw % 90 === 0;
  const c = quarter ? Math.round(Math.cos(a)) : Math.cos(a);
  const s = quarter ? Math.round(Math.sin(a)) : Math.sin(a);
  return (x, z) => [c * x + s * z, c * z - s * x];
}

export interface YardPart {
  /** After the object's own name: '' for its main part. */
  readonly suffix: string;
  readonly kind: string;
  readonly solid: SolidMode | null;
  readonly visible: boolean;
  /** Draped over the ground, rather than raised whole. */
  readonly follow: boolean;
  /** Heights between which it sways with the object's tree. */
  readonly sway: { readonly from: number; readonly to: number } | null;
  readonly meshes: readonly MeshBuilder[];
}

/** A tree's crown and how it moves (`extras.wind.tree`, src/volume/yardScene.ts). */
export interface YardCrown {
  readonly position: V3;
  readonly height: number;
  readonly depth: number;
  readonly crownRadius: number;
  readonly trunkTau: number;
  readonly foliageTau: number;
  readonly windAmp: number;
  readonly phase: number;
  readonly trunkRadius: number;
}

export interface YardModel {
  readonly crown: YardCrown | null;
  readonly parts: readonly YardPart[];
}

type Spacing = readonly [number, number, number];

/**
 * How a closed box `w` × `h` × `d` is voxelized on cells `cell`: whole cells
 * whose centre is inside it, or, when it is thinner than a cell somewhere, every
 * cell it touches, so it still blocks the wind.
 */
export function boxMode(w: number, h: number, d: number, cell: Spacing): SolidMode {
  return Math.min(w, d) < Math.max(cell[0], cell[2]) * (1 - 1e-9) || h < cell[1] * (1 - 1e-9) ? 'surface' : 'volume';
}

const part = (kind: string, meshes: readonly MeshBuilder[], more: Partial<YardPart> = {}): YardPart => ({
  suffix: '', kind, solid: null, visible: true, follow: false, sway: null, meshes, ...more,
});

/** The meshes of `o`, solid as fits a grid of cells `cell` (m). */
export function yardModel(o: BoxObject, cell: Spacing): YardModel {
  switch (o.kind) {
    case 'house': return { crown: null, parts: [house(o, cell)] };
    case 'fence': return { crown: null, parts: fence(o, cell) };
    case 'tree': return tree(o, cell);
    case 'wall': {
      // Its foot is under the ground, so no slope leaves a gap below it.
      const mesh = new MeshBuilder('wall')
        .box([o.x - o.w / 2, -WALL_FOOT, o.z - o.d / 2], [o.x + o.w / 2, o.h, o.z + o.d / 2]).turned(o.yaw, o.x, o.z);
      return { crown: null, parts: [part('wall', [mesh], { solid: boxMode(o.w, o.h, o.d, cell), follow: true })] };
    }
    case 'block': {
      const mesh = new MeshBuilder('block')
        .box([o.x - o.w / 2, o.y, o.z - o.d / 2], [o.x + o.w / 2, o.y + o.h, o.z + o.d / 2]).turned(o.yaw, o.x, o.z);
      return { crown: null, parts: [part('block', [mesh], { solid: boxMode(o.w, o.h, o.d, cell) })] };
    }
  }
}

/** Depth (m) of a wall's foot below the ground. */
const WALL_FOOT = 0.5;

/**
 * Body + gable roof along z, one closed mesh (walls and roof are two primitives
 * of it). Turned to an angle, it is cut into strips that meet corner to
 * corner: where a corner lay in the middle of another face's edge, snapping
 * the turned corners to the voxelizer's lattice could open a sliver there.
 */
function house(o: BoxObject, cell: Spacing): YardPart {
  const [x0, x1, z0, z1, top] = [o.x - o.w / 2, o.x + o.w / 2, o.z - o.d / 2, o.z + o.d / 2, o.h];
  const mid = (x0 + x1) / 2;
  const ov = SOLID_GEOMETRY.roofOverhang;
  const apex = top + top * SOLID_GEOMETRY.roofHeightFrac;
  const [xl, xr] = [x0 - ov, x1 + ov];
  const solid = boxMode(o.w, o.h, o.d, cell);
  if (o.yaw % 90 !== 0) {
    const walls = new MeshBuilder(SIDING[o.style % 3]!);
    const roof = new MeshBuilder(ROOF[o.style % 3]!);
    const rise = (x: number) => (x === mid ? apex : top + ((apex - top) * ov) / (mid - xl));
    const strips: [number, number, number, number][] = [
      // From x to x; the height of the slope above each.
      [xl, x0, top, rise(x0)], [x0, mid, rise(x0), apex], [mid, x1, apex, rise(x1)], [x1, xr, rise(x1), top],
    ];
    for (const [a, b, ya, yb] of strips) {
      const eave = a === xl || b === xr;
      const foot = eave ? top : 0;
      (eave ? roof : walls).poly([[a, foot, z0], [b, foot, z0], [b, foot, z1], [a, foot, z1]]);
      roof.poly([[a, ya, z0], [a, ya, z1], [b, yb, z1], [b, yb, z0]]);
      // Gables, over the walls: a corner where the slope meets the eave.
      const gable = (z: number): V3[] => [
        [a, top, z], ...(ya > top ? [[a, ya, z] as V3] : []), ...(yb > top ? [[b, yb, z] as V3] : []), [b, top, z],
      ];
      walls.poly(gable(z0)).poly(gable(z1).reverse());
      if (eave) continue;
      walls.poly([[a, 0, z0], [a, top, z0], [b, top, z0], [b, 0, z0]]).poly([[a, 0, z1], [b, 0, z1], [b, top, z1], [a, top, z1]]);
    }
    walls.poly([[x0, 0, z0], [x0, 0, z1], [x0, top, z1], [x0, top, z0]]).poly([[x1, 0, z0], [x1, top, z0], [x1, top, z1], [x1, 0, z1]]);
    return part('house', [walls, roof].map((m) => m.turned(o.yaw, o.x, o.z)), { solid });
  }
  const walls = new MeshBuilder(SIDING[o.style % 3]!)
    .poly([[x0, 0, z0], [x1, 0, z0], [x1, 0, z1], [x0, 0, z1]]) // floor
    .poly([[x0, 0, z0], [x0, 0, z1], [x0, top, z1], [x0, top, z0]]) // -x wall
    .poly([[x1, 0, z0], [x1, top, z0], [x1, top, z1], [x1, 0, z1]]) // +x wall
    .poly([[x0, 0, z0], [x0, top, z0], [x1, top, z0], [x1, 0, z0]]) // -z wall
    .poly([[x0, 0, z1], [x1, 0, z1], [x1, top, z1], [x0, top, z1]]) // +z wall
    .poly([[xl, top, z0], [mid, apex, z0], [xr, top, z0]]) // gable -z
    .poly([[xl, top, z1], [xr, top, z1], [mid, apex, z1]]); // gable +z
  const roof = new MeshBuilder(ROOF[o.style % 3]!)
    .poly([[xl, top, z0], [xl, top, z1], [mid, apex, z1], [mid, apex, z0]]) // left slope
    .poly([[xr, top, z0], [mid, apex, z0], [mid, apex, z1], [xr, top, z1]]) // right slope
    .poly([[xl, top, z0], [x0, top, z0], [x0, top, z1], [xl, top, z1]]) // eave underside -x
    .poly([[x1, top, z0], [xr, top, z0], [xr, top, z1], [x1, top, z1]]); // eave underside +x
  const meshes = [walls, roof].map((m) => m.turned(o.yaw, o.x, o.z));
  return part('house', meshes, { solid });
}

/** Whole cells of size `h` that a trunk's solid part takes: x, y and z ranges (m). */
function trunkCells(o: BoxObject, [hx, hy, hz]: Spacing): { x: [number, number]; top: number; z: [number, number] } {
  const across = (centre: number, h: number, length: number): [number, number] => {
    const n = Math.max(1, Math.round(o.w / h));
    const first = Math.max(EDGE_CLEAR, Math.min(Math.round(length / h) - EDGE_CLEAR - n, Math.round(centre / h - n / 2)));
    return [first * h, (first + n) * h];
  };
  const rows = Math.max(1, Math.min(Math.round(VOLUME_DOMAIN.h / hy) - EDGE_CLEAR - 1, Math.round((o.h * SOLID_GEOMETRY.trunkSolidFrac) / hy)));
  return { x: across(o.x, hx, VOLUME_DOMAIN.w), top: rows * hy, z: across(o.z, hz, VOLUME_DOMAIN.d) };
}

/**
 * A crown (procedural leaves), a round trunk that sways above its solid part,
 * and an invisible collider for that part: whole cells of the default grid, or
 * of a coarser one, whose cells would not all hold one of those.
 */
function tree(o: BoxObject, cell: Spacing): YardModel {
  const td = LAYOUT.trees[o.style % LAYOUT.trees.length]!;
  const crownY = o.h * 0.72;
  const crownRadius = 0.22 * o.h;
  const trunkRadius = Math.max(0.06, o.w * 0.8);
  const base = spacing(gridById(DEFAULT_VOLUME_GRID));
  const drawn = trunkCells(o, base);
  const coarser = cell.some((h, a) => h > base[a]! * (1 + 1e-9));
  const solid = coarser ? trunkCells(o, cell) : drawn;
  const middle = ([a, b]: [number, number]) => (a + b) / 2;
  // The visual trunk is centred on the collider column and runs up into the crown.
  const top = crownY + crownRadius * 0.5;
  return {
    crown: {
      position: [o.x, crownY, o.z],
      // Full height before the distance scaling `depth`: their product is the tree's height.
      height: o.h === td.height * td.depth ? td.height : o.h / td.depth,
      depth: td.depth, crownRadius, trunkTau: td.trunkTau, foliageTau: td.foliageTau, windAmp: td.windAmp, phase: td.phase,
      trunkRadius,
    },
    parts: [
      part('collider', [
        new MeshBuilder('collider').box([solid.x[0], 0, solid.z[0]], [solid.x[1], solid.top, solid.z[1]]),
      ], { suffix: '_collider', solid: 'volume', visible: false }),
      part('trunk', [
        new MeshBuilder('bark')
          .column(middle(drawn.x), middle(drawn.z), 0, top, trunkRadius * 1.25, trunkRadius * 0.55),
      ], { suffix: '_trunk', sway: { from: drawn.top, to: top } }),
    ],
  };
}

/**
 * Boards, thinner than a cell (surface voxelization keeps them one cell thick),
 * and posts and rails that are only drawn. On terrain both are draped over the
 * ground (src/volume/terrain.ts).
 */
function fence(o: BoxObject, cell: Spacing): YardPart[] {
  const [x0, x1] = [o.x - o.w / 2, o.x + o.w / 2];
  const back = o.z + o.d / 2;
  const boards = new MeshBuilder('fence').box([x0, 0, o.z - o.d / 2], [x1, o.h, back]);
  const frame = new MeshBuilder('fence');
  const posts = Math.max(1, Math.round((x1 - x0) / 2.4));
  for (let p = 0; p <= posts; p++) {
    const px = x0 + ((x1 - x0) * p) / posts;
    frame.box([px - 0.05, 0, back], [px + 0.05, o.h + 0.1, back + 0.1]);
  }
  const rail = (y: number) => frame.box([x0, y, back], [x1, y + 0.08, back + 0.06]);
  if (o.h > 0.5) rail(o.h - 0.35);
  if (o.h > 0.9) rail(0.25);
  const turned = [boards, frame].map((m) => m.turned(o.yaw, o.x, o.z)) as [MeshBuilder, MeshBuilder];
  return [
    part('fence', [turned[0]], { solid: boxMode(o.w, o.h, o.d, cell), follow: true }),
    part('post', [turned[1]], { suffix: '_posts', follow: true }),
  ];
}

/**
 * Collider meshes → the solver's solid mask.
 *
 * The GPU does this (`voxelize.wgsl`, two compute passes, `createVoxelizer`);
 * `voxelizeCpu` is the same algorithm in TypeScript, used by the unit tests
 * and by `check:volume`, which compares the two masks cell by cell.
 *
 * Mask value: 0 fluid, `id + 1` inside collider `id` (the larger id wins where
 * colliders overlap). Two modes, set per object in the asset:
 *
 * - **volume**: closed (watertight) meshes, e.g. a house. A cell is solid when
 *   its centre is inside the mesh: for each (i, k) column a ray along +y counts
 *   the triangles it crosses below each cell centre (odd = inside). Vertical
 *   faces never cross a vertical ray and are skipped; shared edges are owned by
 *   exactly one triangle (a top-left style rule in the x–z plane).
 * - **surface**: thin shells, e.g. a fence board. A cell is solid when the
 *   triangle touches the cell's box (separating-axis test), so a board thinner
 *   than a cell still blocks one layer of cells.
 *
 * Cells within {@link EDGE_CLEAR} cells of the open sides, and the top
 * `EDGE_CLEAR + 1` rows, stay fluid: the open-boundary conditions
 * (`boundaries` in buoyancy.wgsl) need them.
 *
 * Terrain (src/volume/terrain.ts) is a third pass, `voxelize_terrain`: the
 * cells of each column whose centre is at or below the ground's height table,
 * mask value {@link VOL_TERRAIN_MASK}. The ground runs out to the open sides
 * (its profiles are level there) and also keeps the top rows clear. It is the
 * ground, not an obstacle: it is voxelized with the obstacles off too.
 */

export type SolidMode = 'volume' | 'surface';

export interface ColliderObject {
  name: string;
  mode: SolidMode;
  /** World-space triangles, 9 floats (three xyz vertices) each. */
  triangles: Float32Array;
}

export interface GridDims {
  nx: number;
  ny: number;
  nz: number;
}

export const EDGE_CLEAR = 3;

/**
 * `VOL_TERRAIN_ID` in dim3.wgsl. The mask holds `id + 1`; the ground's id is
 * above every collider's, so where a collider reaches into the ground
 * (`atomicMax`) the cell is ground.
 */
export const VOL_TERRAIN_ID = 254;
export const VOL_TERRAIN_MASK = VOL_TERRAIN_ID + 1;
/** Colliders an asset may have (ids below the ground's). */
export const MAX_COLLIDERS = VOL_TERRAIN_ID;
/** Rows of the parity bit set per column in voxelize.wgsl (`array<u32, 4>`). */
export const MAX_VOXEL_ROWS = 128;

/** True for cells that may become solid (away from the open sides and top). */
export function voxelizable(g: GridDims, i: number, j: number, k: number): boolean {
  return i >= EDGE_CLEAR && i < g.nx - EDGE_CLEAR && k >= EDGE_CLEAR && k < g.nz - EDGE_CLEAR && j < g.ny - EDGE_CLEAR - 1;
}

/** Edge u→v owns points exactly on it (one of an edge and its reverse does). */
function ownsEdge(dx: number, dz: number): boolean {
  return dz < 0 || (dz === 0 && dx > 0);
}

/**
 * Height where the vertical line through (px, pz) crosses triangle `t` of
 * `tris`, or null if it misses (or the triangle is vertical).
 */
export function columnCrossing(tris: Float32Array, t: number, px: number, pz: number): number | null {
  const o = t * 9;
  let ax = tris[o]!, ay = tris[o + 1]!, az = tris[o + 2]!;
  let bx = tris[o + 3]!, by = tris[o + 4]!, bz = tris[o + 5]!;
  let cx = tris[o + 6]!, cy = tris[o + 7]!, cz = tris[o + 8]!;
  const area = (bx - ax) * (cz - az) - (bz - az) * (cx - ax);
  if (Math.abs(area) < 1e-12) return null;
  if (area < 0) {
    [bx, by, bz, cx, cy, cz] = [cx, cy, cz, bx, by, bz];
  }
  const edge = (ux: number, uz: number, vx: number, vz: number) => (vx - ux) * (pz - uz) - (vz - uz) * (px - ux);
  const w0 = edge(bx, bz, cx, cz);
  const w1 = edge(cx, cz, ax, az);
  const w2 = edge(ax, az, bx, bz);
  const inside = (w: number, dx: number, dz: number) => w > 0 || (w === 0 && ownsEdge(dx, dz));
  if (!inside(w0, cx - bx, cz - bz) || !inside(w1, ax - cx, az - cz) || !inside(w2, bx - ax, bz - az)) return null;
  return (w0 * ay + w1 * by + w2 * cy) / (w0 + w1 + w2);
}

/** Separating-axis triangle / box overlap (touching counts as overlap). */
export function triangleTouchesBox(
  tris: Float32Array, t: number, center: readonly [number, number, number], half: readonly [number, number, number],
): boolean {
  const o = t * 9;
  const at = (k: number): [number, number, number] =>
    [tris[o + k * 3]! - center[0], tris[o + k * 3 + 1]! - center[1], tris[o + k * 3 + 2]! - center[2]];
  const v0 = at(0), v1 = at(1), v2 = at(2);
  const e = [
    [v1[0]! - v0[0]!, v1[1]! - v0[1]!, v1[2]! - v0[2]!],
    [v2[0]! - v1[0]!, v2[1]! - v1[1]!, v2[2]! - v1[2]!],
    [v0[0]! - v2[0]!, v0[1]! - v2[1]!, v0[2]! - v2[2]!],
  ] as const;
  const dot = (a: readonly number[], b: readonly number[]) => a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
  const separated = (L: readonly number[]): boolean => {
    const p0 = dot(L, v0), p1 = dot(L, v1), p2 = dot(L, v2);
    const r = half[0] * Math.abs(L[0]!) + half[1] * Math.abs(L[1]!) + half[2] * Math.abs(L[2]!);
    return Math.min(p0, p1, p2) > r || Math.max(p0, p1, p2) < -r;
  };
  // Box face normals.
  for (let a = 0; a < 3; a++) {
    if (Math.min(v0[a]!, v1[a]!, v2[a]!) > half[a]! || Math.max(v0[a]!, v1[a]!, v2[a]!) < -half[a]!) return false;
  }
  // Triangle plane.
  const n = [
    e[0][1] * e[1][2] - e[0][2] * e[1][1],
    e[0][2] * e[1][0] - e[0][0] * e[1][2],
    e[0][0] * e[1][1] - e[0][1] * e[1][0],
  ];
  if (separated(n)) return false;
  // Edge × box axis.
  for (const ed of e) {
    if (separated([0, -ed[2], ed[1]]) || separated([ed[2], 0, -ed[0]]) || separated([-ed[1], ed[0], 0])) return false;
  }
  return true;
}

/** The CPU reference voxelizer (same rules as voxelize.wgsl). */
export function voxelizeCpu(objects: readonly ColliderObject[], g: GridDims, h: readonly [number, number, number]): Uint32Array<ArrayBuffer> {
  if (g.ny > MAX_VOXEL_ROWS) throw new Error(`voxelize: ny ${g.ny} > ${MAX_VOXEL_ROWS}`);
  const mask = new Uint32Array(g.nx * g.ny * g.nz);
  const idx = (i: number, j: number, k: number) => (k * g.ny + j) * g.nx + i;
  const parity = new Uint8Array(g.ny);

  objects.forEach((obj, id) => {
    const count = obj.triangles.length / 9;
    if (obj.mode === 'volume') {
      for (let k = 0; k < g.nz; k++) {
        for (let i = 0; i < g.nx; i++) {
          const px = (i + 0.5) * h[0];
          const pz = (k + 0.5) * h[2];
          parity.fill(0);
          let any = false;
          for (let t = 0; t < count; t++) {
            const y = columnCrossing(obj.triangles, t, px, pz);
            if (y === null) continue;
            any = true;
            const jh = Math.max(0, Math.min(g.ny, Math.floor(y / h[1] - 0.5) + 1));
            for (let j = jh; j < g.ny; j++) parity[j]! ^= 1;
          }
          if (!any) continue;
          for (let j = 0; j < g.ny; j++) {
            if (parity[j] && voxelizable(g, i, j, k)) mask[idx(i, j, k)] = Math.max(mask[idx(i, j, k)]!, id + 1);
          }
        }
      }
      return;
    }
    const half = [h[0] / 2, h[1] / 2, h[2] / 2] as const;
    for (let t = 0; t < count; t++) {
      const o = t * 9;
      const lo = [0, 1, 2].map((a) => Math.min(obj.triangles[o + a]!, obj.triangles[o + 3 + a]!, obj.triangles[o + 6 + a]!));
      const hi = [0, 1, 2].map((a) => Math.max(obj.triangles[o + a]!, obj.triangles[o + 3 + a]!, obj.triangles[o + 6 + a]!));
      const n = [g.nx, g.ny, g.nz];
      const c0 = lo.map((v, a) => Math.max(0, Math.floor(v / h[a]!)));
      const c1 = hi.map((v, a) => Math.min(n[a]! - 1, Math.floor(v / h[a]!)));
      for (let k = c0[2]!; k <= c1[2]!; k++) {
        for (let j = c0[1]!; j <= c1[1]!; j++) {
          for (let i = c0[0]!; i <= c1[0]!; i++) {
            if (!voxelizable(g, i, j, k)) continue;
            const center = [(i + 0.5) * h[0], (j + 0.5) * h[1], (k + 0.5) * h[2]] as const;
            if (triangleTouchesBox(obj.triangles, t, center, half)) mask[idx(i, j, k)] = Math.max(mask[idx(i, j, k)]!, id + 1);
          }
        }
      }
    }
  });
  return mask;
}

export function countSolid(mask: Uint32Array): number {
  let n = 0;
  for (const v of mask) if (v) n++;
  return n;
}

/**
 * GPU layout of the colliders for voxelize.wgsl: triangles as `vec4f`
 * vertices (xyz, w = collider index as float), and one `vec4u` per collider:
 * first triangle, triangle count, mode (0 volume, 1 surface), 0.
 */
export function packColliders(objects: readonly ColliderObject[]): { vertices: Float32Array<ArrayBuffer>; objects: Uint32Array<ArrayBuffer>; triangles: number } {
  const triangles = objects.reduce((s, o) => s + o.triangles.length / 9, 0);
  const vertices = new Float32Array(Math.max(1, triangles) * 12);
  const table = new Uint32Array(Math.max(1, objects.length) * 4);
  let t = 0;
  objects.forEach((o, id) => {
    const n = o.triangles.length / 9;
    table.set([t, n, o.mode === 'volume' ? 0 : 1, 0], id * 4);
    for (let k = 0; k < n * 3; k++) {
      vertices.set([o.triangles[k * 3]!, o.triangles[k * 3 + 1]!, o.triangles[k * 3 + 2]!, id], (t * 3 + k) * 4);
    }
    t += n;
  });
  return { vertices, objects: table, triangles };
}

// --- GPU ------------------------------------------------------------------------------

/** The ground for one run: the f32 height per column (`k * nx + i`, src/volume/terrain.ts) on the GPU. */
export interface VoxelGround {
  heights: GPUBuffer;
}

export interface Voxelizer {
  /**
   * Clear `solid`, voxelize the colliders into it (nothing when `enabled` is
   * false) and the ground (when given), then resolve with a CPU copy of the
   * mask: the pressure hierarchy is built from it on the CPU
   * (src/volume/pressure.ts).
   */
  run: (
    solid: GPUBuffer, g: GridDims, h: readonly [number, number, number], enabled: boolean, ground?: VoxelGround | null,
  ) => Promise<Uint32Array<ArrayBuffer>>;
  /** Voxelize these colliders from the next run on (the yard placed on new terrain). */
  setColliders: (colliders: readonly ColliderObject[]) => void;
  destroy: () => void;
}

/** Bytes of `VoxU` in voxelize.wgsl. */
const VOX_UNIFORM_BYTES = 48;

export async function createVoxelizer(
  device: GPUDevice,
  initial: readonly ColliderObject[],
  module: GPUShaderModule,
): Promise<Voxelizer> {
  const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
  let colliders = initial;
  let packed = packColliders(colliders);
  let verts: GPUBuffer;
  let objects: GPUBuffer;
  const upload = () => {
    if (colliders.length > MAX_COLLIDERS) throw new Error(`voxelize: ${colliders.length} colliders > ${MAX_COLLIDERS}`);
    verts = device.createBuffer({ label: 'vox triangles', size: packed.vertices.byteLength, usage: storage });
    objects = device.createBuffer({ label: 'vox colliders', size: packed.objects.byteLength, usage: storage });
    device.queue.writeBuffer(verts, 0, packed.vertices);
    device.queue.writeBuffer(objects, 0, packed.objects);
  };
  upload();
  const uniform = device.createBuffer({ label: 'vox params', size: VOX_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  // Bound in place of the ground table when there is none.
  const noGround = device.createBuffer({ label: 'vox no ground', size: 16, usage: storage });

  const C = GPUShaderStage.COMPUTE;
  const layout = device.createBindGroupLayout({
    label: 'voxelize',
    entries: [
      { binding: 0, visibility: C, buffer: { type: 'uniform' } },
      { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
      { binding: 3, visibility: C, buffer: { type: 'storage' } },
      { binding: 4, visibility: C, buffer: { type: 'read-only-storage' } },
    ],
  });
  const pl = device.createPipelineLayout({ bindGroupLayouts: [layout] });
  const [volume, surface, terrain] = await Promise.all([
    device.createComputePipelineAsync({ label: 'voxelize_volume', layout: pl, compute: { module, entryPoint: 'voxelize_volume' } }),
    device.createComputePipelineAsync({ label: 'voxelize_surface', layout: pl, compute: { module, entryPoint: 'voxelize_surface' } }),
    device.createComputePipelineAsync({ label: 'voxelize_terrain', layout: pl, compute: { module, entryPoint: 'voxelize_terrain' } }),
  ]);

  return {
    async run(solid, g, h, enabled, ground) {
      const n = g.nx * g.ny * g.nz;
      if (g.ny > MAX_VOXEL_ROWS) throw new Error(`voxelize: ny ${g.ny} > ${MAX_VOXEL_ROWS}`);
      const u = new ArrayBuffer(VOX_UNIFORM_BYTES);
      new Uint32Array(u, 0, 4).set([g.nx, g.ny, g.nz, colliders.length]);
      new Float32Array(u, 16, 3).set(h);
      new Uint32Array(u, 28, 2).set([packed.triangles, EDGE_CLEAR]);
      device.queue.writeBuffer(uniform, 0, u);
      const group = device.createBindGroup({
        label: 'voxelize', layout,
        entries: [
          { binding: 0, resource: { buffer: uniform } },
          { binding: 1, resource: { buffer: verts } },
          { binding: 2, resource: { buffer: objects } },
          { binding: 3, resource: { buffer: solid } },
          { binding: 4, resource: { buffer: ground?.heights ?? noGround } },
        ],
      });
      const staging = device.createBuffer({ label: 'vox readback', size: n * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = device.createCommandEncoder({ label: 'voxelize' });
      enc.clearBuffer(solid, 0, n * 4);
      const obstacles = enabled && colliders.length > 0;
      if (obstacles || ground) {
        const pass = enc.beginComputePass({ label: 'voxelize' });
        pass.setBindGroup(0, group);
        if (obstacles) {
          pass.setPipeline(volume);
          pass.dispatchWorkgroups(Math.ceil(g.nx / 8), Math.ceil(g.nz / 8));
          pass.setPipeline(surface);
          pass.dispatchWorkgroups(Math.ceil(packed.triangles / 64));
        }
        if (ground) {
          pass.setPipeline(terrain);
          pass.dispatchWorkgroups(Math.ceil(g.nx / 8), Math.ceil(g.nz / 8));
        }
        pass.end();
      }
      enc.copyBufferToBuffer(solid, 0, staging, 0, n * 4);
      device.queue.submit([enc.finish()]);
      try {
        await staging.mapAsync(GPUMapMode.READ);
        return new Uint32Array(staging.getMappedRange().slice(0));
      } finally {
        staging.destroy();
      }
    },
    setColliders(next) {
      if (next === colliders) return;
      verts.destroy();
      objects.destroy();
      colliders = next;
      packed = packColliders(colliders);
      upload();
    },
    destroy() {
      for (const b of [verts, objects, uniform, noGround]) b.destroy();
    },
  };
}

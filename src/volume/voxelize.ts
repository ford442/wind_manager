/**
 * Collider meshes → the solver's solid mask.
 *
 * The GPU does this (`voxelize.wgsl`, two compute passes, `createVoxelizer`);
 * `voxelizeCpu` is the same algorithm in TypeScript, used by the unit tests
 * and by `check:volume`, which compares the two masks cell by cell.
 *
 * Mask value: 0 fluid, `id + 1` inside collider `id` (the larger id wins where
 * colliders overlap). Two modes, set per object:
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
 * Both twins read the same integer triangles: vertices are snapped once, on
 * the CPU, to a lattice of {@link SUB} steps per cell ({@link latticeColliders}).
 * Cell centres and faces are lattice points, so every inside / above / touches
 * decision is a sign of an integer expression: exact on the CPU (well inside
 * 2^53) and on the GPU (i32, with 64-bit products in two words). No GPU's
 * rounding, fused multiply-add or division can move a cell, whatever the mesh
 * or its rotation. A snapped vertex moves by at most 1/128 of a cell.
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
  /** The scene object this collider belongs to (src/scene/objects.ts), if any. */
  owner?: number | undefined;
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

// --- The integer lattice --------------------------------------------------------------

/** Lattice steps per cell (even: cell centres are lattice points). `SUB` in voxelize.wgsl. */
export const SUB = 64;
/**
 * Longest side (m) of a triangle's bounding box. It keeps the 32-bit products
 * of voxelize.wgsl in range on every grid (at most 8 cells per metre).
 */
export const MAX_TRIANGLE_SPAN = 64;
/** Triangle × column (volume) and cell (surface) tests one run may cost before it is refused. */
export const MAX_VOXEL_WORK = 400_000_000;

/** Colliders as lattice triangles for one grid: what both voxelizers read. */
export interface LatticeColliders {
  /** Three `vec4i` per triangle: xyz in 1/{@link SUB} cells, w = collider index. Volume triangles first. */
  vertices: Int32Array<ArrayBuffer>;
  /** One `vec4u` per collider: first triangle, triangle count, mode (0 volume, 1 surface), 0. */
  objects: Uint32Array<ArrayBuffer>;
  triangles: number;
  /** Triangles of `volume` colliders: the first this many. */
  volumeTriangles: number;
}

/**
 * Snap `objects` to the lattice of grid `g`, dropping the triangles that
 * cannot mark a cell: a volume's vertical faces and those that lie between the
 * column centres (most of a finely modelled import), a surface's outside the
 * grid. Throws on a triangle too large or not finite, and when the rest would
 * take the GPU too long.
 */
export function latticeColliders(
  objects: readonly ColliderObject[], g: GridDims, h: readonly [number, number, number],
): LatticeColliders {
  const n = [g.nx, g.ny, g.nz] as const;
  const kept = [0, 1].map(() => [] as { id: number; v: Int32Array }[]);
  const table = new Uint32Array(Math.max(1, objects.length) * 4);
  let surfaceWork = 0;
  // Lattice points that are centres within [lo, hi] along axis a.
  const holdsCentre = (lo: number, hi: number, a: 0 | 2) => {
    const first = Math.max(0, Math.ceil((lo - SUB / 2) / SUB));
    return first < n[a] && first * SUB + SUB / 2 <= hi;
  };
  objects.forEach((obj, id) => {
    const surface = obj.mode === 'surface';
    const list = kept[surface ? 1 : 0]!;
    const before = list.length;
    for (let o = 0; o + 9 <= obj.triangles.length; o += 9) {
      const v = new Int32Array(9);
      const lo = [Infinity, Infinity, Infinity];
      const hi = [-Infinity, -Infinity, -Infinity];
      for (let c = 0; c < 9; c++) {
        const a = c % 3;
        const x = obj.triangles[o + c]!;
        const q = Math.round((x / h[a]!) * SUB);
        if (!(Math.abs(q) < 2 ** 30)) throw new Error(`voxelize: ${obj.name} has a vertex far outside the yard`);
        v[c] = q;
        lo[a] = Math.min(lo[a]!, q);
        hi[a] = Math.max(hi[a]!, q);
      }
      for (let a = 0; a < 3; a++) {
        if ((hi[a]! - lo[a]!) * h[a]! > MAX_TRIANGLE_SPAN * SUB) {
          throw new Error(`voxelize: ${obj.name} has a triangle longer than ${MAX_TRIANGLE_SPAN} m`);
        }
      }
      if (surface) {
        const cells = [0, 1, 2].map((a) =>
          Math.min(n[a]! - 1, Math.floor(hi[a]! / SUB)) - Math.max(0, Math.floor(lo[a]! / SUB)) + 1);
        if (cells.some((c) => c <= 0)) continue;
        surfaceWork += cells[0]! * cells[1]! * cells[2]!;
      } else {
        if (!holdsCentre(lo[0]!, hi[0]!, 0) || !holdsCentre(lo[2]!, hi[2]!, 2)) continue;
        if (doubleArea(v, 0) === 0) continue;
      }
      list.push({ id, v });
    }
    table.set([before, list.length - before, surface ? 1 : 0, 0], id * 4);
  });
  const [volumes, surfaces] = kept as [typeof kept[0], typeof kept[0]];
  const work = volumes.length * g.nx * g.nz + surfaceWork;
  if (work > MAX_VOXEL_WORK) {
    throw new Error(`voxelize: the solid parts are too detailed (${volumes.length + surfaces.length} triangles)`);
  }
  // Surface triangles follow the volume ones.
  for (let id = 0; id < objects.length; id++) if (table[id * 4 + 2] === 1) table[id * 4]! += volumes.length;
  const triangles = volumes.length + surfaces.length;
  const vertices = new Int32Array(Math.max(1, triangles) * 12);
  [...volumes, ...surfaces].forEach(({ id, v }, t) => {
    for (let k = 0; k < 3; k++) {
      const o = (t * 3 + k) * 4;
      vertices[o] = v[k * 3]!;
      vertices[o + 1] = v[k * 3 + 1]!;
      vertices[o + 2] = v[k * 3 + 2]!;
      vertices[o + 3] = id;
    }
  });
  return { vertices, objects: table, triangles, volumeTriangles: volumes.length };
}

/** Twice the signed area of a triangle seen along y (9 lattice coordinates from `o`). */
function doubleArea(v: ArrayLike<number>, o: number): number {
  return (v[o + 3]! - v[o]!) * (v[o + 8]! - v[o + 2]!) - (v[o + 5]! - v[o + 2]!) * (v[o + 6]! - v[o]!);
}

/** Edge u→v owns points exactly on it (one of an edge and its reverse does). */
function ownsEdge(dx: number, dz: number): boolean {
  return dz < 0 || (dz === 0 && dx > 0);
}

/**
 * The first row whose centre is above triangle `v` (9 lattice coordinates)
 * where the vertical line through lattice point (px, pz) crosses it, in
 * [0, ny]; null if the line misses it. A centre on the triangle is not above it.
 */
export function crossingRow(v: ArrayLike<number>, px: number, pz: number, ny: number): number | null {
  const [ax, ay, az] = [v[0]!, v[1]!, v[2]!];
  let [bx, by, bz, cx, cy, cz] = [v[3]!, v[4]!, v[5]!, v[6]!, v[7]!, v[8]!];
  const area = doubleArea(v, 0);
  if (area === 0) return null;
  if (area < 0) [bx, by, bz, cx, cy, cz] = [cx, cy, cz, bx, by, bz];
  const edge = (ux: number, uz: number, wx: number, wz: number) => (wx - ux) * (pz - uz) - (wz - uz) * (px - ux);
  const w0 = edge(bx, bz, cx, cz);
  const w1 = edge(cx, cz, ax, az);
  const w2 = edge(ax, az, bx, bz);
  const inside = (w: number, dx: number, dz: number) => w > 0 || (w === 0 && ownsEdge(dx, dz));
  if (!inside(w0, cx - bx, cz - bz) || !inside(w1, ax - cx, az - cz) || !inside(w2, bx - ax, bz - az)) return null;
  // Height (weighted mean) above the lowest vertex, as a fraction rise / |area|.
  const y0 = Math.min(ay, by, cy);
  const rise = w0 * (ay - y0) + w1 * (by - y0) + w2 * (cy - y0);
  const above = (j: number) => (j * SUB + SUB / 2 - y0) * Math.abs(area) > rise;
  let j = Math.max(0, Math.min(ny, Math.floor((y0 + rise / Math.abs(area)) / SUB)));
  while (j > 0 && above(j - 1)) j--;
  while (j < ny && !above(j)) j++;
  return j;
}

/**
 * Separating-axis overlap of triangle `v` (9 lattice coordinates) and cell
 * (i, j, k); touching counts as overlap.
 */
export function triangleTouchesCell(v: ArrayLike<number>, i: number, j: number, k: number): boolean {
  const R = SUB / 2;
  const c = [i * SUB + R, j * SUB + R, k * SUB + R] as const;
  const p = [0, 1, 2].map((q) => [v[q * 3]! - c[0], v[q * 3 + 1]! - c[1], v[q * 3 + 2]! - c[2]] as const);
  const [v0, v1, v2] = p as [typeof p[0], typeof p[0], typeof p[0]];
  for (const a of [0, 1, 2] as const) {
    if (Math.min(v0[a], v1[a], v2[a]) > R || Math.max(v0[a], v1[a], v2[a]) < -R) return false;
  }
  const sub = (a: typeof v0, b: typeof v0) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]] as const;
  const [e0, e1, e2] = [sub(v1, v0), sub(v2, v1), sub(v0, v2)];
  // Triangle plane: all three vertices are the same distance along its normal.
  const nx = e0[1] * e1[2] - e0[2] * e1[1];
  const ny = e0[2] * e1[0] - e0[0] * e1[2];
  const nz = e0[0] * e1[1] - e0[1] * e1[0];
  if (Math.abs(nx * v0[0] + ny * v0[1] + nz * v0[2]) > R * (Math.abs(nx) + Math.abs(ny) + Math.abs(nz))) return false;
  // Edge × box axis: the axis (la, lb) in the plane of coordinates (a, b).
  const separated = (la: number, lb: number, a: 0 | 1 | 2, b: 0 | 1 | 2): boolean => {
    const q0 = la * v0[a] + lb * v0[b];
    const q1 = la * v1[a] + lb * v1[b];
    const q2 = la * v2[a] + lb * v2[b];
    const r = R * (Math.abs(la) + Math.abs(lb));
    return Math.min(q0, q1, q2) > r || Math.max(q0, q1, q2) < -r;
  };
  for (const e of [e0, e1, e2]) {
    if (separated(-e[2], e[1], 1, 2) || separated(e[2], -e[0], 0, 2) || separated(-e[1], e[0], 0, 1)) return false;
  }
  return true;
}

/** The CPU reference voxelizer (same rules as voxelize.wgsl). */
export function voxelizeCpu(objects: readonly ColliderObject[], g: GridDims, h: readonly [number, number, number]): Uint32Array<ArrayBuffer> {
  if (g.ny > MAX_VOXEL_ROWS) throw new Error(`voxelize: ny ${g.ny} > ${MAX_VOXEL_ROWS}`);
  const lattice = latticeColliders(objects, g, h);
  const mask = new Uint32Array(g.nx * g.ny * g.nz);
  const mark = (i: number, j: number, k: number, id: number) => {
    if (!voxelizable(g, i, j, k)) return;
    const c = (k * g.ny + j) * g.nx + i;
    mask[c] = Math.max(mask[c]!, id + 1);
  };
  const tri = (t: number) => {
    const o = t * 12;
    const V = lattice.vertices;
    return [V[o]!, V[o + 1]!, V[o + 2]!, V[o + 4]!, V[o + 5]!, V[o + 6]!, V[o + 8]!, V[o + 9]!, V[o + 10]!];
  };
  // Per (column, row): does the parity flip from this row up?
  const rows = g.ny + 1;
  const flips = new Uint8Array(g.nx * g.nz * rows);

  objects.forEach((_, id) => {
    const [first, count, mode] = [lattice.objects[id * 4]!, lattice.objects[id * 4 + 1]!, lattice.objects[id * 4 + 2]!];
    if (count === 0) return;
    if (mode === 0) {
      flips.fill(0);
      for (let t = first; t < first + count; t++) {
        const v = tri(t);
        const range = (a: 0 | 2, n: number) => [
          Math.max(0, Math.ceil((Math.min(v[a]!, v[a + 3]!, v[a + 6]!) - SUB / 2) / SUB)),
          Math.min(n - 1, Math.floor((Math.max(v[a]!, v[a + 3]!, v[a + 6]!) - SUB / 2) / SUB)),
        ] as const;
        const [i0, i1] = range(0, g.nx);
        const [k0, k1] = range(2, g.nz);
        for (let k = k0; k <= k1; k++) {
          for (let i = i0; i <= i1; i++) {
            const row = crossingRow(v, i * SUB + SUB / 2, k * SUB + SUB / 2, g.ny);
            if (row !== null) flips[(k * g.nx + i) * rows + row]! ^= 1;
          }
        }
      }
      for (let k = 0; k < g.nz; k++) {
        for (let i = 0; i < g.nx; i++) {
          let inside = 0;
          for (let j = 0; j < g.ny; j++) {
            inside ^= flips[(k * g.nx + i) * rows + j]!;
            if (inside) mark(i, j, k, id);
          }
        }
      }
      return;
    }
    const n = [g.nx, g.ny, g.nz];
    for (let t = first; t < first + count; t++) {
      const v = tri(t);
      const c0 = [0, 1, 2].map((a) => Math.max(0, Math.floor(Math.min(v[a]!, v[a + 3]!, v[a + 6]!) / SUB)));
      const c1 = [0, 1, 2].map((a) => Math.min(n[a]! - 1, Math.floor(Math.max(v[a]!, v[a + 3]!, v[a + 6]!) / SUB)));
      for (let k = c0[2]!; k <= c1[2]!; k++) {
        for (let j = c0[1]!; j <= c1[1]!; j++) {
          for (let i = c0[0]!; i <= c1[0]!; i++) {
            if (voxelizable(g, i, j, k) && triangleTouchesCell(v, i, j, k)) mark(i, j, k, id);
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
  /** The colliders on the lattice of the grid last voxelized (snapped again for another). */
  interface Uploaded { key: string; lattice: LatticeColliders; verts: GPUBuffer; objects: GPUBuffer }
  let uploaded: Uploaded | null = null;
  const release = () => {
    uploaded?.verts.destroy();
    uploaded?.objects.destroy();
    uploaded = null;
  };
  const upload = (g: GridDims, h: readonly [number, number, number]): Uploaded => {
    const key = [g.nx, g.ny, g.nz, ...h].join();
    if (uploaded?.key === key) return uploaded;
    if (colliders.length > MAX_COLLIDERS) throw new Error(`voxelize: ${colliders.length} colliders > ${MAX_COLLIDERS}`);
    const lattice = latticeColliders(colliders, g, h);
    release();
    const verts = device.createBuffer({ label: 'vox triangles', size: lattice.vertices.byteLength, usage: storage });
    const objects = device.createBuffer({ label: 'vox colliders', size: lattice.objects.byteLength, usage: storage });
    device.queue.writeBuffer(verts, 0, lattice.vertices);
    device.queue.writeBuffer(objects, 0, lattice.objects);
    uploaded = { key, lattice, verts, objects };
    return uploaded;
  };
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
      const { lattice, verts, objects } = upload(g, h);
      const u = new ArrayBuffer(VOX_UNIFORM_BYTES);
      new Uint32Array(u, 0, 4).set([g.nx, g.ny, g.nz, colliders.length]);
      new Float32Array(u, 16, 3).set(h);
      new Uint32Array(u, 28, 3).set([lattice.triangles, EDGE_CLEAR, lattice.volumeTriangles]);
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
      const surfaces = lattice.triangles - lattice.volumeTriangles;
      const obstacles = enabled && lattice.triangles > 0;
      if (obstacles || ground) {
        const pass = enc.beginComputePass({ label: 'voxelize' });
        pass.setBindGroup(0, group);
        if (obstacles) {
          if (lattice.volumeTriangles > 0) {
            pass.setPipeline(volume);
            pass.dispatchWorkgroups(Math.ceil(g.nx / 8), Math.ceil(g.nz / 8));
          }
          if (surfaces > 0) {
            pass.setPipeline(surface);
            pass.dispatchWorkgroups(Math.ceil(surfaces / 64));
          }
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
      release();
      colliders = next;
    },
    destroy() {
      release();
      for (const b of [uniform, noGround]) b.destroy();
    },
  };
}

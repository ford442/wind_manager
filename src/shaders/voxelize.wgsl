// voxelize.wgsl — collider triangles from the yard → the solver's solid mask.
// Same rules as voxelizeCpu in src/volume/voxelize.ts (the CPU reference that
// check:volume compares this against cell by cell):
//
//   voxelize_volume   one thread per (i, k) column; for each closed collider, a
//                     ray along +y flips a parity bit set above every triangle it
//                     crosses; odd = the cell centre is inside.
//   voxelize_surface  one thread per triangle of a thin collider; every cell its
//                     box touches (separating-axis test) becomes solid.
//   voxelize_terrain  one thread per (i, k) column; the cells whose centre is at
//                     or below the ground's height there (src/volume/terrain.ts,
//                     CPU twin voxelizeGroundCpu) become ground. Out to the open
//                     sides; the top rows stay clear.
//
// The colliders' vertices are integers, SUB steps per cell (snapped once, on the
// CPU: latticeColliders). Every decision below is the sign of an integer
// expression, evaluated exactly: i32 where it fits (triangles are at most 64 m
// long), two-word 64-bit products where it does not. So this and the CPU twin
// cannot disagree about a cell, however the GPU rounds its floats.
//
// Mask value: 0 fluid, id + 1 inside collider id (atomicMax: the larger id wins),
// VOL_TERRAIN_ID + 1 (dim3.wgsl) in the ground.
// Assembled as: generated prelude + common + dim3 + grid + this file.

struct VoxU {
  n                : vec3u,
  object_count     : u32,
  h                : vec3f,
  triangle_count   : u32,
  edge_clear       : u32,
  // Triangles of volume colliders: the first this many of `verts`.
  volume_triangles : u32,
  _pad0            : u32,
  _pad1            : u32,
};

@group(0) @binding(0) var<uniform> V : VoxU;
// Three vec4i per triangle: xyz in 1/SUB cells, w = collider index.
@group(0) @binding(1) var<storage, read> verts : array<vec4i>;
// Per collider: first triangle, triangle count, mode (0 volume, 1 surface), 0.
@group(0) @binding(2) var<storage, read> objects : array<vec4u>;
@group(0) @binding(3) var<storage, read_write> mask : array<atomic<u32>>;
// Ground height (m) at each column centre, index k * nx + i.
@group(0) @binding(4) var<storage, read> ground : array<f32>;

const ROW_WORDS : u32 = 4u; // 128 rows (MAX_VOXEL_ROWS)
// Lattice steps per cell (src/volume/voxelize.ts), and from a cell's centre to its faces.
const SUB : i32 = 64;
const HALF_SUB : i32 = 32;

fn voxelizable(c: vec3i) -> bool {
  let n = vec3i(V.n);
  let e = i32(V.edge_clear);
  return c.x >= e && c.x < n.x - e && c.z >= e && c.z < n.z - e && c.y < n.y - e - 1;
}

fn mark(c: vec3i, id: u32) {
  if (!voxelizable(c)) { return; }
  atomicMax(&mask[cell_idx(c, vec3i(V.n))], id + 1u);
}

// --- 64-bit integers, (low word, high word) --------------------------------------

fn mul64(a: u32, b: u32) -> vec2u {
  let al = a & 0xffffu;
  let ah = a >> 16u;
  let bl = b & 0xffffu;
  let bh = b >> 16u;
  let ll = al * bl;
  let lh = al * bh;
  let hl = ah * bl;
  let mid = (ll >> 16u) + (lh & 0xffffu) + (hl & 0xffffu);
  return vec2u((ll & 0xffffu) | (mid << 16u), ah * bh + (lh >> 16u) + (hl >> 16u) + (mid >> 16u));
}

fn add64(a: vec2u, b: vec2u) -> vec2u {
  let lo = a.x + b.x;
  return vec2u(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}

fn neg64(a: vec2u) -> vec2u {
  return add64(~a, vec2u(1u, 0u));
}

// Signed product, two's complement.
fn imul64(a: i32, b: i32) -> vec2u {
  let m = mul64(u32(abs(a)), u32(abs(b)));
  if ((a < 0) != (b < 0)) { return neg64(m); }
  return m;
}

fn abs64(a: vec2u) -> vec2u {
  if ((a.y >> 31u) != 0u) { return neg64(a); }
  return a;
}

// a < b, unsigned.
fn less64(a: vec2u, b: vec2u) -> bool {
  return a.y < b.y || (a.y == b.y && a.x < b.x);
}

// --- volumes ----------------------------------------------------------------------

// Edge u→v owns points exactly on it (exactly one of an edge and its reverse does).
fn owns_edge(d: vec2i) -> bool {
  return d.y < 0 || (d.y == 0 && d.x > 0);
}

fn edge_fn(u: vec2i, v: vec2i, p: vec2i) -> i32 {
  return (v.x - u.x) * (p.y - u.y) - (v.y - u.y) * (p.x - u.x);
}

fn inside_edge(w: i32, d: vec2i) -> bool {
  return w > 0 || (w == 0 && owns_edge(d));
}

// Whether the centre of row j is above `rise` / `area` over height y0.
fn row_above(j: i32, y0: i32, rise: vec2u, area: u32) -> bool {
  let c = j * SUB + HALF_SUB - y0;
  return c > 0 && less64(rise, mul64(u32(c), area));
}

// The first row whose centre is above triangle t where the vertical line
// through p (x, z) crosses it, in [0, ny]; -1 when it misses. Twin of crossingRow.
fn crossing_row(t: u32, p: vec2i, ny: i32) -> i32 {
  let a = verts[t * 3u].xyz;
  var b = verts[t * 3u + 1u].xyz;
  var c = verts[t * 3u + 2u].xyz;
  // Outside its box: also what bounds every product below.
  if (any(p < min(a.xz, min(b.xz, c.xz))) || any(p > max(a.xz, max(b.xz, c.xz)))) { return -1; }
  let area = (b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x);
  if (area == 0) { return -1; }
  if (area < 0) {
    let tmp = b;
    b = c;
    c = tmp;
  }
  let w0 = edge_fn(b.xz, c.xz, p);
  let w1 = edge_fn(c.xz, a.xz, p);
  let w2 = edge_fn(a.xz, b.xz, p);
  if (!inside_edge(w0, c.xz - b.xz) || !inside_edge(w1, a.xz - c.xz) || !inside_edge(w2, b.xz - a.xz)) {
    return -1;
  }
  let y0 = min(a.y, min(b.y, c.y));
  let rise = add64(
    add64(mul64(u32(w0), u32(a.y - y0)), mul64(u32(w1), u32(b.y - y0))), mul64(u32(w2), u32(c.y - y0)),
  );
  let whole = u32(abs(area));
  // A float estimate, then exact steps to the row.
  let est = (f32(y0) + (f32(rise.y) * 4294967296.0 + f32(rise.x)) / f32(whole)) / f32(SUB);
  var j = i32(clamp(floor(est), 0.0, f32(ny)));
  while (j > 0 && row_above(j - 1, y0, rise, whole)) { j--; }
  while (j < ny && !row_above(j, y0, rise, whole)) { j++; }
  return j;
}

// XOR the bits for rows [first, rows).
fn flip_from(bits: ptr<function, array<u32, 4>>, first: u32, rows: u32) {
  for (var w = 0u; w < ROW_WORDS; w++) {
    let lo = max(first, w * 32u);
    let hi = min(rows, w * 32u + 32u);
    if (lo >= hi) { continue; }
    let count = hi - lo;
    var m = 0xffffffffu;
    if (count < 32u) { m = (1u << count) - 1u; }
    (*bits)[w] ^= m << (lo - w * 32u);
  }
}

@compute @workgroup_size(8, 8)
fn voxelize_volume(@builtin(global_invocation_id) gid: vec3u) {
  let n = vec3i(V.n);
  let i = i32(gid.x);
  let k = i32(gid.y);
  if (i >= n.x || k >= n.z) { return; }
  let p = vec2i(i, k) * SUB + HALF_SUB;
  for (var o = 0u; o < V.object_count; o++) {
    let ob = objects[o];
    if (ob.z != 0u) { continue; }
    var bits = array<u32, 4>(0u, 0u, 0u, 0u);
    var hit = false;
    for (var t = ob.x; t < ob.x + ob.y; t++) {
      let row = crossing_row(t, p, n.y);
      if (row < 0) { continue; }
      hit = true;
      flip_from(&bits, u32(row), u32(n.y));
    }
    if (!hit) { continue; }
    for (var j = 0; j < n.y; j++) {
      if (((bits[u32(j) / 32u] >> (u32(j) % 32u)) & 1u) != 0u) { mark(vec3i(i, j, k), o); }
    }
  }
}

// --- surfaces ---------------------------------------------------------------------

// The axis (la, lb) in the plane of two coordinates separates the triangle
// (its vertices' two coordinates q0, q1, q2, from the cell's centre) from the cell.
fn separated(l: vec2i, q0: vec2i, q1: vec2i, q2: vec2i) -> bool {
  let p0 = l.x * q0.x + l.y * q0.y;
  let p1 = l.x * q1.x + l.y * q1.y;
  let p2 = l.x * q2.x + l.y * q2.y;
  let r = HALF_SUB * (abs(l.x) + abs(l.y));
  return min(p0, min(p1, p2)) > r || max(p0, max(p1, p2)) < -r;
}

// Separating-axis triangle / cell overlap; touching counts as overlap. Twin of triangleTouchesCell.
fn triangle_touches_cell(a: vec3i, b: vec3i, c: vec3i, cell: vec3i) -> bool {
  let center = cell * SUB + HALF_SUB;
  let v0 = a - center;
  let v1 = b - center;
  let v2 = c - center;
  if (any(min(v0, min(v1, v2)) > vec3i(HALF_SUB)) || any(max(v0, max(v1, v2)) < vec3i(-HALF_SUB))) { return false; }
  let e0 = v1 - v0;
  let e1 = v2 - v1;
  let e2 = v0 - v2;
  // Triangle plane: all three vertices are the same distance along its normal.
  let nrm = vec3i(e0.y * e1.z - e0.z * e1.y, e0.z * e1.x - e0.x * e1.z, e0.x * e1.y - e0.y * e1.x);
  let dist = abs64(add64(add64(imul64(nrm.x, v0.x), imul64(nrm.y, v0.y)), imul64(nrm.z, v0.z)));
  let an = vec3u(abs(nrm));
  let r = add64(add64(mul64(an.x, u32(HALF_SUB)), mul64(an.y, u32(HALF_SUB))), mul64(an.z, u32(HALF_SUB)));
  if (less64(r, dist)) { return false; }
  var edges = array<vec3i, 3>(e0, e1, e2);
  for (var q = 0u; q < 3u; q++) {
    let ed = edges[q];
    if (separated(vec2i(-ed.z, ed.y), v0.yz, v1.yz, v2.yz)) { return false; }
    if (separated(vec2i(ed.z, -ed.x), v0.xz, v1.xz, v2.xz)) { return false; }
    if (separated(vec2i(-ed.y, ed.x), v0.xy, v1.xy, v2.xy)) { return false; }
  }
  return true;
}

// The cell a lattice coordinate is in (floor; >> keeps the sign).
fn lattice_cell(v: vec3i) -> vec3i {
  return v >> vec3u(6u);
}

@compute @workgroup_size(64)
fn voxelize_surface(@builtin(global_invocation_id) gid: vec3u) {
  let t = V.volume_triangles + gid.x;
  if (t >= V.triangle_count) { return; }
  let va = verts[t * 3u];
  let id = u32(va.w);
  let a = va.xyz;
  let b = verts[t * 3u + 1u].xyz;
  let c = verts[t * 3u + 2u].xyz;
  let n = vec3i(V.n);
  let c0 = max(lattice_cell(min(a, min(b, c))), vec3i(0));
  let c1 = min(lattice_cell(max(a, max(b, c))), n - 1);
  for (var k = c0.z; k <= c1.z; k++) {
    for (var j = c0.y; j <= c1.y; j++) {
      for (var i = c0.x; i <= c1.x; i++) {
        let cell = vec3i(i, j, k);
        if (voxelizable(cell) && triangle_touches_cell(a, b, c, cell)) { mark(cell, id); }
      }
    }
  }
}

@compute @workgroup_size(8, 8)
fn voxelize_terrain(@builtin(global_invocation_id) gid: vec3u) {
  let n = vec3i(V.n);
  let i = i32(gid.x);
  let k = i32(gid.y);
  if (i >= n.x || k >= n.z) { return; }
  let top = ground[k * n.x + i];
  // One correctly rounded product and a compare: the CPU twin gets the same cells.
  let rows = n.y - i32(V.edge_clear) - 1;
  for (var j = 0; j < rows; j++) {
    if ((f32(j) + 0.5) * V.h.y > top) { break; }
    atomicMax(&mask[cell_idx(vec3i(i, j, k), n)], VOL_TERRAIN_ID + 1u);
  }
}

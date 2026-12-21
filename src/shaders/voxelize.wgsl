// voxelize.wgsl — collider triangles from the yard asset → the solver's solid
// mask. Same rules as voxelizeCpu in src/volume/voxelize.ts (the CPU reference
// that check:volume compares this against cell by cell):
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
// Mask value: 0 fluid, id + 1 inside collider id (atomicMax: the larger id wins),
// VOL_TERRAIN_ID + 1 (dim3.wgsl) in the ground.
// Assembled as: generated prelude + common + dim3 + grid + this file.

struct VoxU {
  n              : vec3u,
  object_count   : u32,
  h              : vec3f,
  triangle_count : u32,
  edge_clear     : u32,
  _pad0          : u32,
  _pad1          : u32,
  _pad2          : u32,
};

@group(0) @binding(0) var<uniform> V : VoxU;
// Three vec4f per triangle: xyz, w = collider index.
@group(0) @binding(1) var<storage, read> verts : array<vec4f>;
// Per collider: first triangle, triangle count, mode (0 volume, 1 surface), 0.
@group(0) @binding(2) var<storage, read> objects : array<vec4u>;
@group(0) @binding(3) var<storage, read_write> mask : array<atomic<u32>>;
// Ground height (m) at each column centre, index k * nx + i.
@group(0) @binding(4) var<storage, read> ground : array<f32>;

const ROW_WORDS : u32 = 4u; // 128 rows (MAX_VOXEL_ROWS)

fn voxelizable(c: vec3i) -> bool {
  let n = vec3i(V.n);
  let e = i32(V.edge_clear);
  return c.x >= e && c.x < n.x - e && c.z >= e && c.z < n.z - e && c.y < n.y - e - 1;
}

fn mark(c: vec3i, id: u32) {
  if (!voxelizable(c)) { return; }
  atomicMax(&mask[cell_idx(c, vec3i(V.n))], id + 1u);
}

// Edge u→v owns points exactly on it (exactly one of an edge and its reverse does).
fn owns_edge(d: vec2f) -> bool {
  return d.y < 0.0 || (d.y == 0.0 && d.x > 0.0);
}

fn edge_fn(u: vec2f, v: vec2f, p: vec2f) -> f32 {
  return (v.x - u.x) * (p.y - u.y) - (v.y - u.y) * (p.x - u.x);
}

fn inside_edge(w: f32, d: vec2f) -> bool {
  return w > 0.0 || (w == 0.0 && owns_edge(d));
}

// x = 1 when the vertical line through p (x, z) crosses triangle t, y = its height.
fn crossing(t: u32, p: vec2f) -> vec2f {
  let a = verts[t * 3u].xyz;
  var b = verts[t * 3u + 1u].xyz;
  var c = verts[t * 3u + 2u].xyz;
  let area = (b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x);
  if (abs(area) < 1.0e-12) { return vec2f(0.0); }
  if (area < 0.0) {
    let tmp = b;
    b = c;
    c = tmp;
  }
  let w0 = edge_fn(b.xz, c.xz, p);
  let w1 = edge_fn(c.xz, a.xz, p);
  let w2 = edge_fn(a.xz, b.xz, p);
  if (!inside_edge(w0, c.xz - b.xz) || !inside_edge(w1, a.xz - c.xz) || !inside_edge(w2, b.xz - a.xz)) {
    return vec2f(0.0);
  }
  return vec2f(1.0, (w0 * a.y + w1 * b.y + w2 * c.y) / (w0 + w1 + w2));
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
  let p = vec2f((f32(i) + 0.5) * V.h.x, (f32(k) + 0.5) * V.h.z);
  for (var o = 0u; o < V.object_count; o++) {
    let ob = objects[o];
    if (ob.z != 0u) { continue; }
    var bits = array<u32, 4>(0u, 0u, 0u, 0u);
    var hit = false;
    for (var t = ob.x; t < ob.x + ob.y; t++) {
      let cr = crossing(t, p);
      if (cr.x == 0.0) { continue; }
      hit = true;
      let jh = clamp(i32(floor(cr.y / V.h.y - 0.5)) + 1, 0, n.y);
      flip_from(&bits, u32(jh), u32(n.y));
    }
    if (!hit) { continue; }
    for (var j = 0; j < n.y; j++) {
      if (((bits[u32(j) / 32u] >> (u32(j) % 32u)) & 1u) != 0u) { mark(vec3i(i, j, k), o); }
    }
  }
}

// Separating-axis triangle / box overlap; touching counts as overlap.
fn separated(L: vec3f, v0: vec3f, v1: vec3f, v2: vec3f, half: vec3f) -> bool {
  let p0 = dot(L, v0);
  let p1 = dot(L, v1);
  let p2 = dot(L, v2);
  let r = dot(half, abs(L));
  return min(p0, min(p1, p2)) > r || max(p0, max(p1, p2)) < -r;
}

fn triangle_touches_box(a: vec3f, b: vec3f, c: vec3f, center: vec3f, half: vec3f) -> bool {
  let v0 = a - center;
  let v1 = b - center;
  let v2 = c - center;
  if (any(min(v0, min(v1, v2)) > half) || any(max(v0, max(v1, v2)) < -half)) { return false; }
  let e0 = v1 - v0;
  let e1 = v2 - v1;
  let e2 = v0 - v2;
  // Same component formula as the CPU reference (not cross()) so both round alike.
  let nrm = vec3f(e0.y * e1.z - e0.z * e1.y, e0.z * e1.x - e0.x * e1.z, e0.x * e1.y - e0.y * e1.x);
  if (separated(nrm, v0, v1, v2, half)) { return false; }
  var edges = array<vec3f, 3>(e0, e1, e2);
  for (var q = 0u; q < 3u; q++) {
    let ed = edges[q];
    if (separated(vec3f(0.0, -ed.z, ed.y), v0, v1, v2, half)) { return false; }
    if (separated(vec3f(ed.z, 0.0, -ed.x), v0, v1, v2, half)) { return false; }
    if (separated(vec3f(-ed.y, ed.x, 0.0), v0, v1, v2, half)) { return false; }
  }
  return true;
}

@compute @workgroup_size(64)
fn voxelize_surface(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x;
  if (t >= V.triangle_count) { return; }
  let va = verts[t * 3u];
  let id = u32(va.w);
  if (id >= V.object_count || objects[id].z != 1u) { return; }
  let a = va.xyz;
  let b = verts[t * 3u + 1u].xyz;
  let c = verts[t * 3u + 2u].xyz;
  let n = vec3i(V.n);
  let c0 = max(vec3i(floor(min(a, min(b, c)) / V.h)), vec3i(0));
  let c1 = min(vec3i(floor(max(a, max(b, c)) / V.h)), n - 1);
  let half = 0.5 * V.h;
  for (var k = c0.z; k <= c1.z; k++) {
    for (var j = c0.y; j <= c1.y; j++) {
      for (var i = c0.x; i <= c1.x; i++) {
        let cell = vec3i(i, j, k);
        if (!voxelizable(cell)) { continue; }
        let center = (vec3f(cell) + 0.5) * V.h;
        if (triangle_touches_box(a, b, c, center, half)) { mark(cell, id); }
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

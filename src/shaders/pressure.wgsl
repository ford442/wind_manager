// pressure.wgsl — divergence, the multigrid smoother and transfers, and the
// velocity projection.
//
// Two discretizations, picked by the variant's `projection` policy (each is a
// pair of entry points; the multigrid passes are shared):
//
// - centred (slice): the exact collocated projection. A = h² GᵀG with central
//   differences, so A couples a node to its neighbours two cells away and
//   splits into four interleaved sub-grids; src/sim/pressure.ts builds it per
//   level (edges to x+1, y+1, x+2, y+2) with MG_STRIDE = 2 aggregation.
// - face (volume): an approximate projection. Face velocities are cell
//   averages, A is the compact face Laplacian (edges to x+1, y+1, z+1, built
//   by src/volume/pressure.ts, which explains why), and each cell velocity is
//   corrected by the average of its two face pressure gradients. Edge weights
//   are in units of h.x, so a non-cubic cell only changes the weights.

@group(0) @binding(1) var<storage, read_write> vel : array<VelCell>;
// Pressure storage precision (src/solver/variant.ts `solverPrelude`): f32,
// unless the device has shader-f16 and asks for it; then the coarse multigrid
// levels store p and rhs as f16 (LevelScalar in their module, CoarseScalar
// where a finer level writes or reads them). Arithmetic is always f32.
@group(0) @binding(2) var<storage, read_write> rhs : array<LevelScalar>;
@group(0) @binding(3) var<storage, read> p_in : array<LevelScalar>;
@group(0) @binding(4) var<storage, read_write> p_out : array<LevelScalar>;
@group(0) @binding(5) var<storage, read> solid : array<u32>;
@group(0) @binding(6) var<uniform> L : Level;
@group(0) @binding(7) var<storage, read> graph : array<PressureNode>;
@group(0) @binding(8) var<storage, read> coarse_p : array<CoarseScalar>;
@group(0) @binding(9) var<storage, read_write> coarse_rhs : array<CoarseScalar>;
@group(0) @binding(10) var<storage, read_write> coarse_zero : array<CoarseScalar>;

fn p_at(k: u32) -> f32 { return f32(p_in[k]); }
fn rhs_at(k: u32) -> f32 { return f32(rhs[k]); }

// ---- centred (slice) ------------------------------------------------------

// Velocity component a of cell c takes part in the centred gradient: the cell
// and both neighbours along a are fluid. Open sides and the open top count
// as fluid; the floor does not.
fn free_axis(c: VecNi, a: u32) -> bool {
  let n = grid_n();
  let e = axis_unit(a);
  if (!fluid(c)) { return false; }
  var lo : bool;
  if (a == 1u) {
    lo = c.y > 0 && fluid(c - e);
  } else {
    lo = c[a] == 0 || fluid(c - e);
  }
  return lo && (c[a] == n[a] - 1 || fluid(c + e));
}

fn u_axis(c: VecNi, a: u32) -> f32 {
  if (!free_axis(c, a)) { return 0.0; }
  return vel[cell_idx(c, grid_n())][a];
}

// Free side rows of one y parity in the x = i column.
fn side_rows(i: i32, parity: i32) -> f32 {
  var c = VecNi(0);
  c.x = i;
  var count = 0.0;
  for (var j = parity; j < grid_n().y; j += 2) {
    c.y = j;
    if (free_axis(c, 0u)) { count += 1.0; }
  }
  return count;
}

// Ambient wind through the side of boundary cell c (m/s, +x): the wind on the
// upwind side, and downwind whatever carries the same air out again. The rows
// of one y parity form a system of their own, closed at the top, so what
// comes in must leave through the sides; where terrain makes the two side
// columns unequal the outflow is scaled to match (twin of sideFlux,
// src/sim/pressure.ts).
fn side_flux(c: VecNi, wx: f32) -> f32 {
  let upwind = select(grid_n().x - 1, 0, wx > 0.0);
  if (c.x == upwind) { return wx; }
  return wx * side_rows(upwind, c.y % 2) / side_rows(c.x, c.y % 2);
}

// Cold start: the V-cycles start from p = 0.
@compute @workgroup_size(WG_X, WG_Y, WG_Z)
fn divergence_centred(@builtin(global_invocation_id) gid: vec3u) {
  let n = grid_n();
  let c = cell_of_gid(gid);
  if (!inside(c, n)) { return; }
  let k = cell_idx(c, n);
  p_out[k] = 0.0;
  rhs[k] = 0.0;
  if (!fluid(c)) { return; }
  // h Gᵀu: the negative divergence, including side-gradient boundary rows.
  var d = u_axis(c - axis_unit(0u), 0u) - u_axis(c + axis_unit(0u), 0u);
  for (var a = 1u; a < DIM; a++) {
    d += u_axis(c - axis_unit(a), a);
    d -= u_axis(c + axis_unit(a), a);
  }
  for (var a = 0u; a < DIM; a++) {
    if (a == 1u) { continue; }
    if (c[a] == 0) { d -= u_axis(c, a); }
    if (c[a] == n[a] - 1) { d += u_axis(c, a); }
  }
  // Ambient wind crosses the sides: their rows prescribe its flux, and stay
  // closed to departures from it as in calm air. (The slice's wind is along x.)
  let wx = ambient_wind().x;
  if (wx != 0.0 && (c.x == 0 || c.x == n.x - 1) && free_axis(c, 0u)) {
    d += select(-2.0, 2.0, c.x == 0) * side_flux(c, wx);
  }
  rhs[k] = LevelScalar(0.5 * cell_h().x * d);
}

@compute @workgroup_size(WG_X, WG_Y, WG_Z)
fn project_centred(@builtin(global_invocation_id) gid: vec3u) {
  let n = grid_n();
  let c = cell_of_gid(gid);
  if (!inside(c, n)) { return; }
  let k = cell_idx(c, n);
  if (!fluid(c)) { vel[k] = VelCell(0.0); return; }
  let h = cell_h();
  var v = VecN(0.0);
  for (var a = 0u; a < DIM; a++) {
    if (!free_axis(c, a)) { continue; }
    let e = axis_unit(a);
    var hi = 0.0;
    var lo = 0.0;
    if (a == 1u) {
      // Zero ghost pressure above the open top.
      if (c.y + 1 < n.y) { hi = p_at(u32(cell_idx(c + e, n))); }
      lo = p_at(u32(cell_idx(c - e, n)));
    } else {
      hi = p_at(u32(cell_idx(min(c + e, n - 1), n)));
      lo = p_at(u32(cell_idx(max(c - e, VecNi(0)), n)));
    }
    v[a] = vel[k][a] - 0.5 * (hi - lo) / h[a];
  }
  vel[k] = widen(v);
}

// ---- face (volume) --------------------------------------------------------

// Face velocity on the `dir` (+1 / -1) face of fluid cell c along axis a:
// the average with a fluid neighbour, 0 on a solid face or the floor, the
// cell's own value on the open sides and top.
fn face_u(c: VecNi, a: u32, dir: i32) -> f32 {
  let n = grid_n();
  let o = c + axis_unit(a) * dir;
  let u = vel[cell_idx(c, n)][a];
  if (!inside(o, n)) {
    if (a == 1u && dir < 0) { return 0.0; }
    return u;
  }
  if (!fluid(o)) { return 0.0; }
  return 0.5 * (u + vel[cell_idx(o, n)][a]);
}

// Warm start: p keeps the previous substep's pressure.
@compute @workgroup_size(WG_X, WG_Y, WG_Z)
fn divergence_face(@builtin(global_invocation_id) gid: vec3u) {
  let n = grid_n();
  let c = cell_of_gid(gid);
  if (!inside(c, n)) { return; }
  let k = cell_idx(c, n);
  rhs[k] = 0.0;
  if (!fluid(c)) { return; }
  let h = cell_h();
  var div = 0.0;
  for (var a = 0u; a < DIM; a++) {
    div += (face_u(c, a, 1) - face_u(c, a, -1)) / h[a];
  }
  // A p = -h.x² D_f u_f  (A is the positive form of -D_f G_f, in units of h.x).
  rhs[k] = LevelScalar(-h.x * h.x * div);
}

// Pressure gradient on the `dir` face of fluid cell c along axis a: zero on
// solid faces, the floor and the open sides (Neumann); zero ghost pressure
// above the top.
fn face_grad(c: VecNi, k: i32, a: u32, dir: i32) -> f32 {
  let n = grid_n();
  let h = cell_h();
  let o = c + axis_unit(a) * dir;
  if (!inside(o, n)) {
    if (a == 1u && dir > 0) { return (0.0 - p_at(u32(k))) / h.y; }
    return 0.0;
  }
  if (!fluid(o)) { return 0.0; }
  return f32(dir) * (p_at(u32(cell_idx(o, n))) - p_at(u32(k))) / h[a];
}

@compute @workgroup_size(WG_X, WG_Y, WG_Z)
fn project_face(@builtin(global_invocation_id) gid: vec3u) {
  let n = grid_n();
  let c = cell_of_gid(gid);
  if (!inside(c, n)) { return; }
  let k = cell_idx(c, n);
  if (!fluid(c)) { vel[k] = VelCell(0.0); return; }
  var v = narrow(vel[k]);
  for (var a = 0u; a < DIM; a++) {
    v[a] -= 0.5 * (face_grad(c, k, a, 1) + face_grad(c, k, a, -1));
  }
  // No flow into a wall: drop the component pointing into a solid neighbour
  // or the floor (as `boundaries` does before the solve).
  for (var a = 0u; a < DIM; a++) {
    let e = axis_unit(a);
    if (inside(c + e, n) && !fluid(c + e)) { v[a] = min(v[a], 0.0); }
    if (inside(c - e, n) && !fluid(c - e)) { v[a] = max(v[a], 0.0); }
  }
  if (c.y == 0) { v.y = 0.0; }
  vel[k] = widen(v);
}

// ---- multigrid (both) -----------------------------------------------------
//
// Level L of size L.n; graph nodes store their edges to the higher
// neighbours (EDGES of them, see edge_offset), so a node's sum also walks
// back along the lower neighbours' edges.

fn level_n() -> vec3u {
  return to3u(L.n, 1u);
}

fn level_index(g: vec3u) -> u32 {
  let n = level_n();
  return (g.z * n.y + g.y) * n.x + g.x;
}

fn level_inside(g: vec3u) -> bool {
  let n = level_n();
  return g.x < n.x && g.y < n.y && g.z < n.z;
}

// Index offset of graph edge d: x+1, y+1, x+2, y+2 for the centred slice
// stencil; x+1, y+1, z+1 for the volume's face stencil.
fn edge_offset(d: u32) -> u32 {
  let n = level_n();
  if (DIM == 2u) {
    let offsets = array<u32, 4>(1u, n.x, 2u, 2u * n.x);
    return offsets[d];
  }
  let offsets = array<u32, 3>(1u, n.x, n.x * n.y);
  return offsets[d];
}

fn neighbour_sum(k: u32) -> f32 {
  var sum = 0.0;
  for (var d = 0u; d < EDGES; d++) {
    let off = edge_offset(d);
    let w = graph[k].edges[d];
    if (w > 0.0) { sum += w * p_at(k + off); }
    if (k >= off) {
      let nb = k - off;
      let back = graph[nb].edges[d];
      if (back > 0.0) { sum += back * p_at(nb); }
    }
  }
  return sum;
}

@compute @workgroup_size(WG_X, WG_Y, WG_Z)
fn pressure_smooth(@builtin(global_invocation_id) gid: vec3u) {
  if (!level_inside(gid)) { return; }
  let k = level_index(gid);
  let diagonal = graph[k].diagonal;
  p_out[k] = 0.0;
  if (graph[k].fluid == 0u || diagonal <= 0.0) { return; }
  // Weighted Jacobi damps the high-frequency error before restriction.
  p_out[k] = LevelScalar(mix(p_at(k), (rhs_at(k) + neighbour_sum(k)) / diagonal, MG_OMEGA));
}

// Coarse node g aggregates 2^DIM fine nodes. With MG_STRIDE s, along each axis
// the children of g are 2s (g / s) + g % s and that + s: s = 1 is the plain
// 2×2(×2) block, s = 2 keeps the centred stencil's interleaved sub-grids apart.
@compute @workgroup_size(WG_X, WG_Y, WG_Z)
fn restrict_residual(@builtin(global_invocation_id) gid: vec3u) {
  let n = level_n();
  let cn = to3u(L.n / 2u, 1u);
  if (gid.x >= cn.x || gid.y >= cn.y || gid.z >= cn.z) { return; }
  let ck = (gid.z * cn.y + gid.y) * cn.x + gid.x;
  let base = 2u * MG_STRIDE * (gid / MG_STRIDE) + gid % MG_STRIDE;
  var residual = 0.0;
  for (var c = 0u; c < CORNERS; c++) {
    var f = base;
    for (var a = 0u; a < DIM; a++) {
      f[a] += MG_STRIDE * ((c >> a) & 1u);
    }
    let k = level_index(f);
    if (graph[k].fluid != 0u) {
      residual += rhs_at(k) - graph[k].diagonal * p_at(k) + neighbour_sum(k);
    }
  }
  coarse_rhs[ck] = CoarseScalar(residual);
  coarse_zero[ck] = 0.0;
}

@compute @workgroup_size(WG_X, WG_Y, WG_Z)
fn prolongate(@builtin(global_invocation_id) gid: vec3u) {
  if (!level_inside(gid)) { return; }
  let k = level_index(gid);
  // Inactive coarse aggregates have identically zero correction.
  if (graph[k].fluid != 0u) {
    let cn = to3u(L.n / 2u, 1u);
    let pc = MG_STRIDE * (gid / (2u * MG_STRIDE)) + gid % MG_STRIDE;
    p_out[k] = LevelScalar(f32(p_out[k]) + MG_OVERCORRECT * f32(coarse_p[(pc.z * cn.y + pc.y) * cn.x + pc.x]));
  }
}

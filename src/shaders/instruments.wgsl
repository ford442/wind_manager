// instruments.wgsl — what the tool measures, for the slice (DIM = 2) and the
// yard volume (DIM = 3). Assembled like a solver stage (generated prelude +
// common + dim2|dim3 + grid + solver + this file); src/instruments/ drives it.
//
// Every reduction here is a fixed tree (strided per-thread sums, then halving
// in workgroup memory), never a float atomic, so a run measures the same
// numbers every time it is replayed.
//
// In each substep, between the drop update and `apply` (src/solver/solver.ts):
//   budget_partial  one thread per cell: the vapour the drops released into
//                   the cell this substep, exactly as `apply` will add it
//                   (fixed point, clamped the same way), summed per workgroup
//                   in 64-bit integers;
//   budget_total    one workgroup: adds the substep's total to the running sum.
//
// Once per frame, after the substeps (src/instruments/gpu.ts):
//   cells_partial   one thread per cell: non-finite count, T range, max |u|,
//                   vapour excess Σ(q − q_amb)V and heat deficit Σ(T_amb − T)V;
//   columns_partial one thread per ground column: the cold pool (contiguous
//                   cells from the ground with ΔT_v < −threshold), its depth
//                   and buoyancy integral ∫ g ΔT_v / T_v dz, the strongest
//                   horizontal wind in the ground layer, and how far from the
//                   source the cold air and the outward gust reach, per sector
//                   (winds relative to the ambient wind);
//   finalize        one workgroup: reduce both sets of partials and sample
//                   the probes (anemometer / thermometer / hygrometer).
//
// `out` (u32 words, floats bit-cast; layout in src/instruments/layout.ts):
//   [0, NV)          the reduced values, in the order of the VAL_* constants
//   20, 21           evaporated vapour since reset: Σ raw acc_qt (u64 lo, hi)
//   32 + 8 i …       probe i: u, v, w, |u|, T, q, RH (%), inside a solid (0/1)

@group(0) @binding(1) var<storage, read> vel : array<VelCell>;
@group(0) @binding(2) var<storage, read> tf : array<f32>;
@group(0) @binding(3) var<storage, read> qf : array<f32>;
// [q, T] fixed point per cell, as droplets.wgsl `deposit` accumulates it.
@group(0) @binding(4) var<storage, read> acc_qt : array<i32>;
@group(0) @binding(5) var<storage, read> solid : array<u32>;
@group(0) @binding(6) var<storage, read_write> partials : array<u32>;
@group(0) @binding(7) var<storage, read_write> out : array<u32>;
@group(0) @binding(8) var<uniform> I : InstrumentParams;

const MAX_PROBES : u32 = 16u;

struct InstrumentParams {
  // First water emitter (x, y, z; w = 1 when there is one): fronts are
  // measured from here.
  source      : vec4f,
  // ΔT_v (K, positive) below ambient that counts as cold-pool air.
  cold_dtv    : f32,
  // Height above the ground (m) of the layer whose strongest wind is the
  // "max outflow" (at least the ground cell).
  layer_h     : f32,
  // Outward ground speed (m/s) that marks the gust front.
  front_speed : f32,
  probe_count : u32,
  // Probe positions (x, y, z; w unused).
  probes      : array<vec4f, MAX_PROBES>,
};

const IWG : u32 = 128u;

// Reduced values (one record per workgroup in `partials`, then in `out`).
const VAL_BAD       : u32 = 0u;  // non-finite cells                 sum
const VAL_MIN_T     : u32 = 1u;  // min T (°C)                        min
const VAL_MAX_T     : u32 = 2u;  // max T (°C)                        max
const VAL_MAX_SPEED : u32 = 3u;  // max |u| (m/s)                     max
const VAL_Q_EXCESS  : u32 = 4u;  // Σ (q − q_amb) V (m³)              sum
const VAL_T_DEFICIT : u32 = 5u;  // Σ (T_amb − T) V (K m³)            sum
const VAL_COLD_COLS : u32 = 6u;  // columns with cold-pool air        sum
const VAL_DEPTH     : u32 = 7u;  // Σ cold-pool depth (m)             sum
const VAL_MAX_DEPTH : u32 = 8u;  // deepest cold pool (m)             max
const VAL_BUOY      : u32 = 9u;  // Σ ∫ g ΔT_v / T_v dz (m²/s²)       sum
const VAL_OUTFLOW   : u32 = 10u; // max horizontal wind − ambient, ground layer max
const VAL_COLD_FRONT: u32 = 11u; // 4 sectors (−x, +x, −z, +z) (m)    max
const VAL_GUST_FRONT: u32 = 15u; // 4 sectors (m)                     max
const NV            : u32 = 19u;
const CELL_VALS     : u32 = 6u;  // [0, 6): the cell pass; [6, NV): columns

const OUT_EVAP  : u32 = 20u;
const OUT_PROBE : u32 = 32u;
const PROBE_WORDS : u32 = 8u;

const BIG : f32 = 1.0e30;

// apply_scatter.wgsl `apply` adds clamp(dq, 0, 5e-3) with dq = raw / SCALE_Q.
const RAW_Q_MAX : i32 = 50000000; // 5e-3 * SCALE_Q

const OP_SUM : u32 = 0u;
const OP_MIN : u32 = 1u;
const OP_MAX : u32 = 2u;

fn op_of(v: u32) -> u32 {
  if (v == VAL_MIN_T) { return OP_MIN; }
  if (v == VAL_MAX_T || v == VAL_MAX_SPEED || v == VAL_MAX_DEPTH || v >= VAL_OUTFLOW) { return OP_MAX; }
  return OP_SUM;
}

fn identity(v: u32) -> f32 {
  let op = op_of(v);
  if (op == OP_MIN) { return BIG; }
  if (op == OP_MAX) { return -BIG; }
  return 0.0;
}

fn combine(v: u32, a: f32, b: f32) -> f32 {
  let op = op_of(v);
  if (op == OP_MIN) { return min(a, b); }
  if (op == OP_MAX) { return max(a, b); }
  return a + b;
}

// Exponent all ones: inf or NaN. A bit test, because WGSL lets the compiler
// assume floats are finite (x != x may be folded away).
fn non_finite(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u;
}

fn groups(count: u32) -> u32 {
  return (count + IWG - 1u) / IWG;
}

fn cell_groups() -> u32 {
  return groups(cell_count());
}

fn column_groups() -> u32 {
  return groups(floor_slot_count());
}

// `partials`: [budget: 2 words × cell groups | cells: NV × cell groups | columns: NV × column groups].
fn cell_base() -> u32 {
  return 2u * cell_groups();
}

fn column_base() -> u32 {
  return cell_base() + NV * cell_groups();
}

// --- workgroup reductions ----------------------------------------------------

var<workgroup> red : array<f32, 2432>; // NV * IWG
var<workgroup> red64 : array<vec2u, IWG>;

// Halve values [v0, v1) of `red` down to slot 0. Called from uniform control flow.
fn reduce_tree(tid: u32, v0: u32, v1: u32) {
  for (var s = IWG / 2u; s > 0u; s = s >> 1u) {
    workgroupBarrier();
    if (tid < s) {
      for (var v = v0; v < v1; v++) {
        red[v * IWG + tid] = combine(v, red[v * IWG + tid], red[v * IWG + tid + s]);
      }
    }
  }
  workgroupBarrier();
}

fn add64(a: vec2u, b: vec2u) -> vec2u {
  let lo = a.x + b.x;
  return vec2u(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}

fn reduce64(tid: u32) {
  for (var s = IWG / 2u; s > 0u; s = s >> 1u) {
    workgroupBarrier();
    if (tid < s) {
      red64[tid] = add64(red64[tid], red64[tid + s]);
    }
  }
  workgroupBarrier();
}

// --- evaporation budget (inside each substep) --------------------------------

@compute @workgroup_size(128)
fn budget_partial(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_index) tid: u32,
  @builtin(workgroup_id) wg: vec3u,
) {
  var raw = 0u;
  let k = gid.x;
  if (k < cell_count() && solid[k] == 0u) {
    raw = u32(clamp(acc_qt[2u * k], 0, RAW_Q_MAX));
  }
  red64[tid] = vec2u(raw, 0u);
  reduce64(tid);
  if (tid == 0u) {
    partials[2u * wg.x] = red64[0].x;
    partials[2u * wg.x + 1u] = red64[0].y;
  }
}

@compute @workgroup_size(128)
fn budget_total(@builtin(local_invocation_index) tid: u32) {
  var acc = vec2u(0u);
  let n = cell_groups();
  for (var g = tid; g < n; g += IWG) {
    acc = add64(acc, vec2u(partials[2u * g], partials[2u * g + 1u]));
  }
  red64[tid] = acc;
  reduce64(tid);
  if (tid == 0u) {
    let sum = add64(vec2u(out[OUT_EVAP], out[OUT_EVAP + 1u]), red64[0]);
    out[OUT_EVAP] = sum.x;
    out[OUT_EVAP + 1u] = sum.y;
  }
}

// --- frame pass ------------------------------------------------------------

fn clear_values(tid: u32, v0: u32, v1: u32) {
  for (var v = v0; v < v1; v++) {
    red[v * IWG + tid] = identity(v);
  }
}

@compute @workgroup_size(128)
fn cells_partial(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_index) tid: u32,
  @builtin(workgroup_id) wg: vec3u,
) {
  clear_values(tid, 0u, CELL_VALS);
  let k = gid.x;
  if (k < cell_count() && solid[k] == 0u) {
    let t = tf[k];
    let q = qf[k];
    let u = narrow(vel[k]);
    var bad = non_finite(t) || non_finite(q);
    for (var a = 0u; a < DIM; a++) {
      bad = bad || non_finite(u[a]);
    }
    if (bad) {
      red[VAL_BAD * IWG + tid] = 1.0;
    } else {
      let vol = cell_volume();
      red[VAL_MIN_T * IWG + tid] = t;
      red[VAL_MAX_T * IWG + tid] = t;
      red[VAL_MAX_SPEED * IWG + tid] = length(u);
      red[VAL_Q_EXCESS * IWG + tid] = (q - P.q_amb) * vol;
      red[VAL_T_DEFICIT * IWG + tid] = (P.t_amb - t) * vol;
    }
  }
  reduce_tree(tid, 0u, CELL_VALS);
  if (tid == 0u) {
    for (var v = 0u; v < CELL_VALS; v++) {
      partials[cell_base() + wg.x * NV + v] = bitcast<u32>(red[v * IWG]);
    }
  }
}

// Horizontal components of a velocity (x, and z in 3D).
fn horizontal(u: VecN) -> vec2f {
  var h = vec2f(u.x, 0.0);
  for (var a = 2u; a < DIM; a++) {
    h.y = u[a];
  }
  return h;
}

fn column_values(tid: u32, f: u32) {
  let n = grid_n();
  let h = cell_h();
  let j0 = ground_row(i32(f));
  let base = floor_cell(i32(f), j0);
  if (!fluid(base)) { return; }

  // Column centre in the horizontal plane (z = 0 in the slice).
  var c = vec2f((f32(base.x) + 0.5) * h.x, 0.0);
  for (var a = 2u; a < DIM; a++) {
    c.y = (f32(base[a]) + 0.5) * h[a];
  }

  let tv_amb = virt_temp(P.t_amb, P.q_amb);
  var depth = 0.0;
  var buoy = 0.0;
  var outflow = 0.0;
  var ground_u = vec2f(0.0);
  var ground_n = 0.0;
  var cold = true;
  for (var j = j0; j < n.y; j++) {
    var cell = base;
    cell.y = j;
    if (!fluid(cell)) { break; }
    let k = cell_idx(cell, n);
    // The outflow is what the spray adds to the ambient wind.
    let uh = horizontal(narrow(vel[k]) - ambient_wind());
    let above = (f32(j - j0) + 0.5) * h.y;
    if (j == j0 || above < I.layer_h) {
      outflow = max(outflow, length(uh));
    }
    if (j < j0 + 2) {
      ground_u += uh;
      ground_n += 1.0;
    }
    if (cold) {
      let dtv = virt_temp(tf[k], qf[k]) - tv_amb;
      if (dtv < -I.cold_dtv) {
        depth += h.y;
        buoy += G_ACC * (-dtv) / tv_amb * h.y;
      } else {
        cold = false;
      }
    }
    if (!cold && above >= I.layer_h && j >= j0 + 1) { break; }
  }

  red[VAL_OUTFLOW * IWG + tid] = outflow;
  if (depth > 0.0) {
    red[VAL_COLD_COLS * IWG + tid] = 1.0;
    red[VAL_DEPTH * IWG + tid] = depth;
    red[VAL_MAX_DEPTH * IWG + tid] = depth;
    red[VAL_BUOY * IWG + tid] = buoy;
  }
  if (I.source.w < 0.5) { return; }

  var src = vec2f(I.source.x, 0.0);
  if (DIM == 3u) { src.y = I.source.z; }
  let d = c - src;
  let r = length(d);
  var sector = 0u;
  if (abs(d.x) >= abs(d.y)) {
    sector = select(1u, 0u, d.x < 0.0);
  } else {
    sector = select(3u, 2u, d.y < 0.0);
  }
  if (depth > 0.0) {
    red[(VAL_COLD_FRONT + sector) * IWG + tid] = r;
  }
  if (r > 1.0e-6 && ground_n > 0.0 && dot(ground_u / ground_n, d / r) > I.front_speed) {
    red[(VAL_GUST_FRONT + sector) * IWG + tid] = r;
  }
}

@compute @workgroup_size(128)
fn columns_partial(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_index) tid: u32,
  @builtin(workgroup_id) wg: vec3u,
) {
  clear_values(tid, CELL_VALS, NV);
  if (gid.x < floor_slot_count()) {
    column_values(tid, gid.x);
  }
  reduce_tree(tid, CELL_VALS, NV);
  if (tid == 0u) {
    for (var v = CELL_VALS; v < NV; v++) {
      partials[column_base() + wg.x * NV + v] = bitcast<u32>(red[v * IWG]);
    }
  }
}

fn sample_probe(i: u32) {
  let n = grid_n();
  let h = cell_h();
  var pos = VecN(0.0);
  for (var a = 0u; a < DIM; a++) {
    pos[a] = I.probes[i][a];
  }
  let st = stencil_at(pos, h, n);
  var us : array<VecN, CORNERS>;
  var ts : array<f32, CORNERS>;
  var qs : array<f32, CORNERS>;
  for (var c = 0u; c < CORNERS; c++) {
    let k = cell_idx(corner(st, c), n);
    us[c] = narrow(vel[k]);
    ts[c] = tf[k];
    qs[c] = qf[k];
  }
  let u = blend_v(st, us);
  let t = blend(st, ts);
  let q = blend(st, qs);
  var w = 0.0;
  for (var a = 2u; a < DIM; a++) {
    w = u[a];
  }
  let o = OUT_PROBE + i * PROBE_WORDS;
  out[o] = bitcast<u32>(u.x);
  out[o + 1u] = bitcast<u32>(u.y);
  out[o + 2u] = bitcast<u32>(w);
  out[o + 3u] = bitcast<u32>(length(u));
  out[o + 4u] = bitcast<u32>(t);
  out[o + 5u] = bitcast<u32>(q);
  out[o + 6u] = bitcast<u32>(100.0 * q / q_sat(t));
  out[o + 7u] = select(0u, 1u, solid_at(pos) >= 0);
}

// The hover / tap readout (src/instruments/readout.ts): the probes' own
// sampling at one point, into probes[0]'s slot of its own `out`.
@compute @workgroup_size(1)
fn sample_hover() {
  sample_probe(0u);
}

@compute @workgroup_size(128)
fn finalize(@builtin(local_invocation_index) tid: u32) {
  let cg = cell_groups();
  let colg = column_groups();
  for (var v = 0u; v < NV; v++) {
    var acc = identity(v);
    let cells = v < CELL_VALS;
    let count = select(colg, cg, cells);
    let b = select(column_base(), cell_base(), cells);
    for (var g = tid; g < count; g += IWG) {
      acc = combine(v, acc, bitcast<f32>(partials[b + g * NV + v]));
    }
    red[v * IWG + tid] = acc;
  }
  reduce_tree(tid, 0u, NV);
  if (tid == 0u) {
    for (var v = 0u; v < NV; v++) {
      out[v] = bitcast<u32>(red[v * IWG]);
    }
  }
  if (tid < min(I.probe_count, MAX_PROBES)) {
    sample_probe(tid);
  }
}

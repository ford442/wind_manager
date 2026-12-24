// buoyancy.wgsl — virtual-temperature buoyancy, damping, canopy drag, and the
// edge / wall pass before the pressure projection.

@group(0) @binding(1) var<storage, read_write> vel : array<VelCell>;
@group(0) @binding(2) var<storage, read_write> tf : array<f32>;
@group(0) @binding(3) var<storage, read_write> qf : array<f32>;
@group(0) @binding(4) var<storage, read> solid : array<u32>;

// Relative virtual-temperature anomaly of cell c, its row clamped to the grid.
fn tv_anom(c: VecNi) -> f32 {
  let n = grid_n();
  var cc = c;
  cc.y = clamp(c.y, 0, n.y - 1);
  let kk = cell_idx(cc, n);
  let tv_amb = virt_temp(P.t_amb, P.q_amb);
  return (virt_temp(tf[kk], qf[kk]) - tv_amb) / tv_amb;
}

// With BUOYANCY_Y_SPREAD (volume) the buoyancy is weighted [1/4, 1/2, 1/4] in
// y. The centred gradient makes p(j-1) - p(j+1) the integral of the buoyancy
// over [y(j-1), y(j+1)]: half of each neighbour and all of cell j. Without the
// weights the floor row's buoyancy (where spray cools the air most) never
// reaches the pressure, and a cold pool on the ground cannot push outward.
// That pass reads neighbours' T/q, so relaxation toward ambient then happens
// in `advect` (RELAX_IN_ADVECT) instead of here.
@compute @workgroup_size(WG_X, WG_Y, WG_Z)
fn buoyancy(@builtin(global_invocation_id) gid: vec3u) {
  let n = grid_n();
  let c = cell_of_gid(gid);
  if (!inside(c, n)) { return; }
  let k = cell_idx(c, n);
  if (solid[k] != 0u) { return; }

  var v = narrow(vel[k]);
  if (BUOYANCY_Y_SPREAD) {
    let up = axis_unit(1u);
    let b = 0.25 * tv_anom(c - up) + 0.5 * tv_anom(c) + 0.25 * tv_anom(c + up);
    v.y += P.dt * G_ACC * b;
  } else {
    let tv = virt_temp(tf[k], qf[k]);
    let tv_amb = virt_temp(P.t_amb, P.q_amb);
    v.y += P.dt * G_ACC * (tv - tv_amb) / tv_amb;
  }

  // Damping acts on the departure from the ambient wind, so the wind itself
  // neither decays nor needs a forcing.
  if (windy()) {
    let w = ambient_wind();
    v = w + (v - w) * (1.0 - P.damp * P.dt);
  } else {
    v *= 1.0 - P.damp * P.dt;
  }
  if (P.canopy_cd > 0.0) {
    // Porous canopy drag F = −C_d LAD |u| u, semi-implicit so a dense crown
    // slows the air without reversing it: u ← u / (1 + dt C_d LAD |u|).
    let lad = cell_lad(k);
    if (lad > 0.0) {
      v = v / (1.0 + P.dt * P.canopy_cd * lad * length(v));
    }
  }
  vel[k] = widen(v);
  if (!RELAX_IN_ADVECT) {
    tf[k] += (P.t_amb - tf[k]) * P.relax * P.dt;
    qf[k] += (P.q_amb - qf[k]) * P.relax * P.dt;
  }
}

// On a lateral (open) side of the domain.
fn on_side_edge(c: VecNi, n: VecNi) -> bool {
  for (var a = 0u; a < DIM; a++) {
    if (a != 1u && (c[a] == 0 || c[a] == n[a] - 1)) { return true; }
  }
  return false;
}

// Sponge of a zero-gradient side cell: its normal velocity `v` loses 8 % of
// its departure from the ambient component `w` (twin of edgeSponge,
// src/physics/wind.ts).
fn edge_sponge(v: f32, w: f32) -> f32 {
  return select(w + 0.92 * (v - w), v * 0.92, w == 0.0);
}

// Whether the ambient wind enters the domain at cell c: it lies on an upwind
// side (twin of windInflow, src/physics/wind.ts). Never in calm air.
fn wind_inflow(c: VecNi, n: VecNi) -> bool {
  let w = ambient_wind();
  for (var a = 0u; a < DIM; a++) {
    if (a == 1u) { continue; }
    if ((c[a] == 0 && w[a] > 0.0) || (c[a] == n[a] - 1 && w[a] < 0.0)) { return true; }
  }
  return false;
}

// Domain edges (open sides, open top, floor) and solid walls, before the
// projection. Edge cells copy their T/q/u from a cell further in, except where
// the ambient wind blows in: those are ambient air at the wind velocity. Solid cells
// copy T/q from their fluid neighbours. Solids are kept clear of the side and
// top edges (two cells in sim/solids.ts, three in volume/voxelize.ts EDGE_CLEAR), so no
// cell reads a neighbour that another thread in this dispatch rewrites:
// interior wall-side cells change only their own velocity, which nobody else
// reads here.
@compute @workgroup_size(WG_X, WG_Y, WG_Z)
fn boundaries(@builtin(global_invocation_id) gid: vec3u) {
  let n = grid_n();
  let c = cell_of_gid(gid);
  if (!inside(c, n)) { return; }
  let k = cell_idx(c, n);

  if (solid[k] != 0u) {
    // Inside a solid: no velocity. T/q are the mean of the fluid face
    // neighbours (ambient if buried), so samplers next to a wall read air.
    var t_sum = 0.0;
    var q_sum = 0.0;
    var cnt = 0.0;
    for (var a = 0u; a < DIM; a++) {
      for (var s = 0u; s < 2u; s++) {
        let o = select(c + axis_unit(a), c - axis_unit(a), s == 1u);
        if (!fluid(o)) { continue; }
        // Skip side-edge cells, which this pass rewrites. Only terrain
        // reaches the side edges (other solids are kept clear of them).
        if (on_side_edge(o, n)) { continue; }
        let kk = cell_idx(o, n);
        t_sum += tf[kk];
        q_sum += qf[kk];
        cnt += 1.0;
      }
    }
    vel[k] = VelCell(0.0);
    if (cnt > 0.0) {
      tf[k] = t_sum / cnt;
      qf[k] = q_sum / cnt;
    } else {
      tf[k] = P.t_amb;
      qf[k] = P.q_amb;
    }
    return;
  }

  // Bit a: a solid cell on the high / low side along axis a.
  var wall_hi = 0u;
  var wall_lo = 0u;
  for (var a = 0u; a < DIM; a++) {
    if (is_solid(c + axis_unit(a))) { wall_hi |= 1u << a; }
    if (is_solid(c - axis_unit(a))) { wall_lo |= 1u << a; }
  }
  let edge = any(c == VecNi(0)) || any(c == n - 1);
  if (!edge && (wall_hi | wall_lo) == 0u) { return; }

  var v = narrow(vel[k]);
  var t = tf[k];
  var q = qf[k];
  let top = c.y == n.y - 1;
  let wind = ambient_wind();

  if (EDGE_NEAREST_INTERIOR) {
    // Volume: zero gradient from the nearest cell on no edge (the floor is
    // not an edge here: floor cells stay on the floor).
    var src = c;
    var sides = 0u;
    for (var a = 0u; a < DIM; a++) {
      if (a == 1u) {
        if (top) { src.y = n.y - 2; }
      } else {
        src[a] = clamp(c[a], 1, n[a] - 2);
        if (c[a] == 0 || c[a] == n[a] - 1) { sides |= 1u << a; }
      }
    }
    if (sides != 0u || top) {
      let kk = cell_idx(src, n);
      v = narrow(vel[kk]);
      t = tf[kk];
      q = qf[kk];
      for (var a = 0u; a < DIM; a++) {
        if ((sides & (1u << a)) != 0u) { v[a] = edge_sponge(v[a], wind[a]); }
      }
      if (top) {
        t = mix(t, P.t_amb, 0.5);
        q = mix(q, P.q_amb, 0.5);
      }
    }
  } else {
    // Slice: a side cell copies the next cell in along its axis; the top row
    // then copies the row below it.
    for (var a = 0u; a < DIM; a++) {
      if (a == 1u || !(c[a] == 0 || c[a] == n[a] - 1)) { continue; }
      var src = c;
      src[a] = select(n[a] - 2, 1, c[a] == 0);
      let kk = cell_idx(src, n);
      v = narrow(vel[kk]);
      t = tf[kk];
      q = qf[kk];
      v[a] = edge_sponge(v[a], wind[a]);
    }
    if (top) {
      var src = c;
      src.y = n.y - 2;
      let kk = cell_idx(src, n);
      v = narrow(vel[kk]);
      t = mix(tf[kk], P.t_amb, 0.5);
      q = mix(qf[kk], P.q_amb, 0.5);
    }
  }
  if (wind_inflow(c, n)) {
    v = wind;
    t = P.t_amb;
    q = P.q_amb;
  }
  if (c.y == 0) { v.y = 0.0; }

  // Solid faces are walls: drop the velocity component that points into one.
  for (var a = 0u; a < DIM; a++) {
    if ((wall_hi & (1u << a)) != 0u) { v[a] = min(v[a], 0.0); }
    if ((wall_lo & (1u << a)) != 0u) { v[a] = max(v[a], 0.0); }
  }

  vel[k] = widen(v);
  tf[k] = t;
  qf[k] = q;
}

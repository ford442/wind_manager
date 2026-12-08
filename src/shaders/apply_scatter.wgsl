// apply_scatter.wgsl — apply the droplet scatter to u, T, q, and update the
// surface wetness, for the slice (DIM = 2) and the yard volume (DIM = 3).
// The wetness pass is the `SPLASH_VAPORIZES` policy's: `apply_wet` (slice:
// ground columns, wall faces and the surface-humidity integral) or
// `apply_wet_evaporate` (volume: wet floor cells evaporate into the air).

@group(0) @binding(1) var<storage, read_write> vel : array<VelCell>;
@group(0) @binding(2) var<storage, read_write> tf : array<f32>;
@group(0) @binding(3) var<storage, read_write> qf : array<f32>;
// [q, T] per cell, fixed point (droplets.wgsl `deposit`).
@group(0) @binding(4) var<storage, read_write> acc_qt : array<atomic<i32>>;
@group(0) @binding(5) var<storage, read> solid : array<u32>;
@group(0) @binding(6) var<storage, read_write> acc_m : array<atomic<i32>>;
// Wetness slots (see droplets.wgsl) and their fixed-point accumulator.
@group(0) @binding(7) var<storage, read_write> wet : array<f32>;
@group(0) @binding(8) var<storage, read_write> acc_wet : array<atomic<i32>>;
// Slice only: slow-decay integral of surface humidity + splash per ground column.
@group(0) @binding(9) var<storage, read_write> q_dep : array<f32>;

@compute @workgroup_size(64)
fn apply(@builtin(global_invocation_id) gid: vec3u) {
  let k = i32(gid.x);
  if (gid.x >= cell_count()) { return; }

  let dq = f32(atomicExchange(&acc_qt[2 * k], 0)) / SCALE_Q;
  let dtemp = f32(atomicExchange(&acc_qt[2 * k + 1], 0)) / SCALE_T;
  var dv = VecN(0.0);
  for (var a = 0u; a < DIM; a++) {
    dv[a] = f32(atomicExchange(&acc_m[i32(DIM) * k + i32(a)], 0)) / SCALE_M;
  }
  // Deposits already skip solid cells; drop anything that still lands there.
  if (solid[k] != 0u) { return; }

  qf[k] = clamp(qf[k] + clamp(dq, 0.0, 5.0e-3), 0.0, 0.05);
  tf[k] = clamp(tf[k] + clamp(dtemp, -10.0, 10.0), P.t_amb - 40.0, P.t_amb + 40.0);
  let dvc = clamp(dv, VecN(-5.0), VecN(5.0));
  vel[k] = widen(clamp(narrow(vel[k]) + dvc, VecN(-40.0), VecN(40.0)));
}

// Take slot i's new water and let the old dry: returns (wetness, new water).
fn soak(i: i32) -> vec2f {
  let dw = f32(atomicExchange(&acc_wet[i], 0)) / SCALE_WET;
  let w = clamp(wet[i] * (1.0 - WET_DECAY * P.dt) + clamp(dw, 0.0, 0.65), 0.0, 1.0);
  wet[i] = w;
  return vec2f(w, dw);
}

// Slice: one thread per ground column, then one per solid face (wall wetness).
@compute @workgroup_size(64)
fn apply_wet(@builtin(global_invocation_id) gid: vec3u) {
  let i = i32(gid.x);
  let nx = i32(P.nx);
  if (gid.x >= P.nx + N_SOLIDS * N_SOLID_FACES) { return; }

  let dw = soak(i).y;
  if (i >= nx) { return; } // wall faces have no surface-humidity integral

  let k0 = cell_index(i, 0, nx);
  let k1 = cell_index(i, 1, nx);
  let q_surf = mix(qf[k0], qf[k1], 0.55);
  let q_ex = max(0.0, q_surf - P.q_amb);
  let splash = clamp(dw * 2.2, 0.0, 0.4);
  var dep = q_dep[i] * (1.0 - QDEP_DECAY * P.dt);
  dep += (q_ex * QDEP_INTEG + splash) * P.dt;
  q_dep[i] = clamp(dep, 0.0, 1.0);
}

// Wet ground evaporates into the cell above it at a surface transfer velocity
// (m/s), driven by the saturation deficit: the floor can cool the air to its
// wet-bulb temperature and no further.
const WET_EVAP_VEL : f32 = 0.005;

// Volume: one thread per floor cell.
@compute @workgroup_size(64)
fn apply_wet_evaporate(@builtin(global_invocation_id) gid: vec3u) {
  let n = grid_n();
  let floor_cells = cell_count() / u32(n.y);
  if (gid.x >= floor_cells) { return; }
  let i = i32(gid.x);
  let w = soak(i).x;
  // Floor slot i is cell (i % nx, 0, i / nx).
  let k = (i / n.x) * n.y * n.x + i % n.x;
  if (solid[k] != 0u || w <= 0.0) { return; }
  let deficit = max(0.0, q_sat(tf[k]) - qf[k]);
  let dq = min(deficit, w * WET_EVAP_VEL / cell_h().y * deficit * P.dt);
  qf[k] += dq;
  if (P.latent_on > 0.5) {
    tf[k] -= L_VAP * dq / CP_AIR;
  }
}

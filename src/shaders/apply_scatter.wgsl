// apply_scatter.wgsl — apply the droplet scatter to u, T, q, and update the
// surface wetness, for the slice (DIM = 2) and the yard volume (DIM = 3).
// The wetness pass is the `SPLASH_VAPORIZES` policy's: `apply_wet` (slice:
// ground columns, wall faces and the surface-humidity integral) or
// `apply_wet_evaporate` (volume: wet floor cells evaporate into the air).
// Optional passes: `canopy_evaporate` (wet leaves, when canopy drag is on) and
// `surface_energy` (the sun-heated ground skin).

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

  // The column's two lowest air rows (above the terrain, if any).
  let gr = ground_row(i);
  let k0 = cell_index(i, gr, nx);
  let k1 = cell_index(i, gr + 1, nx);
  let q_surf = mix(qf[k0], qf[k1], 0.55);
  let q_ex = max(0.0, q_surf - P.q_amb);
  let splash = clamp(dw * 2.2, 0.0, 0.4);
  var dep = q_dep[i] * (1.0 - QDEP_DECAY * P.dt);
  dep += (q_ex * QDEP_INTEG + splash) * P.dt;
  q_dep[i] = clamp(dep, 0.0, 1.0);
}

// Wet ground evaporates into the air cell above it at WET_EVAP_VEL (common.wgsl).

// Volume: one thread per floor cell.
@compute @workgroup_size(64)
fn apply_wet_evaporate(@builtin(global_invocation_id) gid: vec3u) {
  let n = grid_n();
  let floor_cells = cell_count() / u32(n.y);
  if (gid.x >= floor_cells) { return; }
  let i = i32(gid.x);
  let w = soak(i).x;
  // With the surface energy balance on, `surface_energy` evaporates the wet
  // ground with the skin's latent heat instead.
  if (P.seb_on > 0.5) { return; }
  // The column's lowest air cell: row 0 on flat ground, above the terrain.
  let k = cell_idx(floor_cell(i, ground_row(i)), n);
  if (solid[k] != 0u || w <= 0.0) { return; }
  let deficit = max(0.0, q_sat(tf[k]) - qf[k]);
  let dq = min(deficit, w * WET_EVAP_VEL / cell_h().y * deficit * P.dt);
  qf[k] += dq;
  if (P.latent_on > 0.5) {
    tf[k] -= L_VAP * dq / CP_AIR;
  }
}

// --- canopy: wet-leaf evaporation --------------------------------------------

// Two-sided leaf boundary-layer conductance for vapour (m/s):
// g_v = LEAF_GV √(max(|u|, LEAF_U_MIN) / LEAF_SIZE).
fn leaf_conductance(speed: f32) -> f32 {
  return LEAF_GV * sqrt(max(speed, LEAF_U_MIN) / LEAF_SIZE);
}

// Vapour (kg/kg) that leaves of density `lad` holding `water` kg/m³ give to
// air with saturation deficit `deficit` in `dt`: deficit (1 − exp(−LAD g_v
// f_wet dt)), f_wet = (W / W_max)^(2/3), at most the water held. Twin of
// canopyEvaporation (src/physics/canopy.ts).
fn canopy_evaporation(lad: f32, water: f32, speed: f32, deficit: f32, dt: f32) -> f32 {
  let cap = LEAF_WATER_CAP * lad;
  if (cap <= 0.0) { return 0.0; }
  let w = min(water, cap);
  let f_wet = pow(w / cap, 2.0 / 3.0);
  let dq = deficit * (1.0 - exp(-lad * leaf_conductance(speed) * f_wet * dt));
  return min(dq, w / RHO_AIR);
}

// One thread per cell: intercepted water joins the leaf film (capped at what
// the leaves hold; the rest drips off and is not tracked), and the film
// evaporates into the cell, cooling it.
@compute @workgroup_size(64)
fn canopy_evaporate(@builtin(global_invocation_id) gid: vec3u) {
  let k = i32(gid.x);
  if (gid.x >= cell_count()) { return; }
  let slot = canopy_slot(k);
  let dw = f32(atomicExchange(&acc_wet[slot], 0)) / SCALE_WET;
  let lad = cell_lad(k);
  if (lad <= 0.0 || solid[k] != 0u) {
    wet[slot] = 0.0;
    return;
  }
  var w = min(wet[slot] + max(dw, 0.0), LEAF_WATER_CAP * lad);
  if (w > 0.0) {
    let deficit = max(0.0, q_sat(tf[k]) - qf[k]);
    let dq = canopy_evaporation(lad, w, length(narrow(vel[k])), deficit, P.dt);
    qf[k] += dq;
    if (P.latent_on > 0.5) {
      tf[k] -= L_VAP * dq / CP_AIR;
    }
    w = max(0.0, w - dq * RHO_AIR);
  }
  wet[slot] = w;
}

// --- surface energy balance ---------------------------------------------------
// A thin ground skin per floor slot (temperature in the skin slots of `wet`):
//   C dT_s/dt = SW − LW(T_s) − H − G − L·E
// SW is absorbed sunlight (CPU: sun, shade by solids and leaves; < 0 where a
// solid covers the ground), LW = ε σ (T_s⁴ − (T_amb − ΔT_sky)⁴), H = (h_free +
// h_forced |u|)(T_s − T_air) heats the air cell above, G = λ (T_s − T_amb)
// into the soil, E = ρ v_e w (q_sat(T_s) − q_air)⁺ from wet ground. Twin of
// src/physics/surface.ts.

const K0 : f32 = 273.15;

// Net longwave loss of the skin (W/m²).
fn longwave_net(ts: f32, t_amb: f32) -> f32 {
  let tk = ts + K0;
  let sky = t_amb - SEB_SKY_DEPRESSION + K0;
  return SEB_EMISSIVITY * SIGMA_SB * (tk * tk * tk * tk - sky * sky * sky * sky);
}

fn heat_transfer_coeff(speed: f32) -> f32 {
  return SEB_H_FREE + SEB_H_FORCED * speed;
}

// One semi-implicit step (LW linearized about T_s; H and G implicit).
// Returns (new T_s °C, H W/m² with the new T_s, E kg/m²/s).
fn skin_step(ts: f32, sw: f32, ta: f32, qa: f32, wet_frac: f32, speed: f32, t_amb: f32, dt: f32) -> vec3f {
  let tk = ts + K0;
  let a = 4.0 * SEB_EMISSIVITY * SIGMA_SB * tk * tk * tk;
  let lw = longwave_net(ts, t_amb);
  let hc = heat_transfer_coeff(speed);
  let e = RHO_AIR * WET_EVAP_VEL * wet_frac * max(0.0, q_sat(ts) - qa);
  let cdt = SEB_SKIN_C / dt;
  let next = (cdt * ts + sw - lw + a * ts + hc * ta + SEB_SOIL_G * t_amb - L_VAP * e)
           / (cdt + a + hc + SEB_SOIL_G);
  return vec3f(next, hc * (next - ta), e);
}

// One thread per floor slot. The slice's drops already vaporized on impact
// (SPLASH_VAPORIZES), so there the wet skin only cools; in the volume the
// evaporated water enters the air cell (instead of apply_wet_evaporate).
@compute @workgroup_size(64)
fn surface_energy(@builtin(global_invocation_id) gid: vec3u) {
  let f = i32(gid.x);
  if (gid.x >= floor_slot_count()) { return; }
  let sw = ground_sw(f);
  if (sw < 0.0) { return; }
  let n = grid_n();
  let c = floor_cell(f, ground_row(f));
  if (!inside(c, n)) { return; }
  let k = cell_idx(c, n);
  if (solid[k] != 0u) { return; }

  let ta = tf[k];
  let qa = qf[k];
  let r = skin_step(wet[skin_slot(f)], sw, ta, qa, wet[f], length(narrow(vel[k])), P.t_amb, P.dt);
  wet[skin_slot(f)] = r.x;
  let dz = cell_h().y;
  tf[k] = ta + r.y * P.dt / (RHO_AIR * CP_AIR * dz);
  if (!SPLASH_VAPORIZES) {
    qf[k] = qa + min(r.z * P.dt / (RHO_AIR * dz), max(0.0, q_sat(ta) - qa));
  }
}

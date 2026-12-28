// apply_scatter.wgsl — apply the droplet scatter to u, T, q, and update the
// surface wetness, for the slice (DIM = 2) and the yard volume (DIM = 3).
// The wetness pass is the `SPLASH_VAPORIZES` policy's: `apply_wet` (slice:
// ground columns, wall faces and the surface-humidity integral) or
// `apply_wet_evaporate` (volume: wet floor cells evaporate into the air).
// Optional passes: `canopy_evaporate` (wet leaves, when canopy drag is on) and
// `surface_energy` (the sun-heated ground skin) or, with the soil column on,
// `soil_column` (the skin over water and heat stored in the ground).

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

// --- soil column ---------------------------------------------------------------
// With the soil column on (P.soil_on, src/physics/soil.ts, docs/physics.md "Soil
// column"), `soil_column` replaces `surface_energy`: under each skin, a store
// of surface water (kg/m²) and SOIL_LAYERS layers of loam (1, 3, 9, 27 cm)
// with a water content θ and a temperature each (soil_slot in solver.wgsl).
// Every exchange is bounded by what its source holds and its destination has
// room for; the skin and layer temperatures take one backward-Euler step
// together. Twin of soilStep (src/physics/soil.ts) and ref/wind_ref.cpp.

struct SoilState {
  ts   : f32,   // skin temperature (°C)
  pond : f32,   // surface water (kg/m²)
  th   : vec4f, // θ of each layer (m³/m³)
  tl   : vec4f, // temperature of each layer (°C)
}

struct SoilOut {
  col : SoilState,
  e   : f32, // evaporation into the air cell (kg/m²/s)
  h   : f32, // sensible heat into the air cell, with the new T_s (W/m²)
}

// Layer thicknesses (m): SOIL_DZ_TOP · SOIL_DZ_RATIO^i.
fn soil_dz() -> vec4f {
  let r = SOIL_DZ_RATIO;
  return SOIL_DZ_TOP * vec4f(1.0, r, r * r, r * r * r);
}

// (θ/θ_s)^p, 0 for a dry layer (pow(0, p) is not defined in WGSL).
fn soil_rel_pow(theta: f32, p: f32) -> f32 {
  let s = max(0.0, theta) / SOIL_THETA_S;
  return select(0.0, pow(s, p), s > 0.0);
}

fn soil_conductivity(theta: f32) -> f32 {
  return SOIL_KSAT * soil_rel_pow(theta, 2.0 * SOIL_B + 3.0);
}

fn soil_diffusivity(theta: f32) -> f32 {
  return SOIL_B * SOIL_KSAT * SOIL_PSI_S / SOIL_THETA_S * soil_rel_pow(theta, SOIL_B + 2.0);
}

fn soil_beta(theta: f32) -> f32 {
  return clamp((theta - SOIL_THETA_WP) / (SOIL_THETA_FC - SOIL_THETA_WP), 0.0, 1.0);
}

fn infiltration_capacity(theta: f32, dz_top: f32) -> f32 {
  return SOIL_KSAT * (1.0 + SOIL_PSI_F * (1.0 - theta / SOIL_THETA_S) / (0.5 * dz_top));
}

fn soil_lambda(theta: f32) -> f32 {
  return SOIL_LAMBDA_DRY + (SOIL_LAMBDA_SAT - SOIL_LAMBDA_DRY) * theta / SOIL_THETA_S;
}

fn soil_cv(theta: f32) -> f32 {
  return SOIL_C_DRY + RHO_W * CP_WATER * theta;
}

// m kg/m² of water at t_in mixed into heat capacity cap (J/m²/K) at t.
fn mix_water(t: f32, cap: f32, m: f32, t_in: f32) -> f32 {
  return (cap * t + CP_WATER * m * t_in) / (cap + CP_WATER * m);
}

// Visual wetness (0–1) of the ground: surface water against what grass holds,
// or a top layer wetter than field capacity.
fn soil_surface_wetness(pond: f32, theta0: f32) -> f32 {
  return max(min(1.0, pond / SOIL_POND_RET),
             clamp((theta0 - SOIL_THETA_FC) / (SOIL_THETA_S - SOIL_THETA_FC), 0.0, 1.0));
}

fn soil_step(c: SoilState, sw: f32, ta: f32, qa: f32, speed: f32, t_amb: f32, rain_in: f32, dz_air: f32,
             dt: f32) -> SoilOut {
  let dz = soil_dz();
  var th = c.th;
  var tl = c.tl;

  // 1. Rain joins the surface water and mixes into the skin at the air's temperature.
  let rain = max(0.0, rain_in);
  let cs0 = SEB_SKIN_C + CP_WATER * c.pond;
  var pond = c.pond + rain;
  let ts_mix = mix_water(c.ts, cs0, rain, ta);

  // 2. Evaporation: surface water first, then β(θ₁) of the rest of the demand;
  //    at most what the air cell can take.
  let e_wet = RHO_AIR * WET_EVAP_VEL * max(0.0, q_sat(ts_mix) - qa);
  let air_cap = RHO_AIR * dz_air * max(0.0, q_sat(ta) - qa);
  let ev_pond = min(min(e_wet * dt, pond), air_cap);
  let ev_soil = min(min(soil_beta(th.x) * (e_wet * dt - ev_pond), RHO_W * th.x * dz.x), air_cap - ev_pond);
  pond -= ev_pond;
  th.x -= ev_soil / (RHO_W * dz.x);
  let e = (ev_pond + ev_soil) / dt;

  // 3. Infiltration of the surface water beyond what grass holds.
  let infil = min(min(max(0.0, pond - SOIL_POND_RET), RHO_W * infiltration_capacity(th.x, dz.x) * dt),
                  RHO_W * (SOIL_THETA_S - th.x) * dz.x);
  tl.x = mix_water(tl.x, soil_cv(th.x) * dz.x, infil, ts_mix);
  th.x += infil / (RHO_W * dz.x);
  pond -= infil;

  // 4. Runoff (leaves the domain).
  pond -= max(0.0, pond - SOIL_POND_MAX);

  // 5. Between layers, top down: gravity K(θ_upper) and capillary diffusion
  //    (never past equal θ), bounded by what each holds and has room for.
  for (var i = 0u; i + 1u < SOIL_LAYERS; i++) {
    let a = th[i];
    let b = th[i + 1u];
    let dza = dz[i];
    let dzb = dz[i + 1u];
    let mg = RHO_W * soil_conductivity(a) * dt;
    let md = RHO_W * (a - b) * min(soil_diffusivity(0.5 * (a + b)) * dt / (0.5 * (dza + dzb)), dza * dzb / (dza + dzb));
    let down = min(RHO_W * a * dza, RHO_W * (SOIL_THETA_S - b) * dzb);
    let up = min(RHO_W * b * dzb, RHO_W * (SOIL_THETA_S - a) * dza);
    let m = min(down, max(-up, mg + md));
    if (m > 0.0) {
      tl[i + 1u] = mix_water(tl[i + 1u], soil_cv(b) * dzb, m, tl[i]);
    } else if (m < 0.0) {
      tl[i] = mix_water(tl[i], soil_cv(a) * dza, -m, tl[i + 1u]);
    }
    th[i] = a - m / (RHO_W * dza);
    th[i + 1u] = b + m / (RHO_W * dzb);
  }

  // 6. Free drainage out of the bottom layer.
  let drain = min(RHO_W * soil_conductivity(th.w) * dt, RHO_W * th.w * dz.w);
  th.w -= drain / (RHO_W * dz.w);
  th = clamp(th, vec4f(0.0), vec4f(SOIL_THETA_S));
  pond = clamp(pond, 0.0, SOIL_POND_MAX);

  // 7. Heat: one backward-Euler step for the increments of [T_s, T_1 … T_4]
  //    (LW linearized about the mixed skin; H, G and conduction implicit).
  //    Tridiagonal, solved by the Thomas algorithm.
  var t : array<f32, 5>;
  var k : array<f32, 5>;
  var sub : array<f32, 5>;
  var dia : array<f32, 5>;
  var sup : array<f32, 5>;
  var rhs : array<f32, 5>;
  t[0] = ts_mix;
  k[0] = soil_lambda(th.x) / (0.5 * dz.x);
  for (var i = 0u; i < SOIL_LAYERS; i++) {
    t[i + 1u] = tl[i];
    k[i + 1u] = 0.0;
    if (i + 1u < SOIL_LAYERS) {
      k[i + 1u] = 1.0 / (0.5 * dz[i] / soil_lambda(th[i]) + 0.5 * dz[i + 1u] / soil_lambda(th[i + 1u]));
    }
  }
  let tk = ts_mix + K0;
  let lw_a = 4.0 * SEB_EMISSIVITY * SIGMA_SB * tk * tk * tk;
  let hc = heat_transfer_coeff(speed);
  let cs = SEB_SKIN_C + CP_WATER * pond;
  sub[0] = 0.0;
  dia[0] = cs / dt + lw_a + hc + k[0];
  sup[0] = -k[0];
  rhs[0] = sw - longwave_net(ts_mix, t_amb) - hc * (ts_mix - ta) - k[0] * (ts_mix - t[1]) - L_VAP * e;
  for (var i = 1u; i <= SOIL_LAYERS; i++) {
    let cap = soil_cv(th[i - 1u]) * dz[i - 1u];
    sub[i] = -k[i - 1u];
    dia[i] = cap / dt + k[i - 1u] + k[i];
    sup[i] = -k[i];
    rhs[i] = k[i - 1u] * (t[i - 1u] - t[i]);
    if (i < SOIL_LAYERS) {
      rhs[i] += k[i] * (t[i + 1u] - t[i]);
    }
  }
  for (var i = 1u; i <= SOIL_LAYERS; i++) {
    let w = sub[i] / dia[i - 1u];
    dia[i] -= w * sup[i - 1u];
    rhs[i] -= w * rhs[i - 1u];
  }
  var x : array<f32, 5>;
  x[SOIL_LAYERS] = rhs[SOIL_LAYERS] / dia[SOIL_LAYERS];
  for (var j = 0u; j < SOIL_LAYERS; j++) {
    let i = SOIL_LAYERS - 1u - j;
    x[i] = (rhs[i] - sup[i] * x[i + 1u]) / dia[i];
  }

  var out : SoilOut;
  out.col.ts = ts_mix + x[0];
  out.col.pond = pond;
  out.col.th = th;
  out.col.tl = tl + vec4f(x[1], x[2], x[3], x[4]);
  out.e = e;
  out.h = hc * (out.col.ts - ta);
  return out;
}

// One thread per floor slot: take the water that reached the ground this
// substep (droplets.wgsl `deposit_rain`), step the column, and give the air
// cell above its sensible heat and vapour. In both variants the evaporated
// water enters the air cell: with the soil on, the slice's drops soak in
// instead of vaporizing on impact.
@compute @workgroup_size(64)
fn soil_column(@builtin(global_invocation_id) gid: vec3u) {
  let f = i32(gid.x);
  if (gid.x >= floor_slot_count()) { return; }
  let rain = f32(atomicExchange(&acc_wet[skin_slot(f)], 0)) / SCALE_RAIN;
  let sw = ground_sw(f);
  if (sw < 0.0) { return; } // under a house or trunk: no column
  let n = grid_n();
  let c = floor_cell(f, ground_row(f));
  if (!inside(c, n)) { return; }
  let k = cell_idx(c, n);
  if (solid[k] != 0u) { return; }

  var col : SoilState;
  col.ts = wet[skin_slot(f)];
  col.pond = wet[soil_slot(f, 0u)];
  for (var i = 0u; i < SOIL_LAYERS; i++) {
    col.th[i] = wet[soil_slot(f, 1u + i)];
    col.tl[i] = wet[soil_slot(f, 1u + SOIL_LAYERS + i)];
  }
  let ta = tf[k];
  let qa = qf[k];
  let dz = cell_h().y;
  let r = soil_step(col, sw, ta, qa, length(narrow(vel[k])), P.t_amb, rain, dz, P.dt);

  wet[skin_slot(f)] = r.col.ts;
  wet[soil_slot(f, 0u)] = r.col.pond;
  for (var i = 0u; i < SOIL_LAYERS; i++) {
    wet[soil_slot(f, 1u + i)] = r.col.th[i];
    wet[soil_slot(f, 1u + SOIL_LAYERS + i)] = r.col.tl[i];
  }
  tf[k] = ta + r.h * P.dt / (RHO_AIR * CP_AIR * dz);
  // soil_step keeps E dt within ρ dz (q_sat(T_a) − q_a).
  qf[k] = qa + r.e * P.dt / (RHO_AIR * dz);
  wet[f] = max(wet[f], soil_surface_wetness(r.col.pond, r.col.th.x));
}

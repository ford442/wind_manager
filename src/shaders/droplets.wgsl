// droplets.wgsl — emit, droplet update and air injection, for the slice
// (DIM = 2) and the yard volume (DIM = 3). Per drop: the d² evaporation law,
// latent cooling, semi-implicit Stokes drag with a Reynolds correction, and
// two-way coupling through fixed-point scatter accumulators. What happens
// when a drop reaches the ground or a wall is the `SPLASH_VAPORIZES` policy
// (src/solver/variant.ts).

@group(0) @binding(1) var<storage, read_write> drops : array<Droplet>;
@group(0) @binding(2) var<storage, read_write> emit_counter : atomic<u32>;
@group(0) @binding(3) var<storage, read> vel : array<VelCell>;
@group(0) @binding(4) var<storage, read> tf : array<f32>;
@group(0) @binding(5) var<storage, read> qf : array<f32>;
// [q, T] per cell, fixed point.
@group(0) @binding(6) var<storage, read_write> acc_qt : array<atomic<i32>>;
// `update` binds 8 storage buffers, the WebGPU default per-stage limit (see
// src/sim/limits.ts and volumeLimits in src/volume/main.ts).
@group(0) @binding(7) var<storage, read> solid : array<u32>;
// DIM velocity components per cell, fixed point.
@group(0) @binding(8) var<storage, read_write> acc_m : array<atomic<i32>>;
// Wetness slots: slice — nx ground columns, then N_SOLIDS * N_SOLID_FACES wall
// faces; volume — one per floor cell (floor_slot).
@group(0) @binding(9) var<storage, read_write> acc_wet : array<atomic<i32>>;

// Per-emitter parameters for this substep. `emit` / `air_inject` dispatch with
// workgroup_id.y = emitter index, so every emitter in one pass reads its own row.
@group(0) @binding(10) var<uniform> E : array<Emitter, MAX_EMITTERS>;

fn fixed_pt(v: f32) -> i32 {
  return i32(clamp(round(v), -2.0e9, 2.0e9));
}

fn deposit_m(k: i32, w: f32, dvel: VecN) {
  if (w <= 0.0) { return; }
  for (var a = 0u; a < DIM; a++) {
    atomicAdd(&acc_m[i32(DIM) * k + i32(a)], fixed_pt(w * dvel[a] * SCALE_M));
  }
}

fn deposit(k: i32, w: f32, dq: f32, dtemp: f32, dvel: VecN) {
  if (w <= 0.0) { return; }
  atomicAdd(&acc_qt[2 * k], fixed_pt(w * dq * SCALE_Q));
  atomicAdd(&acc_qt[2 * k + 1], fixed_pt(w * dtemp * SCALE_T));
  deposit_m(k, w, dvel);
}

fn deposit_wet(slot: i32, w: f32, amount: f32) {
  atomicAdd(&acc_wet[slot], fixed_pt(w * amount * SCALE_WET));
}

// With the soil column on: water (kg/m²) reaching floor slot f's soil, which
// `soil_column` (apply_scatter.wgsl) takes from the slot's skin entry of
// acc_wet. One deposit is capped at 1 kg/m² so a big volume parcel cannot
// overflow the fixed-point accumulator.
fn deposit_rain(f: i32, kg_m2: f32) {
  if (P.soil_on <= 0.5 || kg_m2 <= 0.0) { return; }
  atomicAdd(&acc_wet[skin_slot(f)], fixed_pt(min(kg_m2, 1.0) * SCALE_RAIN));
}

fn corner_fluid(st: Stencil, n: VecNi) -> array<f32, CORNERS> {
  var f : array<f32, CORNERS>;
  for (var c = 0u; c < CORNERS; c++) {
    f[c] = select(1.0, 0.0, solid[cell_idx(corner(st, c), n)] != 0u);
  }
  return f;
}

// Interpolated scatter that only lands in fluid cells: air inside a house
// never receives heat, vapor or momentum.
fn deposit_fluid(pos: VecN, dq: f32, dtemp: f32, dvel: VecN) {
  let n = grid_n();
  let st = stencil_at(pos, cell_h(), n);
  let w = fluid_weights(st, corner_fluid(st, n));
  for (var c = 0u; c < CORNERS; c++) {
    deposit(cell_idx(corner(st, c), n), w[c], dq, dtemp, dvel);
  }
}

// Momentum only (air sources): touches acc_m, never acc_qt.
fn deposit_m_fluid(pos: VecN, dvel: VecN) {
  let n = grid_n();
  let st = stencil_at(pos, cell_h(), n);
  let w = fluid_weights(st, corner_fluid(st, n));
  for (var c = 0u; c < CORNERS; c++) {
    deposit_m(cell_idx(corner(st, c), n), w[c], dvel);
  }
}

// --- SPLASH_VAPORIZES = true (the slice) ---------------------------------------
// A drop that lands turns into vapor at once, with 12 % of its latent heat
// (GROUND_TEMP), and sheds GROUND_SPLASH of its velocity along the surface.
// With the soil column on, its water soaks into the ground instead (no vapor,
// no cooling here): `soil_column` evaporates it later with the skin's energy.

// Ground impact at x: vapor, cooling and splash into the floor row and 40 % of
// it into the row above, wetness into the ground columns, linear in x. (The
// splash and wetness carry the column weight twice, as they always have.)
fn vaporize_on_ground(pos: VecN, v: VecN, m_liquid: f32, mcell: f32, wet_amt: f32) {
  let soil = P.soil_on > 0.5;
  let dq = select(m_liquid / mcell, 0.0, soil);
  var dtemp = 0.0;
  if (P.latent_on > 0.5 && !soil) {
    dtemp = -(L_VAP * m_liquid * GROUND_TEMP) / (mcell * CP_AIR);
  }
  var splash = VecN(0.0);
  splash.x = v.x * GROUND_SPLASH;
  let n = grid_n();
  let st = stencil_at(pos, cell_h(), n);
  for (var c = 0u; c < CORNERS; c++) {
    if ((c & 2u) != 0u) { continue; } // floor corners: y bit clear
    let w = lateral_weight(st, c);
    var g = corner(st, c);
    g.y = 0;
    let f = floor_slot(g, n);
    // The column's lowest air row: 0 on flat ground, above the terrain.
    let gr = ground_row(f);
    let s = splash * w;
    g.y = gr;
    deposit(cell_idx(g, n), w, dq, dtemp, s);
    g.y = gr + 1;
    deposit(cell_idx(g, n), w * 0.4, dq * 0.4, dtemp * 0.4, s * 0.4);
    deposit_wet(f, w, wet_amt * w);
    deposit_rain(f, w * m_liquid / floor_area());
  }
}

// A drop that ends a substep inside a solid leaves its water on the face it
// struck (vapor, a little latent cooling, splash along the face), runs some
// down to the ground column at the foot of the wall, then dies. `p_from` is
// the last fluid position, `p_to` where the drop entered solid `id`. The faces
// are the slice's: left / right walls and roofs (wall wetness slots). With the
// soil column on, the share that runs down (WALL_DRAIN) soaks into the ground
// at the foot of the wall instead of vaporizing.
fn vaporize_on_wall(p_from: VecN, p_to: VecN, id: i32, v: VecN, m_liquid: f32, mcell: f32, wet_amt: f32) {
  if (m_liquid <= 1.0e-15) { return; }
  if (u32(id) >= N_SOLIDS) {
    // Terrain (TERRAIN_ID): the drop has landed on the ground.
    vaporize_on_ground(p_from, v, m_liquid, mcell, wet_amt);
    return;
  }
  let nx = i32(P.nx);
  let h = cell_h();
  let fc = VecNi(floor(p_from / h));
  let tc = VecNi(floor(p_to / h));
  // Which face: the axis whose step alone enters the solid. A drop dropping
  // onto a roof or trunk top crosses a horizontal face; one flying into a
  // wall crosses a vertical face.
  var side_hit = abs(p_to.x - p_from.x) * 1.0001 >= abs(p_to.y - p_from.y);
  if (tc.x != fc.x && tc.y == fc.y) { side_hit = true; }
  if (tc.y != fc.y && tc.x == fc.x) { side_hit = false; }
  if (tc.x != fc.x && tc.y != fc.y) {
    var across = fc;
    across.x = tc.x;
    var down = fc;
    down.y = tc.y;
    side_hit = solid_id(across) >= 0 && solid_id(down) < 0;
  }

  let drained = select(0.0, WALL_DRAIN, P.soil_on > 0.5);
  let m_vapor = m_liquid * (1.0 - drained);
  let dq = m_vapor / mcell;
  var dtemp = 0.0;
  if (P.latent_on > 0.5) {
    dtemp = -(L_VAP * m_vapor * GROUND_TEMP) / (mcell * CP_AIR);
  }
  var splash = VecN(0.0);
  splash.x = v.x * GROUND_SPLASH;
  let sid = u32(id);
  if (side_hit) {
    // Water runs up/down the wall; the cooled, splashed air leaves along it.
    splash = VecN(0.0);
    splash.y = v.y * WALL_SPLASH;
    let face = select(1u, 0u, p_to.x > p_from.x);
    deposit_wet(solid_face_slot(nx, sid, face), 1.0 - WALL_DRAIN, wet_amt);
  } else {
    // Roof or trunk top: water sheds off both eaves.
    let half_wet = 0.5 * (1.0 - WALL_DRAIN);
    deposit_wet(solid_face_slot(nx, sid, 0u), half_wet, wet_amt);
    deposit_wet(solid_face_slot(nx, sid, 1u), half_wet, wet_amt);
  }
  deposit_fluid(p_from, dq, dtemp, splash);
  deposit_wet(clamp(fc.x, 0, nx - 1), WALL_DRAIN, wet_amt);
  deposit_rain(clamp(fc.x, 0, nx - 1), drained * m_liquid / floor_area());
}

// --- SPLASH_VAPORIZES = false (the volume) -------------------------------------
// Water only wets the ground; apply_wet_evaporate (apply_scatter.wgsl)
// evaporates it later, limited by the air's saturation deficit (with the soil
// column on, it soaks into the soil and `soil_column` does). A volume hose
// lands thousands of drops per second on a few cells: vaporizing them on
// impact cools the ground without bound.

// Splash momentum into the fluid floor cells, wetness on the floor slots and
// (soil column on) the m_liquid kg of water into their soil, interpolated
// along the lateral axes.
fn wet_ground(pos: VecN, splash: VecN, wet_amt: f32, m_liquid: f32) {
  let n = grid_n();
  let st = stencil_at(pos, cell_h(), n);
  for (var c = 0u; c < CORNERS; c++) {
    if ((c & 2u) != 0u) { continue; } // floor corners: y bit clear
    let w = lateral_weight(st, c);
    if (w <= 0.0) { continue; }
    var g = corner(st, c);
    g.y = ground_row(floor_slot(g, n));
    let k = cell_idx(g, n);
    if (solid[k] == 0u) {
      deposit(k, w, 0.0, 0.0, splash);
    }
    deposit_wet(floor_slot(g, n), w, wet_amt);
    deposit_rain(floor_slot(g, n), w * m_liquid / floor_area());
  }
}

// --- drop sizes (src/physics/dropsize.ts) ------------------------------------

// erf⁻¹(x), Giles' single-precision polynomial (relative error < 1.3e-7).
// Twin of erfinvApprox (src/physics/dropsize.ts) and ref/wind_ref.cpp.
fn erfinv_approx(x: f32) -> f32 {
  var w = -log((1.0 - x) * (1.0 + x));
  var p : f32;
  if (w < 5.0) {
    w = w - 2.5;
    p = 2.81022636e-8;
    p = 3.43273939e-7 + p * w;
    p = -3.5233877e-6 + p * w;
    p = -4.39150654e-6 + p * w;
    p = 0.00021858087 + p * w;
    p = -0.00125372503 + p * w;
    p = -0.00417768164 + p * w;
    p = 0.246640727 + p * w;
    p = 1.50140941 + p * w;
  } else {
    w = sqrt(w) - 3.0;
    p = -0.000200214257;
    p = 0.000100950558 + p * w;
    p = 0.00134934322 + p * w;
    p = -0.00367342844 + p * w;
    p = 0.00573950773 + p * w;
    p = -0.0076224613 + p * w;
    p = 0.00943887047 + p * w;
    p = 1.00167406 + p * w;
    p = 2.83297682 + p * w;
  }
  return p * x;
}

// Standard normal quantile Φ⁻¹(u) = √2 erf⁻¹(2u − 1).
fn probit(u: f32) -> f32 {
  return 1.41421356 * erfinv_approx(2.0 * u - 1.0);
}

// Log-normal quantile r_med σ_g^Φ⁻¹(u).
fn lognormal_quantile(u: f32, r_med: f32, sigma_g: f32) -> f32 {
  return r_med * exp(log(sigma_g) * probit(u));
}

// Rosin–Rammler quantile X (−ln(1 − u))^(1/n).
fn rosin_rammler_quantile(u: f32, x: f32, n: f32) -> f32 {
  return x * pow(-log(1.0 - u), 1.0 / n);
}

// A radius from the emitter's distribution, truncated to [r_min, r_max]:
// uniform u is mapped onto [F(r_min), F(r_max)] (u_lo, u_hi from the CPU),
// then through the quantile. Log-uniform keeps the original sampler exactly.
fn sample_radius(em: Emitter, u: f32) -> f32 {
  if (em.dist == DIST_LOGUNIFORM) {
    return em.r_min * pow(em.r_max / em.r_min, u);
  }
  let v = clamp(em.u_lo + (em.u_hi - em.u_lo) * u, 1.0e-7, 0.99999988);
  var r : f32;
  if (em.dist == DIST_LOGNORMAL) {
    r = lognormal_quantile(v, em.d_scale, em.d_shape);
  } else {
    r = rosin_rammler_quantile(v, em.d_scale, em.d_shape);
  }
  return clamp(r, em.r_min, em.r_max);
}

// --- canopy interception -----------------------------------------------------

// Chance that foliage of leaf area density `lad` (m²/m³) catches a drop
// travelling `dist` metres through it: 1 − exp(−G · LAD · dist).
fn interception_probability(lad: f32, dist: f32) -> f32 {
  return 1.0 - exp(-LEAF_G * lad * dist);
}

// --- kernels -----------------------------------------------------------------

@compute @workgroup_size(64)
fn emit(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.y >= P.emitter_count) { return; }
  let em = E[gid.y];
  if (em.kind != 0u || gid.x >= em.count) { return; }
  var seed = pcg(em.seed ^ (gid.x * 0x9E3779B9u + 1u));

  // The CPU gives each water row a run of pool slots (Emitter.slot): a
  // drop's slot is fixed by its row and index, not by which thread got to an
  // atomic first, so the same seed fills the same pool on every run. The
  // counter only counts drops emitted (the HUD's "Emitted").
  atomicAdd(&emit_counter, 1u);
  let slot = (em.slot + gid.x) % P.max_droplets;
  let dir = emit_dir(em, &seed);
  let speed = em.speed * (0.8 + 0.4 * rand01(&seed));
  let r = sample_radius(em, rand01(&seed));
  let origin = emit_origin(em, &seed);
  drops[slot] = new_drop(origin, dir * speed, r, em);
}

@compute @workgroup_size(128)
fn update(@builtin(global_invocation_id) gid: vec3u) {
  let di = gid.x;
  if (di >= P.max_droplets) { return; }
  var d = drops[di];
  if (!drop_alive(d)) { return; }

  // Real drops this parcel stands for (1 in the slice).
  let mult = drop_mult(d);
  let n = grid_n();
  let h = cell_h();
  let pos = d.pos;
  let vd = d.vel;
  let radius = d.radius;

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
  let ua = blend_v(st, us);
  let ta = blend(st, ts);
  let qa = blend(st, qs);

  let rel = length(ua - vd);
  let re = 2.0 * radius * rel / NU_AIR;

  let sh = 2.0 + 0.6 * sqrt(re) * pow(SC_AIR, 1.0 / 3.0);
  let deficit = max(0.0, q_sat(ta) - qa);
  let dr2 = -(2.0 * DV_H2O * sh * RHO_AIR / RHO_W) * deficit;
  let r_new = sqrt(max(0.0, radius * radius + dr2 * P.dt));
  let dm = RHO_W * (4.0 / 3.0) * PI
         * max(0.0, radius * radius * radius - r_new * r_new * r_new);

  var tau = RHO_W * (2.0 * radius) * (2.0 * radius) / (18.0 * MU_AIR);
  tau = tau / (1.0 + 0.15 * pow(max(re, 0.0), 0.687));
  tau = max(tau, 1.0e-5);
  var gvec = VecN(0.0);
  gvec.y = -G_ACC;
  let vel_new = (vd + P.dt * (ua / tau + gvec)) / (1.0 + P.dt / tau);

  let mcell = cell_air_mass();
  let dq = mult * dm / mcell;
  var dtemp = 0.0;
  if (P.latent_on > 0.5) {
    dtemp = -(L_VAP * mult * dm) / (mcell * CP_AIR);
  }
  let m_drop = RHO_W * (4.0 / 3.0) * PI * radius * radius * radius;
  let dvel = -(mult * m_drop * (vel_new - vd - gvec * P.dt)) / mcell;

  let w = fluid_weights(st, corner_fluid(st, n));
  for (var c = 0u; c < CORNERS; c++) {
    deposit(cell_idx(corner(st, c), n), w[c], dq, dtemp, dvel);
  }

  let pos_new = pos + vel_new * P.dt;
  d.vel = vel_new;
  d.pos = pos_new;
  d.radius = r_new;

  let m_liquid = mult * RHO_W * (4.0 / 3.0) * PI * r_new * r_new * r_new;
  let wet_amt = clamp((m_liquid / mcell) / 2.0e-4, 0.02, 0.55);

  // Canopy interception: leaves in the drop's cell catch it with probability
  // 1 − exp(−G LAD |v| dt); its water joins the leaf film (canopy slots,
  // kg/m³), which `canopy_evaporate` (apply_scatter.wgsl) dries.
  if (P.canopy_cd > 0.0) {
    let kc = cell_idx(VecNi(floor(pos_new / h)), n);
    if (inside(VecNi(floor(pos_new / h)), n) && solid[kc] == 0u) {
      let lad = cell_lad(kc);
      if (lad > 0.0) {
        var iseed = pcg(P.seed ^ (di * 0x85EBCA6Bu + 0x27D4EB2Fu));
        if (rand01(&iseed) < interception_probability(lad, length(vel_new) * P.dt)) {
          // Water beyond what the leaves hold drips off (canopy_evaporate caps
          // the film too); capping each drop here also keeps one big volume
          // parcel from overflowing the fixed-point accumulator.
          deposit_wet(canopy_slot(kc), 1.0, min(m_liquid / cell_volume(), LEAF_WATER_CAP * lad));
          kill_drop(&d);
          drops[di] = d;
          return;
        }
      }
    }
  }

  // Solid contact (house, trunk or terrain). The midpoint is tested too so a
  // fast drop cannot skip a thin trunk in one substep.
  let mid = 0.5 * (pos + pos_new);
  let hit_mid = solid_at(mid);
  var hit = hit_mid;
  var hit_at = mid;
  if (hit_mid < 0) {
    hit = solid_at(pos_new);
    hit_at = pos_new;
  }
  if (hit >= 0 && pos_new.y > 0.0) {
    var last_fluid = pos;
    if (hit_mid < 0) { last_fluid = mid; }
    if (SPLASH_VAPORIZES) {
      vaporize_on_wall(last_fluid, hit_at, hit, vel_new, m_liquid, mcell, wet_amt);
    } else if (m_liquid > 1.0e-15) {
      // The water runs down the wall and wets the ground at its foot.
      wet_ground(last_fluid, VecN(0.0), wet_amt, m_liquid);
      if (is_ground_id(hit)) {
        // Terrain: the drop has landed on the ground (as on the floor below).
        var horiz = vel_new;
        horiz.y = 0.0;
        wet_ground(last_fluid, horiz * GROUND_SPLASH * m_liquid / mcell, wet_amt);
      } else {
        // The water runs down the wall and wets the ground at its foot.
        wet_ground(last_fluid, VecN(0.0), wet_amt);
      }
    }
    kill_drop(&d);
    drops[di] = d;
    return;
  }

  let dom = VecN(n) * h;
  var oob = pos_new.y >= dom.y;
  for (var a = 0u; a < DIM; a++) {
    if (a != 1u && (pos_new[a] <= 0.0 || pos_new[a] >= dom[a])) { oob = true; }
  }

  if (pos_new.y <= 0.0) {
    if (m_liquid > 1.0e-15) {
      if (SPLASH_VAPORIZES) {
        vaporize_on_ground(pos_new, vel_new, m_liquid, mcell, wet_amt);
      } else {
        // Splash: a share of the drop's horizontal momentum per unit cell air
        // mass (a per-drop GROUND_SPLASH * v at a hose's drop rate runs away
        // into a ground jet).
        var horiz = vel_new;
        horiz.y = 0.0;
        wet_ground(pos_new, horiz * GROUND_SPLASH * m_liquid / mcell, wet_amt, m_liquid);
      }
    }
    kill_drop(&d);
  } else if (r_new < R_KILL || oob) {
    kill_drop(&d);
  }
  drops[di] = d;
}

// Pure momentum injection: no droplets, mass, humidity or latent heat.
@compute @workgroup_size(64)
fn air_inject(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.y >= P.emitter_count) { return; }
  let em = E[gid.y];
  if (em.kind != 1u || gid.x >= em.count) { return; }
  var seed = pcg(em.seed ^ (gid.x * 0x9E3779B9u + 77u));

  let dir = emit_dir(em, &seed);
  let speed = em.speed * (0.75 + 0.5 * rand01(&seed));
  let reach = 0.08 + rand01(&seed) * 0.38;
  let origin = emit_origin(em, &seed);
  if (solid_at(origin) >= 0) { return; } // nozzle inside a house

  // Walk out along the jet in half-cell steps and stop in front of the first
  // solid: an air stream pushes on a wall, it does not reach the far side.
  let step_len = 0.5 * min_h();
  var at = origin;
  let steps = u32(ceil(reach / step_len));
  for (var s = 1u; s <= steps; s++) {
    let next = origin + dir * min(reach, f32(s) * step_len);
    if (solid_at(next) >= 0) { break; }
    at = next;
  }

  deposit_m_fluid(at, dir * speed * 0.22);
}

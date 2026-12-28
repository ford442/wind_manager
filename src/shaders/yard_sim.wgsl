// yard_sim.wgsl — the yard renderer's compute passes before anything is drawn.
// Consumer: src/volume/scene.ts. Per frame, after the solver substeps:
//   bake            solver buffers → vel_tex (velocity, ΔT) and aux_tex (RH, solid, wet, ground),
//                   3D rgba16float textures every later pass samples with hardware trilinear
//   tree_sway       low-pass sway of each tree from the wind loading up its trunk
//   grass_update    spring–damper bend of the lawn (2× the solver's x–z resolution)
//   particles_update  3D tracers carried by the wind, dust lofted from dry ground
//   splat_drops / splat_dust  extinction of drops and dust into the mist grid (fixed point)
//   mist_resolve    accumulators + humidity haze → mist_tex (σ drops, σ haze, σ dust)
//   sun_volume      transmittance toward the sun and the sky at half the mist resolution,
//                   through mist, solids and tree crowns: the shadow volume the mist and
//                   the drops read; and toward the sun through mist and terrain alone,
//                   for surfaces, whose solids' shadows come from the shadow map

// --- bake -----------------------------------------------------------------------

@compute @workgroup_size(4, 4, 4)
fn bake(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid >= U.n)) { return; }
  let n = vec3i(U.n);
  let i = cell_idx(vec3i(gid), n);
  let s = select(0.0, 1.0, src_solid[i] != 0u);
  let ground = select(0.0, 1.0, src_solid[i] == VOL_TERRAIN_ID + 1u);
  let t = src_t[i];
  let rh = clamp(src_q[i] / max(q_sat(t), 1.0e-6), 0.0, 1.5);
  var w = 0.0;
  if (gid.y == 0u) { w = src_wet[gid.z * U.n.x + gid.x]; }
  textureStore(vel_out, gid, vec4f(src_vel[i].xyz * (1.0 - s), t - U.t_amb));
  textureStore(aux_out, gid, vec4f(rh, s, w, ground));
}

// --- bake_diag ------------------------------------------------------------------
// The side view's derived fields, dispatched only while it shows one of them.
// Vorticity comes from the velocity here (the solver keeps it only while the
// turbulence terms are on), with advect.wgsl's `velocity_gradient` convention.

// Velocity next door: zero inside a solid, own past the domain edge.
fn diag_vel(c: vec3i, own: vec3f) -> vec3f {
  let n = vec3i(U.n);
  if (any(c < vec3i(0)) || any(c >= n)) { return own; }
  let k = cell_idx(c, n);
  if (src_solid[k] != 0u) { return vec3f(0.0); }
  return src_vel[k].xyz;
}

@compute @workgroup_size(4, 4, 4)
fn bake_diag(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid >= U.n)) { return; }
  let c = vec3i(gid);
  let i = cell_idx(c, vec3i(U.n));
  if (src_solid[i] != 0u) {
    textureStore(diag_out, gid, vec4f(0.0));
    return;
  }
  let own = src_vel[i].xyz;
  let dx = diag_vel(c + vec3i(1, 0, 0), own) - diag_vel(c - vec3i(1, 0, 0), own);
  let dy = diag_vel(c + vec3i(0, 1, 0), own) - diag_vel(c - vec3i(0, 1, 0), own);
  let dz = diag_vel(c + vec3i(0, 0, 1), own) - diag_vel(c - vec3i(0, 0, 1), own);
  // ω = ∇×u, the two components normal to the slices (central differences).
  let wx = dy.z / (2.0 * U.h.y) - dz.y / (2.0 * U.h.z);
  let wz = dx.y / (2.0 * U.h.x) - dy.x / (2.0 * U.h.y);
  let dtv = virt_temp(src_t[i], src_q[i]) - U.range.w;
  textureStore(diag_out, gid, vec4f(wz, -wx, src_p[i] * U.range.z, dtv));
}

// --- tree_sway ------------------------------------------------------------------

// Wind at p, lifted out of the ground's cells if p is in them.
fn wind_over_ground(p: vec3f) -> vec3f {
  return wind_at(vec3f(p.x, max(p.y, over_ground(p.xz, 0.0).y), p.z));
}

fn low_pass(s: f32, goal: f32, tau: f32, dt: f32) -> f32 {
  return s + (goal - s) * (1.0 - exp(-dt / max(0.05, tau)));
}

@compute @workgroup_size(16)
fn tree_sway_update(@builtin(global_invocation_id) gid: vec3u) {
  let ti = gid.x;
  if (ti >= U.march.y) { return; }
  let td = trees[ti];
  let height = td.c.x * td.c.y;
  // Wind loading up the tree: trunk and lower branches near the ground (where
  // an outflow gust runs), the crown above, from the tree's base (c.w). Sampled
  // just outside the bark on both x sides (the cells inside the trunk read
  // zero), never inside the ground's cells.
  var wind = vec2f(0.0);
  var wsum = 0.0;
  let heights = array<f32, 6>(0.25, 0.6, 1.0, 0.45 * height, 0.65 * height, 0.85 * height);
  let areas = array<f32, 6>(1.0, 0.8, 0.6, 1.0, 1.0, 0.8);
  let side = td.c.z + U.h.x;
  for (var s = 0u; s < 6u; s++) {
    let p = vec3f(td.a.x, heights[s] + td.c.w, td.a.z);
    let v = 0.5 * (wind_over_ground(p + vec3f(side, 0.0, 0.0)) + wind_over_ground(p - vec3f(side, 0.0, 0.0)));
    wind += areas[s] * v.xz;
    wsum += areas[s];
  }
  wind /= wsum;
  // Crown displacement: 1 m per m/s of loading times windAmp and depth (a
  // visual gain, as the slice's pixel gain is).
  let goal = wind * td.b.z * td.c.y;
  let k = ti * STATE_PER_TREE;
  state_rw[k] = low_pass(state_rw[k], goal.x * 0.42, td.b.x, U.dt);
  state_rw[k + 1u] = low_pass(state_rw[k + 1u], goal.y * 0.42, td.b.x, U.dt);
  state_rw[k + 2u] = low_pass(state_rw[k + 2u], goal.x * 1.15, td.b.y, U.dt);
  state_rw[k + 3u] = low_pass(state_rw[k + 3u], goal.y * 1.15, td.b.y, U.dt);
}

// --- grass_update ---------------------------------------------------------------
// One spring–damper per lawn cell (2·nx × 2·nz over the yard): x, z = bend
// (tip lean per unit height), y, w... stored as (bend.x, bend.z, rate.x, rate.z).
// The rest bend is the drag of the wind 15 cm above the ground, saturating; a little noise
// proportional to the wind speed stands in for the gusts the grid cannot
// resolve. Blades read it bilinearly (vol_scene.wgsl vs_grass).

const GRASS_OMEGA : f32 = 9.0;  // rad/s (≈ 1.4 Hz)
const GRASS_ZETA  : f32 = 0.22;

fn grass_dims() -> vec2u { return U.n.xz * 2u; }

@compute @workgroup_size(8, 8)
fn grass_update(@builtin(global_invocation_id) gid: vec3u) {
  let gd = grass_dims();
  if (any(gid.xy >= gd)) { return; }
  let idx = gid.y * gd.x + gid.x;
  var s = grass_rw[idx];
  if (U.dt <= 0.0) { return; }
  let xz = (vec2f(gid.xy) + 0.5) / vec2f(gd) * U.domain.xz;
  let v = wind_at(over_ground(xz, 0.15)).xz;
  let speed = length(v);
  let gust = (vec2f(hash01(idx, U.frame * 2u), hash01(idx, U.frame * 2u + 1u)) - 0.5) * speed * 0.5;
  let goal = (v + gust) * 0.6 / (1.0 + 0.35 * speed);
  // Semi-implicit Euler in substeps of at most 1/60 s.
  let steps = u32(ceil(U.dt * 60.0));
  let h = U.dt / f32(steps);
  for (var k = 0u; k < min(steps, 8u); k++) {
    let acc = GRASS_OMEGA * GRASS_OMEGA * (goal - s.xy) - 2.0 * GRASS_ZETA * GRASS_OMEGA * s.zw;
    s = vec4f(s.xy, s.zw + acc * h);
    s = vec4f(s.xy + s.zw * h, s.zw);
  }
  grass_rw[idx] = s;
}

// --- particles_update -----------------------------------------------------------
// particles_rw[0, n_tracers): tracers, massless, RK2 through the wind, respawned
// with a bias toward moving air. [n_tracers, n_tracers + n_dust): dust grains
// (one particle stands for a puff), lofted from dry ground where the ground
// wind exceeds u_t = wind_vis.y, with a flux ∝ ((u − u_t) / u_t)³ (the cubic
// excess of saltation, relative to the threshold so a gentle front over a low
// threshold lifts as visibly as a strong one over a high threshold), relaxing
// to the air with τ = 0.25 s, settling at 4 cm/s.

fn rng(seed: ptr<function, u32>) -> f32 {
  *seed = pcg(*seed);
  return f32(*seed) / 4294967296.0;
}

fn dead(p: Particle) -> Particle {
  var q = p;
  q.life = 0.0;
  return q;
}

fn update_tracer(p0: Particle, seed: ptr<function, u32>) -> Particle {
  var p = p0;
  let dt = U.dt;
  if (p.life <= 0.0 || p.age >= p.life) {
    // Respawn: a few tries at a random open point, favouring moving air.
    for (var k = 0u; k < 4u; k++) {
      let c = vec3f(rng(seed), rng(seed) * 0.85, rng(seed)) * U.domain;
      let v = wind_at(c);
      if (solid_at(c) > 0.2) { continue; }
      if (rng(seed) > 0.12 + length(v) * 1.4) { continue; }
      p.pos = c;
      p.vel = v;
      p.age = 0.0;
      p.life = 3.0 + 4.0 * rng(seed);
      return p;
    }
    return dead(p);
  }
  let v1 = wind_at(p.pos);
  let v2 = wind_at(p.pos + 0.5 * dt * v1);
  p.pos += dt * v2;
  p.vel = v2;
  p.age += dt;
  if (!in_domain(p.pos) || solid_at(p.pos) > 0.5) { return dead(p); }
  return p;
}

fn update_dust(p0: Particle, seed: ptr<function, u32>) -> Particle {
  var p = p0;
  let dt = U.dt;
  if (p.life <= 0.0 || p.age >= p.life) {
    let xz = vec2f(rng(seed), rng(seed)) * U.domain.xz;
    let ground = over_ground(xz, 0.12);
    let v = wind_at(ground);
    let u = length(v.xz);
    let dry = 1.0 - smoothstep(0.03, 0.25, wet_at(xz));
    let x = max(0.0, u - U.wind_vis.y) / max(U.wind_vis.y, 0.05);
    // Expected spawns per particle-try per second: a front 50 % over the
    // threshold refills a slot every ~1.3 s where it blows.
    let rate = min(6.0 * x * x * x, 30.0) * dry;
    if (obstacle_at(ground) > 0.2 || rng(seed) > rate * dt) { return dead(p); }
    p.pos = vec3f(xz.x, ground_at(xz) + (0.04 + 0.12 * rng(seed)), xz.y);
    p.vel = vec3f(v.x, 0.35 * u, v.z);
    p.age = 0.0;
    p.life = 3.0 + 4.0 * rng(seed);
    return p;
  }
  let air = wind_at(p.pos);
  let kick = (vec3f(rng(seed), rng(seed), rng(seed)) - 0.5) * (0.4 + 1.6 * length(air)) * sqrt(dt);
  let goal = air + vec3f(0.0, -0.04, 0.0);
  p.vel += (goal - p.vel) * (1.0 - exp(-dt / 0.25)) + kick;
  p.pos += p.vel * dt;
  p.age += dt;
  let floor_y = ground_at(p.pos.xz) + 0.02;
  if (p.pos.y < floor_y) {
    p.pos.y = floor_y;
    p.vel.y = max(p.vel.y, 0.0);
    p.age += dt * 2.0; // grains that touch down settle out sooner
  }
  if (!in_domain(p.pos) || obstacle_at(p.pos) > 0.5) { return dead(p); }
  return p;
}

@compute @workgroup_size(64)
fn particles_update(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  let n_tr = U.counts.z;
  if (i >= n_tr + U.counts.w || U.dt <= 0.0) { return; }
  var seed = pcg(i * 0x9e3779b9u + U.frame * 0x85ebca6bu + 17u);
  let p = particles_rw[i];
  if (i < n_tr) {
    particles_rw[i] = update_tracer(p, &seed);
  } else {
    particles_rw[i] = update_dust(p, &seed);
  }
}

// --- splat_drops / splat_dust -------------------------------------------------
// Extinction coefficient σ = Σ N · Q_ext · π r² / V (Q_ext ≈ 2 for drops far
// larger than the wavelength), trilinearly splatted into the mist grid as
// fixed point with stochastic rounding (unbiased for the many tiny shares).
// acc: two u32 per mist cell (drops, dust); cleared by the encoder each frame.

const SPLAT_SCALE : f32 = 1048576.0; // 2^20 per (1/m)

fn mist_index(c: vec3i) -> i32 {
  let m = vec3i(U.mist_n);
  return (c.z * m.y + c.y) * m.x + c.x;
}

fn splat(p: vec3f, channel: u32, sigma: f32, seed: ptr<function, u32>) {
  let m = vec3i(U.mist_n);
  let g = p / U.domain * vec3f(U.mist_n) - 0.5;
  let i0 = vec3i(floor(g));
  let f = g - vec3f(i0);
  for (var c = 0u; c < 8u; c++) {
    let o = vec3i(i32(c & 1u), i32((c >> 1u) & 1u), i32((c >> 2u) & 1u));
    let cell = i0 + o;
    if (any(cell < vec3i(0)) || any(cell >= m)) { continue; }
    let w3 = select(1.0 - f, f, o == vec3i(1));
    let v = w3.x * w3.y * w3.z * sigma * SPLAT_SCALE;
    let q = u32(min(floor(v + rng(seed)), 4.0e9));
    if (q > 0u) { atomicAdd(&acc[u32(mist_index(cell)) * 2u + channel], q); }
  }
}

fn mist_cell_volume() -> f32 {
  let c = U.domain / vec3f(U.mist_n);
  return c.x * c.y * c.z;
}

@compute @workgroup_size(128)
fn splat_drops(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= U.counts.x) { return; }
  let d = drops[i];
  if (d.mult <= 0.0 || !in_domain(d.pos)) { return; }
  var seed = pcg(i * 747796405u + U.frame);
  let sigma = d.mult * 2.0 * PI * d.radius * d.radius / mist_cell_volume() * U.mist_gain;
  splat(d.pos, 0u, sigma, &seed);
}

@compute @workgroup_size(64)
fn splat_dust(@builtin(global_invocation_id) gid: vec3u) {
  let i = U.counts.z + gid.x;
  if (gid.x >= U.counts.w) { return; }
  let p = particles[i];
  if (p.life <= 0.0) { return; }
  var seed = pcg(i * 2891336453u + U.frame);
  let fade = smoothstep(0.0, 0.4, p.age) * (1.0 - smoothstep(0.7, 1.0, p.age / p.life));
  splat(p.pos, 1u, U.wind_vis.z * fade / mist_cell_volume(), &seed);
}

// --- mist_resolve ---------------------------------------------------------------
// Humid air scatters more: hygroscopic haze particles swell as RH rises,
// σ_haze = σ0 · (1 − RH)^−γ (Hänel). Only the excess over the ambient air is
// kept here (the background is the sky's aerial perspective), so the plume of
// moist air around the spray shows as a faint veil even where no drops are.

@compute @workgroup_size(4, 4, 4)
fn mist_resolve(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid >= U.mist_n)) { return; }
  let i = u32(mist_index(vec3i(gid)));
  let p = (vec3f(gid) + 0.5) / vec3f(U.mist_n) * U.domain;
  let aux = textureSampleLevel(aux_tex, samp, uvw(p), 0.0);
  let rh = clamp(aux.x, 0.0, 0.985);
  let rh0 = clamp(U.haze.z, 0.0, 0.985);
  let haze = U.haze.x * U.haze_gain * max(0.0, pow(1.0 - rh, -U.haze.y) - pow(1.0 - rh0, -U.haze.y));
  let open = 1.0 - step(0.5, aux.y - aux.w);
  let drops_s = f32(acc_in[i * 2u]) / SPLAT_SCALE;
  let dust_s = f32(acc_in[i * 2u + 1u]) / SPLAT_SCALE;
  textureStore(mist_out, gid, vec4f(drops_s, haze, dust_s, 0.0) * open);
}

// --- sun_volume -----------------------------------------------------------------

const SOLID_SIGMA : f32 = 60.0; // 1/m: a voxel of wall is opaque
const LEAF_SIGMA  : f32 = 1.8;  // 1/m inside a crown (leaf area density × G)

// Extinction (1/m) at p: x of everything, y of mist and terrain alone, z of the crowns alone.
// Solids block by their cells; the ground by its drawn surface (a lit slope's
// staircase does not shade the next step).
fn extinction_at(p: vec3f) -> vec3f {
  let u = uvw(p);
  let m = textureSampleLevel(mist_tex, samp, u, 0.0).xyz;
  let a = textureSampleLevel(aux_tex, samp, u, 0.0);
  var open = m.x + m.y + m.z;
  var s = open + SOLID_SIGMA * (a.y - a.w);
  if (has(F_TERRAIN) && p.y < ground_at(p.xz)) {
    s += SOLID_SIGMA;
    open += SOLID_SIGMA;
  }
  var crowns = 0.0;
  for (var t = 0u; t < U.march.y; t++) {
    let td = trees[t];
    let c = crown_at(t);
    let d = length((p - c) * vec3f(1.0, 1.15, 1.0));
    crowns += LEAF_SIGMA * (1.0 - smoothstep(0.55 * td.a.w, td.a.w, d));
  }
  return vec3f(s + crowns, open, crowns);
}

// Transmittance from p along dir, by extinction_at's channels. A wall in the
// way does not end the march: y goes on behind it, for the light that reaches
// leaves in shadow. Once y is dark so is everything it lights.
fn transmittance(p: vec3f, dir: vec3f, steps: u32) -> vec3f {
  let span = yard_span(p, dir);
  let len = max(0.0, span.y);
  if (len <= 0.0) { return vec3f(1.0); }
  let ds = min(len / f32(steps), 0.5);
  var tau = vec3f(0.0);
  for (var s = 0u; s < steps; s++) {
    let t = (f32(s) + 0.5) * ds;
    if (t > len) { break; }
    tau += extinction_at(p + dir * t) * ds;
    if (tau.y > 8.0) { break; }
  }
  // Leaving the yard below the ground around it (level beyond the edges).
  if (has(F_TERRAIN)) {
    let exit = p + dir * len;
    if (exit.y < ground_at(exit.xz) - 1.0e-3) { return vec3f(0.0); }
  }
  return exp(-tau);
}

@compute @workgroup_size(4, 4, 4)
fn sun_volume(@builtin(global_invocation_id) gid: vec3u) {
  let sn = (U.mist_n + 1u) / 2u;
  if (any(gid >= sn)) { return; }
  var p = (vec3f(gid) + 0.5) / vec3f(sn) * U.domain;
  // A texel under the ground holds the light on the surface above it, so a
  // surface sampling the volume between texels reads lit ground, not rock.
  if (has(F_TERRAIN)) { p.y = max(p.y, ground_at(p.xz) + 0.05); }
  // Start half a sun cell out so a cell does not shadow itself.
  let lead = 0.5 * length(U.domain / vec3f(sn));
  let t_sun = transmittance(p + U.sun_dir * lead * 0.5, U.sun_dir, U.march.w);
  // Sky: the zenith and two directions 40° off it, across and along the sun.
  let side = normalize(vec3f(U.sun_dir.z, 0.0, -U.sun_dir.x) + vec3f(1.0e-4, 0.0, 0.0));
  let up = vec3f(0.0, 1.0, 0.0);
  let half_steps = max(4u, U.march.w / 2u);
  let t_sky = 0.5 * transmittance(p + up * lead * 0.5, up, half_steps).x
    + 0.25 * transmittance(p, normalize(up + side * 0.84), half_steps).x
    + 0.25 * transmittance(p, normalize(up - side * 0.84), half_steps).x;
  textureStore(sun_out, gid, vec4f(t_sun.x, t_sky, t_sun.y, t_sun.z));
}

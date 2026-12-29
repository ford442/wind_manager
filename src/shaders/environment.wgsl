// environment.wgsl — stylized backyard (sky, ground, grass, trees, houses,
// clouds, mist) drawn in WebGPU, sampling the sim's velocity buffer directly.
//
// Assembled as: generated (MAX_EMITTERS) + common.wgsl + this file +
// environment_shapes.wgsl (the shape and stroke stages).
// Consumer: src/render/environment.ts (uniform layout ENV_PARAMS_LAYOUT there).
//
// All drawing math is in canvas pixels with y pointing down, matching the 2D
// canvas overlay this replaces, then converted to clip space at the end.
//
// Frame flow (one command buffer, after the sim step):
//   1. `env_update` (compute) advances the stateful low-pass filters — blade
//      angles, tree trunk/foliage sway (the hero-tree lag), flag sway, cloud
//      drift — into `state`.
//   2. In the field render pass: `fs_env_backdrop` (sky, ground strip,
//      ground moisture), `vs_env_shapes` (clouds, mist, houses, foliage) and
//      `vs_env_strokes` (blades, trunks, flags) read `vel` and `state`.

// Objects of the scene are drawn by solid id: MAX_SOLIDS is the room there is
// for them (common.wgsl), E.solid_count how many there are.
const N_CLOUDS : u32 = 5u;
const N_MIST   : u32 = 18u;
const MAX_BLADES : u32 = 1024u;

// `state` layout (f32 indices).
const S_OBJ   : u32 = 0u;                  // two per solid id: tree [trunk, foliage], house [flag, -]
const S_CLOUD : u32 = 2u * MAX_SOLIDS;     // drift (m) per cloud
const S_BLADE : u32 = S_CLOUD + 8u;        // angle (rad) per blade
// Threads [0, OBJ_THREADS) update objects, then clouds; the rest update blades.
const OBJ_THREADS : u32 = MAX_SOLIDS + 8u;

// Shape instance ranges (vs_env_shapes).
const SH_CLOUD : u32 = 0u;                       // 4 ellipses per cloud
const SH_MIST  : u32 = 20u;                      // 1 gradient ellipse per sample
const SH_OBJ   : u32 = 38u;                      // OBJ_PRIMS per solid id
const OBJ_PRIMS : u32 = 12u;
const TREE_PRIMS : u32 = 11u;                    // of which a tree uses

// Stroke instance ranges (vs_env_strokes).
const ST_OBJ   : u32 = 0u;                       // one per solid id: a tree's trunk, a house's flag
const ST_BLADE : u32 = MAX_SOLIDS;
const STROKE_SEGS : u32 = 12u;

// EnvParams.flags
const F_GRASS    : u32 = 1u;
const F_TREES    : u32 = 2u;
const F_HOUSES   : u32 = 4u;
const F_CLOUDS   : u32 = 8u;
const F_MIST     : u32 = 16u;
const F_WET      : u32 = 32u;
const F_MOISTURE : u32 = 64u;
const F_ACTIVE   : u32 = 128u;

struct EnvParams {
  nx         : u32,
  ny         : u32,
  h          : f32,
  n_blades   : u32,
  domain_w   : f32,
  domain_h   : f32,
  canvas_w   : f32,
  canvas_h   : f32,
  sim_time   : f32,
  dt         : f32,
  sky_alpha  : f32,
  flags      : u32,
  grass_resp : f32,
  rh_amb     : f32,
  water_count: u32,
  solid_count: u32, // solid ids in use
  // xy: water emitter position (m).
  water      : array<vec4f, MAX_EMITTERS>,
};

// SolidDef.a.w: what the object is (KIND_CODE in src/sim/solids.ts).
const KIND_HOUSE : u32 = 0u;
const KIND_TREE  : u32 = 1u;
const KIND_WALL  : u32 = 2u;
const KIND_FENCE : u32 = 3u;
const KIND_BLOCK : u32 = 4u;

// One object of the scene, exactly as src/sim/solids.ts rasterized it into the
// sim's mask (metres; `packSolidDefs`), by solid id. Everything is drawn from
// these, so what blocks the wind is what is on screen.
struct SolidDef {
  a : vec4f, // x0, x1, top (body box: [x0, x1] x [base, top]), kind
  b : vec4f, // roof apex x, roof half base, roof height, chimney (0/1)
  c : vec4f, // base (the ground under it); trees: height (m), depth, phase
  d : vec4f, // trees: sway sample height above base (m), trunkTau, foliageTau, windAmp
  e : vec4f, // trees: sway sample x (m), leaf layers, unused
};

// Ground profile samples across the domain (src/sim/terrain.ts terrainProfile).
const GROUND_SAMPLES : u32 = 128u;

struct SceneLayout {
  clouds : array<vec4f, N_CLOUDS>, // xFrac, yFrac, s, phase
  // Ground height (m) at GROUND_SAMPLES evenly spaced x, four per vec4f.
  ground : array<vec4f, 32>,
  solids : array<SolidDef>, // MAX_SOLIDS
};

@group(0) @binding(0) var<uniform> E : EnvParams;
@group(0) @binding(1) var<storage, read> vel : array<vec2f>;
@group(0) @binding(2) var<storage, read> state : array<f32>;
@group(0) @binding(3) var<storage, read> scene : SceneLayout;
@group(0) @binding(4) var<storage, read> tf : array<f32>;
@group(0) @binding(5) var<storage, read> qf : array<f32>;
// Ground columns [0, nx), then wall faces (`solid_face_slot`).
@group(0) @binding(6) var<storage, read> wet : array<f32>;
@group(0) @binding(7) var<storage, read> q_dep : array<f32>;
@group(0) @binding(8) var<storage, read_write> state_rw : array<f32>;

// --- Field sampling ----------------------------------------------------------

fn sample_vel(pos: vec2f) -> vec2f {
  let nx = i32(E.nx);
  let b = bilin_at(pos, E.h, nx, i32(E.ny));
  return bilin_blend(
    b,
    vel[cell_index(b.i0, b.j0, nx)], vel[cell_index(b.i1, b.j0, nx)],
    vel[cell_index(b.i0, b.j1, nx)], vel[cell_index(b.i1, b.j1, nx)],
  );
}

struct Col1 { i0 : i32, i1 : i32, fx : f32 };

fn col_at(world_x: f32) -> Col1 {
  let nx = i32(E.nx);
  let gx = clamp(world_x / E.h - 0.5, 0.0, f32(nx - 1) - 1.0e-4);
  let i0 = i32(floor(gx));
  return Col1(i0, min(i0 + 1, nx - 1), gx - f32(i0));
}

// Ground moisture index from 1D wet/q_dep and the bottom two T/q rows only.
fn ground_moisture(world_x: f32) -> vec3f {
  let c = col_at(world_x);
  let nx = i32(E.nx);
  let wv = mix(wet[c.i0], wet[c.i1], c.fx);
  let qd = mix(q_dep[c.i0], q_dep[c.i1], c.fx);
  let k00 = cell_index(c.i0, 0, nx);
  let k10 = cell_index(c.i1, 0, nx);
  let k01 = cell_index(c.i0, 1, nx);
  let k11 = cell_index(c.i1, 1, nx);
  let t = mix(mix(tf[k00], tf[k01], 0.55), mix(tf[k10], tf[k11], 0.55), c.fx);
  let q = mix(mix(qf[k00], qf[k01], 0.55), mix(qf[k10], qf[k11], 0.55), c.fx);
  let qs = q_sat(t);
  var rh_s = 0.0;
  if (qs > 1.0e-6) { rh_s = clamp(q / qs, 0.0, 1.0); }
  let rh_a = E.rh_amb;
  let vapor = max(0.0, (rh_s - rh_a) / max(1.0 - rh_a, 0.06));
  let gm = min(1.0, max(wv, max(qd * 0.95, vapor * 0.68)));
  return vec3f(gm, wv, qd);
}

// --- Helpers -----------------------------------------------------------------

// Terrain height (m) under world x (0 on flat ground).
fn ground_h(world_x: f32) -> f32 {
  let s = clamp(world_x / E.domain_w * f32(GROUND_SAMPLES) - 0.5, 0.0, f32(GROUND_SAMPLES - 1u));
  let i0 = u32(floor(s));
  let i1 = min(i0 + 1u, GROUND_SAMPLES - 1u);
  let g0 = scene.ground[i0 / 4u][i0 % 4u];
  let g1 = scene.ground[i1 / 4u][i1 % 4u];
  return mix(g0, g1, s - f32(i0));
}

fn has(f: u32) -> bool { return (E.flags & f) != 0u; }

fn px_per_m() -> f32 { return E.canvas_w / E.domain_w; }

fn world_to_px(p: vec2f) -> vec2f {
  return vec2f(p.x / E.domain_w * E.canvas_w, (1.0 - p.y / E.domain_h) * E.canvas_h);
}

fn px_to_clip(p: vec2f) -> vec4f {
  return vec4f(p.x / E.canvas_w * 2.0 - 1.0, 1.0 - p.y / E.canvas_h * 2.0, 0.0, 1.0);
}

fn low_pass(s: f32, goal: f32, tau: f32, dt: f32) -> f32 {
  return s + (goal - s) * (1.0 - exp(-dt / max(0.05, tau)));
}

fn low_pass_rate(s: f32, goal: f32, rate: f32, dt: f32) -> f32 {
  return s + (goal - s) * (1.0 - exp(-rate * dt));
}

fn hash01(i: u32, k: u32) -> f32 {
  return f32(pcg(i * 4u + k + 0x9e3779b9u)) / 4294967296.0;
}

fn rgb(hex: u32) -> vec3f {
  return vec3f(f32((hex >> 16u) & 255u), f32((hex >> 8u) & 255u), f32(hex & 255u)) / 255.0;
}

struct Blade { x : f32, height : f32, phase : f32, thickness : f32 };

// Static blade attributes from the index (replaces Math.random in the old rebuild).
fn blade_def(i: u32) -> Blade {
  let n = E.n_blades;
  let margin = 0.08;
  var t = 0.5;
  if (n > 1u) { t = f32(i) / f32(n - 1u); }
  var b : Blade;
  b.x = margin + t * (E.domain_w - 2.0 * margin) + (hash01(i, 0u) - 0.5) * 0.06;
  b.height = 0.22 + hash01(i, 1u) * 0.38;
  b.phase = hash01(i, 2u) * 2.0 * PI;
  b.thickness = 0.9 + hash01(i, 3u) * 0.7;
  return b;
}

fn solid_kind(id: u32) -> u32 { return u32(scene.solids[id].a.w); }

// An object's body from its rasterized solid: centre x (px), ground y (px), w, h (px).
fn body_px(hi: u32) -> vec4f {
  let sd = scene.solids[hi].a;
  let ground = world_to_px(vec2f(0.5 * (sd.x + sd.y), scene.solids[hi].c.x));
  let top = world_to_px(vec2f(0.0, sd.z)).y;
  return vec4f(ground, (sd.y - sd.x) * px_per_m(), ground.y - top);
}

// Wind at the flag / chimney: just above the roof apex, outside the solid.
fn house_vx(hi: u32) -> f32 {
  let sd = scene.solids[hi];
  return sample_vel(vec2f(sd.b.x, sd.a.z + sd.b.z + 2.0 * E.h)).x;
}

fn face_wet(id: u32, face: u32) -> f32 {
  return clamp(wet[solid_face_slot(i32(E.nx), id, face)], 0.0, 1.0);
}

// --- 1. State update ---------------------------------------------------------

@compute @workgroup_size(64)
fn env_update(@builtin(global_invocation_id) gid: vec3u) {
  let g = gid.x;
  let dt = E.dt;
  let time = E.sim_time;

  if (g < MAX_SOLIDS) {
    if (g >= E.solid_count) { return; }
    let k = S_OBJ + g * 2u;
    let kind = solid_kind(g);
    if (kind == KIND_HOUSE) {
      state_rw[k] = low_pass_rate(state_rw[k], house_vx(g) * px_per_m() * 0.55, 5.5, dt);
      return;
    }
    if (kind != KIND_TREE) { return; }
    let td = scene.solids[g];
    let v = sample_vel(vec2f(td.e.x, td.c.x + td.d.x));
    let sway_scale = px_per_m() * 0.11 * td.c.z;
    let wind_x = v.x * 0.82 + v.y * 0.14;
    let gust = wind_x * td.d.w * sway_scale;
    let phase = td.c.w;
    let idle = sin(time * 1.35 + phase) * sway_scale * 0.35;
    state_rw[k] = low_pass(state_rw[k], gust * 0.42 + idle * 0.25, td.d.y, dt);
    state_rw[k + 1u] = low_pass(
      state_rw[k + 1u],
      gust * 1.15 + idle * 0.9 + sin(time * 2.4 + phase * 1.7) * sway_scale * 0.2,
      td.d.z,
      dt,
    );
    return;
  }

  if (g < MAX_SOLIDS + N_CLOUDS) {
    let i = g - MAX_SOLIDS;
    let cd = scene.clouds[i];
    let base_x = cd.x * E.domain_w;
    let cy = cd.y * E.domain_h;
    var drift = state_rw[S_CLOUD + i];
    let vx = sample_vel(vec2f(base_x + drift, cy)).x;
    drift += vx * dt * 0.22 + 0.012 * dt;
    let span = E.domain_w * 0.08;
    if (drift > span) { drift = -span; }
    if (drift < -span) { drift = span; }
    state_rw[S_CLOUD + i] = drift;
    return;
  }

  if (g < OBJ_THREADS) { return; }
  let bi = g - OBJ_THREADS;
  if (bi >= E.n_blades || bi >= MAX_BLADES) { return; }
  let b = blade_def(bi);
  let vx = sample_vel(vec2f(b.x, ground_h(b.x) + 0.05)).x;
  let goal = clamp(vx * 18.0, -1.15, 1.15) + sin(time * 2.1 + b.phase) * 0.04;
  let step = min(1.0, E.grass_resp * dt);
  let k = S_BLADE + bi;
  state_rw[k] = state_rw[k] + (goal - state_rw[k]) * step;
}

// --- 2a. Backdrop: sky, ground strip, ground moisture ------------------------

struct BackOut {
  @builtin(position) pos : vec4f,
};

@vertex
fn vs_env_backdrop(@builtin(vertex_index) vi: u32) -> BackOut {
  var pts = array<vec2f, 3>(vec2f(-1.0, -3.0), vec2f(3.0, 1.0), vec2f(-1.0, 1.0));
  var o : BackOut;
  o.pos = vec4f(pts[vi], 0.0, 1.0);
  return o;
}

// Premultiplied "source over" (what the 2D canvas did, layer by layer).
fn over(dst: vec4f, col: vec3f, a: f32) -> vec4f {
  return vec4f(col * a + dst.rgb * (1.0 - a), a + dst.a * (1.0 - a));
}

fn sky_color(y: f32, ground_y: f32) -> vec3f {
  let t = clamp(y / (ground_y + E.canvas_h * 0.04), 0.0, 1.0);
  let c0 = rgb(0x0f172au);
  let c1 = rgb(0x1e3a5fu);
  let c2 = rgb(0x334155u);
  if (t < 0.45) { return mix(c0, c1, t / 0.45); }
  if (t < 0.78) { return mix(c1, c2, (t - 0.45) / 0.33); }
  return c2;
}

@fragment
fn fs_env_backdrop(in: BackOut) -> @location(0) vec4f {
  let x = in.pos.x;
  let y = in.pos.y;
  let H = E.canvas_h;
  let strip = H * 0.09;
  let ground_y = H - strip;
  var c = vec4f(0.0);

  if (y < ground_y + H * 0.05) {
    c = over(c, sky_color(y, ground_y), E.sky_alpha);
  }

  // Terrain: earth under the ground line, a grass edge along it.
  let wx = x / E.canvas_w * E.domain_w;
  let wy = (1.0 - y / H) * E.domain_h;
  let gh = ground_h(wx);
  if (gh > 0.0 && wy < gh) {
    let depth = (gh - wy) * px_per_m();
    c = over(c, mix(rgb(0x3f6212u), rgb(0x3b2f22u), smoothstep(2.0, 10.0, depth)), 0.95);
  }

  if (y >= ground_y) {
    let a = 0.9;
    c = over(c, rgb(0x166534u), a);
    for (var i = 0; i < 5; i++) {
      let y0 = ground_y + 4.0 + f32(i) * (strip / 6.0);
      if (y >= y0 && y < y0 + 3.0) { c = over(c, rgb(0x14532du), a); }
    }
    if (y < ground_y + 1.0) { c = over(c, rgb(0x4ade80u), a * 0.18); }

    if (has(F_ACTIVE)) {
      let moisture_vis = has(F_WET) || has(F_MOISTURE);
      let any_ground = has(F_GRASS) || has(F_TREES) || has(F_HOUSES) || moisture_vis;
      var ga = 0.35;
      if (has(F_GRASS)) { ga = 0.55; }
      if (any_ground && moisture_vis) {
        // 96 flat columns, sampled at column centres like the canvas version.
        let cols = 96.0;
        let col = floor(x / E.canvas_w * cols);
        let wx = (col + 0.5) / cols * E.domain_w;
        let m = ground_moisture(wx);
        let stain = min(1.0, m.z * 1.05);
        let puddle = min(1.0, m.y * 1.1);
        let rgb8 = vec3f(
          round(34.0 - stain * 22.0 - puddle * 8.0 + m.x * 4.0),
          round(96.0 - stain * 48.0 - puddle * 28.0),
          round(42.0 + stain * 42.0 + puddle * 22.0),
        );
        c = over(c, clamp(rgb8, vec3f(0.0), vec3f(255.0)) / 255.0, ga);
        let st = (y - ground_y) / strip;
        var sheen : vec4f;
        if (st < 0.55) {
          sheen = mix(vec4f(90.0, 180.0, 210.0, 0.08 * 255.0), vec4f(30.0, 90.0, 120.0, 0.10 * 255.0), st / 0.55);
        } else {
          sheen = mix(vec4f(30.0, 90.0, 120.0, 0.10 * 255.0), vec4f(12.0, 40.0, 58.0, 0.18 * 255.0), (st - 0.55) / 0.45);
        }
        c = over(c, sheen.rgb / 255.0, sheen.a / 255.0);
      } else if (has(F_GRASS)) {
        c = over(c, vec3f(22.0, 83.0, 52.0) / 255.0, ga * 0.85);
      }
    }
  }

  if (c.a <= 0.0) { discard; }
  return vec4f(c.rgb / c.a, c.a);
}

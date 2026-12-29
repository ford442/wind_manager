struct RParams {
  nx          : u32,
  ny          : u32,
  h           : f32,
  mode        : u32,
  t_amb       : f32,
  q_amb       : f32,
  canvas_w    : f32,
  canvas_h    : f32,
  show_wet    : f32,
  time        : f32,
  max_tracers : u32,
  tracer_life : f32,
  show_tracers: f32,
  show_streaks: f32,
  show_ground_moisture : f32,
  palette     : u32,        // 0 classic, 1 colour-vision-deficiency safe (palette.wgsl)
  // The shown overlay's colour range, in its own unit (RH as a fraction):
  // src/scale/ resolves it (fixed, automatic or typed).
  range_lo    : f32,
  range_hi    : f32,
  pressure_scale : f32,     // Pa per unit of the solver's pressure (RHO_AIR / dt)
  _pad0       : f32,
};

struct EmitterVis {
  pos     : vec2f,
  angle   : f32,
  spread  : f32,
  selected: f32,
  typ     : f32,
  _pad0   : f32,
  _pad1   : f32,
};

@group(0) @binding(0) var<uniform> R : RParams;
@group(0) @binding(1) var<storage, read> vel : array<vec2f>;
@group(0) @binding(2) var<storage, read> tf : array<f32>;
@group(0) @binding(3) var<storage, read> qf : array<f32>;
@group(0) @binding(4) var<storage, read> drops : array<Droplet>;
@group(0) @binding(5) var<storage, read> emitters : array<EmitterVis>;
@group(0) @binding(6) var<storage, read> wet : array<f32>;
@group(0) @binding(7) var<storage, read> tracers : array<Tracer>;
@group(0) @binding(8) var<storage, read> q_dep : array<f32>;
// Solid mask (0 fluid, id + 1 solid); src/sim/solids.ts.
@group(0) @binding(9) var<storage, read> solid : array<u32>;
// The finest multigrid level's solution p = dt·P/ρ. Only the pressure overlay
// (`fs_pressure`) and `cs_extent` read it: fs_overlay stays within the fragment
// storage buffers a compatibility device offers (src/sim/tiers.ts).
@group(0) @binding(10) var<storage, read> press : array<f32>;
// cs_extent: [max ~order_key, max order_key] of the shown overlay's cells.
@group(0) @binding(11) var<storage, read_write> extent : array<atomic<u32>, 2>;

// Bilinear velocity lookup on this module's `vel` binding.
fn sample_vel(pos: vec2f, h: f32, nx: i32, ny: i32) -> vec2f {
  let b = bilin_at(pos, h, nx, ny);
  return bilin_blend(
    b,
    vel[cell_index(b.i0, b.j0, nx)], vel[cell_index(b.i1, b.j0, nx)],
    vel[cell_index(b.i0, b.j1, nx)], vel[cell_index(b.i1, b.j1, nx)],
  );
}

fn world_to_clip(p: vec2f) -> vec2f {
  let dom = vec2f(f32(R.nx), f32(R.ny)) * R.h;
  return p / dom * 2.0 - 1.0;
}

struct FSOut {
  @builtin(position) pos : vec4f,
  @location(0) uv : vec2f,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> FSOut {
  var pts = array<vec2f, 3>(vec2f(-1.0, -3.0), vec2f(3.0, 1.0), vec2f(-1.0, 1.0));
  var o : FSOut;
  o.pos = vec4f(pts[vi], 0.0, 1.0);
  o.uv = pts[vi] * 0.5 + 0.5;
  return o;
}

// Overlay ramps in the page's palette (palette.wgsl).
fn cb_palette() -> bool { return R.palette != 0u; }
fn ramp_speed(t: f32) -> vec3f { return pal_speed(t, cb_palette()); }
fn ramp_temp(t: f32) -> vec3f { return pal_temp(t, cb_palette()); }
fn ramp_rh(t: f32) -> vec3f { return pal_rh(t, cb_palette()); }

fn sample_wet(world_x: f32, nx: i32, h: f32) -> f32 {
  let gx = clamp(world_x / h - 0.5, 0.0, f32(nx - 1) - 1.0e-4);
  let i0 = i32(floor(gx));
  let i1 = min(i0 + 1, nx - 1);
  let fx = gx - f32(i0);
  return mix(wet[i0], wet[i1], fx);
}

fn sample_q_dep(world_x: f32, nx: i32, h: f32) -> f32 {
  let gx = clamp(world_x / h - 0.5, 0.0, f32(nx - 1) - 1.0e-4);
  let i0 = i32(floor(gx));
  let i1 = min(i0 + 1, nx - 1);
  let fx = gx - f32(i0);
  return mix(q_dep[i0], q_dep[i1], fx);
}

fn ambient_rh_frac() -> f32 {
  return clamp(R.q_amb / max(q_sat(R.t_amb), 1.0e-6), 0.0, 1.0);
}

fn sample_surface_rh(world_x: f32, nx: i32, h: f32) -> f32 {
  let gx = clamp(world_x / h - 0.5, 0.0, f32(nx - 1) - 1.0e-4);
  let i0 = i32(floor(gx));
  let i1 = min(i0 + 1, nx - 1);
  let fx = gx - f32(i0);
  let k00 = cell_index(i0, 0, nx);
  let k10 = cell_index(i1, 0, nx);
  let k01 = cell_index(i0, 1, nx);
  let k11 = cell_index(i1, 1, nx);
  let t = mix(mix(tf[k00], tf[k10], fx), mix(tf[k01], tf[k11], fx), 0.55);
  let q = mix(mix(qf[k00], qf[k10], fx), mix(qf[k01], qf[k11], fx), 0.55);
  return clamp(q / max(q_sat(t), 1.0e-6), 0.0, 1.0);
}

fn ground_moisture_index(world_x: f32, nx: i32, h: f32) -> f32 {
  let wv = sample_wet(world_x, nx, h);
  let qd = sample_q_dep(world_x, nx, h);
  let rh_s = sample_surface_rh(world_x, nx, h);
  let rh_a = ambient_rh_frac();
  let vapor = clamp((rh_s - rh_a) / max(1.0 - rh_a, 0.06), 0.0, 1.0);
  return clamp(max(wv, max(qd * 0.95, vapor * 0.68)), 0.0, 1.0);
}

fn apply_ground_moisture_band(col: vec3f, world: vec2f, nx: i32, ny: i32) -> vec3f {
  let band_h = R.h * 3.2;
  if (world.y > band_h) { return col; }
  let band = smoothstep(band_h, 0.0, world.y);
  let wv = sample_wet(world.x, nx, R.h);
  let qd = sample_q_dep(world.x, nx, R.h);
  let gm = ground_moisture_index(world.x, nx, R.h);

  let dry_ground = vec3f(0.10, 0.14, 0.09);
  let stain_col = vec3f(0.05, 0.30, 0.40);
  let puddle_col = vec3f(0.012, 0.07, 0.14);
  var ground_tint = mix(dry_ground, stain_col, qd);
  ground_tint = mix(ground_tint, puddle_col, wv * 0.85);

  let darken = 1.0 - gm * 0.58 - wv * 0.22;
  var out_col = mix(col, col * darken + ground_tint * 0.78, band * (0.45 + gm * 0.55));

  let stain_rim = smoothstep(0.06, 0.28, qd) * (1.0 - smoothstep(0.72, 1.0, qd));
  out_col += vec3f(0.04, 0.20, 0.30) * stain_rim * band * 0.14;

  let sparkle = sin(world.x * 52.0 + R.time * 7.0) * sin(world.x * 37.0 - R.time * 5.0);
  out_col += vec3f(0.20, 0.48, 0.62) * max(0.0, sparkle) * wv * band * 0.20;
  return out_col;
}

// Velocity next door: zero inside a solid (no slip), own past the domain
// edge, as the solver's velocity_gradient takes it (advect.wgsl).
fn nb_vel(i: i32, j: i32, nx: i32, ny: i32, own: vec2f) -> vec2f {
  if (i < 0 || j < 0 || i >= nx || j >= ny) { return own; }
  let k = cell_index(i, j, nx);
  if (solid[k] != 0u) { return vec2f(0.0); }
  return vel[k];
}

// ω = ∂v/∂x − ∂u/∂y at a cell (1/s), anticlockwise positive, from the
// velocity itself (the solver keeps it only while turbulence terms are on).
fn vorticity_at(i: i32, j: i32, nx: i32, ny: i32) -> f32 {
  let k = cell_index(i, j, nx);
  if (solid[k] != 0u) { return 0.0; }
  let own = vel[k];
  let dvdx = nb_vel(i + 1, j, nx, ny, own).y - nb_vel(i - 1, j, nx, ny, own).y;
  let dudy = nb_vel(i, j + 1, nx, ny, own).x - nb_vel(i, j - 1, nx, ny, own).x;
  return (dvdx - dudy) / (2.0 * R.h);
}

fn virt_temp_anomaly(t: f32, q: f32) -> f32 {
  return virt_temp(t, q) - virt_temp(R.t_amb, R.q_amb);
}

fn pressure_at(i: i32, j: i32, nx: i32) -> f32 {
  return press[cell_index(i, j, nx)] * R.pressure_scale;
}

// The shown overlay's number at a cell, in the range's unit: modes 1 speed,
// 2 ΔT, 3 RH, 5 ΔT_v, 6 vorticity, 7 pressure (0 and 4 have no scale).
fn cell_value(i: i32, j: i32, nx: i32, ny: i32) -> f32 {
  let k = cell_index(i, j, nx);
  switch R.mode {
    case 1u: { return length(vel[k]); }
    case 2u: { return tf[k] - R.t_amb; }
    case 3u: { return clamp(qf[k] / max(q_sat(tf[k]), 1.0e-6), 0.0, 1.0); }
    case 5u: { return virt_temp_anomaly(tf[k], qf[k]); }
    case 6u: { return vorticity_at(i, j, nx, ny); }
    case 7u: { return pressure_at(i, j, nx); }
    default: { return 0.0; }
  }
}

// The extent of the shown overlay over the fluid cells, for the automatic
// range: dispatched only while it is on. Non-finite cells are left out.
@compute @workgroup_size(64)
fn cs_extent(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= R.nx * R.ny || solid[gid.x] != 0u) { return; }
  let v = cell_value(i32(gid.x % R.nx), i32(gid.x / R.nx), i32(R.nx), i32(R.ny));
  if ((bitcast<u32>(v) & 0x7f800000u) == 0x7f800000u) { return; }
  let key = order_key(v);
  atomicMax(&extent[0], ~key);
  atomicMax(&extent[1], key);
}

// The colour of the solid cell at `world` (alpha 0 in fluid), cell-exact
// (nearest cell, not bilinear): the field view shows exactly what the solver
// treats as wall. Hatched so it reads as "no data" rather than a field value.
fn solid_colour(world: vec2f, nx: i32, ny: i32) -> vec4f {
  let ci = clamp(i32(floor(world.x / R.h)), 0, nx - 1);
  let cj = clamp(i32(floor(world.y / R.h)), 0, ny - 1);
  let sv = solid[cell_index(ci, cj, nx)];
  if (sv == TERRAIN_ID + 1u) {
    // Terrain: earth, darker with depth below the surface.
    var depth = 0;
    for (var j = cj + 1; j < ny && solid[cell_index(ci, j, nx)] == sv; j++) { depth++; if (depth > 8) { break; } }
    return vec4f(mix(vec3f(0.24, 0.30, 0.14), vec3f(0.17, 0.13, 0.09), f32(min(depth, 8)) / 8.0), 1.0);
  }
  if (sv != 0u) {
    let hatch = step(0.5, fract((world.x + world.y) / (R.h * 3.0)));
    return vec4f(mix(vec3f(0.16, 0.19, 0.25), vec3f(0.21, 0.25, 0.32), hatch), 1.0);
  }
  return vec4f(0.0);
}

// Mode 7, a pipeline of its own.
@fragment
fn fs_pressure(in: FSOut) -> @location(0) vec4f {
  let nx = i32(R.nx);
  let ny = i32(R.ny);
  let world = in.uv * vec2f(f32(nx), f32(R.ny)) * R.h;
  let wall = solid_colour(world, nx, ny);
  if (wall.a > 0.0) { return wall; }
  let b = bilin_at(world, R.h, nx, ny);
  let p = mix(
    mix(pressure_at(b.i0, b.j0, nx), pressure_at(b.i1, b.j0, nx), b.fx),
    mix(pressure_at(b.i0, b.j1, nx), pressure_at(b.i1, b.j1, nx), b.fx),
    b.fy,
  );
  return vec4f(ramp_temp(scale_div(p, R.range_lo, R.range_hi)), 1.0);
}

@fragment
fn fs_overlay(in: FSOut) -> @location(0) vec4f {
  let nx = i32(R.nx);
  let ny = i32(R.ny);
  let world = in.uv * vec2f(f32(nx), f32(R.ny)) * R.h;
  let b = bilin_at(world, R.h, nx, ny);
  let k00 = cell_index(b.i0, b.j0, nx);
  let k10 = cell_index(b.i1, b.j0, nx);
  let k01 = cell_index(b.i0, b.j1, nx);
  let k11 = cell_index(b.i1, b.j1, nx);

  var col = vec3f(0.045, 0.055, 0.085);
  if (R.mode == 1u) {
    let v = mix(mix(vel[k00], vel[k10], b.fx), mix(vel[k01], vel[k11], b.fx), b.fy);
    col = ramp_speed(scale_seq(length(v), R.range_lo, R.range_hi));
  } else if (R.mode == 2u) {
    let t = mix(mix(tf[k00], tf[k10], b.fx), mix(tf[k01], tf[k11], b.fx), b.fy);
    col = ramp_temp(scale_div(t - R.t_amb, R.range_lo, R.range_hi));
    if (R.show_ground_moisture > 0.5) {
      col = apply_ground_moisture_band(col, world, nx, ny);
    }
  } else if (R.mode == 3u) {
    let t = mix(mix(tf[k00], tf[k10], b.fx), mix(tf[k01], tf[k11], b.fx), b.fy);
    let q = mix(mix(qf[k00], qf[k10], b.fx), mix(qf[k01], qf[k11], b.fx), b.fy);
    let rh = clamp(q / max(q_sat(t), 1.0e-6), 0.0, 1.0);
    col = ramp_rh(scale_seq(rh, R.range_lo, R.range_hi));
    if (R.show_ground_moisture > 0.5) {
      col = apply_ground_moisture_band(col, world, nx, ny);
    }
  } else if (R.mode == 4u) {
    let wv = sample_wet(world.x, nx, R.h);
    let qd = sample_q_dep(world.x, nx, R.h);
    let gm = ground_moisture_index(world.x, nx, R.h);
    let band_h = R.h * 3.6;
    let band = smoothstep(band_h, 0.0, world.y);
    let t = mix(mix(tf[k00], tf[k10], b.fx), mix(tf[k01], tf[k11], b.fx), b.fy);
    let q = mix(mix(qf[k00], qf[k10], b.fx), mix(qf[k01], qf[k11], b.fx), b.fy);
    let rh = clamp(q / max(q_sat(t), 1.0e-6), 0.0, 1.0);
    let aloft = ramp_rh(rh) * 0.18 + vec3f(0.028, 0.038, 0.062);
    let dry_soil = vec3f(0.12, 0.16, 0.10);
    let stain = vec3f(0.04, 0.34, 0.44);
    let puddle = vec3f(0.015, 0.08, 0.16);
    var ground = mix(dry_soil, stain, qd);
    ground = mix(ground, puddle, wv * 0.9);
    ground = mix(ground, ramp_rh(gm), 0.35);
    ground *= 1.0 - gm * 0.42;
    col = mix(aloft, ground, band);
    let stain_rim = smoothstep(0.05, 0.25, qd) * (1.0 - smoothstep(0.7, 1.0, qd));
    col += vec3f(0.06, 0.24, 0.34) * stain_rim * band * 0.16;
    let sparkle = sin(world.x * 48.0 + R.time * 8.0) * sin(world.x * 29.0 - R.time * 5.5);
    col += vec3f(0.18, 0.42, 0.55) * max(0.0, sparkle) * wv * band * 0.22;
  } else if (R.mode == 5u) {
    let t = mix(mix(tf[k00], tf[k10], b.fx), mix(tf[k01], tf[k11], b.fx), b.fy);
    let q = mix(mix(qf[k00], qf[k10], b.fx), mix(qf[k01], qf[k11], b.fx), b.fy);
    col = ramp_temp(scale_div(virt_temp_anomaly(t, q), R.range_lo, R.range_hi));
  } else if (R.mode == 6u) {
    let w = mix(
      mix(vorticity_at(b.i0, b.j0, nx, ny), vorticity_at(b.i1, b.j0, nx, ny), b.fx),
      mix(vorticity_at(b.i0, b.j1, nx, ny), vorticity_at(b.i1, b.j1, nx, ny), b.fx),
      b.fy,
    );
    col = ramp_temp(scale_div(w, R.range_lo, R.range_hi));
  }

  let wall = solid_colour(world, nx, ny);
  if (wall.a > 0.0) { return wall; }

  if (R.show_wet > 0.5 && R.show_ground_moisture < 0.5 && R.mode <= 2u) {
    let world_y = in.uv.y * f32(ny) * R.h;
    if (world_y < R.h * 2.2) {
      let wv = sample_wet(world.x, nx, R.h);
      let band = smoothstep(R.h * 2.2, 0.0, world_y);
      let wet_col = vec3f(0.04, 0.10, 0.20);
      col = mix(col, col * 0.62 + wet_col, wv * band * 0.82);
      let sparkle = sin(world.x * 48.0 + R.time * 9.0) * sin(world.x * 31.0 - R.time * 6.0);
      let speck = max(0.0, sparkle) * wv * band * 0.18;
      col += vec3f(0.35, 0.55, 0.75) * speck;
    }
  }

  return vec4f(col, 1.0);
}

const ARROW_STRIDE : u32 = 8u;

@vertex
fn vs_arrows(@builtin(vertex_index) vi: u32,
             @builtin(instance_index) ii: u32) -> @builtin(position) vec4f {
  let gw = R.nx / ARROW_STRIDE;
  let gh = R.ny / ARROW_STRIDE;
  if (ii >= gw * gh) { return vec4f(0.0, 0.0, 2.0, 1.0); }
  let ci = (ii % gw) * ARROW_STRIDE + ARROW_STRIDE / 2u;
  let cj = (ii / gw) * ARROW_STRIDE + ARROW_STRIDE / 2u;
  let k = i32(cj * R.nx + ci);
  if (k < 0 || k >= i32(R.nx * R.ny)) { return vec4f(0.0, 0.0, 2.0, 1.0); }
  let v = vel[k];
  let sp = length(v);
  let base = (vec2f(f32(ci), f32(cj)) + 0.5) * R.h;
  if (sp < 0.03) { return vec4f(0.0, 0.0, 2.0, 1.0); }

  let dir = v / sp;
  let len = min(0.06 + sp * 0.11, 0.42);
  let tip = base + dir * len;
  let perp = vec2f(-dir.y, dir.x);
  let hl = dir * len * 0.30;
  let hw = perp * len * 0.18;

  var p = base;
  switch (vi) {
    case 0u: { p = base; }
    case 1u: { p = tip; }
    case 2u: { p = tip; }
    case 3u: { p = tip - hl + hw; }
    case 4u: { p = tip; }
    default: { p = tip - hl - hw; }
  }
  return vec4f(world_to_clip(p), 0.0, 1.0);
}

@fragment
fn fs_arrows() -> @location(0) vec4f {
  return vec4f(0.92, 0.96, 1.0, 0.55);
}

struct DropOut {
  @builtin(position) pos : vec4f,
  @location(0) col : vec4f,
};

@vertex
fn vs_drops(@builtin(vertex_index) vi: u32) -> DropOut {
  let di = vi / 6u;
  let corner = vi % 6u;
  var o : DropOut;
  o.pos = vec4f(0.0, 0.0, 2.0, 1.0);
  o.col = vec4f(0.0);
  if (di >= arrayLength(&drops)) { return o; }
  let d = drops[di];
  if (d.alive == 0u) { return o; }

  let px = 0.003 + d.radius * 1.8;
  let c = world_to_clip(d.pos);
  var offset = vec2f(0.0);
  switch (corner) {
    case 0u: { offset = vec2f(-px, -px); }
    case 1u: { offset = vec2f( px, -px); }
    case 2u: { offset = vec2f( px,  px); }
    case 3u: { offset = vec2f(-px, -px); }
    case 4u: { offset = vec2f( px,  px); }
    default: { offset = vec2f(-px,  px); }
  }
  let dom = vec2f(f32(R.nx), f32(R.ny)) * R.h;
  let clipOff = offset / dom * 2.0;
  o.pos = vec4f(c + clipOff, 0.0, 1.0);
  let alpha = clamp(0.35 + d.radius * 800.0, 0.25, 0.85);
  o.col = vec4f(0.55, 0.82, 0.98, alpha);
  return o;
}

@fragment
fn fs_drops(in: DropOut) -> @location(0) vec4f {
  return in.col;
}

struct EmitterOut {
  @builtin(position) pos : vec4f,
  @location(0) col : vec4f,
};

@vertex
fn vs_emitter(@builtin(vertex_index) vi: u32,
              @builtin(instance_index) ii: u32) -> EmitterOut {
  var o : EmitterOut;
  let em = emitters[ii];
  let ex = em.pos.x;
  let ey = em.pos.y;
  let ang = em.angle;
  let spr = em.spread;
  let is_air = em.typ > 0.5;
  let sel = em.selected > 0.5;
  let dir = vec2f(sin(ang), cos(ang));
  let perp = vec2f(-dir.y, dir.x);
  let center = vec2f(ex, ey);

  let glow_r = 0.24;
  let core_r = 0.10;
  let cone_len = 0.58;
  let shaft_len = 0.42;
  let shaft_hw = 0.018;
  let line_hw = 0.008;

  let base_rgb = pal_emitter(is_air, cb_palette());
  let sel_boost = select(0.0, 0.18, sel);

  var p = center;
  var col = vec4f(0.0);

  if (vi < 24u) {
    let seg = vi / 3u;
    let corner = vi % 3u;
    let a0 = f32(seg) * PI * 2.0 / 8.0 - PI * 0.5;
    let a1 = f32(seg + 1u) * PI * 2.0 / 8.0 - PI * 0.5;
    if (corner == 0u) { p = center; }
    else if (corner == 1u) { p = center + vec2f(cos(a0), sin(a0)) * glow_r; }
    else { p = center + vec2f(cos(a1), sin(a1)) * glow_r; }
    col = vec4f(base_rgb, 0.22 + sel_boost);
  } else if (vi < 48u) {
    let vi2 = vi - 24u;
    let seg = vi2 / 3u;
    let corner = vi2 % 3u;
    let a0 = f32(seg) * PI * 2.0 / 8.0;
    let a1 = f32(seg + 1u) * PI * 2.0 / 8.0;
    if (corner == 0u) { p = center; }
    else if (corner == 1u) { p = center + vec2f(cos(a0), sin(a0)) * core_r; }
    else { p = center + vec2f(cos(a1), sin(a1)) * core_r; }
    col = vec4f(base_rgb + vec3f(sel_boost), 0.95);
  } else if (is_air) {
    let viA = vi - 48u;
    let arrow_idx = viA / 12u;
    let corner = viA % 12u;
    let stream_len = 0.68;
    let stream_hw = 0.013;

    if (arrow_idx < 3u) {
      var spread_dir = -spr;
      if (arrow_idx == 1u) { spread_dir = 0.0; }
      if (arrow_idx == 2u) { spread_dir = spr; }
      let ad = dir * cos(spread_dir) + perp * sin(spread_dir);
      let an = vec2f(-ad.y, ad.x);
      let tip = center + ad * stream_len;
      let head = center + ad * (stream_len + 0.14);
      let back = tip - ad * 0.1;
      if (corner < 6u) {
        switch (corner) {
          case 0u: { p = center + an * stream_hw; }
          case 1u: { p = center - an * stream_hw; }
          case 2u: { p = tip - an * stream_hw; }
          case 3u: { p = center + an * stream_hw; }
          case 4u: { p = tip + an * stream_hw; }
          default: { p = tip - an * stream_hw; }
        }
        col = vec4f(mix(base_rgb, vec3f(0.95), 0.45), 0.78);
      } else {
        let c2 = corner - 6u;
        if (c2 == 0u) { p = tip; }
        else if (c2 == 1u) { p = head; }
        else if (c2 == 2u) { p = back + an * 0.06; }
        else if (c2 == 3u) { p = tip; }
        else if (c2 == 4u) { p = back - an * 0.06; }
        else { p = head; }
        col = vec4f(0.92, 1.0, 0.95, select(0.88, 0.98, sel));
      }
    } else {
      let handle_c = center + dir * (stream_len + 0.14);
      let handle_r = 0.065;
      let seg = (viA - 36u) / 3u;
      let hc = (viA - 36u) % 3u;
      let a0 = f32(seg) * PI * 2.0 / 3.0;
      let a1 = f32(seg + 1u) * PI * 2.0 / 3.0;
      if (hc == 0u) { p = handle_c; }
      else if (hc == 1u) { p = handle_c + vec2f(cos(a0), sin(a0)) * handle_r; }
      else { p = handle_c + vec2f(cos(a1), sin(a1)) * handle_r; }
      col = vec4f(0.92, 1.0, 0.95, select(0.7, 0.9, sel));
    }
  } else if (vi < 51u) {
    let left = dir * cos(spr) + perp * sin(spr);
    let right = dir * cos(spr) - perp * sin(spr);
    switch (vi - 48u) {
      case 0u: { p = center; }
      case 1u: { p = center + left * cone_len; }
      default: { p = center + right * cone_len; }
    }
    col = vec4f(mix(base_rgb, vec3f(1.0), 0.35), 0.14 + sel_boost * 0.5);
  } else if (vi < 69u) {
    let vi3 = vi - 51u;
    let part = vi3 / 6u;
    let corner = vi3 % 6u;
    if (part < 2u) {
      let spread_dir = select(spr, -spr, part == 1u);
      let edge_dir = dir * cos(spread_dir) + perp * sin(spread_dir);
      let en = vec2f(-edge_dir.y, edge_dir.x);
      let tip = center + edge_dir * cone_len;
      switch (corner) {
        case 0u: { p = center + en * line_hw; }
        case 1u: { p = center - en * line_hw; }
        case 2u: { p = tip - en * line_hw; }
        case 3u: { p = center + en * line_hw; }
        case 4u: { p = tip + en * line_hw; }
        default: { p = tip - en * line_hw; }
      }
      col = vec4f(mix(base_rgb, vec3f(0.95), 0.4), 0.55);
    } else {
      let tip = center + dir * shaft_len;
      switch (corner) {
        case 0u: { p = center + perp * shaft_hw; }
        case 1u: { p = center - perp * shaft_hw; }
        case 2u: { p = tip - perp * shaft_hw; }
        case 3u: { p = center + perp * shaft_hw; }
        case 4u: { p = tip + perp * shaft_hw; }
        default: { p = tip - perp * shaft_hw; }
      }
      col = vec4f(mix(base_rgb, vec3f(0.95), 0.5), 0.85);
    }
  } else if (vi < 75u) {
    let tip = center + dir * shaft_len;
    let head = center + dir * (shaft_len + 0.12);
    let back = tip - dir * 0.09;
    let tri = vi - 69u;
    if (tri == 0u) { p = tip; }
    else if (tri == 1u) { p = head; }
    else if (tri == 2u) { p = back + perp * 0.07; }
    else if (tri == 3u) { p = tip; }
    else if (tri == 4u) { p = back - perp * 0.07; }
    else { p = head; }
    col = vec4f(0.95, 0.98, 1.0, select(0.82, 0.95, sel));
  } else {
    let vi4 = vi - 75u;
    let handle_c = center + dir * (shaft_len + 0.12);
    let handle_r = 0.07;
    let seg = vi4 / 3u;
    let corner = vi4 % 3u;
    let a0 = f32(seg) * PI * 2.0 / 6.0;
    let a1 = f32(seg + 1u) * PI * 2.0 / 6.0;
    if (corner == 0u) { p = handle_c; }
    else if (corner == 1u) { p = handle_c + vec2f(cos(a0), sin(a0)) * handle_r; }
    else { p = handle_c + vec2f(cos(a1), sin(a1)) * handle_r; }
    col = vec4f(0.95, 0.98, 1.0, select(0.75, 0.92, sel));
  }

  o.pos = vec4f(world_to_clip(p), 0.0, 1.0);
  o.col = col;
  return o;
}

@fragment
fn fs_emitter(in: EmitterOut) -> @location(0) vec4f {
  return in.col;
}

struct TracerOut {
  @builtin(position) pos : vec4f,
  @location(0) col : vec4f,
};

fn tracer_speed_col(sp: f32, tint: f32) -> vec3f {
  let t = clamp(sp / 4.0, 0.0, 1.0);
  let cool = vec3f(0.72, 0.88, 1.0);
  let fast = vec3f(1.0, 0.95, 0.72);
  let base = mix(cool, fast, t);
  let hue = vec3f(
    0.55 + tint * 0.25,
    0.78 + tint * 0.12,
    0.98 - tint * 0.2,
  );
  return mix(hue, base, 0.55);
}

fn tracer_fade(age: f32) -> f32 {
  let t = clamp(age / max(R.tracer_life, 0.1), 0.0, 1.0);
  let fade_in = smoothstep(0.0, 0.06, t);
  let fade_out = 1.0 - smoothstep(0.72, 1.0, t);
  return fade_in * fade_out;
}

@vertex
fn vs_tracer_streaks(@builtin(vertex_index) vi: u32) -> TracerOut {
  let ti = vi / 2u;
  let endpt = vi % 2u;
  var o : TracerOut;
  o.pos = vec4f(0.0, 0.0, 2.0, 1.0);
  o.col = vec4f(0.0);
  if (ti >= R.max_tracers) { return o; }

  let tr = tracers[ti];
  if (tr.alive == 0u) { return o; }

  let nx = i32(R.nx);
  let ny = i32(R.ny);
  let sp = length(sample_vel(tr.pos, R.h, nx, ny));
  let fade = tracer_fade(tr.age);
  let p = select(tr.prev_pos, tr.pos, endpt == 1u);
  o.pos = vec4f(world_to_clip(p), 0.0, 1.0);
  let alpha = select(0.08, 0.55, endpt == 1u) * fade * (0.45 + 0.55 * clamp(sp / 3.0, 0.0, 1.0));
  o.col = vec4f(tracer_speed_col(sp, tr.tint), alpha);
  return o;
}

@vertex
fn vs_tracer_dots(@builtin(vertex_index) vi: u32) -> TracerOut {
  let ti = vi / 6u;
  let corner = vi % 6u;
  var o : TracerOut;
  o.pos = vec4f(0.0, 0.0, 2.0, 1.0);
  o.col = vec4f(0.0);
  if (ti >= R.max_tracers) { return o; }

  let tr = tracers[ti];
  if (tr.alive == 0u) { return o; }

  let nx = i32(R.nx);
  let ny = i32(R.ny);
  let sp = length(sample_vel(tr.pos, R.h, nx, ny));
  let fade = tracer_fade(tr.age);
  let px = 0.0022 + clamp(sp * 0.00035, 0.0, 0.004);
  let c = world_to_clip(tr.pos);
  var offset = vec2f(0.0);
  switch (corner) {
    case 0u: { offset = vec2f(-px, -px); }
    case 1u: { offset = vec2f( px, -px); }
    case 2u: { offset = vec2f( px,  px); }
    case 3u: { offset = vec2f(-px, -px); }
    case 4u: { offset = vec2f( px,  px); }
    default: { offset = vec2f(-px,  px); }
  }
  let dom = vec2f(f32(R.nx), f32(R.ny)) * R.h;
  o.pos = vec4f(c + offset / dom * 2.0, 0.0, 1.0);
  o.col = vec4f(tracer_speed_col(sp, tr.tint), 0.35 + fade * 0.5);
  return o;
}

@fragment
fn fs_tracers(in: TracerOut) -> @location(0) vec4f {
  return in.col;
}

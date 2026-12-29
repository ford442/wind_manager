// yard_bind.wgsl — every binding of the yard renderer, all in group 0.
// Every yard pipeline is created with layout 'auto', so its bind group holds
// exactly the bindings its entry point statically uses: the table `USES` in
// src/volume/scene.ts lists them per entry point. Bindings 0–19 are read,
// 20–31 written, 32–36 are the solver's buffers (read by `bake` only), 37–45
// the culled draws, the shadow map and the multisampled opaque targets,
// 46–49 the side view's derived fields and its extent.

@group(0) @binding(0) var<uniform> U : YardU;
@group(0) @binding(1) var samp : sampler;                 // linear, clamp to edge
@group(0) @binding(2) var vel_tex : texture_3d<f32>;      // solver grid: velocity (m/s), w = T − T_amb (K)
@group(0) @binding(3) var aux_tex : texture_3d<f32>;      // solver grid: RH (0–1), solid (0/1), ground wetness (j = 0), ground cell (0/1)
@group(0) @binding(4) var mist_tex : texture_3d<f32>;     // mist grid: σ drops, σ haze, σ dust (1/m)
@group(0) @binding(5) var sun_tex : texture_3d<f32>;      // sun grid: transmittance toward the sun, toward the sky, toward the sun through mist and terrain only, through the crowns only
@group(0) @binding(6) var noise_tex : texture_2d<f32>;    // 64 × 64 blue noise ranks (r)
@group(0) @binding(7) var<storage, read> trees : array<YTree>;
@group(0) @binding(8) var<storage, read> tree_state : array<f32>;
@group(0) @binding(9) var depth_tex : texture_depth_2d;
@group(0) @binding(10) var march_a : texture_2d<f32>;     // half res: in-scattered radiance, transmittance
@group(0) @binding(11) var march_b : texture_2d<f32>;     // half res: scene distance, mean scattering distance (m)
@group(0) @binding(12) var history_tex : texture_2d<f32>; // half res: accumulated mist (radiance, transmittance)
@group(0) @binding(13) var scene_tex : texture_2d<f32>;   // HDR yard
@group(0) @binding(14) var bloom_tex : texture_2d<f32>;   // one bloom mip
@group(0) @binding(15) var<storage, read> grass_state : array<vec4f>;
@group(0) @binding(16) var<storage, read> particles : array<Particle>;
@group(0) @binding(17) var<storage, read> drops : array<Droplet>;
@group(0) @binding(18) var<storage, read> mesh_rows : array<vec4f>;
// Ground height (m) at each solver column centre, k * nx + i (src/volume/terrain.ts); read only under F_TERRAIN.
@group(0) @binding(19) var<storage, read> ground_h : array<f32>;

@group(0) @binding(20) var vel_out : texture_storage_3d<rgba16float, write>;
@group(0) @binding(21) var aux_out : texture_storage_3d<rgba16float, write>;
@group(0) @binding(22) var mist_out : texture_storage_3d<rgba16float, write>;
@group(0) @binding(23) var sun_out : texture_storage_3d<rgba16float, write>;
@group(0) @binding(24) var<storage, read_write> state_rw : array<f32>;
@group(0) @binding(25) var<storage, read_write> grass_rw : array<vec4f>;
@group(0) @binding(26) var<storage, read_write> particles_rw : array<Particle>;
@group(0) @binding(27) var<storage, read_write> acc : array<atomic<u32>>;
@group(0) @binding(28) var<storage, read> acc_in : array<u32>;
@group(0) @binding(29) var march_a_out : texture_storage_2d<rgba16float, write>;
@group(0) @binding(30) var march_b_out : texture_storage_2d<rgba16float, write>;
@group(0) @binding(31) var history_out : texture_storage_2d<rgba16float, write>;

@group(0) @binding(32) var<storage, read> src_vel : array<vec4f>;
@group(0) @binding(33) var<storage, read> src_t : array<f32>;
@group(0) @binding(34) var<storage, read> src_q : array<f32>;
@group(0) @binding(35) var<storage, read> src_solid : array<u32>;
@group(0) @binding(36) var<storage, read> src_wet : array<f32>;

@group(0) @binding(37) var<storage, read> visible : array<u32>;            // items the cull pass kept (yard_foliage.wgsl `list_*`)
@group(0) @binding(38) var shadow_tex : texture_depth_2d;                  // the sun's depth map
@group(0) @binding(39) var shadow_samp : sampler_comparison;               // less-equal, linear
@group(0) @binding(40) var<storage, read_write> cull_mask : array<vec4u>;  // yard_cull.wgsl: 128 visibility bits per group
@group(0) @binding(41) var<storage, read_write> cull_offset : array<u32>;  // visible items per group, then where they start
@group(0) @binding(42) var<storage, read_write> visible_rw : array<u32>;
@group(0) @binding(43) var<storage, read_write> draw_args : array<vec4u>;  // drawIndirect arguments per list
@group(0) @binding(44) var color_ms : texture_multisampled_2d<f32>;        // opaque pass, 4 samples: colour
@group(0) @binding(45) var depth_ms : texture_depth_multisampled_2d;       // and depth

// The side view's derived fields (yard_sim.wgsl `bake_diag`): r = ω_z, g = −ω_x
// (1/s), b = pressure − ambient (Pa), a = virtual temperature − ambient (K).
@group(0) @binding(46) var diag_tex : texture_3d<f32>;
@group(0) @binding(47) var diag_out : texture_storage_3d<rgba16float, write>;
@group(0) @binding(48) var<storage, read> src_p : array<f32>;              // the finest level's p = dt·P/ρ
@group(0) @binding(49) var<storage, read_write> extent_rw : array<atomic<u32>, 2>; // [max ~key, max key]

// --- Field lookups (world metres → texture coordinates) ------------------------

fn uvw(p: vec3f) -> vec3f { return p / U.domain; }

fn in_domain(p: vec3f) -> bool { return all(p >= vec3f(0.0)) && all(p <= U.domain); }

// Velocity (m/s), zero inside solids (uses vel_tex, samp).
fn wind_at(p: vec3f) -> vec3f { return textureSampleLevel(vel_tex, samp, uvw(p), 0.0).xyz; }

// Transmittance toward the sun (x) and the sky (y); 1 outside the yard (uses
// sun_tex, samp). Everything in the way counts, at the volume's resolution:
// for what hangs in the air (mist, drops, haze).
fn sun_at(p: vec3f) -> vec2f {
  if (!in_domain(p)) { return vec2f(1.0); }
  return textureSampleLevel(sun_tex, samp, uvw(p), 0.0).xy;
}

// The same for a surface: toward the sun only the mist and the terrain count,
// the shadow map (vol_scene.wgsl `shadow_at`) has the solids and the crowns.
fn sun_through_mist(p: vec3f) -> vec2f {
  if (!in_domain(p)) { return vec2f(1.0); }
  return textureSampleLevel(sun_tex, samp, uvw(p), 0.0).zy;
}

// The same through the crowns alone, where they sway now (vol_scene.wgsl `shadow_filtered`).
fn sun_through_crowns(p: vec3f) -> f32 {
  if (!in_domain(p)) { return 1.0; }
  return textureSampleLevel(sun_tex, samp, uvw(p), 0.0).w;
}

// Solid fraction at p (trilinear; uses aux_tex, samp).
fn solid_at(p: vec3f) -> f32 {
  if (!in_domain(p)) { return 0.0; }
  return textureSampleLevel(aux_tex, samp, uvw(p), 0.0).y;
}

// --- Ground (src/volume/terrain.ts) -----------------------------------------------
// The drawn ground: bilinear between the solver's column centres, level beyond
// the outermost ones; y = 0 without F_TERRAIN. Its staircase of ground cells
// (aux.w) is what the solver sees; surfaces, shadows and particles use this.

// Ground height (m) at (x, z) (uses ground_h, U). Twin of terrain.ts `groundAt`.
fn ground_at(xz: vec2f) -> f32 {
  if (!has(F_TERRAIN)) { return 0.0; }
  let n = vec2i(U.n.xz);
  let g = clamp(xz / U.h.xz - 0.5, vec2f(0.0), vec2f(n - 1));
  let i0 = vec2i(floor(g));
  let i1 = min(i0 + 1, n - 1);
  let f = g - vec2f(i0);
  let a = mix(ground_h[i0.y * n.x + i0.x], ground_h[i0.y * n.x + i1.x], f.x);
  let b = mix(ground_h[i1.y * n.x + i0.x], ground_h[i1.y * n.x + i1.x], f.x);
  return mix(a, b, f.y);
}

// Unit normal of the drawn ground at (x, z), over half a cell each way.
fn ground_normal(xz: vec2f) -> vec3f {
  if (!has(F_TERRAIN)) { return vec3f(0.0, 1.0, 0.0); }
  let e = 0.5 * U.h.xz;
  let dx = (ground_at(xz + vec2f(e.x, 0.0)) - ground_at(xz - vec2f(e.x, 0.0))) / (2.0 * e.x);
  let dz = (ground_at(xz + vec2f(0.0, e.y)) - ground_at(xz - vec2f(0.0, e.y))) / (2.0 * e.y);
  return normalize(vec3f(-dx, 1.0, -dz));
}

// A point `above` metres over the ground at (x, z), and at least at the centre
// of the first cell above its staircase (ground cells read zero wind). Flat
// ground: (x, above, z).
fn over_ground(xz: vec2f, above: f32) -> vec3f {
  if (!has(F_TERRAIN)) { return vec3f(xz.x, above, xz.y); }
  let g = ground_at(xz);
  let air = (floor(g / U.h.y + 0.5) + 0.5) * U.h.y;
  return vec3f(xz.x, max(g + above, air), xz.y);
}

// Solid fraction at p of everything but the ground's cells (uses aux_tex, samp).
fn obstacle_at(p: vec3f) -> f32 {
  if (!in_domain(p)) { return 0.0; }
  let a = textureSampleLevel(aux_tex, samp, uvw(p), 0.0);
  return a.y - a.w;
}

// Ground wetness at (x, z): the j = 0 layer, sampled at its centre height (it
// holds each column's wetness whatever the terrain).
fn wet_at(xz: vec2f) -> f32 {
  if (any(xz < vec2f(0.0)) || any(xz > U.domain.xz)) { return 0.0; }
  return textureSampleLevel(aux_tex, samp, uvw(vec3f(xz.x, 0.5 * U.h.y, xz.y)), 0.0).z;
}

// Blue noise in [0, 1) at a pixel, decorrelated per frame by the golden ratio (uses noise_tex).
fn blue_noise(px: vec2u, k: u32) -> f32 {
  let r = textureLoad(noise_tex, vec2i(px % vec2u(64u)), 0).r;
  return fract(r + f32(U.frame + k * 17u) * 0.6180339887);
}

// --- Trees ----------------------------------------------------------------------

// Sway of tree ti (m): trunk (crown = false) or crown (uses trees, tree_state, U).
fn tree_sway(ti: u32, crown: bool) -> vec2f {
  let td = trees[ti];
  let k = ti * STATE_PER_TREE + select(0u, 2u, crown);
  let size = td.c.x * td.c.y;
  let idle = vec2f(sin(U.time * 1.35 + td.b.w), cos(U.time * 1.1 + td.b.w * 1.7)) * 0.02 * size * 0.2;
  return vec2f(tree_state[k], tree_state[k + 1u]) + idle;
}

// Crown centre including its sway (uses trees, tree_state, U).
fn crown_at(ti: u32) -> vec3f {
  let s = tree_sway(ti, true);
  return trees[ti].a.xyz + vec3f(s.x, 0.0, s.y);
}

// --- Shared vertex helpers --------------------------------------------------------

struct FullOut {
  @builtin(position) pos : vec4f,
  @location(0) ndc : vec2f,
};

fn full_triangle(vi: u32) -> FullOut {
  var pts = array<vec2f, 3>(vec2f(-1.0, -3.0), vec2f(3.0, 1.0), vec2f(-1.0, 1.0));
  var o : FullOut;
  o.pos = vec4f(pts[vi], 0.0, 1.0);
  o.ndc = pts[vi];
  return o;
}

// View ray through an NDC point of the yard view.
fn ray_dir(ndc: vec2f) -> vec3f {
  let far = U.inv_view_proj * vec4f(ndc, 1.0, 1.0);
  return normalize(far.xyz / far.w - U.cam_pos);
}

// Distance (m) from the camera to the surface at NDC xy with depth d.
fn depth_distance(ndc: vec2f, d: f32) -> f32 {
  if (d >= 1.0) { return 1.0e4; }
  let wp = U.inv_view_proj * vec4f(ndc, d, 1.0);
  return length(wp.xyz / wp.w - U.cam_pos);
}

// Ray–box [0, domain]: entry and exit distance (t1 ≤ t0 when it misses).
fn yard_span(o: vec3f, d: vec3f) -> vec2f {
  let inv = 1.0 / select(d, vec3f(1.0e-6), abs(d) < vec3f(1.0e-6));
  let ta = (vec3f(0.0) - o) * inv;
  let tb = (U.domain - o) * inv;
  let lo = min(ta, tb);
  let hi = max(ta, tb);
  return vec2f(max(max(lo.x, lo.y), max(lo.z, 0.0)), min(min(hi.x, hi.y), hi.z));
}

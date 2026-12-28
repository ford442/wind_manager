// vol_scene.wgsl — the yard's surfaces, drawn into the HDR target (rgba16float
// + depth32float). Consumer: src/volume/scene.ts; shared parts yard_common.wgsl
// (uniform, light, sky), yard_bind.wgsl (bindings, field lookups) and
// yard_foliage.wgsl (where each blade, leaf and crown core stands).
// The module goes on in vol_scene_plants.wgsl (cores, markers, leaves, grass)
// and vol_scene_composite.wgsl (resolve, mist, drops, tracers).
//
// Shadow pass: depth of the meshes, crown cores and leaves as the sun sees
// them (vs_shadow_*, no fragment stage).
// Opaque pass, front to back as far as that is known: the glTF meshes (one
// indexed draw; trunks sway with their tree), crown cores and emitter markers,
// leaves (flutter with the local wind, translucent against the sun), grass
// blades (GPU generated around the view, bent by the lawn's spring–damper
// state), ground (wetness, the lawn's bend), sky. Leaves and blades are the
// ones yard_cull.wgsl found in view. With 4 samples per pixel (F_MSAA) it
// draws to multisampled targets and fs_resolve makes one sample of them.
// Composite pass (depth read-only): the half-res mist upsampled depth-aware
// onto the scene, then lit drops and tracer streaks.
//
// Lighting: radiance = albedo × (sun_color · n·l · T_sun + sky · T_sky), see
// yard_common.wgsl. A surface's T_sun is the shadow map (shadow_at: solids and
// crowns) times the mist and terrain in the way (sun_through_mist); T_sky is
// the transmittance volume's.

fn shade_lambert(albedo: vec3f, n: vec3f, ts: vec2f) -> vec3f {
  let ndl = max(dot(n, U.sun_dir), 0.0);
  return albedo * (U.sun_color * ndl * ts.x + sky_ambient(n) * ts.y);
}

// Blinn–Phong lobe normalised like GGX's peak (enough for siding, roofs, wet grass).
fn sun_specular(n: vec3f, v: vec3f, roughness: f32, f0: f32, ts: vec2f) -> vec3f {
  let hv = normalize(U.sun_dir + v);
  let ndl = max(dot(n, U.sun_dir), 0.0);
  let r = clamp(roughness, 0.05, 1.0);
  let e = 2.0 / (r * r * r * r) - 2.0;
  let fres = f0 + (1.0 - f0) * pow(1.0 - max(dot(hv, v), 0.0), 5.0);
  return U.sun_color * PI * ndl * ts.x * fres * (e + 8.0) / (8.0 * PI) * pow(max(dot(n, hv), 0.0), e);
}

// --- Sun shadow map ---------------------------------------------------------------

fn shadow_tap(uv: vec2f, z: f32) -> f32 {
  return textureSampleCompareLevel(shadow_tex, shadow_samp, uv, z);
}

// Share of the sun that reaches p past the solids and crowns, filtered over
// `taps` bilinear compares (tent filters of 3 and 5 texels, Castaño 2013).
// The map covers what casts shadows (src/volume/sunShadow.ts): a point beside it
// has only a crown a gust carried out there above it, which the transmittance
// volume follows; one beyond its far plane is compared there. Callers lift p
// off its own surface.
fn shadow_filtered(p: vec3f, taps: f32) -> f32 {
  let c = U.sun_view_proj * vec4f(p, 1.0);
  if (any(abs(c.xy) >= vec2f(1.0))) { return sun_through_crowns(p); }
  let uv = vec2f(c.x * 0.5 + 0.5, 0.5 - c.y * 0.5);
  let z = clamp(c.z, 0.0, 1.0);
  if (taps < 2.0) { return shadow_tap(uv, z); }
  let t = uv * U.shadow.x;
  let base = floor(t + 0.5);
  let s = t + 0.5 - base;
  let o = (base - 0.5) / U.shadow.x;
  let px = 1.0 / U.shadow.x;
  if (taps < 5.0) {
    let w0 = 3.0 - 2.0 * s;
    let w1 = 1.0 + 2.0 * s;
    let a = o + ((2.0 - s) / w0 - 1.0) * px;
    let b = o + (s / w1 + 1.0) * px;
    return (w0.x * w0.y * shadow_tap(a, z) + w1.x * w0.y * shadow_tap(vec2f(b.x, a.y), z)
      + w0.x * w1.y * shadow_tap(vec2f(a.x, b.y), z) + w1.x * w1.y * shadow_tap(b, z)) / 16.0;
  }
  let w0 = 4.0 - 3.0 * s;
  let w1 = vec2f(7.0);
  let w2 = 1.0 + 3.0 * s;
  let a = o + ((3.0 - 2.0 * s) / w0 - 2.0) * px;
  let b = o + ((3.0 + s) / w1) * px;
  let d = o + (s / w2 + 2.0) * px;
  let row0 = w0.x * shadow_tap(a, z) + w1.x * shadow_tap(vec2f(b.x, a.y), z) + w2.x * shadow_tap(vec2f(d.x, a.y), z);
  let row1 = w0.x * shadow_tap(vec2f(a.x, b.y), z) + w1.x * shadow_tap(b, z) + w2.x * shadow_tap(vec2f(d.x, b.y), z);
  let row2 = w0.x * shadow_tap(vec2f(a.x, d.y), z) + w1.x * shadow_tap(vec2f(b.x, d.y), z) + w2.x * shadow_tap(d, z);
  return (w0.y * row0 + w1.y * row1 + w2.y * row2) / 144.0;
}

// The same on a surface with normal n: lifted by the filter's reach, so the
// surface does not shade itself.
fn shadow_at(p: vec3f, n: vec3f) -> f32 {
  let lift = U.shadow.y * select(select(3.0, 2.0, U.shadow.z < 5.0), 1.5, U.shadow.z < 2.0);
  return shadow_filtered(p + n * lift + U.sun_dir * 0.02, U.shadow.z);
}

// --- Output -----------------------------------------------------------------------

// A surface's colour as the opaque pass stores it: seen through the haze, and
// dithered where the target has 6 and 5 bits of mantissa (interleaved
// gradient noise, Jimenez 2014; half a step each way).
fn surface_out(col: vec3f, dist: f32, dir: vec3f, px: vec2f) -> vec4f {
  var c = apply_fog(col, dist, dir);
  if (has(F_PACKED)) {
    let n = fract(52.9829189 * fract(dot(floor(px), vec2f(0.06711056, 0.00583715))));
    c *= 1.0 + (n - 0.5) * vec3f(0.012, 0.012, 0.024);
  }
  return vec4f(c, 1.0);
}

// The four sample positions of a pixel, from its centre (the WebGPU standard pattern).
const SAMPLE_AT = array<vec2f, 4>(vec2f(-0.125, -0.375), vec2f(0.375, -0.125), vec2f(-0.375, 0.125), vec2f(0.125, 0.375));

// Is `uv` on a leaf blade: an ellipse pointed at the tip?
fn on_leaf(u: vec2f) -> bool {
  let width = 1.0 - 0.55 * max(u.y, 0.0);
  return u.x * u.x / (width * width) + u.y * u.y <= 1.0;
}

fn quad_corner(vi: u32) -> vec2f {
  var q = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
                          vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0));
  return q[vi];
}

const HIDDEN : vec4f = vec4f(2.0, 2.0, 2.0, 1.0);

// A caster nearer the sun than the map's near plane lies on that plane: a crown
// still out where a gust held it shades what the map covers all the same.
fn sun_clip(p: vec3f) -> vec4f {
  let c = U.sun_view_proj * vec4f(p, 1.0);
  return vec4f(c.xy, max(c.z, 0.0), c.w);
}

// --- Sky --------------------------------------------------------------------------

@vertex
fn vs_full(@builtin(vertex_index) vi: u32) -> FullOut { return full_triangle(vi); }

// The sky lies on the far plane, drawn last: only where nothing else is.
@vertex
fn vs_sky(@builtin(vertex_index) vi: u32) -> FullOut {
  var o = full_triangle(vi);
  o.pos.z = 1.0;
  return o;
}

@fragment
fn fs_sky(in: FullOut) -> @location(0) vec4f {
  let d = ray_dir(in.ndc);
  return surface_out(sky_radiance(d, true), 0.0, d, in.pos.xy);
}

// --- Ground -----------------------------------------------------------------------

struct GroundOut {
  @builtin(position) pos : vec4f,
  @location(0) world : vec3f,
};

const GROUND_MARGIN : f32 = 220.0;

// Node a of the terrain grid along one axis: the margin, the yard's edge, the
// n solver column centres, the far edge, the far margin (n + 4 nodes).
fn ground_node(a: u32, n: u32, h: f32, extent: f32) -> f32 {
  if (a == 0u) { return -GROUND_MARGIN; }
  if (a == 1u) { return 0.0; }
  if (a == n + 2u) { return extent; }
  if (a > n + 2u) { return extent + GROUND_MARGIN; }
  return (f32(a) - 1.5) * h;
}

// Flat ground: one quad, 6 vertices. Terrain (F_TERRAIN): (nx + 3)(nz + 3)
// quads on the node grid above, each node at ground_at, so the drawn surface
// is the terrain's piecewise-linear surface exactly (scene.ts `groundVertices`).
@vertex
fn vs_ground(@builtin(vertex_index) vi: u32) -> GroundOut {
  var c = array<vec2f, 6>(vec2f(0.0, 0.0), vec2f(0.0, 1.0), vec2f(1.0, 0.0),
                          vec2f(0.0, 1.0), vec2f(1.0, 1.0), vec2f(1.0, 0.0));
  var o : GroundOut;
  if (has(F_TERRAIN)) {
    let quads_x = U.n.x + 3u;
    let q = vi / 6u;
    let a = vec2u(q % quads_x, q / quads_x) + vec2u(c[vi % 6u]);
    let xz = vec2f(ground_node(a.x, U.n.x, U.h.x, U.domain.x), ground_node(a.y, U.n.z, U.h.z, U.domain.z));
    o.world = vec3f(xz.x, ground_at(xz), xz.y);
  } else {
    let xz = -vec2f(GROUND_MARGIN) + c[vi] * (U.domain.xz + 2.0 * GROUND_MARGIN);
    o.world = vec3f(xz.x, 0.0, xz.y);
  }
  o.pos = U.view_proj * vec4f(o.world, 1.0);
  return o;
}

fn value_noise(p: vec2f, k: u32) -> f32 {
  let i = vec2i(floor(p));
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let a = cell_hash(i, k);
  let b = cell_hash(i + vec2i(1, 0), k);
  let c = cell_hash(i + vec2i(0, 1), k);
  let d = cell_hash(i + vec2i(1, 1), k);
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// `fw`: width (m) of a pixel on the lawn; edges are as soft as that.
fn lawn_albedo(xz: vec2f, fw: f32) -> vec3f {
  let n = 0.55 * value_noise(xz * 0.35, 1u) + 0.3 * value_noise(xz * 1.7, 2u) + 0.15 * value_noise(xz * 7.0, 3u);
  var a = U.ground_color * (0.75 + 0.5 * n);
  // Dry patches and mown stripes inside the yard; a paler meadow beyond it.
  a = mix(a, a * vec3f(1.35, 1.2, 0.7), smoothstep(0.62, 0.8, value_noise(xz * 0.12, 4u)) * 0.6);
  let edge = abs(fract(xz.x / 1.6) - 0.5) * 1.6; // m from the middle of a dark stripe's edge pair
  let stripe = smoothstep(-0.5, 0.5, (edge - 0.4) / max(fw, 0.04));
  let mown = a * (0.94 + 0.06 * stripe);
  let meadow = mix(a, a * vec3f(1.3, 1.2, 0.75), 0.5);
  return mix(mown, meadow, smoothstep(0.0, max(fw, 0.3), outside_yard(xz)));
}

// What a wet lawn reflects. Its blades are tilted every way, so it is a rough
// mirror however smooth the water on each: where a pixel covers many blades
// their spread of normals is roughness, up close each patch of blades shows
// its own glint.
const WET_CELL : f32 = 0.03;   // m: blades that lie alike
const WET_TILT : f32 = 0.9;    // slope of the steepest patch
const WET_ROUGH : f32 = 0.5;   // of one patch

fn wet_sheen(xz: vec2f, n: vec3f, v: vec3f, ts: vec2f, fw: f32) -> vec3f {
  let seen = 1.0 - smoothstep(0.3, 1.0, fw / WET_CELL); // share of the tilt a pixel resolves
  let c = vec2i(floor(xz / WET_CELL));
  let tilt = (vec2f(cell_hash(c, 21u), cell_hash(c, 22u)) * 2.0 - 1.0) * WET_TILT * seen;
  let nb = normalize(n + vec3f(tilt.x, 0.0, tilt.y));
  // Slope variances add up (Beckmann: α² = 2σ²); a uniform slope of ±t has σ² = t² / 3.
  let alpha2 = pow(WET_ROUGH, 4.0) + 2.0 / 3.0 * WET_TILT * WET_TILT * (1.0 - seen * seen);
  let rough = pow(min(alpha2, 1.0), 0.25);
  let r = reflect(-v, nb);
  let grazing = 0.02 + max(0.98 - rough, 0.0) * pow(1.0 - max(dot(nb, v), 0.0), 5.0);
  let sky = grazing * sky_radiance(vec3f(r.x, abs(r.y), r.z), false) * ts.y * 0.6;
  // Blades stand in each other's light: about a third of the sun gets in and out again.
  return sky + 0.35 * sun_specular(nb, v, rough, 0.02, ts);
}

@fragment
fn fs_ground(in: GroundOut) -> @location(0) vec4f {
  let p = in.world;
  let xz = p.xz;
  let fw = max(length(dpdx(xz)), length(dpdy(xz)));
  let to_eye = U.cam_pos - p;
  let dist = length(to_eye);
  let v = to_eye / dist;
  let n = ground_normal(xz);
  let wet = clamp(wet_at(xz), 0.0, 1.0);
  var albedo = lawn_albedo(xz, fw) * mix(1.0, 0.45, wet);
  // Wind on the lawn at a distance: bent grass shows its paler underside.
  let bend = lawn_bend(xz);
  albedo *= 1.0 + 0.45 * min(length(bend), 1.0);
  let ts = sun_through_mist(p + vec3f(0.0, 0.12, 0.0)) * vec2f(shadow_at(p, n), 1.0);
  var col = shade_lambert(albedo, n, ts);
  if (wet > 0.0) { col += wet * wet_sheen(xz, n, v, ts, fw); }
  return surface_out(col, dist, -v, in.pos.xy);
}

// --- glTF meshes ------------------------------------------------------------------

struct MeshIn {
  @location(0) pos : vec3f,
  @location(1) nrm : vec3f,
  @location(2) row : u32,
};

struct MeshOut {
  @builtin(position) pos : vec4f,
  @location(0) world : vec3f,
  @location(1) nrm : vec3f,
  @location(2) @interpolate(flat, either) row : u32,
};

// Where a mesh vertex is this frame. Vertices between heights `from` and `to`
// follow the tree: the trunk's sway at the bottom of the band, the crown's at the top.
fn mesh_point(pos: vec3f, row: u32) -> vec3f {
  let b = mesh_rows[row * 2u + 1u];
  if (b.x < 0.0) { return pos; }
  let ti = u32(b.x);
  let w = clamp((pos.y - b.y) / max(b.z - b.y, 1.0e-3), 0.0, 1.0);
  let s = mix(tree_sway(ti, false), tree_sway(ti, true), w) * w;
  return pos + vec3f(s.x, 0.0, s.y);
}

@vertex
fn vs_mesh(in: MeshIn) -> MeshOut {
  let p = mesh_point(in.pos, in.row);
  var o : MeshOut;
  o.world = p;
  o.nrm = in.nrm;
  o.row = in.row;
  o.pos = U.view_proj * vec4f(p, 1.0);
  return o;
}

@vertex
fn vs_shadow_mesh(in: MeshIn) -> @builtin(position) vec4f {
  return sun_clip(mesh_point(in.pos, in.row));
}

// A repeating detail fades to its mean once a pixel covers much of a period.
fn detail(value: f32, mean: f32, periods_per_px: f32) -> f32 {
  return mix(value, mean, smoothstep(0.25, 0.8, periods_per_px));
}

@fragment
fn fs_mesh(in: MeshOut, @builtin(front_facing) front: bool) -> @location(0) vec4f {
  let a = mesh_rows[in.row * 2u];
  let b = mesh_rows[in.row * 2u + 1u];
  let kind = u32(b.w);
  let p = in.world;
  let dp = max(abs(dpdx(p)), abs(dpdy(p))); // m per pixel
  var n = normalize(in.nrm);
  if (!front) { n = -n; }
  let to_eye = U.cam_pos - p;
  let dist = length(to_eye);
  let v = to_eye / dist;
  var albedo = a.xyz;
  var rough = a.w;
  let vertical = abs(n.y) < 0.5;
  if (kind == 1u && vertical) {
    // Lap siding: a shadow line under each 20 cm board.
    let f = p.y / 0.2;
    albedo *= detail(0.78 + 0.22 * smoothstep(0.0, 0.18, fract(f)), 0.98, dp.y / 0.2);
  } else if (kind == 2u) {
    // Shingle courses up the slope, tabs offset per course.
    let course = floor(p.y / 0.11);
    let along = p.z + 0.5 * p.x;
    let tab = cell_hash(vec2i(i32(course), i32(floor(along / 0.3 + course * 0.5))), 7u);
    albedo *= detail((0.75 + 0.5 * tab) * (0.8 + 0.2 * smoothstep(0.0, 0.25, fract(p.y / 0.11))), 0.975, dp.y / 0.11);
  } else if (kind == 3u) {
    let across_x = abs(n.x) > abs(n.z);
    let along = select(p.x, p.z, across_x);
    let per_px = select(dp.x, dp.z, across_x) / 0.14;
    let f = fract(along / 0.14);
    albedo *= detail((0.65 + 0.35 * smoothstep(0.0, 0.06, f) * smoothstep(1.0, 0.94, f))
      * (0.85 + 0.3 * cell_hash(vec2i(i32(floor(along / 0.14)), 0), 9u)), 0.98, per_px);
  } else if (kind == 4u) {
    let ang = atan2(n.z, n.x);
    albedo *= 0.65 + 0.6 * value_noise(vec2f(ang * 3.0, p.y * 4.0), 11u);
    rough = 1.0;
  }
  // The sky's share a sun cell out from the surface (its own voxels are solid).
  let ts = sun_through_mist(p + n * 0.45 + U.sun_dir * 0.15) * vec2f(shadow_at(p, n), 1.0);
  var col = shade_lambert(albedo, n, ts) + sun_specular(n, v, rough, 0.04, ts);
  // Contact darkening where walls meet the ground.
  col *= 0.6 + 0.4 * smoothstep(0.0, 0.6, p.y - ground_at(p.xz));
  return surface_out(col, dist, -v, in.pos.xy);
}

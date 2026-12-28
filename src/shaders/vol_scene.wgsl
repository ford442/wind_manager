// vol_scene.wgsl — the yard's surfaces, drawn into the HDR target (rgba16float
// + depth32float). Consumer: src/volume/scene.ts; shared parts yard_common.wgsl
// (uniform, light, sky), yard_bind.wgsl (bindings, field lookups) and
// yard_foliage.wgsl (where each blade, leaf and crown core stands).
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

// --- Crown cores and emitter markers (sphere impostors) ----------------------------

struct BlobOut {
  @builtin(position) pos : vec4f,
  @location(0) uv : vec2f,
  @location(1) @interpolate(flat, either) center : vec3f,
  @location(2) @interpolate(flat, either) radius : f32,
  @location(3) @interpolate(flat, either) color : vec3f,
  @location(4) @interpolate(flat, either) emissive : f32,
};

struct Blob { center : vec3f, radius : f32, color : vec3f, emissive : f32 };

fn blob_for(ii: u32) -> Blob {
  var b : Blob;
  b.radius = 0.0;
  b.emissive = 0.0;
  if (ii < MAX_TREES * CROWN_BLOBS) {
    let ti = ii / CROWN_BLOBS;
    if (ti >= U.march.y || !has(F_LEAVES)) { return b; }
    let core = crown_core(ii);
    b.center = core.xyz;
    b.radius = core.w;
    b.color = vec3f(0.035, 0.07, 0.025);
    return b;
  }
  let ei = ii - MAX_TREES * CROWN_BLOBS;
  if (ei >= U.counts.y || ei >= MAX_EMITTERS) { return b; }
  let em = U.emitters[ei];
  b.center = em.xyz;
  b.radius = 0.09;
  b.color = select(vec3f(0.15, 0.45, 1.0), vec3f(0.9, 0.9, 0.9), em.w > 0.5);
  b.emissive = 0.6;
  return b;
}

fn billboard_basis(center: vec3f) -> mat3x3f {
  let to_cam = normalize(U.cam_pos - center);
  let right = normalize(cross(vec3f(0.0, 1.0, 0.0), to_cam) + vec3f(1.0e-5, 0.0, 0.0));
  let up = cross(to_cam, right);
  return mat3x3f(right, up, to_cam);
}

@vertex
fn vs_blobs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> BlobOut {
  let b = blob_for(ii);
  var o : BlobOut;
  o.center = b.center;
  o.radius = b.radius;
  o.color = b.color;
  o.emissive = b.emissive;
  o.uv = vec2f(0.0);
  if (b.radius <= 0.0) { o.pos = HIDDEN; return o; }
  let q = quad_corner(vi);
  let m = billboard_basis(b.center);
  // Pull the card toward the camera so the front of the sphere is not clipped.
  let p = b.center + m[2] * b.radius + (m[0] * q.x + m[1] * q.y) * b.radius;
  o.uv = q;
  o.pos = U.view_proj * vec4f(p, 1.0);
  return o;
}

struct BlobFrag {
  @location(0) color : vec4f,
  @builtin(frag_depth) depth : f32,
  @builtin(sample_mask) mask : u32,
};

@fragment
fn fs_blobs(in: BlobOut) -> BlobFrag {
  let dx = dpdx(in.uv);
  let dy = dpdy(in.uv);
  let r2 = min(dot(in.uv, in.uv), 1.0);
  let m = billboard_basis(in.center);
  let n = m[0] * in.uv.x + m[1] * in.uv.y + m[2] * sqrt(1.0 - r2);
  let p = in.center + n * in.radius;
  let clip = U.view_proj * vec4f(p, 1.0);
  let ts = sun_through_mist(p + n * 0.3) * vec2f(shadow_filtered(p + U.sun_dir * 0.05, 1.0), 1.0);
  let col = shade_lambert(in.color, n, ts) + in.color * in.emissive;
  let dist = length(U.cam_pos - p);
  var o : BlobFrag;
  o.color = surface_out(col, dist, normalize(p - U.cam_pos), in.pos.xy);
  o.depth = clamp(clip.z / clip.w, 0.0, 1.0);
  // Samples inside the outline (with one sample, its centre).
  o.mask = select(0u, 1u, dot(in.uv, in.uv) <= 1.0);
  if (has(F_MSAA)) {
    var at = SAMPLE_AT;
    o.mask = 0u;
    for (var k = 0u; k < 4u; k++) {
      let u = in.uv + dx * at[k].x + dy * at[k].y;
      if (dot(u, u) <= 1.0) { o.mask |= 1u << k; }
    }
  }
  return o;
}

// A core's shadow: the disc through its centre, square to the sun (the same
// outline, and the lit half of the sphere stays in front of it).
const DISC_VERTS : u32 = 30u; // 10 slices

@vertex
fn vs_shadow_cores(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> @builtin(position) vec4f {
  if (ii / CROWN_BLOBS >= U.march.y) { return HIDDEN; }
  let core = crown_core(ii);
  let side = normalize(vec3f(U.sun_dir.z, 0.0, -U.sun_dir.x) + vec3f(1.0e-5, 0.0, 0.0));
  let up = cross(U.sun_dir, side);
  let corner = vi % 3u;
  let a = f32(vi / 3u + corner) * 2.0 * PI / f32(DISC_VERTS / 3u);
  let r = select(core.w, 0.0, corner == 2u);
  return sun_clip(core.xyz + (side * cos(a) + up * sin(a)) * r);
}

// --- Leaves -----------------------------------------------------------------------

struct LeafOut {
  @builtin(position) pos : vec4f,
  @location(0) uv : vec2f,
  @location(1) world : vec3f,
  @location(2) nrm : vec3f,
  @location(3) @interpolate(flat, either) tint : vec3f,
  @location(4) ts : vec2f,
};

fn rotate_about(v: vec3f, axis: vec3f, a: f32) -> vec3f {
  return v * cos(a) + cross(axis, v) * sin(a) + axis * dot(axis, v) * (1.0 - cos(a));
}

struct LeafPose {
  centre : vec3f,
  across : vec3f, // half the leaf's width
  along  : vec3f, // half its length
  nrm    : vec3f,
  out    : f32,   // LeafSite.out
};

fn leaf_pose(ii: u32) -> LeafPose {
  let td = trees[ii / max(U.march.z, 1u)];
  let site = leaf_site(ii);
  // Flutter: each leaf swings about its own axis at its own rate, harder in
  // stronger local wind, and is pushed a little downwind.
  let w = wind_at(site.centre);
  let speed = length(w);
  let h2 = hash3(ii, 40u);
  let rate = 6.0 + 6.0 * h2.x;
  let amp = 0.18 + 0.55 * min(speed, 3.0);
  let swing = sin(U.time * rate + h2.y * 6.2832) * amp + sin(U.time * rate * 2.3 + h2.z * 6.2832) * amp * 0.35;
  var l : LeafPose;
  l.centre = site.centre + vec3f(w.x, 0.0, w.z) * 0.035 * (1.0 + sin(U.time * rate * 0.5 + h2.z * 6.0));
  l.nrm = normalize(site.dir + (hash3(ii, 50u) - 0.5) * 1.4);
  let axis = normalize(cross(l.nrm, vec3f(0.0, 1.0, 0.0)) + vec3f(1.0e-4, 0.0, 0.0));
  l.nrm = rotate_about(l.nrm, axis, swing);
  let size = (0.07 + 0.05 * h2.z) * clamp(td.c.y * 1.1, 0.6, 1.2) * td.a.w / 1.1;
  l.across = axis * size;
  l.along = cross(l.nrm, axis) * size * 1.5;
  l.out = site.out;
  return l;
}

@vertex
fn vs_leaves(@builtin(vertex_index) vi: u32, @builtin(instance_index) slot: u32) -> LeafOut {
  let ii = visible[list_leaves() + slot];
  let l = leaf_pose(ii);
  let q = quad_corner(vi);
  let p = l.centre + l.across * q.x + l.along * q.y;
  var o : LeafOut;
  o.uv = q;
  o.world = p;
  o.nrm = l.nrm;
  let hero = select(0.0, 0.06, ii / max(U.march.z, 1u) + 1u == U.march.y);
  let k = hash01(ii, 60u);
  o.tint = mix(vec3f(0.05, 0.13, 0.03), vec3f(0.11, 0.21, 0.04), k) + vec3f(0.0, hero, 0.0);
  // Outer leaves see more sky.
  o.ts = sun_through_mist(p) * vec2f(1.0, 0.55 + 0.45 * smoothstep(0.4, 1.0, l.out));
  o.pos = U.view_proj * vec4f(p, 1.0);
  return o;
}

// Every leaf, in view or not, as a kite of about its area.
@vertex
fn vs_shadow_leaves(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> @builtin(position) vec4f {
  let l = leaf_pose(ii);
  var kite = array<vec2f, 6>(vec2f(0.0, -1.1), vec2f(1.0, -0.1), vec2f(0.0, 1.1), vec2f(0.0, -1.1), vec2f(0.0, 1.1), vec2f(-1.0, -0.1));
  let q = kite[vi];
  return sun_clip(l.centre + l.across * q.x + l.along * q.y);
}

// Share of the sunlight on a crown that reaches the leaves in its shade.
const LEAF_GLOW : vec3f = vec3f(0.07, 0.12, 0.03);

struct LeafFrag {
  @location(0) color : vec4f,
  @builtin(sample_mask) mask : u32,
};

@fragment
fn fs_leaves(in: LeafOut, @builtin(front_facing) front: bool) -> LeafFrag {
  let u = in.uv;
  let dx = dpdx(u);
  let dy = dpdy(u);
  var o : LeafFrag;
  // Which samples lie on the leaf (with one sample, its centre).
  o.mask = select(0u, 1u, on_leaf(u));
  if (has(F_MSAA)) {
    var at = SAMPLE_AT;
    o.mask = 0u;
    for (var k = 0u; k < 4u; k++) {
      if (on_leaf(u + dx * at[k].x + dy * at[k].y)) { o.mask |= 1u << k; }
    }
  }
  if (o.mask == 0u) { discard; }
  var n = normalize(in.nrm);
  if (!front) { n = -n; }
  let ndl = dot(n, U.sun_dir);
  // Past its own thickness and its nearest neighbours', which let light through.
  let open = shadow_filtered(in.world + U.sun_dir * 0.06, 1.0);
  // Sun through the leaf (back-lit leaves glow yellow-green).
  let through = max(-ndl, 0.0) * vec3f(0.55, 0.75, 0.18);
  let direct = (max(ndl, 0.0) + through * 2.2) * open;
  // What the leaves in its way let past arrives green and from all round.
  let lit = U.sun_color * in.ts.x * in.tint * (direct + (1.0 - open) * LEAF_GLOW);
  let vein = 0.9 + 0.1 * smoothstep(0.0, 0.08, abs(u.x));
  let col = (lit + in.tint * sky_ambient(n) * in.ts.y) * vein;
  let to_eye = U.cam_pos - in.world;
  o.color = surface_out(col, length(to_eye), -normalize(to_eye), in.pos.xy);
  return o;
}

// --- Grass blades -----------------------------------------------------------------
// The blades the cull pass found in view (sites: yard_foliage.wgsl). Each leans
// by the lawn state under it plus its own flutter.

struct BladeOut {
  @builtin(position) pos : vec4f,
  @location(0) color : vec3f,
  @location(1) world : vec3f,
};

// A strip of 3 segments × (L, R) + tip.
@vertex
fn vs_grass(@builtin(vertex_index) vi: u32, @builtin(instance_index) slot: u32) -> BladeOut {
  let t = select(f32(vi / 2u) / 3.0, 1.0, vi == 6u);
  return blade_vertex(visible[slot], t, select(-1.0, 1.0, (vi % 2u) == 1u) * (1.0 - t * 0.85));
}

// A triangle, where the curve would not show (yard_cull.wgsl).
@vertex
fn vs_grass_far(@builtin(vertex_index) vi: u32, @builtin(instance_index) slot: u32) -> BladeOut {
  return blade_vertex(visible[far_blade_slot(slot)], select(0.0, 1.0, vi == 2u), select(-1.0, 1.0, vi == 1u));
}

// The point at `t` of the blade's height and `s` half widths across it.
fn blade_vertex(ii: u32, t: f32, s: f32) -> BladeOut {
  let site = blade_site(ii);
  let cell = site.cell;
  let base_xz = site.xz;
  let gy = ground_at(base_xz);
  let base = vec3f(base_xz.x, gy, base_xz.y);
  let height = blade_height(site);
  // A blade thinner than U.lod.z pixels is drawn that wide, and as much closer
  // to the lawn's own colour (below): the average a pixel would see, where a
  // sliver would hit or miss its samples.
  let true_width = (0.011 + 0.009 * cell_hash(cell, 5u)) / sqrt(site.density);
  let width = max(true_width, U.lod.z * max((U.view_proj * vec4f(base, 1.0)).w, 0.0) / U.lod.x);
  let phase = cell_hash(cell, 6u) * 6.2832;
  var bend = blade_bend(site);
  let flutter = (0.04 + 0.12 * min(length(bend), 1.0)) * sin(U.time * (4.5 + 3.0 * cell_hash(cell, 8u)) + phase);
  let bl = length(bend);
  let across_wind = select(vec2f(cos(phase), sin(phase)), vec2f(-bend.y, bend.x) / max(bl, 1.0e-4), bl > 0.02);
  bend += across_wind * flutter * 0.4 + vec2f(cos(phase), sin(phase)) * 0.06;
  let lean_len = min(length(bend), BLADE_LEAN);
  bend = bend / max(length(bend), 1.0e-4) * lean_len;

  // Blade plane: a random facing, turned partly toward the eye.
  let to_cam = normalize(U.cam_pos.xz - base_xz + vec2f(1.0e-4, 0.0));
  let rnd = vec2f(cos(phase * 1.7), sin(phase * 1.7));
  let facing = normalize(mix(rnd, to_cam, 0.45) + vec2f(1.0e-4, 0.0));
  let across = vec2f(-facing.y, facing.x);

  let lean = bend * t * t * height;
  let y = height * t * (1.0 - 0.32 * lean_len * lean_len * t * t / (1.0 + lean_len * lean_len));
  let w = select(width, 0.0, t >= 1.0);
  let p = base + vec3f(lean.x + across.x * s * w * 0.5, y, lean.y + across.y * s * w * 0.5);
  var o : BladeOut;
  o.world = p;
  o.pos = U.view_proj * vec4f(p, 1.0);

  // Per-vertex light: dark base to pale tip, softened normal, sun through the blade.
  let wet = clamp(wet_at(base_xz), 0.0, 1.0);
  let tone = cell_hash(cell, 9u);
  let albedo = mix(U.ground_color * 0.55, U.ground_color * mix(vec3f(1.5, 1.6, 0.9), vec3f(1.9, 1.7, 0.8), tone), t)
    * mix(1.0, 0.6, wet);
  var nrm = normalize(vec3f(facing.x, 0.0, facing.y) * 0.45 + vec3f(0.0, 1.0, 0.0) - vec3f(lean.x, 0.0, lean.y) * 0.5);
  let ts = sun_through_mist(vec3f(p.x, max(p.y, gy + 0.12), p.z))
    * vec2f(shadow_filtered(vec3f(p.x, p.y + 0.02, p.z) + U.sun_dir * 0.03, 1.0), 1.0);
  let ndl = dot(nrm, U.sun_dir);
  let through = max(-dot(vec3f(facing.x, 0.0, facing.y), U.sun_dir), 0.0) * 0.35;
  let occl = 0.35 + 0.65 * t;
  o.color = albedo * (U.sun_color * (max(ndl, 0.0) + through) * ts.x + sky_ambient(nrm) * ts.y) * occl;
  let own = true_width / width;
  if (own < 1.0) {
    let lawn = lawn_albedo(base_xz, 0.1) * mix(1.0, 0.45, wet) * (1.0 + 0.45 * min(length(lawn_bend(base_xz)), 1.0));
    o.color = mix(shade_lambert(lawn, ground_normal(base_xz), ts), o.color, own);
  }
  return o;
}

@fragment
fn fs_grass(in: BladeOut) -> @location(0) vec4f {
  let to_eye = U.cam_pos - in.world;
  return surface_out(in.color, length(to_eye), -normalize(to_eye), in.pos.xy);
}

// --- Resolve ----------------------------------------------------------------------
// One sample per pixel from the four of the opaque pass. Colours are averaged
// as the tonemapper will show them (weights 1 / (1 + exposed brightness),
// Karis 2013): plain radiance would let one bright sample of the sky or a
// sunlit wall decide the pixel, and leave its edge jagged. The depth is the
// nearest sample's, as the mist march takes its block's: mist and drops stay
// behind an edge they are behind of.

struct ResolveFrag {
  @location(0) color : vec4f,
  @builtin(frag_depth) depth : f32,
};

@fragment
fn fs_resolve(in: FullOut) -> ResolveFrag {
  let px = vec2i(in.pos.xy);
  var sum = vec3f(0.0);
  var wsum = 0.0;
  var depth = 1.0;
  for (var k = 0; k < 4; k++) {
    let c = textureLoad(color_ms, px, k).rgb;
    let w = 1.0 / (1.0 + U.exposure * max(c.r, max(c.g, c.b)));
    sum += c * w;
    wsum += w;
    depth = min(depth, textureLoad(depth_ms, px, k));
  }
  var o : ResolveFrag;
  o.color = vec4f(sum / wsum, 1.0);
  o.depth = depth;
  return o;
}

// --- Composite: mist over the scene -------------------------------------------------
// Depth-aware upsample of the half-res accumulated mist: of the four half-res
// texels around this pixel, weight each by bilinear distance and by how well
// its scene distance matches this pixel's, so mist does not bleed across a
// silhouette. Output (radiance, transmittance) blends as dst·T + radiance.

@fragment
fn fs_composite(in: FullOut) -> @location(0) vec4f {
  if (!has(F_VOLUME)) { discard; }
  let px = vec2i(in.pos.xy);
  let d = textureLoad(depth_tex, px, 0);
  let t_full = depth_distance(in.ndc, d);
  let half = vec2i(U.screen.zw);
  let hp = in.pos.xy * 0.5 - 0.5;
  let i0 = vec2i(floor(hp));
  let f = hp - vec2f(i0);
  var sum = vec4f(0.0);
  var wsum = 0.0;
  for (var k = 0u; k < 4u; k++) {
    let o = vec2i(i32(k & 1u), i32(k >> 1u));
    let q = clamp(i0 + o, vec2i(0), half - 1);
    let wb = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
    let t_half = textureLoad(march_b, q, 0).x;
    let wd = 1.0 / (1.0e-3 + abs(t_half - t_full) / max(t_full, 0.5));
    let w = (wb + 1.0e-3) * wd;
    sum += textureLoad(history_tex, q, 0) * w;
    wsum += w;
  }
  return sum / max(wsum, 1.0e-6);
}

// --- Drops ------------------------------------------------------------------------

struct DropOut {
  @builtin(position) pos : vec4f,
  @location(0) uv : vec2f,
  @location(1) @interpolate(flat, either) light : vec3f,
};

@vertex
fn vs_drops(@builtin(vertex_index) vi: u32, @builtin(instance_index) slot: u32) -> DropOut {
  let d = drops[visible[list_drops() + slot]];
  let c = U.view_proj * vec4f(d.pos, 1.0);
  var o : DropOut;
  let q = quad_corner(vi);
  // A drop is far below a pixel: draw a pixel-sized glint, slightly larger for big drops.
  let px = 0.8 + clamp(d.radius / 4.0e-4, 0.0, 1.4);
  o.pos = vec4f(c.xy + q * px / U.screen.xy * 2.0 * c.w, c.z, c.w);
  o.uv = q;
  let ts = sun_at(d.pos);
  let cos_t = dot(normalize(d.pos - U.cam_pos), U.sun_dir);
  o.light = PI * U.sun_color * droplet_phase(cos_t) * ts.x * 0.35 + sky_average() * ts.y * 0.5;
  return o;
}

@fragment
fn fs_drops(in: DropOut) -> @location(0) vec4f {
  let r = length(in.uv);
  if (r > 1.0) { discard; }
  let a = 0.4 * (1.0 - r * r);
  return vec4f(in.light * a, a);
}

// --- Tracer streaks ---------------------------------------------------------------

struct TracerOut {
  @builtin(position) pos : vec4f,
  @location(0) color : vec4f,
  @location(1) across : f32,
};

fn speed_ramp(t: f32) -> vec3f {
  // Lit streaks: viridis lifted off black in the colour-vision-safe palette.
  if (has(F_CVD)) { return mix(vec3f(0.12), vec3f(1.0), pal_viridis(t)); }
  let c0 = vec3f(0.20, 0.45, 1.00);
  let c1 = vec3f(0.30, 0.95, 0.85);
  let c2 = vec3f(1.00, 0.80, 0.30);
  if (t < 0.5) { return mix(c0, c1, t * 2.0); }
  return mix(c1, c2, (t - 0.5) * 2.0);
}

@vertex
fn vs_tracers(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> TracerOut {
  var o : TracerOut;
  o.pos = HIDDEN;
  o.color = vec4f(0.0);
  o.across = 0.0;
  if (ii >= U.counts.z || !has(F_TRACERS)) { return o; }
  let p = particles[ii];
  if (p.life <= 0.0) { return o; }
  let speed = length(p.vel);
  let head = p.pos;
  // The path over the last `streak` seconds, at most 1 m long (the jet near the nozzle is fast).
  let tail = p.pos - p.vel * min(U.wind_vis.w, 1.0 / max(speed, 1.0e-3));
  let ch = U.view_proj * vec4f(head, 1.0);
  let ct = U.view_proj * vec4f(tail, 1.0);
  if (ch.w <= 0.05 || ct.w <= 0.05) { return o; }
  let sh = ch.xy / ch.w;
  let st = ct.xy / ct.w;
  let dir_px = (sh - st) * U.screen.xy;
  let len_px = length(dir_px);
  let along = select(vec2f(1.0, 0.0), dir_px / len_px, len_px > 1.0e-3);
  let perp = vec2f(-along.y, along.x) / U.screen.xy * 2.0;
  let q = quad_corner(vi);
  let at_head = q.y > 0.0;
  let c = select(ct, ch, at_head);
  let width_px = 1.8;
  o.pos = vec4f(c.xy + perp * q.x * width_px * 0.5 * c.w, c.z, c.w);
  o.across = q.x;
  let fade = smoothstep(0.0, 0.5, p.age) * (1.0 - smoothstep(0.75, 1.0, p.age / p.life));
  // A gentle outflow (0.2–0.5 m/s) must read: full strength from 0.45 m/s.
  let a = U.wind_vis.x * smoothstep(0.03, 0.45, speed) * fade * select(0.25, 1.0, at_head);
  o.color = vec4f(speed_ramp(clamp(speed / 2.5, 0.0, 1.0)) * 2.0, a);
  return o;
}

@fragment
fn fs_tracers(in: TracerOut) -> @location(0) vec4f {
  let a = in.color.a * (1.0 - in.across * in.across);
  return vec4f(in.color.rgb * a, a * 0.5);
}

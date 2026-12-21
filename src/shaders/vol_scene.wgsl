// vol_scene.wgsl — the yard's surfaces, drawn into the HDR target (rgba16float
// + depth32float). Consumer: src/volume/scene.ts; shared parts yard_common.wgsl
// (uniform, light, sky) and yard_bind.wgsl (bindings, field lookups).
//
// Opaque pass: sky, ground (wetness, sun shadow from the transmittance volume,
// the lawn's bend), the glTF meshes (one indexed draw; trunks sway with their
// tree), crown cores and emitter markers, leaves (flutter with the local wind,
// translucent against the sun), grass blades (GPU generated around the view,
// bent by the lawn's spring–damper state).
// Composite pass (depth read-only): the half-res mist upsampled depth-aware
// onto the scene, then lit drops and tracer streaks.
//
// Lighting: radiance = albedo × (sun_color · n·l · T_sun + sky · T_sky), see
// yard_common.wgsl; T_sun, T_sky from sun_tex (sun_at), which already holds the
// houses', the crowns' and the mist's shadow.

const CROWN_BLOBS : u32 = 6u;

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

fn quad_corner(vi: u32) -> vec2f {
  var q = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
                          vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0));
  return q[vi];
}

const HIDDEN : vec4f = vec4f(2.0, 2.0, 2.0, 1.0);

// --- Sky --------------------------------------------------------------------------

@vertex
fn vs_full(@builtin(vertex_index) vi: u32) -> FullOut { return full_triangle(vi); }

@fragment
fn fs_sky(in: FullOut) -> @location(0) vec4f {
  let d = ray_dir(in.ndc);
  return vec4f(apply_fog(sky_radiance(d, true), 0.0, d), 1.0);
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

// Bend of the lawn at (x, z): bilinear in the 2·nx × 2·nz spring–damper grid,
// fading to still air outside the yard (uses grass_state, U).
fn lawn_bend(xz: vec2f) -> vec2f {
  let gd = vec2i(U.n.xz * 2u);
  let g = clamp(xz / U.domain.xz * vec2f(gd) - 0.5, vec2f(0.0), vec2f(gd - 1) - 1.0e-3);
  let i0 = vec2i(floor(g));
  let f = g - vec2f(i0);
  let i1 = min(i0 + 1, gd - 1);
  let s00 = grass_state[i0.y * gd.x + i0.x].xy;
  let s10 = grass_state[i0.y * gd.x + i1.x].xy;
  let s01 = grass_state[i1.y * gd.x + i0.x].xy;
  let s11 = grass_state[i1.y * gd.x + i1.x].xy;
  let b = mix(mix(s00, s10, f.x), mix(s01, s11, f.x), f.y);
  let outside = length(max(max(-xz, xz - U.domain.xz), vec2f(0.0)));
  return b * exp(-outside / 1.5);
}

fn cell_hash(c: vec2i, k: u32) -> f32 {
  return f32(pcg((bitcast<u32>(c.x) * 73856093u) ^ (bitcast<u32>(c.y) * 19349663u) ^ (k * 83492791u))) / 4294967296.0;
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

fn lawn_albedo(xz: vec2f) -> vec3f {
  let n = 0.55 * value_noise(xz * 0.35, 1u) + 0.3 * value_noise(xz * 1.7, 2u) + 0.15 * value_noise(xz * 7.0, 3u);
  var a = U.ground_color * (0.75 + 0.5 * n);
  // Dry patches and mown stripes inside the yard; a paler meadow beyond it.
  a = mix(a, a * vec3f(1.35, 1.2, 0.7), smoothstep(0.62, 0.8, value_noise(xz * 0.12, 4u)) * 0.6);
  let inside = all(xz >= vec2f(0.0)) && all(xz <= U.domain.xz);
  if (inside) {
    a *= 0.94 + 0.06 * step(0.5, fract(xz.x / 1.6));
  } else {
    a = mix(a, a * vec3f(1.3, 1.2, 0.75), 0.5);
  }
  return a;
}

@fragment
fn fs_ground(in: GroundOut) -> @location(0) vec4f {
  let p = in.world;
  let xz = p.xz;
  let to_eye = U.cam_pos - p;
  let dist = length(to_eye);
  let v = to_eye / dist;
  let n = ground_normal(xz);
  let wet = clamp(wet_at(xz), 0.0, 1.0);
  var albedo = lawn_albedo(xz) * mix(1.0, 0.45, wet);
  // Wind on the lawn at a distance: bent grass shows its paler underside.
  let bend = lawn_bend(xz);
  albedo *= 1.0 + 0.45 * min(length(bend), 1.0);
  let ts = sun_at(p + vec3f(0.0, 0.12, 0.0));
  var col = shade_lambert(albedo, n, ts);
  // Wet grass: a sky reflection and a sun glint.
  let r = reflect(-v, n);
  let fres = 0.02 + 0.98 * pow(1.0 - max(dot(n, v), 0.0), 5.0);
  col += wet * (fres * sky_radiance(r, false) * ts.y * 0.6 + sun_specular(n, v, 0.25, 0.02, ts));
  return vec4f(apply_fog(col, dist, -v), 1.0);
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

@vertex
fn vs_mesh(in: MeshIn) -> MeshOut {
  let b = mesh_rows[in.row * 2u + 1u];
  var p = in.pos;
  if (b.x >= 0.0) {
    // Vertices between heights `from` and `to` follow the tree: the trunk's
    // sway at the bottom of the band, the crown's at the top.
    let ti = u32(b.x);
    let w = clamp((p.y - b.y) / max(b.z - b.y, 1.0e-3), 0.0, 1.0);
    let s = mix(tree_sway(ti, false), tree_sway(ti, true), w) * w;
    p += vec3f(s.x, 0.0, s.y);
  }
  var o : MeshOut;
  o.world = p;
  o.nrm = in.nrm;
  o.row = in.row;
  o.pos = U.view_proj * vec4f(p, 1.0);
  return o;
}

@fragment
fn fs_mesh(in: MeshOut, @builtin(front_facing) front: bool) -> @location(0) vec4f {
  let a = mesh_rows[in.row * 2u];
  let b = mesh_rows[in.row * 2u + 1u];
  let kind = u32(b.w);
  let p = in.world;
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
    let f = fract(p.y / 0.2);
    albedo *= 0.78 + 0.22 * smoothstep(0.0, 0.18, f);
  } else if (kind == 2u) {
    // Shingle courses up the slope, tabs offset per course.
    let course = floor(p.y / 0.11);
    let along = p.z + 0.5 * p.x;
    let tab = cell_hash(vec2i(i32(course), i32(floor(along / 0.3 + course * 0.5))), 7u);
    albedo *= (0.75 + 0.5 * tab) * (0.8 + 0.2 * smoothstep(0.0, 0.25, fract(p.y / 0.11)));
  } else if (kind == 3u) {
    let along = select(p.x, p.z, abs(n.x) > abs(n.z));
    let f = fract(along / 0.14);
    albedo *= (0.65 + 0.35 * smoothstep(0.0, 0.06, f) * smoothstep(1.0, 0.94, f))
      * (0.85 + 0.3 * cell_hash(vec2i(i32(floor(along / 0.14)), 0), 9u));
  } else if (kind == 4u) {
    let ang = atan2(n.z, n.x);
    albedo *= 0.65 + 0.6 * value_noise(vec2f(ang * 3.0, p.y * 4.0), 11u);
    rough = 1.0;
  }
  // Sample the shadow volume a sun cell out from the surface (its own voxels are solid).
  let ts = sun_at(p + n * 0.45 + U.sun_dir * 0.15);
  var col = shade_lambert(albedo, n, ts) + sun_specular(n, v, rough, 0.04, ts);
  // Contact darkening where walls meet the ground.
  col *= 0.6 + 0.4 * smoothstep(0.0, 0.6, p.y - ground_at(p.xz));
  return vec4f(apply_fog(col, dist, -v), 1.0);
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
    let td = trees[ti];
    let r = td.a.w;
    let off = (hash3(ii, 10u) - vec3f(0.5, 0.4, 0.5)) * r * 0.9;
    b.center = crown_at(ti) + off;
    b.radius = r * (0.45 + 0.2 * hash01(ii, 13u));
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

struct DepthFrag {
  @location(0) color : vec4f,
  @builtin(frag_depth) depth : f32,
};

@fragment
fn fs_blobs(in: BlobOut) -> DepthFrag {
  let r2 = dot(in.uv, in.uv);
  if (r2 > 1.0) { discard; }
  let m = billboard_basis(in.center);
  let n = m[0] * in.uv.x + m[1] * in.uv.y + m[2] * sqrt(1.0 - r2);
  let p = in.center + n * in.radius;
  let clip = U.view_proj * vec4f(p, 1.0);
  let ts = sun_at(p + n * 0.3);
  var col = shade_lambert(in.color, n, ts) + in.color * in.emissive;
  let dist = length(U.cam_pos - p);
  var o : DepthFrag;
  o.color = vec4f(apply_fog(col, dist, normalize(p - U.cam_pos)), 1.0);
  o.depth = clamp(clip.z / clip.w, 0.0, 1.0);
  return o;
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

@vertex
fn vs_leaves(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> LeafOut {
  var o : LeafOut;
  o.pos = HIDDEN;
  o.uv = vec2f(0.0);
  o.world = vec3f(0.0);
  o.nrm = vec3f(0.0, 1.0, 0.0);
  o.tint = vec3f(0.0);
  o.ts = vec2f(1.0);
  let per = max(U.march.z, 1u);
  let ti = ii / per;
  if (ti >= U.march.y || !has(F_LEAVES)) { return o; }
  let td = trees[ti];
  let r = td.a.w;
  let h = hash3(ii, 30u);
  // Uniform direction, radius biased toward the crown's surface.
  let z = h.x * 2.0 - 1.0;
  let phi = h.y * 2.0 * PI;
  let s = sqrt(max(0.0, 1.0 - z * z));
  let dir = vec3f(s * cos(phi), z, s * sin(phi));
  let rad = r * (0.42 + 0.58 * pow(h.z, 0.3));
  var center = crown_at(ti) + dir * rad * vec3f(1.0, 0.86, 1.0);
  // Flutter: each leaf swings about its own axis at its own rate, harder in
  // stronger local wind, and is pushed a little downwind.
  let w = wind_at(center);
  let speed = length(w);
  let h2 = hash3(ii, 40u);
  let rate = 6.0 + 6.0 * h2.x;
  let amp = 0.18 + 0.55 * min(speed, 3.0);
  let swing = sin(U.time * rate + h2.y * 6.2832) * amp + sin(U.time * rate * 2.3 + h2.z * 6.2832) * amp * 0.35;
  center += vec3f(w.x, 0.0, w.z) * 0.035 * (1.0 + sin(U.time * rate * 0.5 + h2.z * 6.0));
  var nrm = normalize(dir + (hash3(ii, 50u) - 0.5) * 1.4);
  let axis = normalize(cross(nrm, vec3f(0.0, 1.0, 0.0)) + vec3f(1.0e-4, 0.0, 0.0));
  nrm = rotate_about(nrm, axis, swing);
  let tang = axis;
  let bit = cross(nrm, tang);
  let size = (0.07 + 0.05 * h2.z) * clamp(td.c.y * 1.1, 0.6, 1.2) * r / 1.1;
  let q = quad_corner(vi);
  let p = center + tang * q.x * size + bit * q.y * size * 1.5;
  o.uv = q;
  o.world = p;
  o.nrm = nrm;
  let hero = select(0.0, 0.06, ti + 1u == U.march.y);
  let k = hash01(ii, 60u);
  o.tint = mix(vec3f(0.05, 0.13, 0.03), vec3f(0.11, 0.21, 0.04), k) + vec3f(0.0, hero, 0.0);
  // Outer leaves see more sky; the crown's own leaves are in sun_tex.
  o.ts = sun_at(p) * vec2f(1.0, 0.55 + 0.45 * smoothstep(0.4, 1.0, rad / r));
  o.pos = U.view_proj * vec4f(p, 1.0);
  return o;
}

@fragment
fn fs_leaves(in: LeafOut, @builtin(front_facing) front: bool) -> @location(0) vec4f {
  // Leaf blade: an ellipse pointed at the tip.
  let u = in.uv;
  let width = 1.0 - 0.55 * max(u.y, 0.0);
  if (u.x * u.x / (width * width) + u.y * u.y > 1.0) { discard; }
  var n = normalize(in.nrm);
  if (!front) { n = -n; }
  let ndl = dot(n, U.sun_dir);
  // Sun through the leaf (back-lit leaves glow yellow-green).
  let through = max(-ndl, 0.0) * vec3f(0.55, 0.75, 0.18);
  let lit = U.sun_color * (max(ndl, 0.0) * in.tint + through * in.tint * 2.2) * in.ts.x;
  let vein = 0.9 + 0.1 * smoothstep(0.0, 0.08, abs(u.x));
  var col = (lit + in.tint * sky_ambient(n) * in.ts.y) * vein;
  let to_eye = U.cam_pos - in.world;
  return vec4f(apply_fog(col, length(to_eye), -normalize(to_eye)), 1.0);
}

// --- Grass blades -----------------------------------------------------------------
// Generated around U.grass.xy on a world-aligned lattice of spacing U.grass.z
// (so blades do not swim as the patch follows the view), thinned with
// distance; each blade leans by the lawn state under it plus its own flutter.

struct BladeOut {
  @builtin(position) pos : vec4f,
  @location(0) color : vec3f,
  @location(1) world : vec3f,
};

const BLADE_VERTS : u32 = 7u; // strip: 3 segments × (L, R) + tip

@vertex
fn vs_grass(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> BladeOut {
  var o : BladeOut;
  o.pos = HIDDEN;
  o.color = vec3f(0.0);
  o.world = vec3f(0.0);
  if (ii >= U.n_blades || !has(F_GRASS)) { return o; }
  let sp = U.grass.z;
  let radius = U.grass.w;
  let side = u32(ceil(2.0 * radius / sp));
  let cell = vec2i(floor(U.grass.xy / sp)) - vec2i(i32(side / 2u)) + vec2i(i32(ii % side), i32(ii / side));
  let base_xz = (vec2f(cell) + vec2f(cell_hash(cell, 1u), cell_hash(cell, 2u))) * sp;
  if (length(base_xz - U.grass.xy) > radius) { return o; }
  // Fewer, wider blades away from the eye (the patch may sit ahead of it).
  let dist = length(base_xz - U.cam_pos.xz);
  let reach = radius + length(U.cam_pos.xz - U.grass.xy);
  let density = clamp(1.3 - dist / reach * 1.25, 0.1, 1.0);
  if (cell_hash(cell, 3u) > density) { return o; }
  let outside = length(max(max(-base_xz, base_xz - U.domain.xz), vec2f(0.0)));
  if (outside > 6.0) { return o; }
  let gy = ground_at(base_xz);
  let base = vec3f(base_xz.x, gy, base_xz.y);
  if (obstacle_at(vec3f(base_xz.x, gy + 0.5 * U.h.y, base_xz.y)) > 0.3) { return o; }

  let height = (0.14 + 0.26 * cell_hash(cell, 4u)) * (1.0 - 0.3 * clamp(outside / 6.0, 0.0, 1.0));
  let width = (0.011 + 0.009 * cell_hash(cell, 5u)) / sqrt(density);
  let phase = cell_hash(cell, 6u) * 6.2832;
  var bend = lawn_bend(base_xz);
  let stiff = 0.75 + 0.5 * cell_hash(cell, 7u);
  bend /= stiff;
  let flutter = (0.04 + 0.12 * min(length(bend), 1.0)) * sin(U.time * (4.5 + 3.0 * cell_hash(cell, 8u)) + phase);
  let bl = length(bend);
  let across_wind = select(vec2f(cos(phase), sin(phase)), vec2f(-bend.y, bend.x) / max(bl, 1.0e-4), bl > 0.02);
  bend += across_wind * flutter * 0.4 + vec2f(cos(phase), sin(phase)) * 0.06;
  let lean_len = min(length(bend), 1.4);
  bend = bend / max(length(bend), 1.0e-4) * lean_len;

  // Blade plane: a random facing, turned partly toward the eye.
  let to_cam = normalize(U.cam_pos.xz - base_xz + vec2f(1.0e-4, 0.0));
  let rnd = vec2f(cos(phase * 1.7), sin(phase * 1.7));
  let facing = normalize(mix(rnd, to_cam, 0.45) + vec2f(1.0e-4, 0.0));
  let across = vec2f(-facing.y, facing.x);

  let seg = vi / 2u;
  let s = select(-1.0, 1.0, (vi % 2u) == 1u);
  let t = select(f32(seg) / 3.0, 1.0, vi == 6u);
  let lean = bend * t * t * height;
  let y = height * t * (1.0 - 0.32 * lean_len * lean_len * t * t / (1.0 + lean_len * lean_len));
  let w = select(width * (1.0 - t * 0.85), 0.0, vi == 6u);
  let p = base + vec3f(lean.x + across.x * s * w * 0.5, y, lean.y + across.y * s * w * 0.5);
  o.world = p;
  o.pos = U.view_proj * vec4f(p, 1.0);

  // Per-vertex light: dark base to pale tip, softened normal, sun through the blade.
  let wet = clamp(wet_at(base_xz), 0.0, 1.0);
  let tone = cell_hash(cell, 9u);
  let albedo = mix(U.ground_color * 0.55, U.ground_color * mix(vec3f(1.5, 1.6, 0.9), vec3f(1.9, 1.7, 0.8), tone), t)
    * mix(1.0, 0.6, wet);
  var nrm = normalize(vec3f(facing.x, 0.0, facing.y) * 0.45 + vec3f(0.0, 1.0, 0.0) - vec3f(lean.x, 0.0, lean.y) * 0.5);
  let ts = sun_at(vec3f(p.x, max(p.y, gy + 0.12), p.z));
  let ndl = dot(nrm, U.sun_dir);
  let through = max(-dot(vec3f(facing.x, 0.0, facing.y), U.sun_dir), 0.0) * 0.35;
  let occl = 0.35 + 0.65 * t;
  o.color = albedo * (U.sun_color * (max(ndl, 0.0) + through) * ts.x + sky_ambient(nrm) * ts.y) * occl;
  return o;
}

@fragment
fn fs_grass(in: BladeOut) -> @location(0) vec4f {
  let to_eye = U.cam_pos - in.world;
  return vec4f(apply_fog(in.color, length(to_eye), -normalize(to_eye)), 1.0);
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
fn vs_drops(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> DropOut {
  var o : DropOut;
  o.pos = HIDDEN;
  o.uv = vec2f(0.0);
  o.light = vec3f(0.0);
  if (ii >= U.counts.x || !has(F_DROPS)) { return o; }
  let d = drops[ii];
  if (d.mult <= 0.0) { return o; }
  let c = U.view_proj * vec4f(d.pos, 1.0);
  if (c.w <= 0.0) { return o; }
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

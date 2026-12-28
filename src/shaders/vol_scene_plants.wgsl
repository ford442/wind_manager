// vol_scene_plants.wgsl — the yard's crown cores, emitter markers, leaves and
// grass blades (their shadow casters too). Follows vol_scene.wgsl.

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

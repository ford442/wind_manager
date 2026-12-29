// environment_shapes.wgsl — the stylized scene's shapes (clouds, mist, houses,
// foliage) and strokes (blades, trunks, flags). Follows environment.wgsl.

// --- 2b. Shapes: ellipses, rings, rects, triangles, gradient ellipses --------

const K_NONE    : u32 = 0u;
const K_ELLIPSE : u32 = 1u;
const K_RING    : u32 = 2u;
const K_RECT    : u32 = 3u;
const K_TRI     : u32 = 4u;  // origin at base centre, apex at -y
const K_MIST    : u32 = 5u;

struct Shape {
  center : vec2f, // px
  half   : vec2f, // radii / half extents (px); for K_TRI: half base, height
  rot    : f32,
  kind   : u32,
  param  : f32,   // ring width (K_RING) or gradient radius (K_MIST)
  color  : vec4f,
};

fn no_shape() -> Shape {
  return Shape(vec2f(0.0), vec2f(0.0), 0.0, K_NONE, 0.0, vec4f(0.0));
}

fn ellipse(c: vec2f, r: vec2f, rot: f32, col: vec4f) -> Shape {
  return Shape(c, r, rot, K_ELLIPSE, 0.0, col);
}

// Canvas fillRect(x, y, w, h) with top-left origin.
fn rect_tl(x: f32, y: f32, w: f32, h: f32, col: vec4f) -> Shape {
  return Shape(vec2f(x + w * 0.5, y + h * 0.5), vec2f(w * 0.5, h * 0.5), 0.0, K_RECT, 0.0, col);
}

fn cloud_shape(ci: u32, k: u32) -> Shape {
  if (!has(F_CLOUDS)) { return no_shape(); }
  let cd = scene.clouds[ci];
  let wx = cd.x * E.domain_w + state[S_CLOUD + ci];
  let cy = cd.y * E.domain_h;
  let vy = sample_vel(vec2f(wx, cy)).y;
  let p = world_to_px(vec2f(wx, cy));
  let bob = sin(E.sim_time * 0.45 + cd.w) * 2.0 + vy * 1.5;
  let s = cd.z * px_per_m() * 0.028;
  let col = vec4f(226.0 / 255.0, 232.0 / 255.0, 240.0 / 255.0, 0.72);
  switch (k) {
    case 0u: { return ellipse(vec2f(p.x, p.y + bob), vec2f(26.0, 11.0) * s, 0.0, col); }
    case 1u: { return ellipse(vec2f(p.x - 18.0 * s, p.y - 1.0 + bob), vec2f(17.0, 12.0) * s, 0.0, col); }
    case 2u: { return ellipse(vec2f(p.x + 19.0 * s, p.y + 1.0 + bob), vec2f(15.0, 9.5) * s, 0.0, col); }
    default: { return ellipse(vec2f(p.x - 5.0 * s, p.y - 7.0 + bob), vec2f(12.0, 9.0) * s, 0.0, col); }
  }
}

fn mist_shape(i: u32) -> Shape {
  if (!has(F_MIST)) { return no_shape(); }
  let t = (f32(i) + 0.5) / f32(N_MIST);
  let wx = 0.2 + t * (E.domain_w - 0.4);
  let wy = 0.12 + sin(f32(i) * 1.3) * 0.04;
  let vx = sample_vel(vec2f(wx, wy)).x;
  var spray = 0.0;
  for (var e = 0u; e < E.water_count && e < MAX_EMITTERS; e++) {
    let d = distance(vec2f(wx, wy), E.water[e].xy);
    spray = max(spray, max(0.0, 1.0 - d / 3.5) * 0.35);
  }
  let gust = min(1.0, abs(vx) / 1.8) * 0.5;
  let alpha = min(0.42, spray + gust * 0.28);
  if (alpha < 0.06) { return no_shape(); }
  let strip_h = E.canvas_h * 0.14;
  let base_y = E.canvas_h - strip_h * 0.35;
  let px = world_to_px(vec2f(wx, 0.0)).x;
  let wobble = sin(E.sim_time * 1.6 + f32(i) * 0.9) * strip_h * 0.08;
  let drift = vx * px_per_m() * 8.0;
  let r = strip_h * (0.22 + f32(i % 3u) * 0.04);
  return Shape(
    vec2f(px + drift, base_y + wobble), vec2f(r * 1.35, r * 0.55), vx * 0.04,
    K_MIST, r, vec4f(0.0, 0.0, 0.0, alpha),
  );
}

// Spray-wetted walls darken from the struck side inwards.
fn wet_face(id: u32, face: u32, body: vec4f) -> Shape {
  let wv = face_wet(id, face);
  if (wv < 0.01) { return no_shape(); }
  let band = body.z * (0.18 + 0.22 * wv);
  let x = select(body.x + body.z * 0.5 - band, body.x - body.z * 0.5, face == 0u);
  return rect_tl(x, body.y - body.w, band, body.w, vec4f(rgb(0x0b1626u), 0.62 * wv));
}

// Walls, fences and blocks: the body box, a lighter coping, wet faces.
fn box_shape(id: u32, kind: u32, k: u32) -> Shape {
  if (!has(F_HOUSES)) { return no_shape(); }
  let bp = body_px(id);
  let left = bp.x - bp.z * 0.5;
  let top = bp.y - bp.w;
  var body = rgb(0x57534eu);
  var cap = rgb(0x8a8580u);
  if (kind == KIND_FENCE) {
    body = rgb(0x5b4024u);
    cap = rgb(0x7c5a35u);
  } else if (kind == KIND_BLOCK) {
    body = rgb(0x3f4a5au);
    cap = rgb(0x66758au);
  }
  switch (k) {
    case 0u: { return rect_tl(left, top, bp.z, bp.w, vec4f(body, 1.0)); }
    case 1u: { return rect_tl(left, top, bp.z, min(3.0, bp.w), vec4f(cap, 1.0)); }
    case 10u, 11u: { return wet_face(id, k - 10u, bp); }
    default: { return no_shape(); }
  }
}

fn house_shape(hi: u32, k: u32) -> Shape {
  if (!has(F_HOUSES)) { return no_shape(); }
  let hp = body_px(hi);
  let roof = scene.solids[hi].b;
  let hx = hp.x;
  let gy = hp.y;
  let w = hp.z;
  let h = hp.w;
  let chimney = roof.w > 0.5;
  let win_w = w * 0.11;
  let win_h = h * 0.14;
  let chim_x = hx + w * 0.22;
  let chim_base = gy - h - h * 0.42;
  switch (k) {
    case 0u: { return rect_tl(hx - w * 0.5, gy - h, w, h, vec4f(rgb(0x334155u), 1.0)); }
    case 1u: {
      // Same triangle the mask steps through (solids.ts `inRoof`).
      return Shape(vec2f(hx, gy - h), vec2f(roof.y, roof.z) * px_per_m(), 0.0, K_TRI, 0.0, vec4f(rgb(0x1e2937u), 1.0));
    }
    case 2u: { return rect_tl(hx - w * 0.28, gy - h * 0.68, win_w, win_h, vec4f(rgb(0x64748bu), 1.0)); }
    case 3u: { return rect_tl(hx + w * 0.12, gy - h * 0.68, win_w, win_h, vec4f(rgb(0x64748bu), 1.0)); }
    case 4u: {
      if (w <= 55.0) { return no_shape(); }
      return rect_tl(hx - w * 0.28, gy - h * 0.42, win_w, win_h, vec4f(rgb(0x64748bu), 1.0));
    }
    case 5u: { return rect_tl(hx - w * 0.06, gy - h * 0.22, w * 0.12, h * 0.22, vec4f(rgb(0x1e2937u), 1.0)); }
    case 6u: {
      if (!chimney) { return no_shape(); }
      return rect_tl(chim_x, chim_base - h * 0.18, w * 0.08, h * 0.18, vec4f(rgb(0x475569u), 1.0));
    }
    case 10u, 11u: { return wet_face(hi, k - 10u, hp); }
    default: {
      if (!chimney) { return no_shape(); }
      let i = k - 7u;
      let t = f32(i) * 0.5;
      let smoke_drift = state[S_OBJ + hi * 2u] * 0.35 + house_vx(hi) * px_per_m() * 0.2;
      let sy = chim_base - h * (0.22 + t * 0.2);
      let sx = chim_x + w * 0.04 + smoke_drift * (0.4 + t * 0.5);
      let wobble = sin(E.sim_time * 2.2 + f32(hi) * 1.7 + f32(i)) * 3.0;
      return Shape(
        vec2f(sx + wobble, sy), vec2f(4.0 + t * 3.0, 3.0 + t * 2.0), 0.0, K_RING, 1.2,
        vec4f(203.0 / 255.0, 213.0 / 255.0, 225.0 / 255.0, 0.55),
      );
    }
  }
}

struct TreePx {
  ground : vec2f,
  h_px   : f32,
  trunk  : f32,
  foliage: f32,
};

fn tree_px(id: u32) -> TreePx {
  let td = scene.solids[id];
  var o : TreePx;
  // Rooted on the trunk's rasterized column (snapped to the sim grid).
  o.ground = world_to_px(vec2f(td.b.x, td.c.x));
  o.h_px = (td.c.y / E.domain_h) * E.canvas_h;
  o.trunk = state[S_OBJ + id * 2u];
  o.foliage = state[S_OBJ + id * 2u + 1u];
  return o;
}

fn tree_shape(id: u32, k: u32) -> Shape {
  if (!has(F_TREES)) { return no_shape(); }
  let td = scene.solids[id];
  let depth = td.c.z;
  let phase = td.c.w;
  let tp = tree_px(id);
  var base = vec4f(rgb(0x15803du), 1.0);
  if (depth > 0.85) { base = vec4f(rgb(0x166534u), 1.0); }
  let layers = u32(td.e.y);

  if (k == TREE_PRIMS - 1u) {
    let top_sway = tp.foliage * 1.18;
    return ellipse(
      vec2f(tp.ground.x + top_sway * 0.55, tp.ground.y - tp.h_px - 5.0 * depth),
      vec2f(10.0, 8.0) * depth, top_sway * 0.015, base,
    );
  }
  let i = k / 2u;
  if (i >= layers) { return no_shape(); }
  let t = f32(i) / f32(max(1u, layers - 1u));
  let ly = tp.ground.y - tp.h_px * (0.16 + t * 0.72);
  let layer_sway = tp.trunk * (1.0 - t) * 0.45 + tp.foliage * (0.55 + t * 0.55);
  let lx = tp.ground.x + layer_sway * (0.65 + t * 0.35);
  let r = (14.0 + (tp.h_px / 7.0) * (0.8 + sin(f32(i) + phase) * 0.12) - f32(i) * 1.2) * depth;
  if (k % 2u == 0u) {
    return ellipse(vec2f(lx, ly), vec2f(r * 0.92, r * (0.68 + t * 0.08)), layer_sway * 0.008, base);
  }
  return ellipse(vec2f(lx - r * 0.22, ly - r * 0.18), vec2f(r * 0.42, r * 0.3), 0.0, vec4f(74.0 / 255.0, 222.0 / 255.0, 128.0 / 255.0, 0.16));
}

fn shape_for(id: u32) -> Shape {
  if (id < SH_MIST) { return cloud_shape((id - SH_CLOUD) / 4u, (id - SH_CLOUD) % 4u); }
  if (id < SH_OBJ) { return mist_shape(id - SH_MIST); }
  let obj = (id - SH_OBJ) / OBJ_PRIMS;
  let k = (id - SH_OBJ) % OBJ_PRIMS;
  if (obj >= min(E.solid_count, MAX_SOLIDS)) { return no_shape(); }
  let kind = solid_kind(obj);
  switch (kind) {
    case KIND_HOUSE: { return house_shape(obj, k); }
    case KIND_TREE: {
      if (k >= TREE_PRIMS) { return no_shape(); }
      return tree_shape(obj, k);
    }
    case KIND_WALL, KIND_FENCE, KIND_BLOCK: { return box_shape(obj, kind, k); }
    default: { return no_shape(); }
  }
}

struct ShapeOut {
  @builtin(position) pos : vec4f,
  @location(0) local : vec2f,                       // px, shape frame
  @location(1) @interpolate(flat, either) half : vec2f,
  @location(2) @interpolate(flat, either) kp : vec2f,       // kind, param
  @location(3) @interpolate(flat, either) color : vec4f,
};

@vertex
fn vs_env_shapes(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> ShapeOut {
  let s = shape_for(ii);
  var o : ShapeOut;
  o.half = s.half;
  o.kp = vec2f(f32(s.kind), s.param);
  o.color = s.color;
  if (s.kind == K_NONE) {
    o.pos = vec4f(2.0, 2.0, 0.0, 1.0); // off-screen, zero area
    o.local = vec2f(0.0);
    return o;
  }
  var corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0),
    vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
  );
  let pad = 1.5 + s.param;
  var ext = s.half + vec2f(pad);
  var origin = vec2f(0.0);
  if (s.kind == K_TRI) {
    ext = vec2f(s.half.x, s.half.y * 0.5) + vec2f(pad);
    origin = vec2f(0.0, -s.half.y * 0.5);
  }
  let local = origin + corners[vi] * ext;
  let c = cos(s.rot);
  let sn = sin(s.rot);
  let world = s.center + vec2f(local.x * c - local.y * sn, local.x * sn + local.y * c);
  o.pos = px_to_clip(world);
  o.local = local;
  return o;
}

fn ellipse_sd(p: vec2f, r: vec2f) -> f32 {
  let rr = max(r, vec2f(1.0e-3));
  return (length(p / rr) - 1.0) * min(rr.x, rr.y);
}

@fragment
fn fs_env_shapes(in: ShapeOut) -> @location(0) vec4f {
  let kind = u32(in.kp.x + 0.5);
  let p = in.local;
  let r = in.half;
  var cov = 0.0;
  var col = in.color;
  switch (kind) {
    case K_ELLIPSE: { cov = clamp(0.5 - ellipse_sd(p, r), 0.0, 1.0); }
    case K_RING: { cov = clamp(0.5 - (abs(ellipse_sd(p, r)) - in.kp.y * 0.5), 0.0, 1.0); }
    case K_RECT: {
      let d = abs(p) - r;
      cov = clamp(0.5 - max(d.x, d.y), 0.0, 1.0);
    }
    case K_TRI: {
      let hw = r.x;
      let ht = r.y;
      let d_edge = (abs(p.x) * ht - p.y * hw - hw * ht) / sqrt(ht * ht + hw * hw);
      cov = clamp(0.5 - max(p.y, d_edge), 0.0, 1.0);
    }
    case K_MIST: {
      cov = clamp(0.5 - ellipse_sd(p, r), 0.0, 1.0);
      let g = length(p) / max(in.kp.y, 1.0e-3);
      let a = in.color.a;
      if (g < 0.55) {
        col = mix(vec4f(140.0, 200.0, 230.0, a * 255.0), vec4f(100.0, 170.0, 210.0, a * 0.45 * 255.0), g / 0.55) / 255.0;
      } else {
        col = mix(vec4f(100.0, 170.0, 210.0, a * 0.45 * 255.0), vec4f(80.0, 140.0, 180.0, 0.0), min(1.0, (g - 0.55) / 0.45)) / 255.0;
      }
    }
    default: { }
  }
  let alpha = col.a * cov;
  if (alpha <= 0.0) { discard; }
  return vec4f(col.rgb, alpha);
}

// --- 2c. Strokes: tapered quadratic Bezier ribbons ---------------------------

struct Stroke {
  p0 : vec2f,
  p1 : vec2f, // control point
  p2 : vec2f,
  w0 : f32,   // width at p0 (px)
  w1 : f32,   // width at p2 (px)
  color : vec4f,
};

fn no_stroke() -> Stroke {
  return Stroke(vec2f(0.0), vec2f(0.0), vec2f(0.0), 0.0, 0.0, vec4f(0.0));
}

fn trunk_stroke(sid: u32) -> Stroke {
  if (!has(F_TREES)) { return no_stroke(); }
  let tp = tree_px(sid);
  let top_sway = tp.foliage * 1.18;
  let mid_sway = tp.trunk * 0.72 + tp.foliage * 0.35;
  // Base width is the rasterized trunk column.
  let sd = scene.solids[sid].a;
  let w = max(1.5, (sd.y - sd.x) * px_per_m());
  let wv = 0.5 * (face_wet(sid, 0u) + face_wet(sid, 1u));
  let g = tp.ground;
  return Stroke(
    g,
    vec2f(g.x + mid_sway * 0.38, g.y - tp.h_px * 0.52),
    vec2f(g.x + top_sway * 0.52, g.y - tp.h_px),
    w, w * 0.8, vec4f(mix(rgb(0x3f2a1fu), rgb(0x1c1410u), wv), 1.0),
  );
}

fn flag_stroke(hi: u32) -> Stroke {
  if (!has(F_HOUSES)) { return no_stroke(); }
  if (scene.solids[hi].b.w > 0.5) { return no_stroke(); } // chimney houses have smoke instead
  let hp = body_px(hi);
  let fx = hp.x + hp.z * 0.5 + 4.0;
  let fy = hp.y - hp.w - hp.w * 0.35;
  let fs = state[S_OBJ + hi * 2u];
  return Stroke(
    vec2f(fx, fy),
    vec2f(fx + 12.0 + fs * 0.8, fy - 2.0 + fs * 0.2),
    vec2f(fx + 22.0 + fs * 1.6, fy + 4.0 + fs * 0.6),
    1.5, 1.5, vec4f(rgb(0xe2e8f0u), 1.0),
  );
}

fn blade_stroke(bi: u32) -> Stroke {
  if (!has(F_GRASS) || bi >= E.n_blades || bi >= MAX_BLADES) { return no_stroke(); }
  let b = blade_def(bi);
  let angle = state[S_BLADE + bi];
  let base = world_to_px(vec2f(b.x, ground_h(b.x)));
  let len = b.height * E.canvas_h;
  let bend = sin(angle) * len;
  return Stroke(
    base,
    vec2f(base.x + bend * 0.45, base.y - len * 0.55),
    vec2f(base.x + bend, base.y - len),
    b.thickness, b.thickness * 0.4, vec4f(rgb(0x4ade80u), 1.0),
  );
}

fn stroke_for(id: u32) -> Stroke {
  if (id >= ST_BLADE) { return blade_stroke(id - ST_BLADE); }
  let obj = id - ST_OBJ;
  if (obj >= E.solid_count) { return no_stroke(); }
  switch (solid_kind(obj)) {
    case KIND_HOUSE: { return flag_stroke(obj); }
    case KIND_TREE: { return trunk_stroke(obj); }
    default: { return no_stroke(); }
  }
}

struct StrokeOut {
  @builtin(position) pos : vec4f,
  @location(0) across : f32,                    // px from centreline
  @location(1) half_w : f32,
  @location(2) @interpolate(flat, either) color : vec4f,
};

// Triangle strip: 2 * (STROKE_SEGS + 1) vertices per instance.
@vertex
fn vs_env_strokes(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> StrokeOut {
  let s = stroke_for(ii);
  var o : StrokeOut;
  o.color = s.color;
  if (s.w0 <= 0.0) {
    o.pos = vec4f(2.0, 2.0, 0.0, 1.0);
    o.across = 0.0;
    o.half_w = 0.0;
    return o;
  }
  let t = f32(vi / 2u) / f32(STROKE_SEGS);
  let side = f32(vi % 2u) * 2.0 - 1.0;
  let u = 1.0 - t;
  let pos = u * u * s.p0 + 2.0 * u * t * s.p1 + t * t * s.p2;
  var tan = 2.0 * u * (s.p1 - s.p0) + 2.0 * t * (s.p2 - s.p1);
  if (dot(tan, tan) < 1.0e-8) { tan = vec2f(0.0, -1.0); }
  let n = normalize(vec2f(-tan.y, tan.x));
  let half_w = mix(s.w0, s.w1, t) * 0.5;
  let ext = half_w + 1.0; // 1 px for AA
  o.pos = px_to_clip(pos + n * side * ext);
  o.across = side * ext;
  o.half_w = half_w;
  return o;
}

@fragment
fn fs_env_strokes(in: StrokeOut) -> @location(0) vec4f {
  // Thin strokes (< 1 px) keep their area as reduced alpha, like canvas lines.
  let cov = clamp(in.half_w + 0.5 - abs(in.across), 0.0, 1.0) * min(1.0, in.half_w * 2.0 + 0.25);
  let a = in.color.a * cov;
  if (a <= 0.0) { discard; }
  return vec4f(in.color.rgb, a);
}

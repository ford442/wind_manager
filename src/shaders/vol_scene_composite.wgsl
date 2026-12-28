// vol_scene_composite.wgsl — after the opaque pass: resolve its samples, lay
// the mist over the scene, then drops and tracer streaks. Follows
// vol_scene_plants.wgsl.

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

// yard_mist.wgsl — single scattering through the mist, at half resolution.
// Consumer: src/volume/scene.ts, between the opaque pass and the composite.
//
//   mist_march     one ray per half-res pixel from the eye to the nearest
//                  opaque surface of its 2×2 block, through the yard box:
//                  extinction from mist_tex (drops, humidity haze, dust),
//                  in-scattering of the sun (phase × transmittance from
//                  sun_tex) and the sky; energy-conserving per step
//                  (∫ S e^{−σt} dt over the step, Hillaire 2015). The start is
//                  jittered by blue noise that moves each frame.
//   mist_temporal  reproject last frame's result to this frame (prev_view_proj,
//                  at the mean scattering distance), clamp it to this frame's
//                  3×3 neighbourhood, and blend: the jitter averages out over
//                  ~10 frames, a moving camera or a changing plume does not
//                  smear.

fn thermal_ramp(t: f32) -> vec3f {
  // Same ramp as the slice overlay (render.wgsl).
  let cold = vec3f(0.20, 0.50, 0.98);
  let mid  = vec3f(0.055, 0.07, 0.11);
  let warm = vec3f(0.95, 0.42, 0.13);
  if (t < 0.0) { return mix(mid, cold, -t); }
  return mix(mid, warm, t);
}

// NDC of the centre of half-res texel `h` (the middle of its 2×2 block).
fn half_ndc(h: vec2u) -> vec2f {
  let full = U.screen.xy;
  let c = (vec2f(h) * 2.0 + 1.0) / full;
  return vec2f(c.x * 2.0 - 1.0, 1.0 - c.y * 2.0);
}

const DUST_ALBEDO : vec3f = vec3f(0.62, 0.52, 0.40);

@compute @workgroup_size(8, 8)
fn mist_march(@builtin(global_invocation_id) gid: vec3u) {
  let half = vec2u(U.screen.zw);
  if (any(gid.xy >= half)) { return; }
  let full = vec2u(U.screen.xy);
  // Nearest surface of the 2×2 block: the march never runs into a surface.
  let p0 = min(gid.xy * 2u, full - 1u);
  var d = 1.0;
  for (var k = 0u; k < 4u; k++) {
    let q = min(p0 + vec2u(k & 1u, k >> 1u), full - 1u);
    d = min(d, textureLoad(depth_tex, vec2i(q), 0));
  }
  let ndc = half_ndc(gid.xy);
  let dir = ray_dir(ndc);
  let o = U.cam_pos;
  let t_scene = depth_distance(ndc, d);
  let span = yard_span(o, dir);
  let t0 = span.x;
  let t_end = min(span.y, t_scene);
  var scatter = vec3f(0.0);
  var trans = 1.0;
  var dsum = 0.0;
  var wsum = 0.0;
  if (has(F_VOLUME) && t_end > t0) {
    let steps = U.march.x;
    let dt = max((t_end - t0) / f32(steps), 0.04);
    let jitter = blue_noise(gid.xy, 0u);
    let cos_t = dot(dir, U.sun_dir);
    let ph_drop = droplet_phase(cos_t);
    let ph_haze = hg(cos_t, 0.6);
    let ph_dust = hg(cos_t, 0.7);
    let sun = PI * U.sun_color;
    let sky = sky_average();
    for (var s = 0u; s < steps; s++) {
      let t = t0 + (f32(s) + jitter) * dt;
      if (t >= t_end) { break; }
      let p = o + dir * t;
      let u = uvw(p);
      let m = textureSampleLevel(mist_tex, samp, u, 0.0).xyz;
      var sigma_t = m.x + m.y + m.z;
      var emit = vec3f(0.0);
      if (has(F_THERMAL)) {
        // The first volume's temperature view: cold air reads strongly, the
        // warm plume faintly (an overlay, not light).
        let dev = textureSampleLevel(vel_tex, samp, u, 0.0).w / max(U.contrast, 0.2);
        let a = clamp(select(dev * 0.35, -dev, dev < 0.0), 0.0, 1.0);
        let k = a * a * 1.6;
        emit = thermal_ramp(clamp(dev, -1.0, 1.0)) * 1.5 * k;
        sigma_t += k;
      }
      if (sigma_t < 1.0e-5) { continue; }
      let ts = sun_at(p);
      let dust = m.z * DUST_ALBEDO;
      let in_sun = sun * (m.x * ph_drop + m.y * ph_haze + dust * ph_dust) * ts.x;
      let in_sky = sky * (m.x + m.y + dust) * ts.y;
      let source = in_sun + in_sky + emit;
      let tr = exp(-sigma_t * dt);
      let step_light = trans * source * (1.0 - tr) / sigma_t;
      scatter += step_light;
      let w = luminance(step_light) + 1.0e-6 * (1.0 - tr);
      dsum += w * t;
      wsum += w;
      trans *= tr;
      if (trans < 0.01) { break; }
    }
  }
  let d_avg = select(min(t_scene, max(t0, span.y)), dsum / max(wsum, 1.0e-12), wsum > 1.0e-9);
  textureStore(march_a_out, gid.xy, vec4f(scatter, trans));
  textureStore(march_b_out, gid.xy, vec4f(min(t_scene, 6.0e4), min(d_avg, 6.0e4), 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn mist_temporal(@builtin(global_invocation_id) gid: vec3u) {
  let half = vec2u(U.screen.zw);
  if (any(gid.xy >= half)) { return; }
  let cur = textureLoad(march_a, vec2i(gid.xy), 0);
  if (!has(F_HISTORY)) {
    textureStore(history_out, gid.xy, cur);
    return;
  }
  // Where was this texel's mist last frame?
  let ndc = half_ndc(gid.xy);
  let dist = textureLoad(march_b, vec2i(gid.xy), 0).y;
  let wp = U.cam_pos + ray_dir(ndc) * min(dist, 500.0);
  let clip = U.prev_view_proj * vec4f(wp, 1.0);
  let pn = clip.xy / max(clip.w, 1.0e-5);
  let uv = vec2f(pn.x * 0.5 + 0.5, 0.5 - pn.y * 0.5);
  if (clip.w <= 0.0 || any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) {
    textureStore(history_out, gid.xy, cur);
    return;
  }
  var lo = cur;
  var hi = cur;
  for (var k = 0u; k < 9u; k++) {
    let o = vec2i(i32(k % 3u) - 1, i32(k / 3u) - 1);
    let q = clamp(vec2i(gid.xy) + o, vec2i(0), vec2i(half) - 1);
    let c = textureLoad(march_a, q, 0);
    lo = min(lo, c);
    hi = max(hi, c);
  }
  let hist = clamp(textureSampleLevel(history_tex, samp, uv, 0.0), lo, hi);
  textureStore(history_out, gid.xy, mix(hist, cur, 0.12));
}

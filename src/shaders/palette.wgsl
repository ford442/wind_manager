// Overlay palettes, shared by the slice overlays (render.wgsl) and the yard
// renderer (side view, tracer streaks, thermal tint). Every ramp takes `cb`:
//
//   false  the classic ramps (dark → teal → pale yellow, blue ↔ orange);
//   true   colour-vision-deficiency safe: viridis for speed, a cividis-like
//          blue → grey → yellow for humidity, and a temperature diverging map
//          whose two arms differ in luminance as well as hue (blue stays dark,
//          yellow gets bright), so cold and warm still read apart in
//          deuteranopia, protanopia, tritanopia and greyscale. The emitter kinds
//          use the Okabe–Ito sky blue / orange pair.
//
// Every ramp keeps a dark low end, so the overlays still sit on the dark
// canvas and the drops, arrows and tracers drawn over them stay readable.

// Viridis, as the polynomial fit of matplotlib's table (max error ≈ 0.01).
fn pal_viridis(t: f32) -> vec3f {
  let c0 = vec3f(0.2777273272234177, 0.005407344544966578, 0.3340998053353061);
  let c1 = vec3f(0.1050930431085774, 1.404613529898575, 1.384590162594685);
  let c2 = vec3f(-0.3308618287255563, 0.214847559468213, 0.09509516302823659);
  let c3 = vec3f(-4.634230498983486, -5.799100973351585, -19.33244095627987);
  let c4 = vec3f(6.228269936347081, 14.17993336680509, 56.69055260068105);
  let c5 = vec3f(4.776384997670288, -13.74514537774601, -65.35303263337234);
  let c6 = vec3f(-5.435455855934631, 4.645852612178535, 26.3124352495832);
  let x = clamp(t, 0.0, 1.0);
  return clamp(c0 + x * (c1 + x * (c2 + x * (c3 + x * (c4 + x * (c5 + x * c6))))), vec3f(0.0), vec3f(1.0));
}

// Cividis-like: dark blue → neutral grey → yellow, luminance rising throughout.
fn pal_cividis(t: f32) -> vec3f {
  let c0 = vec3f(0.000, 0.135, 0.304);
  let c1 = vec3f(0.487, 0.482, 0.471);
  let c2 = vec3f(0.995, 0.906, 0.215);
  let x = clamp(t, 0.0, 1.0);
  if (x < 0.5) { return mix(c0, c1, x * 2.0); }
  return mix(c1, c2, (x - 0.5) * 2.0);
}

// |u| / scale in [0, 1].
fn pal_speed(t: f32, cb: bool) -> vec3f {
  // Viridis, faded in from the canvas's dark over the lowest quarter so calm
  // air stays dark (luminance still rises throughout).
  if (cb) { return mix(vec3f(0.045, 0.06, 0.10), pal_viridis(t), smoothstep(0.0, 0.25, t)); }
  let c0 = vec3f(0.045, 0.06, 0.10);
  let c1 = vec3f(0.05, 0.42, 0.52);
  let c2 = vec3f(0.95, 0.92, 0.65);
  if (t < 0.5) { return mix(c0, c1, t * 2.0); }
  return mix(c1, c2, (t - 0.5) * 2.0);
}

// Temperature anomaly in [-1, 1]: cold < 0 < warm, dark at zero.
fn pal_temp(t: f32, cb: bool) -> vec3f {
  let mid = vec3f(0.055, 0.07, 0.11);
  var cold = vec3f(0.20, 0.50, 0.98);
  var warm = vec3f(0.95, 0.42, 0.13);
  if (cb) {
    cold = vec3f(0.17, 0.42, 0.98);
    warm = vec3f(1.00, 0.86, 0.25);
  }
  if (t < 0.0) { return mix(mid, cold, -t); }
  return mix(mid, warm, t);
}

// Relative humidity in [0, 1].
fn pal_rh(t: f32, cb: bool) -> vec3f {
  if (cb) { return pal_cividis(t); }
  let c0 = vec3f(0.05, 0.06, 0.10);
  let c1 = vec3f(0.10, 0.35, 0.45);
  let c2 = vec3f(0.75, 0.95, 1.0);
  if (t < 0.5) { return mix(c0, c1, t * 2.0); }
  return mix(c1, c2, (t - 0.5) * 2.0);
}

// Value v on the colour range [lo, hi] (the range in force, src/scale/):
// sequential ramps take [0, 1]; diverging ones [-1, 1] with 0 at v = 0 and
// each side linear to its limit (lo < 0 < hi). TypeScript twins:
// src/scale/palette.ts (test/scale/palette.test.ts).
fn scale_seq(v: f32, lo: f32, hi: f32) -> f32 {
  return clamp((v - lo) / (hi - lo), 0.0, 1.0);
}

fn scale_div(v: f32, lo: f32, hi: f32) -> f32 {
  return clamp(v / select(hi, -lo, v < 0.0), -1.0, 1.0);
}

// Emitter kind: water (spray) or air (fan).
fn pal_emitter(air: bool, cb: bool) -> vec3f {
  if (cb) { return select(vec3f(0.34, 0.71, 0.91), vec3f(0.90, 0.62, 0.0), air); }
  return select(vec3f(0.22, 0.74, 0.97), vec3f(0.20, 0.82, 0.55), air);
}

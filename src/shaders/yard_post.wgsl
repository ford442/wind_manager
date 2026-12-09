// yard_post.wgsl — from the HDR yard to the canvas. Consumer: src/volume/scene.ts.
//
//   fs_bloom_prefilter  scene → bloom mip 0 (half res): 13-tap downsample with a
//                       soft threshold, so only what is brighter than the sky
//                       (the sun, sunlit spray, wet glints) blooms
//   fs_bloom_down       mip i−1 → mip i, the same 13-tap filter
//   fs_bloom_up         mip i+1 → mip i, 3×3 tent, added (blend one + one)
//   fs_output           exposure, bloom, tonemap (AgX, ACES fit or clamp),
//                       extended-range highlights on an HDR canvas, sRGB encoding,
//                       blue-noise dither on an 8-bit one
//   fs_side             the side view: the z slice of T or speed, as the slice app draws it

@vertex
fn vs_full(@builtin(vertex_index) vi: u32) -> FullOut { return full_triangle(vi); }

fn ndc_uv(ndc: vec2f) -> vec2f { return vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5); }

fn scene_at(uv: vec2f) -> vec3f { return textureSampleLevel(scene_tex, samp, uv, 0.0).rgb; }
fn bloom_at(uv: vec2f) -> vec3f { return textureSampleLevel(bloom_tex, samp, uv, 0.0).rgb; }

// 13-tap downsample (Jimenez 2014): five overlapping 2×2 boxes, the centre one
// weighted 0.5. Two copies, one per source, so each pass binds only its own.
const DOWN_OFFS = array<vec2f, 13>(
  vec2f(-2.0, -2.0), vec2f(0.0, -2.0), vec2f(2.0, -2.0),
  vec2f(-1.0, -1.0), vec2f(1.0, -1.0),
  vec2f(-2.0, 0.0), vec2f(0.0, 0.0), vec2f(2.0, 0.0),
  vec2f(-1.0, 1.0), vec2f(1.0, 1.0),
  vec2f(-2.0, 2.0), vec2f(0.0, 2.0), vec2f(2.0, 2.0),
);
const DOWN_W = array<f32, 13>(
  0.03125, 0.0625, 0.03125,
  0.125, 0.125,
  0.0625, 0.125, 0.0625,
  0.125, 0.125,
  0.03125, 0.0625, 0.03125,
);

fn down13_scene(uv: vec2f) -> vec3f {
  let t = 1.0 / vec2f(textureDimensions(scene_tex));
  var offs = DOWN_OFFS;
  var w = DOWN_W;
  var sum = vec3f(0.0);
  for (var k = 0u; k < 13u; k++) { sum += scene_at(uv + offs[k] * t) * w[k]; }
  return sum;
}

fn down13_bloom(uv: vec2f) -> vec3f {
  let t = 1.0 / vec2f(textureDimensions(bloom_tex));
  var offs = DOWN_OFFS;
  var w = DOWN_W;
  var sum = vec3f(0.0);
  for (var k = 0u; k < 13u; k++) { sum += bloom_at(uv + offs[k] * t) * w[k]; }
  return sum;
}

@fragment
fn fs_bloom_prefilter(in: FullOut) -> @location(0) vec4f {
  let c = min(down13_scene(ndc_uv(in.ndc)), vec3f(6.0e4));
  // Soft knee threshold on the brightest channel (Unity / Karis).
  let thr = U.post.y;
  let knee = thr * 0.5;
  let br = max(c.r, max(c.g, c.b));
  let soft = clamp(br - thr + knee, 0.0, 2.0 * knee);
  let contrib = max(soft * soft / (4.0 * knee + 1.0e-4), br - thr) / max(br, 1.0e-4);
  return vec4f(c * contrib, 1.0);
}

@fragment
fn fs_bloom_down(in: FullOut) -> @location(0) vec4f {
  return vec4f(down13_bloom(ndc_uv(in.ndc)), 1.0);
}

@fragment
fn fs_bloom_up(in: FullOut) -> @location(0) vec4f {
  let uv = ndc_uv(in.ndc);
  let t = 1.0 / vec2f(textureDimensions(bloom_tex));
  var sum = vec3f(0.0);
  for (var k = 0u; k < 9u; k++) {
    let o = vec2f(f32(k % 3u) - 1.0, f32(k / 3u) - 1.0);
    let w = (2.0 - abs(o.x)) * (2.0 - abs(o.y)) / 16.0;
    sum += bloom_at(uv + o * t) * w;
  }
  return vec4f(sum, 1.0);
}

// --- Tonemappers ------------------------------------------------------------------

// AgX (Sobotka), the minimal fit by Wrensch: log2 encoding of an inset
// rendering space, a sigmoid polynomial, then back out. Hue-preserving
// desaturation into white for the sun and the sunlit spray.
fn agx_contrast(x: vec3f) -> vec3f {
  let x2 = x * x;
  let x4 = x2 * x2;
  return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

fn tonemap_agx(c: vec3f) -> vec3f {
  let inset = mat3x3f(
    0.842479062253094, 0.0423282422610123, 0.0423756549057051,
    0.0784335999999992, 0.878468636469772, 0.0784336,
    0.0792237451477643, 0.0791661274605434, 0.879142973793104,
  );
  let outset = mat3x3f(
    1.19687900512017, -0.0528968517574562, -0.0529716355144438,
    -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
    -0.0990297440797205, -0.0989611768448433, 1.15107367264116,
  );
  let min_ev = -12.47393;
  let max_ev = 4.026069;
  var v = inset * max(c, vec3f(0.0));
  v = clamp(log2(max(v, vec3f(1.0e-10))), vec3f(min_ev), vec3f(max_ev));
  v = (v - min_ev) / (max_ev - min_ev);
  v = outset * agx_contrast(v);
  // The curve's output is display-encoded (2.2); linearize for the OETF below.
  return pow(clamp(v, vec3f(0.0), vec3f(1.0)), vec3f(2.2));
}

// ACES RRT + ODT, Hill's fit (sRGB primaries in and out).
fn tonemap_aces(c: vec3f) -> vec3f {
  let to_aces = mat3x3f(0.59719, 0.07600, 0.02840, 0.35458, 0.90834, 0.13383, 0.04823, 0.01566, 0.83777);
  let from_aces = mat3x3f(1.60475, -0.10208, -0.00327, -0.53108, 1.10813, -0.07276, -0.07367, -0.00605, 1.07602);
  let v = to_aces * max(c, vec3f(0.0));
  let a = v * (v + 0.0245786) - 0.000090537;
  let b = v * (0.983729 * v + 0.4329510) + 0.238081;
  return clamp(from_aces * (a / b), vec3f(0.0), vec3f(1.0));
}

fn tonemap(c: vec3f) -> vec3f {
  let op = u32(U.post.z);
  if (op == 0u) { return tonemap_agx(c); }
  if (op == 1u) { return tonemap_aces(c); }
  return clamp(c, vec3f(0.0), vec3f(1.0));
}

@fragment
fn fs_output(in: FullOut) -> @location(0) vec4f {
  let uv = ndc_uv(in.ndc);
  var c = scene_at(uv) + bloom_at(uv) * U.post.x;
  c *= U.exposure;
  var mapped = tonemap(c);
  let headroom = U.post.w;
  if (headroom > 1.0) {
    // HDR canvas: SDR white stays at 1 and what the curve clipped (exposed
    // values over 1: the sun, glints, the spray's forward glow) rises toward
    // the display's headroom.
    let e = max(c - 1.0, vec3f(0.0));
    mapped += (headroom - 1.0) * e / (e + headroom);
    return vec4f(srgb_encode(mapped), 1.0);
  }
  let px = vec2u(in.pos.xy);
  let dither = (blue_noise(px, 3u) - 0.5) / 255.0;
  return vec4f(srgb_encode(mapped) + dither, 1.0);
}

// --- Side view --------------------------------------------------------------------

fn ramp_temp(t: f32) -> vec3f {
  let cold = vec3f(0.20, 0.50, 0.98);
  let mid  = vec3f(0.055, 0.07, 0.11);
  let warm = vec3f(0.95, 0.42, 0.13);
  if (t < 0.0) { return mix(mid, cold, -t); }
  return mix(mid, warm, t);
}

fn ramp_speed(t: f32) -> vec3f {
  let c0 = vec3f(0.045, 0.06, 0.10);
  let c1 = vec3f(0.05, 0.42, 0.52);
  let c2 = vec3f(0.95, 0.92, 0.65);
  if (t < 0.5) { return mix(c0, c1, t * 2.0); }
  return mix(c1, c2, (t - 0.5) * 2.0);
}

// Display-referred colours (already sRGB-encoded), as the slice app draws them.
@fragment
fn fs_side(in: FullOut) -> @location(0) vec4f {
  let r = U.side_rect;
  var uv = (in.pos.xy - r.xy) / r.zw;
  uv.y = 1.0 - uv.y;
  // Letterbox to the domain's x:y aspect.
  let aspect = U.domain.x / U.domain.y;
  let box_aspect = r.z / r.w;
  var u = uv;
  if (box_aspect > aspect) {
    u.x = (uv.x - 0.5) * box_aspect / aspect + 0.5;
  } else {
    u.y = (uv.y - 0.5) * aspect / box_aspect + 0.5;
  }
  if (any(u < vec2f(0.0)) || any(u > vec2f(1.0))) { return vec4f(0.03, 0.04, 0.06, 1.0); }
  let world = vec3f(u.x * U.domain.x, u.y * U.domain.y, U.side.x);
  let f = textureSampleLevel(vel_tex, samp, uvw(world), 0.0);
  var col : vec3f;
  if (U.side.y > 0.5) {
    col = ramp_speed(clamp(length(f.xyz) / 3.0, 0.0, 1.0));
  } else {
    col = ramp_temp(clamp(f.w / 3.0, -1.0, 1.0));
  }
  // Solid cells, cell-exact and hatched, as in the slice app.
  let c = vec3i(floor(world / U.h));
  let cc = clamp(c, vec3i(0), vec3i(U.n) - 1);
  if (textureLoad(aux_tex, cc, 0).y > 0.5) {
    let hatch = step(0.5, fract((world.x + world.y) / (U.h.x * 3.0)));
    col = mix(vec3f(0.16, 0.19, 0.25), vec3f(0.21, 0.25, 0.32), hatch);
  }
  // Thin frame.
  let e = min(min(u.x, 1.0 - u.x) * r.z, min(u.y, 1.0 - u.y) * r.w);
  col = mix(vec3f(0.35, 0.45, 0.55), col, smoothstep(0.0, 1.5, e));
  return vec4f(col, 1.0);
}

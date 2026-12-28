// yard_common.wgsl — the yard renderer's frame uniform and pure helpers (no
// bindings): light, sky, phase functions, hashes. Part of every yard module
// (yard_sim, yard_mist, vol_scene, yard_post; src/shaders/modules.ts).
// Uniform layout: YARD_LAYOUT in src/volume/yardUniform.ts, checked against
// this struct by test/volume/yardUniform.test.ts.
//
// Light units: surfaces reflect albedo × (sun_color · n·l · T_sun + sky · T_sky),
// i.e. sun_color is the sun's irradiance / π, so the volume scatters
// σ_s · phase · π · sun_color from the sun and σ_s · sky from the sky.

// YardU.flags
const F_VOLUME  : u32 = 1u;    // mist volume (splat, resolve, sun volume, march)
const F_DROPS   : u32 = 2u;
const F_GRASS   : u32 = 4u;
const F_LEAVES  : u32 = 8u;
const F_THERMAL : u32 = 16u;   // temperature tint in the march (the first volume's view)
const F_TRACERS : u32 = 32u;
const F_DUST    : u32 = 64u;
const F_SHADOW  : u32 = 128u;  // sun_tex holds this frame's transmittance
const F_HISTORY : u32 = 256u;  // the mist history is valid (else the march starts over)
const F_CVD     : u32 = 512u;  // colour-vision-deficiency-safe palette (palette.wgsl)
const F_TERRAIN : u32 = 1024u; // the ground is terrain (ground_h, yard_bind.wgsl); else flat at y = 0
const F_MSAA    : u32 = 2048u; // the opaque pass has 4 samples per pixel (else 1)
const F_PACKED  : u32 = 4096u; // the opaque pass draws to rg11b10ufloat (surface_out dithers its coarse steps)

struct YardU {
  view_proj      : mat4x4f,
  inv_view_proj  : mat4x4f,
  prev_view_proj : mat4x4f,
  cam_pos        : vec3f,
  time           : f32,
  domain         : vec3f,
  t_amb          : f32,
  h              : vec3f,       // solver cell size (m)
  dt             : f32,         // sim time this frame (s); 0 when paused
  n              : vec3u,       // solver grid
  flags          : u32,
  mist_n         : vec3u,       // mist volume resolution
  frame          : u32,
  sun_dir        : vec3f,       // unit, toward the sun
  exposure       : f32,
  sun_color      : vec3f,       // irradiance / π
  mist_gain      : f32,
  sky_zenith     : vec3f,
  haze_gain      : f32,
  sky_horizon    : vec3f,
  contrast       : f32,         // thermal view: K for full tint
  ground_color   : vec3f,       // lawn albedo
  n_blades       : u32,
  screen         : vec4f,       // HDR target w, h; half-res w, h
  yard_rect      : vec4f,       // canvas px: x, y, w, h of the yard view
  side_rect      : vec4f,       // canvas px: x, y, w, h of the side view
  side           : vec4f,       // slice position (m), field (src/volume/sideSlice.ts), axis (0: z = const, 1: x = const), 0
  counts         : vec4u,       // max drops, emitter count, tracers, dust
  post           : vec4f,       // bloom strength, bloom threshold, tonemapper (0 AgX, 1 ACES, 2 clamp), HDR headroom
  wind_vis       : vec4f,       // tracer gain, dust threshold (m/s), dust cross-section (m²), streak (s)
  march          : vec4u,       // steps, trees, leaves per tree, sun-volume steps
  haze           : vec4f,       // σ0 (1/m), γ, ambient RH, background fog (1/m)
  grass          : vec4f,       // blade patch centre x, z (m), blade spacing (m), patch radius (m)
  sun_view_proj  : mat4x4f,     // world → the shadow map's clip space (src/volume/sunShadow.ts)
  shadow         : vec4f,       // shadow map: texels per side, texel size (m, the larger axis), compare taps, 0
  lod            : vec4f,       // px per metre at 1 m from the eye, curve a blade may lose (px), narrowest blade (px), 0
  emitters       : array<vec4f, MAX_EMITTERS>, // xyz, kind (0 water, 1 air)
  range          : vec4f,       // side view's colour range lo, hi (its field's shader unit), Pa per p unit, ambient T_v (°C-offset K)
};

// Trees (yardScene.ts YardTree): crown centre + radius, dynamics, size.
struct YTree {
  a : vec4f, // crown x, y, z, crown radius
  b : vec4f, // trunkTau, foliageTau, windAmp, phase
  c : vec4f, // height, depth, trunk radius, base height (m: raised onto terrain; 0 on flat ground)
};

const MAX_TREES : u32 = 16u;
const STATE_PER_TREE : u32 = 4u; // trunk sway (x, z), crown sway (x, z), metres

// 3D particles (tracers, dust): 32 bytes.
struct Particle {
  pos  : vec3f,
  age  : f32,
  vel  : vec3f,
  life : f32,   // 0 = dead
};

fn rgb(hex: u32) -> vec3f {
  return vec3f(f32((hex >> 16u) & 255u), f32((hex >> 8u) & 255u), f32(hex & 255u)) / 255.0;
}

fn hash01(i: u32, k: u32) -> f32 {
  return f32(pcg(i * 7u + k + 0x9e3779b9u)) / 4294967296.0;
}

fn hash3(i: u32, k: u32) -> vec3f {
  return vec3f(hash01(i, k), hash01(i, k + 1u), hash01(i, k + 2u));
}

fn luminance(c: vec3f) -> f32 {
  return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

// Henyey–Greenstein phase function (1/sr), cos_t = cos of the scattering angle.
fn hg(cos_t: f32, g: f32) -> f32 {
  let d = max(1.0 + g * g - 2.0 * g * cos_t, 1.0e-4);
  return (1.0 - g * g) / (4.0 * PI * d * sqrt(d));
}

// Scattering by drops much larger than the wavelength (the spray's 40–650 µm):
// a strong diffraction peak forward (the sunlit "glow" of a hose seen toward
// the sun), a weak back lobe, and the primary and secondary rainbows at
// deviations of 42° and 51° from the antisolar point, red outside on the
// primary and inside on the secondary (dispersion as per-channel angles).
fn droplet_phase(cos_t: f32) -> vec3f {
  let base = 0.88 * hg(cos_t, 0.86) + 0.12 * hg(cos_t, -0.25);
  // Scattering angle θ = 180° − deviation from the antisolar point.
  let theta = acos(clamp(cos_t, -1.0, 1.0));
  let dev = PI - theta;
  let primary = vec3f(0.7389, 0.7286, 0.7206);   // 42.34°, 41.75°, 41.29° (R, G, B)
  let secondary = vec3f(0.8814, 0.8981, 0.9128); // 50.5°, 51.46°, 52.3°
  let w1 = 0.009;
  let w2 = 0.012;
  let d1 = (vec3f(dev) - primary) / w1;
  let d2 = (vec3f(dev) - secondary) / w2;
  // Inside the primary bow the sky is brighter (Alexander's band is dark).
  let inside = 0.25 * smoothstep(0.0, -0.08, dev - 0.735) * smoothstep(0.35, 0.55, dev);
  let bows = 0.06 * exp(-d1 * d1) + 0.025 * exp(-d2 * d2);
  return vec3f(base) * (1.0 + inside) + bows;
}

// Sky radiance in direction d: zenith-to-horizon gradient, a Mie glow around
// the sun and the sun's disc (bright enough to bloom). Below the horizon the
// ground bounce colour.
fn sky_radiance(d: vec3f, with_sun: bool) -> vec3f {
  let up = clamp(d.y, -1.0, 1.0);
  let t = pow(clamp(up, 0.0, 1.0), 0.45);
  var col = mix(U.sky_horizon, U.sky_zenith, t);
  let mu = dot(d, U.sun_dir);
  col += U.sun_color * (0.06 * hg(mu, 0.76) + 0.015);
  if (up < 0.0) {
    col = mix(col, U.ground_color * (U.sun_color * max(U.sun_dir.y, 0.0) + U.sky_zenith) * 0.8, smoothstep(0.0, -0.08, up));
  }
  if (with_sun) {
    let disc = smoothstep(0.99996, 0.99999, mu);
    col += U.sun_color * 900.0 * disc;
  }
  return col;
}

// Irradiance-weighted sky light on a surface with normal n (cosine-weighted,
// approximated by the gradient at a direction between n and up).
fn sky_ambient(n: vec3f) -> vec3f {
  let sky = mix(U.sky_horizon, U.sky_zenith, 0.45) + U.sun_color * 0.03;
  let ground = U.ground_color * (U.sun_color * max(U.sun_dir.y, 0.0) * 1.2 + U.sky_zenith * 0.5);
  return mix(ground, sky, 0.5 + 0.5 * n.y);
}

// Average sky radiance seen by a point in the open (isotropic in-scatter).
fn sky_average() -> vec3f {
  return mix(U.sky_horizon, U.sky_zenith, 0.4) + U.sun_color * 0.03;
}

// Aerial perspective of the background haze (opaque surfaces, the sky).
fn apply_fog(col: vec3f, dist: f32, dir: vec3f) -> vec3f {
  let f = 1.0 - exp(-U.haze.w * dist);
  let inscatter = U.sky_horizon * 0.9 + U.sun_color * hg(dot(dir, U.sun_dir), 0.6) * 0.6;
  return mix(col, inscatter, f);
}

fn has(f: u32) -> bool { return (U.flags & f) != 0u; }

// sRGB transfer function, mirrored for negative and extended for > 1 values
// (the extended-sRGB encoding a float16 canvas uses).
fn srgb_encode(c: vec3f) -> vec3f {
  let a = abs(c);
  let lo = a * 12.92;
  let hi = 1.055 * pow(a, vec3f(1.0 / 2.4)) - 0.055;
  return sign(c) * select(hi, lo, a <= vec3f(0.0031308));
}

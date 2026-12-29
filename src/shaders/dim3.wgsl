// dim3.wgsl — the yard volume's dimension layer (DIM = 3): buffer layouts and
// the emitter geometry. Twin of dim2.wgsl (the slice), which explains how the
// solver modules are assembled.
//
// Grid: x along the yard, y up, z across the yard from the back fence. Cell
// (i, j, k) has index (k * ny + j) * nx + i and its centre at (ijk + 0.5) * h;
// `h` is per axis so a slab grid (e.g. 256 × 48 × 8) works.

alias VecN = vec3f;
alias VecNi = vec3i;
alias VecNu = vec3u;
// One element of the velocity buffers: xyz + pad.
alias VelCell = vec4f;

// Yard terrain (src/volume/terrain.ts): ground cells carry the mask value
// VOL_TERRAIN_ID + 1, above every collider id (src/volume/voxelize.ts), so the
// ground wins where a collider reaches into it. A drop that strikes it has
// landed on the ground.
const VOL_TERRAIN_ID : u32 = 254u;

// Interpolation corners (2^DIM) and pressure-graph edges stored per node.
const CORNERS : u32 = 8u;
const EDGES   : u32 = 3u;

struct Params {
  // Layout: VOL_PARAMS_LAYOUT in src/volume/uniforms.ts (96 bytes).
  nx           : u32,
  ny           : u32,
  nz           : u32,
  max_droplets : u32,
  h            : vec3f,
  dt           : f32,
  t_amb        : f32,
  q_amb        : f32,
  latent_on    : f32,
  time         : f32,
  seed         : u32,
  emitter_count: u32,
  relax        : f32,
  damp         : f32,
  // Extended physics (PHYSICS_EXT_LAYOUT in src/physics/params.ts): the same
  // offsets 64..95 in both apps. Each is the term's coefficient, 0 when off.
  les_cs       : f32, // Smagorinsky C_s
  vort_eps     : f32, // vorticity confinement ε (non-physical)
  canopy_cd    : f32, // canopy drag coefficient C_d
  coal_eff     : f32, // collision–coalescence efficiency E
  seb_on       : f32, // surface energy balance
  soil_on      : f32, // soil column under the skin (with seb_on)
  wind_x       : f32, // ambient wind, east (m/s)
  wind_z       : f32, // ambient wind, south (m/s)
};

// One water parcel (32 bytes): `mult` real drops of this radius, 0 when the
// parcel is dead. Also read by vol_scene.wgsl.
struct Droplet {
  pos    : vec3f,
  radius : f32,
  vel    : vec3f,
  mult   : f32,
};

// Per-emitter parameters for one substep. Layout: VOL_EMITTER_LAYOUT in
// src/volume/uniforms.ts (80-byte stride). An emitter is a disk of radius
// `size` in the x-z plane at `pos`, spraying a cone of half-angle `spread`
// around the direction tilted `angle` from vertical toward azimuth `azimuth`
// (0 = +x, pi/2 = +z).
struct Emitter {
  pos     : vec3f,
  size    : f32,
  angle   : f32,
  azimuth : f32,
  spread  : f32,
  speed   : f32,
  count   : u32,
  kind    : u32,
  r_min   : f32,
  r_max   : f32,
  seed    : u32,
  // Real drops per parcel: one computational drop stands for `mult` drops of
  // the same size, so a hose's water flow is not bound by the droplet cap.
  mult    : f32,
  // Drop-size distribution (src/physics/dropsize.ts): DIST_*, its scale (m)
  // and shape, and the CDF at r_min / r_max (truncated inverse-CDF sampling).
  dist    : u32,
  d_scale : f32,
  d_shape : f32,
  u_lo    : f32,
  u_hi    : f32,
  // Pool slot of this row's first drop (water rows; src/volume/step.ts): drop
  // `gid.x` goes to slot + gid.x, so where a drop lands never depends on
  // thread scheduling.
  slot    : u32,
};

// Multigrid level size (src/volume/fields.ts writes nx, ny, nz, 0).
struct Level { n: vec3u, _pad: u32 };
// Face-Laplacian node (src/volume/pressure.ts): edges to x+1, y+1, z+1 stored
// on the lower node (edges.w and _pad unused), the diagonal, the fluid flag.
struct PressureNode { edges: vec4f, _pad: vec2f, diagonal: f32, fluid: u32 };

fn params_dims(p: Params) -> VecNi {
  return vec3i(i32(p.nx), i32(p.ny), i32(p.nz));
}

fn params_wind(p: Params) -> VecN {
  return vec3f(p.wind_x, 0.0, p.wind_z);
}

fn params_spacing(p: Params) -> VecN {
  return p.h;
}

// Solid id of the ground (yard terrain).
fn is_ground_id(id: i32) -> bool {
  return id >= 0 && u32(id) == VOL_TERRAIN_ID;
}

fn drop_mult(d: Droplet) -> f32 {
  return d.mult;
}

// Wetness slots before the canopy water (solver.wgsl `canopy_slot`): one per
// floor cell.
fn surface_slots(p: Params) -> u32 {
  return p.nx * p.nz;
}

fn surface_slots_used(p: Params) -> u32 {
  return surface_slots(p);
}

// Set a parcel's multiplicity (coalescence); 0 kills it.
fn set_mult(d: ptr<function, Droplet>, m: f32) {
  (*d).mult = m;
}

fn drop_alive(d: Droplet) -> bool {
  return d.mult > 0.0;
}

fn kill_drop(d: ptr<function, Droplet>) {
  (*d).mult = 0.0;
}

fn new_drop(pos: VecN, vel: VecN, radius: f32, em: Emitter) -> Droplet {
  return Droplet(pos, radius, vel, max(em.mult, 1.0e-3));
}

// Unit vector in a cone of half-angle `spread` around the emitter direction.
fn emit_dir(em: Emitter, seed: ptr<function, u32>) -> VecN {
  let axis = vec3f(sin(em.angle) * cos(em.azimuth), cos(em.angle), sin(em.angle) * sin(em.azimuth));
  let ct = mix(cos(em.spread), 1.0, rand01(seed));
  let st = sqrt(max(0.0, 1.0 - ct * ct));
  let phi = 2.0 * PI * rand01(seed);
  var ref_v = vec3f(1.0, 0.0, 0.0);
  if (abs(axis.x) > 0.9) { ref_v = vec3f(0.0, 0.0, 1.0); }
  let u = normalize(cross(axis, ref_v));
  let v = cross(axis, u);
  return normalize(axis * ct + (u * cos(phi) + v * sin(phi)) * st);
}

// A point on the nozzle disk (radius `size`, horizontal), uniform by area,
// with ±2 cm of height jitter.
fn emit_origin(em: Emitter, seed: ptr<function, u32>) -> VecN {
  let r = em.size * sqrt(rand01(seed));
  let a = 2.0 * PI * rand01(seed);
  return em.pos + vec3f(r * cos(a), (rand01(seed) - 0.5) * 0.04, r * sin(a));
}

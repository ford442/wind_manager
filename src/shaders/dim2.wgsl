// dim2.wgsl — the slice's dimension layer (DIM = 2): buffer layouts and the
// emitter geometry, the only things the solver stages cannot write once for
// both grids. Its twin is dim3.wgsl (the yard volume). Every solver stage
// (droplets, apply_scatter, advect, buoyancy, pressure) is one source written
// against the names both layers define; src/solver/shaders.ts assembles
// `generated + common + dim2|dim3 + grid + solver + stage`.
//
// Grid: x along the slice, y up; cell (i, j) has index j * nx + i and its
// centre at (ij + 0.5) * h. The slice is one metre deep: "volumes" are per
// metre of depth.

alias VecN = vec2f;
alias VecNi = vec2i;
alias VecNu = vec2u;
// One element of the velocity buffers.
alias VelCell = vec2f;

// Interpolation corners (2^DIM) and pressure-graph edges stored per node.
const CORNERS : u32 = 4u;
const EDGES   : u32 = 4u;

struct Params {
  // Global per-substep values. Layout: SIM_PARAMS_LAYOUT in
  // src/sim/simParamsUniform.ts (96 bytes). Per-emitter data is `Emitter`.
  nx           : u32,
  ny           : u32,
  h            : f32,
  dt           : f32,
  t_amb        : f32,
  q_amb        : f32,
  latent_on    : f32,
  time         : f32,
  max_droplets : u32,
  seed         : u32,
  relax        : f32,
  damp         : f32,
  emitter_count: u32,
  solid_count  : u32, // solid ids in use (objects of the scene)
  _pad1        : u32,
  _pad2        : u32,
  // Extended physics (PHYSICS_EXT_LAYOUT in src/physics/params.ts): the same
  // offsets 64..95 in both apps. Each is the term's coefficient, 0 when off.
  les_cs       : f32, // Smagorinsky C_s
  vort_eps     : f32, // vorticity confinement ε (non-physical)
  canopy_cd    : f32, // canopy drag coefficient C_d
  coal_eff     : f32, // collision–coalescence efficiency E
  seb_on       : f32, // surface energy balance
  soil_on      : f32, // soil column under the skin (with seb_on)
  wind_x       : f32, // ambient wind, east (m/s)
  wind_z       : f32, // ambient wind, south (m/s; the slice has no z)
};

// One drop (src/sim/droplets.ts, 24 bytes). Also read by render.wgsl.
struct Droplet {
  pos    : vec2f,
  vel    : vec2f,
  radius : f32,
  alive  : u32,
};

// Per-emitter parameters for one substep. Layout: EMITTER_PARAMS_LAYOUT in
// src/sim/simParamsUniform.ts (64-byte stride). `angle` is from vertical,
// `spread` the half-width of the fan, both in radians.
struct Emitter {
  x      : f32,
  y      : f32,
  angle  : f32,
  spread : f32,
  speed  : f32,
  count  : u32,
  kind   : u32,
  r_min  : f32,
  r_max  : f32,
  seed   : u32,
  // Drop-size distribution (src/physics/dropsize.ts): DIST_*, its scale (m)
  // and shape, and the CDF at r_min / r_max (truncated inverse-CDF sampling).
  dist    : u32,
  d_scale : f32,
  d_shape : f32,
  u_lo    : f32,
  u_hi    : f32,
  // Pool slot of this row's first drop (water rows; src/sim/step.ts): drop
  // `gid.x` goes to slot + gid.x, so where a drop lands never depends on
  // thread scheduling.
  slot    : u32,
};

// Multigrid level size (src/sim/fields.ts writes nx, ny, 0, 0).
struct Level { n: vec2u, _pad: vec2u };
// GᵀG node (src/sim/pressure.ts): edges to x+1, y+1, x+2, y+2 stored on the
// lower node, then the diagonal and the fluid flag.
struct PressureNode { edges: vec4f, diagonal: f32, fluid: u32, _pad: vec2u };

fn params_dims(p: Params) -> VecNi {
  return vec2i(i32(p.nx), i32(p.ny));
}

// The slice is an east–west section: only the east component acts.
fn params_wind(p: Params) -> VecN {
  return vec2f(p.wind_x, 0.0);
}

fn params_spacing(p: Params) -> VecN {
  return vec2f(p.h);
}

// Solid id of the ground (slice terrain, src/sim/terrain.ts).
fn is_ground_id(id: i32) -> bool {
  return id >= 0 && u32(id) == TERRAIN_ID;
}

// Every slice drop is one real drop.
fn drop_mult(d: Droplet) -> f32 {
  return 1.0;
}

// Wetness slots before the canopy water (solver.wgsl `canopy_slot`): the
// ground columns, then room for the wall faces of MAX_SOLIDS solids.
fn surface_slots(p: Params) -> u32 {
  return p.nx + MAX_SOLIDS * N_SOLID_FACES;
}

// Of those, the slots in use.
fn surface_slots_used(p: Params) -> u32 {
  return p.nx + min(p.solid_count, MAX_SOLIDS) * N_SOLID_FACES;
}

// Set a drop's multiplicity (coalescence). A slice drop is one real drop, so
// anything below one half kills it.
fn set_mult(d: ptr<function, Droplet>, m: f32) {
  (*d).alive = select(0u, 1u, m >= 0.5);
}

fn drop_alive(d: Droplet) -> bool {
  return d.alive != 0u;
}

fn kill_drop(d: ptr<function, Droplet>) {
  (*d).alive = 0u;
}

fn new_drop(pos: VecN, vel: VecN, radius: f32, em: Emitter) -> Droplet {
  return Droplet(pos, vel, radius, 1u);
}

// A direction in the emitter's fan: `angle` from vertical ± `spread`.
fn emit_dir(em: Emitter, seed: ptr<function, u32>) -> VecN {
  let a = em.angle + (rand01(seed) - 0.5) * 2.0 * em.spread;
  return vec2f(sin(a), cos(a));
}

// The nozzle: a square jitter of 4 cm (water) or 5 cm (air) around (x, y).
fn emit_origin(em: Emitter, seed: ptr<function, u32>) -> VecN {
  let j = select(0.04, 0.05, em.kind == 1u);
  let jx = (rand01(seed) - 0.5) * j;
  let jy = (rand01(seed) - 0.5) * j;
  return vec2f(em.x + jx, em.y + jy);
}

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
  // src/sim/simParamsUniform.ts (64 bytes). Per-emitter data is `Emitter`.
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
  _pad0        : u32,
  _pad1        : u32,
  _pad2        : u32,
};

// One drop (src/sim/droplets.ts, 24 bytes). Also read by render.wgsl.
struct Droplet {
  pos    : vec2f,
  vel    : vec2f,
  radius : f32,
  alive  : u32,
};

// Per-emitter parameters for one substep. Layout: EMITTER_PARAMS_LAYOUT in
// src/sim/simParamsUniform.ts (48-byte stride). `angle` is from vertical,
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
  _pad0  : u32,
  _pad1  : u32,
};

// Multigrid level size (src/sim/fields.ts writes nx, ny, 0, 0).
struct Level { n: vec2u, _pad: vec2u };
// GᵀG node (src/sim/pressure.ts): edges to x+1, y+1, x+2, y+2 stored on the
// lower node, then the diagonal and the fluid flag.
struct PressureNode { edges: vec4f, diagonal: f32, fluid: u32, _pad: vec2u };

fn params_dims(p: Params) -> VecNi {
  return vec2i(i32(p.nx), i32(p.ny));
}

fn params_spacing(p: Params) -> VecN {
  return vec2f(p.h);
}

// Every slice drop is one real drop.
fn drop_mult(d: Droplet) -> f32 {
  return 1.0;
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

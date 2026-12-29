// common.wgsl — physical constants and dimension-free helpers (q_sat,
// virtual temperature, RNG, the slice's 2D index and bilinear sampling for
// its render passes). Part of every shader module of both apps.
//
// The solver's buffer layouts live in the dimension layers (dim2.wgsl for the
// slice, dim3.wgsl for the yard volume) and its grid helpers in grid.wgsl;
// src/solver/shaders.ts says how each module is assembled.

const PI      : f32 = 3.14159265359;
const G_ACC   : f32 = 9.81;
const L_VAP   : f32 = 2.45e6;
const CP_AIR  : f32 = 1005.0;
const RHO_AIR : f32 = 1.2;
const RHO_W   : f32 = 1000.0;
const MU_AIR  : f32 = 1.8e-5;
const NU_AIR  : f32 = 1.5e-5;
const DV_H2O  : f32 = 2.5e-5;
const SC_AIR  : f32 = 0.6;
const R_KILL  : f32 = 2.0e-6;

const SCALE_Q   : f32 = 1.0e10;
const SCALE_T   : f32 = 1.0e7;
const SCALE_M   : f32 = 1.0e8;
const SCALE_WET : f32 = 1.0e8;

const GROUND_SPLASH : f32 = 0.22;
const GROUND_TEMP   : f32 = 0.12;
const WET_DECAY     : f32 = 0.85;
const QDEP_DECAY    : f32 = 0.06;
const QDEP_INTEG    : f32 = 3.2;

// Solid obstacles (src/sim/solids.ts). The mask holds 0 for fluid and
// `id + 1` inside solid `id`, the object's index in the scene. MAX_SOLIDS is the
// room there is; how many ids are in use is a uniform (`solid_count`). Wall
// wetness lives after the `nx` ground columns of `wet`: slot
// `nx + id * 2 + face`, face 0 = left wall, 1 = right wall.
const MAX_SOLIDS    : u32 = 64u;
const N_SOLID_FACES : u32 = 2u;
// Share of an impacting drop's along-wall velocity shed into the air (the
// wall counterpart of GROUND_SPLASH), and of wall water that runs down to wet
// the ground column at the foot of the wall.
const WALL_SPLASH : f32 = 0.3;
const WALL_DRAIN  : f32 = 0.35;
// Slice terrain (src/sim/terrain.ts): ground cells carry the mask value
// TERRAIN_ID + 1. A drop that strikes terrain lands on the ground.
const TERRAIN_ID : u32 = MAX_SOLIDS;

// --- Extended physics (docs/physics.md "Extended physics"; CPU twins in src/physics/,
// mirrored by src/physics/constants.ts and ref/wind_ref.hpp) ------------------
// Smagorinsky LES: turbulent Prandtl / Schmidt number of T and q, and the
// share of the explicit diffusion stability limit ν_t may reach.
const PR_T     : f32 = 0.7;
const NU_T_CFL : f32 = 0.3;
// Canopy: leaf projection G, water held per m² of leaf (kg), leaf width (m),
// two-sided leaf vapour conductance coefficient (m/s), wind floor for it (m/s).
const LEAF_G         : f32 = 0.5;
const LEAF_WATER_CAP : f32 = 0.2;
const LEAF_SIZE      : f32 = 0.05;
const LEAF_GV        : f32 = 0.0071;
const LEAF_U_MIN     : f32 = 0.1;
// Surface energy balance of the ground skin: Stefan–Boltzmann, emissivity,
// sky temperature below ambient (K), free / forced convection coefficients
// (W/m²/K, W/m²/K per m/s), soil conductance (W/m²/K), skin heat capacity
// (J/m²/K), lawn albedo and diffuse share of the sun (CPU: absorbed sunlight).
const SIGMA_SB           : f32 = 5.670374e-8;
const SEB_EMISSIVITY     : f32 = 0.95;
const SEB_SKY_DEPRESSION : f32 = 18.0;
const SEB_H_FREE         : f32 = 5.7;
const SEB_H_FORCED       : f32 = 3.8;
const SEB_SOIL_G         : f32 = 10.0;
const SEB_SKIN_C         : f32 = 4000.0;
const SEB_ALBEDO         : f32 = 0.23;
const SEB_DIFFUSE        : f32 = 0.15;
// Wet ground evaporates at this surface transfer velocity (m/s) times the
// saturation deficit: the floor can cool the air to its wet-bulb temperature
// and no further.
const WET_EVAP_VEL : f32 = 0.005;
// Soil column under the skin (docs/physics.md "Soil column", src/physics/soil.ts): loam
// (Clapp & Hornberger 1978; Green–Ampt ψ_f from Rawls et al. 1983). Liquid
// water heat capacity (J/kg/K); θ at saturation, field capacity and wilting
// point (m³/m³); retention-curve exponent b; suction ψ_s (m); K_s (m/s);
// wetting-front suction ψ_f (m); surface water grass holds and the most it
// holds before runoff (kg/m²); top layer (m) and the growth of each layer
// below; dry heat capacity (J/m³/K); dry and saturated conductivity (W/m/K);
// period (s) of the wave the starting column follows (CPU only).
const SOIL_LAYERS     : u32 = 4u;
const CP_WATER        : f32 = 4180.0;
const SOIL_THETA_S    : f32 = 0.45;
const SOIL_THETA_FC   : f32 = 0.31;
const SOIL_THETA_WP   : f32 = 0.15;
const SOIL_B          : f32 = 5.4;
const SOIL_PSI_S      : f32 = 0.48;
const SOIL_KSAT       : f32 = 7.0e-6;
const SOIL_PSI_F      : f32 = 0.09;
const SOIL_POND_RET   : f32 = 0.5;
const SOIL_POND_MAX   : f32 = 2.0;
const SOIL_DZ_TOP     : f32 = 0.01;
const SOIL_DZ_RATIO   : f32 = 3.0;
const SOIL_C_DRY      : f32 = 1.2e6;
const SOIL_LAMBDA_DRY : f32 = 0.25;
const SOIL_LAMBDA_SAT : f32 = 1.6;
const SOIL_DAY        : f32 = 86400.0;
// Water reaching the soil (kg/m²), fixed point, in acc_wet's skin slots.
const SCALE_RAIN : f32 = 1.0e9;
// Drop-size distributions (`Emitter.dist`, src/physics/dropsize.ts).
const DIST_LOGUNIFORM    : u32 = 0u;
const DIST_LOGNORMAL     : u32 = 1u;
const DIST_ROSIN_RAMMLER : u32 = 2u;

struct Tracer {
  pos       : vec2f,
  prev_pos  : vec2f,
  age       : f32,
  alive     : u32,
  tint      : f32,
  _pad      : f32,
};

struct Bilin {
  i0 : i32, j0 : i32,
  i1 : i32, j1 : i32,
  fx : f32, fy : f32,
};

fn cell_index(i: i32, j: i32, nx: i32) -> i32 {
  return j * nx + i;
}

fn solid_face_slot(nx: i32, id: u32, face: u32) -> i32 {
  return nx + i32(id * N_SOLID_FACES + face);
}

fn q_sat(t_c: f32) -> f32 {
  let es = 610.94 * exp(17.625 * t_c / (t_c + 243.04));
  let p  = 101325.0;
  return 0.622 * es / (p - 0.378 * es);
}

fn virt_temp(t_c: f32, q: f32) -> f32 {
  return (t_c + 273.15) * (1.0 + 0.61 * q);
}

fn pcg(v: u32) -> u32 {
  var s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}

fn rand01(seed: ptr<function, u32>) -> f32 {
  *seed = pcg(*seed);
  return f32(*seed) / 4294967296.0;
}

fn bilin_at(pos: vec2f, h: f32, nx: i32, ny: i32) -> Bilin {
  let gx = clamp(pos.x / h - 0.5, 0.0, f32(nx - 1) - 1.0e-4);
  let gy = clamp(pos.y / h - 0.5, 0.0, f32(ny - 1) - 1.0e-4);
  let i0 = i32(floor(gx));
  let j0 = i32(floor(gy));
  var b : Bilin;
  b.i0 = i0;
  b.j0 = j0;
  b.i1 = min(i0 + 1, nx - 1);
  b.j1 = min(j0 + 1, ny - 1);
  b.fx = gx - f32(i0);
  b.fy = gy - f32(j0);
  return b;
}

// Bilinear blend of four corner samples with a Bilin's weights. Callers load the
// corners from their own `vel` binding: a helper taking `ptr<storage, ...>` needs
// the WGSL `unrestricted_pointer_parameters` extension, which Naga (CI validator,
// Firefox) does not implement.
fn bilin_blend(b: Bilin, v00: vec2f, v10: vec2f, v01: vec2f, v11: vec2f) -> vec2f {
  return mix(mix(v00, v10, b.fx), mix(v01, v11, b.fx), b.fy);
}

// A float as a u32 in the same order (finite values): the automatic colour
// range takes its extent with atomicMax (src/scale/fields.ts `decodeExtent`).
fn order_key(v: f32) -> u32 {
  let b = bitcast<u32>(v);
  return select(b | 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}

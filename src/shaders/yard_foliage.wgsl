// yard_foliage.wgsl — where every blade, leaf and crown core stands. Part of
// the modules that choose them (yard_cull.wgsl) and draw them (vol_scene.wgsl),
// so both agree on the item behind an index.
//
// The cull pass writes the indices of what is in view into `visible`:
//
//   [0, n_blades)   grass: blades with a curved outline from the front, blades
//                   whose curve is too small to see (one triangle) from the back
//   list_leaves()   leaves, tree by tree
//   list_drops()    live drops

fn list_leaves() -> u32 { return U.n_blades; }
fn list_drops() -> u32 { return U.n_blades + U.march.y * U.march.z; }

// The far grass list runs backwards from the end of the blades' share.
fn far_blade_slot(i: u32) -> u32 { return U.n_blades - 1u - i; }

fn cell_hash(c: vec2i, k: u32) -> f32 {
  return f32(pcg((bitcast<u32>(c.x) * 73856093u) ^ (bitcast<u32>(c.y) * 19349663u) ^ (k * 83492791u))) / 4294967296.0;
}

// --- Grass blades -----------------------------------------------------------------
// Generated around U.grass.xy on a world-aligned lattice of spacing U.grass.z
// (so blades do not swim as the patch follows the view), thinned with distance.

struct BladeSite {
  cell    : vec2i, // seeds everything random about the blade (cell_hash)
  xz      : vec2f,
  density : f32,   // share of the lattice kept here
};

fn blade_site(ii: u32) -> BladeSite {
  let sp = U.grass.z;
  let radius = U.grass.w;
  let side = u32(ceil(2.0 * radius / sp));
  var b : BladeSite;
  b.cell = vec2i(floor(U.grass.xy / sp)) - vec2i(i32(side / 2u)) + vec2i(i32(ii % side), i32(ii / side));
  b.xz = (vec2f(b.cell) + vec2f(cell_hash(b.cell, 1u), cell_hash(b.cell, 2u))) * sp;
  // Fewer, wider blades away from the eye (the patch may sit ahead of it).
  let dist = length(b.xz - U.cam_pos.xz);
  let reach = radius + length(U.cam_pos.xz - U.grass.xy);
  b.density = clamp(1.3 - dist / reach * 1.25, 0.1, 1.0);
  return b;
}

// Distance (m) outside the yard's edge, 0 inside.
fn outside_yard(xz: vec2f) -> f32 {
  return length(max(max(-xz, xz - U.domain.xz), vec2f(0.0)));
}

// Upright height (m): shorter toward the meadow beyond the yard.
fn blade_height(b: BladeSite) -> f32 {
  return (0.14 + 0.26 * cell_hash(b.cell, 4u)) * (1.0 - 0.3 * clamp(outside_yard(b.xz) / 6.0, 0.0, 1.0));
}

// Bend of the lawn at (x, z): bilinear in the 2·nx × 2·nz spring–damper grid,
// fading to still air outside the yard (uses grass_state, U).
fn lawn_bend(xz: vec2f) -> vec2f {
  let gd = vec2i(U.n.xz * 2u);
  let g = clamp(xz / U.domain.xz * vec2f(gd) - 0.5, vec2f(0.0), vec2f(gd - 1) - 1.0e-3);
  let i0 = vec2i(floor(g));
  let f = g - vec2f(i0);
  let i1 = min(i0 + 1, gd - 1);
  let s00 = grass_state[i0.y * gd.x + i0.x].xy;
  let s10 = grass_state[i0.y * gd.x + i1.x].xy;
  let s01 = grass_state[i1.y * gd.x + i0.x].xy;
  let s11 = grass_state[i1.y * gd.x + i1.x].xy;
  let b = mix(mix(s00, s10, f.x), mix(s01, s11, f.x), f.y);
  return b * exp(-outside_yard(xz) / 1.5);
}

// Lean of a blade over its height, from the lawn under it and its own
// stiffness, before its flutter (uses grass_state, U).
fn blade_bend(b: BladeSite) -> vec2f {
  return lawn_bend(b.xz) / (0.75 + 0.5 * cell_hash(b.cell, 7u));
}

// Most a blade leans, and what its flutter and own set add to blade_bend.
const BLADE_LEAN : f32 = 1.4;
const BLADE_STIR : f32 = 0.12;

// --- Leaves -----------------------------------------------------------------------

struct LeafSite {
  centre : vec3f, // at rest on its swaying crown
  dir    : vec3f, // from the crown's centre
  out    : f32,   // distance from it over the crown's radius
};

// Uniform direction, radius biased toward the crown's surface (uses trees, tree_state, U).
fn leaf_site(ii: u32) -> LeafSite {
  let ti = ii / max(U.march.z, 1u);
  let h = hash3(ii, 30u);
  let z = h.x * 2.0 - 1.0;
  let phi = h.y * 2.0 * PI;
  let s = sqrt(max(0.0, 1.0 - z * z));
  var l : LeafSite;
  l.dir = vec3f(s * cos(phi), z, s * sin(phi));
  l.out = 0.42 + 0.58 * pow(h.z, 0.3);
  l.centre = crown_at(ti) + l.dir * l.out * trees[ti].a.w * CROWN_SHAPE;
  return l;
}

// A crown is a little wider than tall.
const CROWN_SHAPE : vec3f = vec3f(1.0, 0.86, 1.0);

// --- Crown cores ------------------------------------------------------------------
// Dark spheres that close a crown's middle, so the sky does not show through
// it. They fill it to CORE_REACH of its radius and no farther: six leaves in
// seven hang outside that (`leaf_site`), and none of the spheres shows past them.

const CROWN_BLOBS : u32 = 6u;
const CORE_REACH : f32 = 0.72;

// Centre (xyz) and radius (w) of core ii (uses trees, tree_state, U).
fn crown_core(ii: u32) -> vec4f {
  let ti = ii / CROWN_BLOBS;
  let r = trees[ti].a.w;
  let c = crown_at(ti);
  if (ii % CROWN_BLOBS == 0u) { return vec4f(c, r * 0.5); }
  let radius = r * (0.28 + 0.12 * hash01(ii, 13u));
  let z = hash01(ii, 10u) * 1.8 - 0.8;
  // Spread around the crown, not wherever chance puts them.
  let phi = (f32(ii % CROWN_BLOBS) + 0.7 * hash01(ii, 11u)) * 2.0 * PI / f32(CROWN_BLOBS - 1u);
  let s = sqrt(max(0.0, 1.0 - z * z));
  let dir = vec3f(s * cos(phi), z, s * sin(phi));
  // The crown's narrowest radius bounds a sphere at any height.
  let reach = CORE_REACH * r * CROWN_SHAPE.y - radius;
  return vec4f(c + dir * reach, radius);
}

// solver.wgsl — the uniform every solver stage reads, and grid helpers that
// need it. Part of every stage module (droplets, apply_scatter, advect,
// buoyancy, pressure), each of which declares its own `solid` mask binding
// (0 fluid, id + 1 inside solid `id`).

@group(0) @binding(0) var<uniform> P : Params;

fn grid_n() -> VecNi {
  return params_dims(P);
}

fn cell_h() -> VecN {
  return params_spacing(P);
}

fn cell_count() -> u32 {
  let n = grid_n();
  var c = 1u;
  for (var a = 0u; a < DIM; a++) {
    c *= u32(n[a]);
  }
  return c;
}

// Air mass of one cell (per metre of depth in the slice).
fn cell_air_mass() -> f32 {
  let h = cell_h();
  var m = RHO_AIR;
  for (var a = 0u; a < DIM; a++) {
    m *= h[a];
  }
  return m;
}

// Smallest cell spacing.
fn min_h() -> f32 {
  let h = cell_h();
  var m = h.x;
  for (var a = 1u; a < DIM; a++) {
    m = min(m, h[a]);
  }
  return m;
}

// Solid id at cell c, or -1 for fluid / outside the grid.
fn solid_id(c: VecNi) -> i32 {
  let n = grid_n();
  if (!inside(c, n)) { return -1; }
  return i32(solid[cell_idx(c, n)]) - 1;
}

fn is_solid(c: VecNi) -> bool {
  return solid_id(c) >= 0;
}

// Fluid and inside the grid.
fn fluid(c: VecNi) -> bool {
  let n = grid_n();
  if (!inside(c, n)) { return false; }
  return solid[cell_idx(c, n)] == 0u;
}

// Solid id at a world position, or -1.
fn solid_at(pos: VecN) -> i32 {
  return solid_id(VecNi(floor(pos / cell_h())));
}

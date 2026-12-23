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

// Ambient wind (src/physics/wind.ts): the uniform air motion far from the
// spray. Calm (zero) skips every rule that uses it.
fn ambient_wind() -> VecN {
  return params_wind(P);
}

fn windy() -> bool {
  return any(ambient_wind() != VecN(0.0));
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

// Volume of one cell (m³; per metre of depth in the slice).
fn cell_volume() -> f32 {
  let h = cell_h();
  var v = 1.0;
  for (var a = 0u; a < DIM; a++) {
    v *= h[a];
  }
  return v;
}

// --- Static cell data after the mask (src/physics/cellData.ts) ---------------
// The `solid` buffer holds [mask n | LAD n | absorbed sunlight F | ground row F]
// (n cells, F floor slots). Readers of the mask alone see only [0, n).

fn floor_slot_count() -> u32 {
  return cell_count() / u32(grid_n().y);
}

// Leaf area density (m²/m³) of cell k.
fn cell_lad(k: i32) -> f32 {
  return bitcast<f32>(solid[i32(cell_count()) + k]);
}

// Sunlight absorbed by the ground skin of floor slot f (W/m²; < 0: no skin).
fn ground_sw(f: i32) -> f32 {
  return bitcast<f32>(solid[2 * i32(cell_count()) + f]);
}

// First row above terrain in the column of floor slot f.
fn ground_row(f: i32) -> i32 {
  return i32(solid[2 * i32(cell_count()) + i32(floor_slot_count()) + f]);
}

// Cell at row j of floor slot f's column.
fn floor_cell(f: i32, j: i32) -> VecNi {
  let n = grid_n();
  var c = VecNi(0);
  c.x = f % n.x;
  c.y = j;
  for (var a = 2u; a < DIM; a++) {
    c[a] = f / n.x;
  }
  return c;
}

// --- Surface state after the wetness slots (wet / acc_wet) -------------------
// [wetness S (surface_slots) | canopy water n (kg/m³) | skin temperature F (°C)].

fn canopy_slot(k: i32) -> i32 {
  return i32(surface_slots(P)) + k;
}

fn skin_slot(f: i32) -> i32 {
  return i32(surface_slots(P) + cell_count()) + f;
}

// Soil column of floor slot f (src/physics/soil.ts SOIL_FIELDS): field 0 is
// the surface water (kg/m²), 1 + i the water content θ of layer i, 1 +
// SOIL_LAYERS + i its temperature (°C). In `acc_wet`, skin_slot(f) gathers the
// water that reached the ground there (SCALE_RAIN, kg/m²).
fn soil_slot(f: i32, field: u32) -> i32 {
  return skin_slot(f) + i32(floor_slot_count() * (1u + field));
}

// Ground area (m², per metre of depth in the slice) under one floor slot.
fn floor_area() -> f32 {
  return cell_volume() / cell_h().y;
}

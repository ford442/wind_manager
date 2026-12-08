// grid.wgsl — grid indexing and interpolation for DIM = 2 or 3, written once
// against the dimension layer's aliases (VecN, VecNi, CORNERS). No bindings:
// the yard volume's scene module uses it too.
//
// Axis a = 0 is x, 1 is y (up, the axis of gravity, the floor and the open
// top), 2 is z. "Lateral" axes are the others: open sides of the domain.

// Linear cell index: x fastest, then y, then z.
fn cell_idx(c: VecNi, n: VecNi) -> i32 {
  var k = 0;
  for (var a = DIM; a > 0u; a--) {
    k = k * n[a - 1u] + c[a - 1u];
  }
  return k;
}

fn inside(c: VecNi, n: VecNi) -> bool {
  return all(c >= VecNi(0)) && all(c < n);
}

fn axis_unit(a: u32) -> VecNi {
  var e = VecNi(0);
  e[a] = 1;
  return e;
}

// Index of a floor slot (one per ground cell): x fastest, then z.
fn floor_slot(c: VecNi, n: VecNi) -> i32 {
  var cc = c;
  var nn = n;
  cc.y = 0;
  nn.y = 1;
  return cell_idx(cc, nn);
}

// A compute invocation's cell (only the first DIM ids are used).
fn cell_of_gid(g: vec3u) -> VecNi {
  var c = VecNi(0);
  for (var a = 0u; a < DIM; a++) {
    c[a] = i32(g[a]);
  }
  return c;
}

// Widen a DIM-vector to three components (missing axes = `fill`).
fn to3u(v: VecNu, fill: u32) -> vec3u {
  var r = vec3u(fill);
  for (var a = 0u; a < DIM; a++) {
    r[a] = v[a];
  }
  return r;
}

// Velocity buffer element <-> velocity (vec4f in 3D carries a zero pad).
fn narrow(c: VelCell) -> VecN {
  var v = VecN(0.0);
  for (var a = 0u; a < DIM; a++) {
    v[a] = c[a];
  }
  return v;
}

fn widen(v: VecN) -> VelCell {
  var c = VelCell(0.0);
  for (var a = 0u; a < DIM; a++) {
    c[a] = v[a];
  }
  return c;
}

// Interpolation stencil at a world position: the 2^DIM cell centres around it,
// clamped to the grid's centres.
struct Stencil {
  i0 : VecNi,
  i1 : VecNi,
  f  : VecN,
};

fn stencil_at(pos: VecN, h: VecN, n: VecNi) -> Stencil {
  let g = clamp(pos / h - 0.5, VecN(0.0), VecN(n - 1) - 1.0e-4);
  let i0 = VecNi(floor(g));
  return Stencil(i0, min(i0 + 1, n - 1), g - VecN(i0));
}

// Corner c in 0 .. CORNERS: bit a selects the upper cell along axis a.
fn corner(st: Stencil, c: u32) -> VecNi {
  var r = st.i0;
  for (var a = 0u; a < DIM; a++) {
    if (((c >> a) & 1u) != 0u) { r[a] = st.i1[a]; }
  }
  return r;
}

fn axis_weight(st: Stencil, c: u32, a: u32) -> f32 {
  return select(1.0 - st.f[a], st.f[a], ((c >> a) & 1u) != 0u);
}

fn corner_weight(st: Stencil, c: u32) -> f32 {
  var w = 1.0;
  for (var a = 0u; a < DIM; a++) {
    w *= axis_weight(st, c, a);
  }
  return w;
}

// Weight of corner c along the lateral axes only (ground deposits).
fn lateral_weight(st: Stencil, c: u32) -> f32 {
  var w = 1.0;
  for (var a = 0u; a < DIM; a++) {
    if (a != 1u) { w *= axis_weight(st, c, a); }
  }
  return w;
}

// Interpolate corner samples. The slice has always blended with nested mix()
// (x, then y) and the volume with trilinear weights; the two round
// differently, so each dimension keeps its own form.
fn blend(st: Stencil, s: array<f32, CORNERS>) -> f32 {
  if (DIM == 2u) {
    return mix(mix(s[0], s[1], st.f.x), mix(s[2], s[3], st.f.x), st.f.y);
  }
  var r = 0.0;
  for (var c = 0u; c < CORNERS; c++) {
    r += corner_weight(st, c) * s[c];
  }
  return r;
}

fn blend_v(st: Stencil, s: array<VecN, CORNERS>) -> VecN {
  if (DIM == 2u) {
    return mix(mix(s[0], s[1], st.f.x), mix(s[2], s[3], st.f.x), st.f.y);
  }
  var r = VecN(0.0);
  for (var c = 0u; c < CORNERS; c++) {
    r += corner_weight(st, c) * s[c];
  }
  return r;
}

// Corner weights with solid corners dropped and the rest renormalized.
// `fluid` holds 1.0 per fluid corner. When only corners with ~zero weight are
// fluid, they split the weight evenly; all zero when every corner is solid.
fn fluid_weights(st: Stencil, fluid: array<f32, CORNERS>) -> array<f32, CORNERS> {
  var w : array<f32, CORNERS>;
  var s = 0.0;
  var cnt = 0.0;
  for (var c = 0u; c < CORNERS; c++) {
    w[c] = corner_weight(st, c) * fluid[c];
    s += w[c];
    cnt += fluid[c];
  }
  for (var c = 0u; c < CORNERS; c++) {
    if (s > 1.0e-6) {
      w[c] = w[c] / s;
    } else if (cnt > 0.0) {
      w[c] = fluid[c] / cnt;
    } else {
      w[c] = 0.0;
    }
  }
  return w;
}

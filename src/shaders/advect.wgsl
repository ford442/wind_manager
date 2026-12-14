// advect.wgsl — semi-Lagrangian advection of u, T, q, plus the optional
// Smagorinsky eddy diffusion and vorticity confinement (`eddy_viscosity`
// computes ν_t and |ω| first).

@group(0) @binding(1) var<storage, read> vel_src : array<VelCell>;
@group(0) @binding(2) var<storage, read> t_src : array<f32>;
@group(0) @binding(3) var<storage, read> q_src : array<f32>;
@group(0) @binding(4) var<storage, read_write> vel_dst : array<VelCell>;
@group(0) @binding(5) var<storage, read_write> t_dst : array<f32>;
@group(0) @binding(6) var<storage, read_write> q_dst : array<f32>;
@group(0) @binding(7) var<storage, read> solid : array<u32>;
// Per cell: (ν_t m²/s, |ω| 1/s), written by `eddy_viscosity`.
@group(0) @binding(8) var<storage, read_write> turb : array<vec2f>;

// --- Smagorinsky LES (src/physics/turbulence.ts, ref/wind_ref.cpp) -----------

// Filter width Δ = (Π h_a)^(1/DIM).
fn filter_width() -> f32 {
  return pow(cell_volume(), 1.0 / f32(DIM));
}

// ν_t = (C_s Δ)² |S|.
fn smagorinsky_nu(cs: f32, delta: f32, s_mag: f32) -> f32 {
  return (cs * delta) * (cs * delta) * s_mag;
}

// Largest ν_t the explicit diffusion stays stable with: NU_T_CFL / (dt Σ 1/h²).
fn eddy_viscosity_limit() -> f32 {
  let h = cell_h();
  var s = 0.0;
  for (var a = 0u; a < DIM; a++) {
    s += 1.0 / (h[a] * h[a]);
  }
  return NU_T_CFL / (P.dt * s);
}

fn vel3(k: i32) -> vec3f {
  var r = vec3f(0.0);
  let v = narrow(vel_src[k]);
  for (var a = 0u; a < DIM; a++) {
    r[a] = v[a];
  }
  return r;
}

// A neighbour's velocity: zero inside a solid (no slip), `own` past the
// domain edge (zero gradient).
fn nb_vel(o: VecNi, n: VecNi, own: vec3f) -> vec3f {
  if (!inside(o, n)) { return own; }
  let ko = cell_idx(o, n);
  if (solid[ko] != 0u) { return vec3f(0.0); }
  return vel3(ko);
}

// g[a][b] = ∂u_b/∂x_a by central differences (rows a ≥ DIM are zero).
fn velocity_gradient(c: VecNi, n: VecNi) -> array<vec3f, 3> {
  let own = vel3(cell_idx(c, n));
  let h = cell_h();
  var g : array<vec3f, 3>;
  for (var a = 0u; a < DIM; a++) {
    let e = axis_unit(a);
    g[a] = (nb_vel(c + e, n, own) - nb_vel(c - e, n, own)) / (2.0 * h[a]);
  }
  return g;
}

// |S| = √(2 S_ij S_ij), S_ij = ½ (∂u_i/∂x_j + ∂u_j/∂x_i).
fn strain_rate_magnitude(g: array<vec3f, 3>) -> f32 {
  var s2 = 0.0;
  for (var a = 0u; a < DIM; a++) {
    for (var b = 0u; b < DIM; b++) {
      let s = 0.5 * (g[a][b] + g[b][a]);
      s2 += s * s;
    }
  }
  return sqrt(2.0 * s2);
}

// ω = ∇ × u (the slice's is along z).
fn vorticity(g: array<vec3f, 3>) -> vec3f {
  return vec3f(g[1][2] - g[2][1], g[2][0] - g[0][2], g[0][1] - g[1][0]);
}

@compute @workgroup_size(WG_X, WG_Y, WG_Z)
fn eddy_viscosity(@builtin(global_invocation_id) gid: vec3u) {
  let n = grid_n();
  let c = cell_of_gid(gid);
  if (!inside(c, n)) { return; }
  let k = cell_idx(c, n);
  if (solid[k] != 0u) {
    turb[k] = vec2f(0.0);
    return;
  }
  let g = velocity_gradient(c, n);
  var nu = 0.0;
  if (P.les_cs > 0.0) {
    nu = min(smagorinsky_nu(P.les_cs, filter_width(), strain_rate_magnitude(g)), eddy_viscosity_limit());
  }
  turb[k] = vec2f(nu, length(vorticity(g)));
}

// |ω| of a neighbour, `own` where it is solid or outside.
fn nb_vort(o: VecNi, n: VecNi, own: f32) -> f32 {
  if (!inside(o, n)) { return own; }
  let ko = cell_idx(o, n);
  if (solid[ko] != 0u) { return own; }
  return turb[ko].y;
}

@compute @workgroup_size(WG_X, WG_Y, WG_Z)
fn advect(@builtin(global_invocation_id) gid: vec3u) {
  let n = grid_n();
  let c = cell_of_gid(gid);
  if (!inside(c, n)) { return; }
  let k = cell_idx(c, n);

  if (solid[k] != 0u) {
    // Not advected: no flow inside a solid. `boundaries` refills T/q from the
    // fluid neighbours so samplers near the wall see air values.
    vel_dst[k] = VelCell(0.0);
    t_dst[k] = t_src[k];
    q_dst[k] = q_src[k];
    return;
  }

  let pos = (VecN(c) + 0.5) * cell_h();
  let back = pos - narrow(vel_src[k]) * P.dt;
  let st = stencil_at(back, cell_h(), n);

  var vs : array<VecN, CORNERS>;
  var ts : array<f32, CORNERS>;
  var qs : array<f32, CORNERS>;
  var fl : array<f32, CORNERS>;
  for (var cn = 0u; cn < CORNERS; cn++) {
    let kk = cell_idx(corner(st, cn), n);
    vs[cn] = narrow(vel_src[kk]);
    ts[cn] = t_src[kk];
    qs[cn] = q_src[kk];
    fl[cn] = select(0.0, 1.0, solid[kk] == 0u);
  }

  // Solid corners hold zero velocity, so the plain blend is the wall's no-slip
  // value. Scalars blend fluid corners only: T/q never come out of a solid.
  var u_new = blend_v(st, vs);

  var t_new = t_src[k];
  var q_new = q_src[k];
  if (ADVECT_FLUID_MEAN) {
    // Volume: weighted mean of the fluid corners.
    var tsum = 0.0;
    var qsum = 0.0;
    var ws = 0.0;
    for (var cn = 0u; cn < CORNERS; cn++) {
      if (fl[cn] > 0.0) {
        let w = corner_weight(st, cn);
        tsum += w * ts[cn];
        qsum += w * qs[cn];
        ws += w;
      }
    }
    if (ws > 1.0e-6) {
      t_new = tsum / ws;
      q_new = qsum / ws;
    }
  } else {
    // Slice: renormalized fluid weights (an even split when the only fluid
    // corners have ~zero weight).
    let w = fluid_weights(st, fl);
    var wsum = w[0];
    for (var cn = 1u; cn < CORNERS; cn++) {
      wsum += w[cn];
    }
    if (!(wsum <= 0.0)) {
      var t = w[0] * ts[0];
      var q = w[0] * qs[0];
      for (var cn = 1u; cn < CORNERS; cn++) {
        t += w[cn] * ts[cn];
        q += w[cn] * qs[cn];
      }
      t_new = t;
      q_new = q;
    }
  }
  if (P.les_cs > 0.0) {
    // Eddy diffusion ∇·(ν_t ∇φ), explicit from the source fields; ν on a face
    // is the mean of its cells. Solid faces: no-slip for u (ghost velocity
    // 0), no flux of T/q; no flux through the domain edges. Scalars diffuse
    // at ν_t / Pr_t.
    let h = cell_h();
    let nu_c = turb[k].x;
    let u_c = narrow(vel_src[k]);
    var du = VecN(0.0);
    var dtt = 0.0;
    var dqq = 0.0;
    for (var a = 0u; a < DIM; a++) {
      let inv_h2 = 1.0 / (h[a] * h[a]);
      for (var s = 0u; s < 2u; s++) {
        let o = select(c + axis_unit(a), c - axis_unit(a), s == 1u);
        if (!inside(o, n)) { continue; }
        let ko = cell_idx(o, n);
        if (solid[ko] != 0u) {
          du -= nu_c * u_c * inv_h2;
          continue;
        }
        let nu_f = 0.5 * (nu_c + turb[ko].x) * inv_h2;
        du += nu_f * (narrow(vel_src[ko]) - u_c);
        dtt += nu_f * (t_src[ko] - t_src[k]);
        dqq += nu_f * (q_src[ko] - q_src[k]);
      }
    }
    u_new += P.dt * du;
    t_new += P.dt * dtt / PR_T;
    q_new += P.dt * dqq / PR_T;
  }
  if (P.vort_eps > 0.0) {
    // Vorticity confinement (Fedkiw et al. 2001), a NON-PHYSICAL visual knob:
    // f = ε Δ (N × ω), N = ∇|ω| / |∇|ω||, puts back the small eddies the
    // semi-Lagrangian step diffuses away.
    let h = cell_h();
    let w = vorticity(velocity_gradient(c, n));
    let wc = turb[k].y;
    var gw = vec3f(0.0);
    for (var a = 0u; a < DIM; a++) {
      let e = axis_unit(a);
      gw[a] = (nb_vort(c + e, n, wc) - nb_vort(c - e, n, wc)) / (2.0 * h[a]);
    }
    let len = length(gw);
    if (len > 1.0e-6) {
      let f = P.vort_eps * filter_width() * cross(gw / len, w);
      for (var a = 0u; a < DIM; a++) {
        u_new[a] += P.dt * f[a];
      }
    }
  }
  vel_dst[k] = widen(u_new);
  if (RELAX_IN_ADVECT) {
    // Relaxing toward ambient here (not in `buoyancy`) lets buoyancy read T/q
    // neighbours that no thread is writing.
    t_new = t_new + (P.t_amb - t_new) * P.relax * P.dt;
    q_new = q_new + (P.q_amb - q_new) * P.relax * P.dt;
  }
  t_dst[k] = t_new;
  q_dst[k] = q_new;
}

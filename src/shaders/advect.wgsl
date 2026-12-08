// advect.wgsl — semi-Lagrangian advection of u, T, q.

@group(0) @binding(1) var<storage, read> vel_src : array<VelCell>;
@group(0) @binding(2) var<storage, read> t_src : array<f32>;
@group(0) @binding(3) var<storage, read> q_src : array<f32>;
@group(0) @binding(4) var<storage, read_write> vel_dst : array<VelCell>;
@group(0) @binding(5) var<storage, read_write> t_dst : array<f32>;
@group(0) @binding(6) var<storage, read_write> q_dst : array<f32>;
@group(0) @binding(7) var<storage, read> solid : array<u32>;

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
  vel_dst[k] = widen(blend_v(st, vs));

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
  if (RELAX_IN_ADVECT) {
    // Relaxing toward ambient here (not in `buoyancy`) lets buoyancy read T/q
    // neighbours that no thread is writing.
    t_new = t_new + (P.t_amb - t_new) * P.relax * P.dt;
    q_new = q_new + (P.q_amb - q_new) * P.relax * P.dt;
  }
  t_dst[k] = t_new;
  q_dst[k] = q_new;
}

// coalesce.wgsl — stochastic collision–coalescence of drops sharing a cell
// (the super-droplet method of Shima et al. 2009, Q. J. R. Meteorol. Soc.
// 135: 1307–1320), for the slice (DIM = 2) and the yard volume (DIM = 3).
// Runs after `update` when coalescence is on:
//
//   coal_clear    one thread per cell: empty the cell's pairing slot and count;
//   coal_pair     one thread per drop: count the drops per cell and pair them
//                 off through the slot (the first parks itself there, the next
//                 takes it), at most ⌊n/2⌋ disjoint pairs per cell;
//   coal_collide  one thread per pair, on its first member: with probability
//                 p = ξ_max K Δt / ΔV · [n(n−1)/2] / ⌊n/2⌋ the pair coalesces.
//
// K = E π (r₁ + r₂)² |v₁ − v₂| is the geometric sweep-out kernel with a
// constant collection efficiency E (P.coal_eff). A slice drop is one real
// drop (ξ = 1): a coalescence kills one and grows the other to
// (r₁³ + r₂³)^(1/3). Mass and momentum are conserved. CPU twin:
// src/physics/coalescence.ts.

@group(0) @binding(1) var<storage, read_write> drops : array<Droplet>;
// Per cell: [parked drop index (NO_DROP when empty), drop count].
@group(0) @binding(2) var<storage, read_write> coal_cells : array<atomic<u32>>;
// Per drop: the partner it collides with, or NO_DROP.
@group(0) @binding(3) var<storage, read_write> partner : array<u32>;
// Declared for solver.wgsl's helpers; no entry point here reads it.
@group(0) @binding(7) var<storage, read> solid : array<u32>;

const NO_DROP : u32 = 0xFFFFFFFFu;

// Collision kernel (m³/s): E π (r₁ + r₂)² |Δv|.
fn collision_kernel(r1: f32, r2: f32, dv: f32, eff: f32) -> f32 {
  let rs = r1 + r2;
  return eff * PI * rs * rs * dv;
}

// Probability that one sampled pair coalesces in dt: ξ_max K dt / ΔV scaled
// up from the ⌊n/2⌋ sampled pairs to all n(n−1)/2 (Shima et al. eq. 13).
fn coalescence_probability(kern: f32, xi_max: f32, dt: f32, dv: f32, n: f32) -> f32 {
  let pairs = max(floor(0.5 * n), 1.0);
  return xi_max * kern * dt / dv * (0.5 * n * (n - 1.0)) / pairs;
}

// Radius of a drop holding the water of `g` drops of radius r_a and one of r_b.
fn coalesced_radius(r_a: f32, r_b: f32, g: f32) -> f32 {
  return pow(g * r_a * r_a * r_a + r_b * r_b * r_b, 1.0 / 3.0);
}

// The cell a drop is in, or -1 outside the grid.
fn drop_cell(pos: VecN) -> i32 {
  let n = grid_n();
  let c = VecNi(floor(pos / cell_h()));
  if (!inside(c, n)) { return -1; }
  return cell_idx(c, n);
}

@compute @workgroup_size(64)
fn coal_clear(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= cell_count()) { return; }
  atomicStore(&coal_cells[2u * gid.x], NO_DROP);
  atomicStore(&coal_cells[2u * gid.x + 1u], 0u);
}

@compute @workgroup_size(128)
fn coal_pair(@builtin(global_invocation_id) gid: vec3u) {
  let di = gid.x;
  if (di >= P.max_droplets) { return; }
  partner[di] = NO_DROP;
  let d = drops[di];
  if (!drop_alive(d)) { return; }
  let k = drop_cell(d.pos);
  if (k < 0) { return; }
  let slot = 2 * k;
  atomicAdd(&coal_cells[slot + 1], 1u);
  // Park here, or take the drop parked here. A few tries cover the races
  // between drops arriving together; a drop that loses them all sits out.
  for (var tries = 0u; tries < 8u; tries++) {
    let cur = atomicLoad(&coal_cells[slot]);
    if (cur == NO_DROP) {
      if (atomicCompareExchangeWeak(&coal_cells[slot], NO_DROP, di).exchanged) { return; }
    } else {
      if (atomicCompareExchangeWeak(&coal_cells[slot], cur, NO_DROP).exchanged) {
        partner[di] = cur;
        return;
      }
    }
  }
}

@compute @workgroup_size(128)
fn coal_collide(@builtin(global_invocation_id) gid: vec3u) {
  let di = gid.x;
  if (di >= P.max_droplets) { return; }
  let dj = partner[di];
  if (dj == NO_DROP) { return; }
  var a = drops[di];
  var b = drops[dj];
  let k = drop_cell(a.pos);
  if (k < 0) { return; }
  let n_cell = f32(atomicLoad(&coal_cells[2 * k + 1]));

  // j: the member with the larger multiplicity, k: the other (Shima's names).
  var j = a;
  var kk = b;
  let a_is_j = drop_mult(a) >= drop_mult(b);
  if (!a_is_j) {
    j = b;
    kk = a;
  }
  let xi_j = drop_mult(j);
  let xi_k = drop_mult(kk);
  let kern = collision_kernel(j.radius, kk.radius, length(j.vel - kk.vel), P.coal_eff);
  let p = coalescence_probability(kern, xi_j, P.dt, cell_volume(), n_cell);
  var seed = pcg(P.seed ^ (di * 0x2C1B3C6Du + 0x297A2D39u));
  let g = min(floor(p) + select(0.0, 1.0, rand01(&seed) < fract(p)), floor(xi_j / xi_k));
  if (g <= 0.0) { return; }

  // Each k-drop swallows g j-drops: mass and momentum conserved.
  let m_j = j.radius * j.radius * j.radius;
  let m_k = kk.radius * kk.radius * kk.radius;
  let v_new = (g * m_j * j.vel + m_k * kk.vel) / (g * m_j + m_k);
  let r_new = coalesced_radius(j.radius, kk.radius, g);
  let left = xi_j - g * xi_k;
  if (left > 1.0e-6 * xi_j) {
    set_mult(&j, left);
    kk.radius = r_new;
    kk.vel = v_new;
  } else {
    // Every j-drop was used: split the k-drops over both parcels.
    let half = floor(0.5 * xi_k);
    set_mult(&j, half);
    set_mult(&kk, xi_k - half);
    j.radius = r_new;
    kk.radius = r_new;
    j.vel = v_new;
    kk.vel = v_new;
  }
  if (a_is_j) {
    drops[di] = j;
    drops[dj] = kk;
  } else {
    drops[di] = kk;
    drops[dj] = j;
  }
}

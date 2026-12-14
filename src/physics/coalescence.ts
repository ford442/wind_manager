/**
 * Collision–coalescence of drops that share a cell (the super-droplet method
 * of Shima et al. 2009), CPU twin of src/shaders/coalesce.wgsl and of
 * ref/wind_ref.cpp. Radii in metres, multiplicities in real drops per
 * computational drop (1 in the slice).
 *
 *   K = E π (r₁ + r₂)² |v₁ − v₂|                       sweep-out kernel (m³/s)
 *   p = ξ_max K Δt / ΔV · [n(n−1)/2] / ⌊n/2⌋           one sampled pair, n drops in the cell
 */

/** Collision kernel (m³/s) with a constant collection efficiency `eff`. */
export function collisionKernel(r1: number, r2: number, dv: number, eff: number): number {
  const rs = r1 + r2;
  return eff * Math.PI * rs * rs * dv;
}

/** Probability that one of the ⌊n/2⌋ sampled pairs of a cell coalesces in dt. */
export function coalescenceProbability(kern: number, xiMax: number, dt: number, cellVolume: number, n: number): number {
  const pairs = Math.max(Math.floor(0.5 * n), 1);
  return xiMax * kern * dt / cellVolume * (0.5 * n * (n - 1)) / pairs;
}

/** Radius of a drop holding the water of `g` drops of radius rA and one of rB. */
export function coalescedRadius(rA: number, rB: number, g: number): number {
  return Math.cbrt(g * rA * rA * rA + rB * rB * rB);
}

export interface SuperDroplet {
  mult: number;
  radius: number;
  vel: number[];
}

/**
 * Apply `gamma` coalescences to a pair (Shima et al. §5.1.3, as coal_collide
 * does): each drop of the lower-multiplicity member swallows γ̃ = min(γ,
 * ⌊ξ_j / ξ_k⌋) of the other's; when that uses up the other member, the result
 * is split over both. Mass and momentum are conserved. Returns the pair in
 * the order given.
 */
export function coalescePair(a: SuperDroplet, b: SuperDroplet, gamma: number): [SuperDroplet, SuperDroplet] {
  const aIsJ = a.mult >= b.mult;
  const j = { ...(aIsJ ? a : b), vel: [...(aIsJ ? a : b).vel] };
  const k = { ...(aIsJ ? b : a), vel: [...(aIsJ ? b : a).vel] };
  const g = Math.min(gamma, Math.floor(j.mult / k.mult));
  if (g <= 0) return [a, b];
  const mJ = j.radius ** 3;
  const mK = k.radius ** 3;
  const vNew = j.vel.map((vj, i) => (g * mJ * vj + mK * k.vel[i]!) / (g * mJ + mK));
  const rNew = coalescedRadius(j.radius, k.radius, g);
  const left = j.mult - g * k.mult;
  if (left > 1e-6 * j.mult) {
    j.mult = left;
    k.radius = rNew;
    k.vel = vNew;
  } else {
    const half = Math.floor(0.5 * k.mult);
    j.mult = half;
    k.mult -= half;
    j.radius = rNew;
    k.radius = rNew;
    j.vel = [...vNew];
    k.vel = vNew;
  }
  return aIsJ ? [j, k] : [k, j];
}

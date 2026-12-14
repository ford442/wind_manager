import { PHYS } from './constants';

/**
 * Smagorinsky LES closure, CPU twin of `eddy_viscosity` / `advect` in
 * src/shaders/advect.wgsl (and of ref/wind_ref.cpp). `grad[a][b]` is
 * ∂u_b/∂x_a; a 2D slice passes 2 × 2.
 *
 *   ν_t = (C_s Δ)² |S|,  |S| = √(2 S_ij S_ij),  S_ij = ½ (∂u_i/∂x_j + ∂u_j/∂x_i),
 *   Δ = (Π h_a)^(1/DIM),  ν_t ≤ NU_T_CFL / (dt Σ 1/h_a²)
 */
export function filterWidth(h: readonly number[]): number {
  return Math.pow(h.reduce((a, b) => a * b, 1), 1 / h.length);
}

export function strainRateMagnitude(grad: readonly (readonly number[])[]): number {
  const d = grad.length;
  let s2 = 0;
  for (let a = 0; a < d; a++) {
    for (let b = 0; b < d; b++) {
      const s = 0.5 * (grad[a]![b]! + grad[b]![a]!);
      s2 += s * s;
    }
  }
  return Math.sqrt(2 * s2);
}

export function smagorinskyNu(cs: number, delta: number, sMag: number): number {
  return (cs * delta) * (cs * delta) * sMag;
}

/** Largest ν_t the explicit diffusion step stays stable with (scalars diffuse at ν_t / Pr_t). */
export function eddyViscosityLimit(dt: number, h: readonly number[]): number {
  return PHYS.NU_T_CFL / (dt * h.reduce((s, x) => s + 1 / (x * x), 0));
}

/**
 * Vorticity confinement force f = ε Δ (N × ω), N = ∇|ω| / |∇|ω|| (0 where
 * |∇|ω|| ≤ 1e-6), as `advect` applies it. NOT physics: a visual knob.
 */
export function confinementForce(
  eps: number, delta: number, gradAbsOmega: readonly number[], omega: readonly number[],
): [number, number, number] {
  const [gx = 0, gy = 0, gz = 0] = gradAbsOmega;
  const [wx = 0, wy = 0, wz = 0] = omega;
  const len = Math.hypot(gx, gy, gz);
  if (len <= 1e-6) return [0, 0, 0];
  const s = eps * delta;
  const n = [gx / len, gy / len, gz / len] as const;
  return [s * (n[1] * wz - n[2] * wy), s * (n[2] * wx - n[0] * wz), s * (n[0] * wy - n[1] * wx)];
}

/** |ω|: 2D |∂v/∂x − ∂u/∂y|, 3D the norm of curl u. */
export function vorticityMagnitude(grad: readonly (readonly number[])[]): number {
  const g = (a: number, b: number) => grad[a]![b]!;
  if (grad.length === 2) return Math.abs(g(0, 1) - g(1, 0));
  return Math.hypot(g(1, 2) - g(2, 1), g(2, 0) - g(0, 2), g(0, 1) - g(1, 0));
}

/**
 * Drop-size distributions for water emitters, shared by both apps.
 *
 * An emitter's radii are drawn from one of three distributions, truncated to
 * the emitter's [rMin, rMax]:
 *
 * - `loguniform` — r = r_min (r_max / r_min)^U, the original sampler (and the
 *   default, so old states and presets spray as before);
 * - `lognormal` — ln r ~ N(ln r_med, ln² σ_g): median radius `dScale`, geometric
 *   standard deviation σ_g = `dShape`;
 * - `rosin-rammler` — F(r) = 1 − exp(−(r / X)^n): characteristic radius
 *   X = `dScale` (63.2 % of drops are smaller), spread n = `dShape`.
 *
 * Truncation is exact inverse-CDF sampling: the CPU computes the CDF at the
 * bounds once per emitter (`truncationBounds`), the GPU maps its uniform
 * U ∈ [0, 1) onto [F(r_min), F(r_max)) and applies the quantile
 * (`sample_radius` in droplets.wgsl, mirrored by `sampleRadius` here).
 *
 * The log-normal quantile needs erf⁻¹; WGSL has none, so both sides use
 * Giles' single-precision approximation ("Approximating the erfinv
 * function", GPU Computing Gems, 2011; relative error < 1.3e-7), whose
 * coefficients ref/ pins. The normal CDF is CPU-only (truncation bounds).
 */
export type DropSizeDist = 'loguniform' | 'lognormal' | 'rosin-rammler';

export const DROP_SIZE_DISTS: readonly DropSizeDist[] = ['loguniform', 'lognormal', 'rosin-rammler'];

/** `Emitter.dist` in dim2.wgsl / dim3.wgsl. */
export const DIST_CODE: Readonly<Record<DropSizeDist, number>> = {
  loguniform: 0,
  lognormal: 1,
  'rosin-rammler': 2,
};

export const DIST_LABEL: Readonly<Record<DropSizeDist, string>> = {
  loguniform: 'Log-uniform (flat in ln r)',
  lognormal: 'Log-normal (median, σ_g)',
  'rosin-rammler': 'Rosin–Rammler (X, n)',
};

/** What an emitter says about its drop sizes (µm, as the UI shows them). */
export interface DropSizeSpec {
  rMinUm: number;
  rMaxUm: number;
  dist: DropSizeDist;
  /** Log-normal median radius / Rosin–Rammler characteristic radius X (µm). */
  dScaleUm: number;
  /** Log-normal σ_g (> 1) / Rosin–Rammler spread n (> 0). */
  dShape: number;
}

export const DROP_SIZE_DEFAULTS = { dist: 'loguniform', dScaleUm: 200, dShape: 2 } as const;

/** Valid ranges for the distribution parameters (clamped on load). */
export const DROP_SIZE_RANGES = {
  dScaleUm: { min: 5, max: 2000 },
  dShape: { lognormal: { min: 1.05, max: 4 }, 'rosin-rammler': { min: 0.8, max: 6 } },
} as const;

export function isDropSizeDist(v: unknown): v is DropSizeDist {
  return v === 'loguniform' || v === 'lognormal' || v === 'rosin-rammler';
}

/** Pull the distribution parameters into range (bounds ordered, shape valid for the kind). */
export function clampDropSize(s: DropSizeSpec): void {
  if (!isDropSizeDist(s.dist)) s.dist = DROP_SIZE_DEFAULTS.dist;
  const sc = DROP_SIZE_RANGES.dScaleUm;
  s.dScaleUm = Number.isFinite(s.dScaleUm) ? Math.max(sc.min, Math.min(sc.max, s.dScaleUm)) : DROP_SIZE_DEFAULTS.dScaleUm;
  const sh = s.dist === 'rosin-rammler' ? DROP_SIZE_RANGES.dShape['rosin-rammler'] : DROP_SIZE_RANGES.dShape.lognormal;
  s.dShape = Number.isFinite(s.dShape) ? Math.max(sh.min, Math.min(sh.max, s.dShape)) : DROP_SIZE_DEFAULTS.dShape;
}

// --- special functions -------------------------------------------------------

/**
 * erf⁻¹(x) for x ∈ (−1, 1): Giles' single-precision polynomial. Twin of
 * `erfinv_approx` in droplets.wgsl and ref/wind_ref.cpp.
 */
export function erfinvApprox(x: number): number {
  let w = -Math.log((1.0 - x) * (1.0 + x));
  let p: number;
  if (w < 5.0) {
    w = w - 2.5;
    p = 2.81022636e-8;
    p = 3.43273939e-7 + p * w;
    p = -3.5233877e-6 + p * w;
    p = -4.39150654e-6 + p * w;
    p = 0.00021858087 + p * w;
    p = -0.00125372503 + p * w;
    p = -0.00417768164 + p * w;
    p = 0.246640727 + p * w;
    p = 1.50140941 + p * w;
  } else {
    w = Math.sqrt(w) - 3.0;
    p = -0.000200214257;
    p = 0.000100950558 + p * w;
    p = 0.00134934322 + p * w;
    p = -0.00367342844 + p * w;
    p = 0.00573950773 + p * w;
    p = -0.0076224613 + p * w;
    p = 0.00943887047 + p * w;
    p = 1.00167406 + p * w;
    p = 2.83297682 + p * w;
  }
  return p * x;
}

/** Standard normal quantile Φ⁻¹(u) = √2 erf⁻¹(2u − 1). */
export function probit(u: number): number {
  return Math.SQRT2 * erfinvApprox(2.0 * u - 1.0);
}

/**
 * erfc(x) with fractional error < 1.2e-7 everywhere (Numerical Recipes'
 * Chebyshev fit). CPU only: the truncation bounds.
 */
export function erfc(x: number): number {
  const z = Math.abs(x);
  const t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418
    + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587
    + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? r : 2 - r;
}

/** Standard normal CDF Φ(z). */
export function normalCdf(z: number): number {
  return 0.5 * erfc(-z / Math.SQRT2);
}

/** Γ(x) for x > 0 (Lanczos, g = 7, n = 9; ~1e-15 relative). */
export function gamma(x: number): number {
  if (x < 0.5) return Math.PI / (Math.sin(Math.PI * x) * gamma(1 - x));
  const c = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
    1.5056327351493116e-7,
  ];
  const z = x - 1;
  let a = c[0]!;
  const t = z + 7.5;
  for (let i = 1; i < 9; i++) a += c[i]! / (z + i);
  return Math.sqrt(2 * Math.PI) * Math.pow(t, z + 0.5) * Math.exp(-t) * a;
}

// --- distributions (radii in metres) -------------------------------------------

const um = (v: number): number => v * 1e-6;

/** Untruncated CDF F(r) of the spec's distribution (log-uniform: over [rMin, rMax]). */
export function dropSizeCdf(s: DropSizeSpec, r: number): number {
  const lo = um(s.rMinUm);
  const hi = um(s.rMaxUm);
  switch (s.dist) {
    case 'lognormal':
      return normalCdf(Math.log(r / um(s.dScaleUm)) / Math.log(s.dShape));
    case 'rosin-rammler':
      return 1 - Math.exp(-Math.pow(r / um(s.dScaleUm), s.dShape));
    case 'loguniform':
      return hi > lo ? Math.min(1, Math.max(0, Math.log(r / lo) / Math.log(hi / lo))) : 0;
  }
}

/** [F(r_min), F(r_max)]: the GPU maps U onto this interval before the quantile. */
export function truncationBounds(s: DropSizeSpec): { uLo: number; uHi: number } {
  if (s.dist === 'loguniform') return { uLo: 0, uHi: 1 };
  return { uLo: dropSizeCdf(s, um(s.rMinUm)), uHi: dropSizeCdf(s, um(s.rMaxUm)) };
}

/** Log-normal quantile r_med · σ_g^Φ⁻¹(u) (m). Twin of `lognormal_quantile` (droplets.wgsl). */
export function lognormalQuantile(u: number, rMed: number, sigmaG: number): number {
  return rMed * Math.exp(Math.log(sigmaG) * probit(u));
}

/** Rosin–Rammler quantile X (−ln(1 − u))^(1/n) (m). Twin of `rosin_rammler_quantile`. */
export function rosinRammlerQuantile(u: number, x: number, n: number): number {
  return x * Math.pow(-Math.log(1.0 - u), 1.0 / n);
}

/** Smallest / largest u the quantile is evaluated at (f32-safe, as in WGSL). */
export const U_EPS_LO = 1.0e-7;
export const U_EPS_HI = 0.99999988;

/**
 * The radius (m) the GPU's `sample_radius` returns for uniform `u` ∈ [0, 1),
 * truncated to [rMin, rMax].
 */
export function sampleRadius(s: DropSizeSpec, u: number, bounds = truncationBounds(s)): number {
  const lo = um(s.rMinUm);
  const hi = um(s.rMaxUm);
  if (s.dist === 'loguniform') return lo * Math.pow(hi / lo, u);
  const v = Math.min(U_EPS_HI, Math.max(U_EPS_LO, bounds.uLo + (bounds.uHi - bounds.uLo) * u));
  const r = s.dist === 'lognormal'
    ? lognormalQuantile(v, um(s.dScaleUm), s.dShape)
    : rosinRammlerQuantile(v, um(s.dScaleUm), s.dShape);
  return Math.min(hi, Math.max(lo, r));
}

/** Closed-form raw moment E[r^k] of an untruncated log-normal: r_med^k exp(k² ln²σ_g / 2). */
export function lognormalMoment(k: number, rMed: number, sigmaG: number): number {
  const s = Math.log(sigmaG);
  return Math.pow(rMed, k) * Math.exp(0.5 * k * k * s * s);
}

/** Closed-form raw moment E[r^k] of an untruncated Rosin–Rammler: X^k Γ(1 + k/n). */
export function rosinRammlerMoment(k: number, x: number, n: number): number {
  return Math.pow(x, k) * gamma(1 + k / n);
}

/**
 * E[r^k] (m^k) of what the emitter actually sprays (truncated), by midpoint
 * quadrature of the sampler over u. Exact for the sampler as implemented, so
 * the water-flow readout matches the GPU.
 */
export function sampledMoment(s: DropSizeSpec, k: number, samples = 2048): number {
  const b = truncationBounds(s);
  let sum = 0;
  for (let i = 0; i < samples; i++) sum += Math.pow(sampleRadius(s, (i + 0.5) / samples, b), k);
  return sum / samples;
}

/** Sauter mean radius r₃₂ = E[r³] / E[r²] (m) of what the emitter sprays. */
export function sauterRadius(s: DropSizeSpec): number {
  return sampledMoment(s, 3) / sampledMoment(s, 2);
}

/** Mean drop mass (kg) of what the emitter sprays. */
export function meanDropMassKg(s: DropSizeSpec): number {
  return 1000 * (4 / 3) * Math.PI * sampledMoment(s, 3);
}

/**
 * Ambient wind: the uniform air motion far from the spray, and what the open
 * edges of the domain do with it (docs/physics.md "Ambient wind").
 *
 * Direction is meteorological: where the wind blows FROM, in degrees clockwise
 * from north (90: an east wind, blowing west). Solver axes are x east, y up,
 * z south (right-handed), so the slice (x, y) is an east–west section seen
 * from the south, and the yard's back fence (z = 0) is its north side.
 *
 * The rules below are the CPU twins of the shaders (pinned by
 * scripts/check-ref-parity.mjs); calm (0, 0) leaves every one of them a no-op.
 */

export interface WindParams {
  /** m/s; 0 is calm. */
  windSpeed: number;
  /** Degrees clockwise from north that the wind blows from. */
  windFromDeg: number;
}

/** Horizontal solver velocity (m/s): x east, z south. */
export interface WindVector {
  x: number;
  z: number;
}

/** Share of the departure from ambient a side cell keeps of its normal velocity (buoyancy.wgsl). */
export const EDGE_KEEP = 0.92;

/** A component this small relative to the speed is a cardinal direction's zero (sin 180° ≠ 0 in floats). */
const SNAP = 1e-9;

/** "Wind from" → the velocity the air moves with. Calm, or a non-finite input, is exactly (0, 0). */
export function windVector(p: WindParams): WindVector {
  const { windSpeed: speed, windFromDeg: deg } = p;
  if (!(speed > 0) || !Number.isFinite(speed) || !Number.isFinite(deg)) return { x: 0, z: 0 };
  const r = (deg * Math.PI) / 180;
  const snap = (v: number) => (Math.abs(v) < SNAP ? 0 : speed * v);
  return { x: snap(-Math.sin(r)), z: snap(Math.cos(r)) };
}

/**
 * The velocity field a reset starts from when there is wind: `w` in every fluid
 * cell (`mask` 0), `stride` floats per cell (2: the slice; 4: the volume's
 * xyz + pad). Calm runs start from zeros, as they always did.
 */
export function windField(w: WindVector, mask: ArrayLike<number>, stride: 2 | 4): Float32Array<ArrayBuffer> {
  const out = new Float32Array(mask.length * stride);
  for (let k = 0; k < mask.length; k++) {
    if (mask[k] !== 0) continue;
    out[k * stride] = w.x;
    if (stride === 4) out[k * stride + 2] = w.z;
  }
  return out;
}

/** 16-point compass name of a direction in degrees clockwise from north. */
export function compassPoint(deg: number): string {
  const points = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW'];
  return points[Math.round((((deg % 360) + 360) % 360) / 22.5) % 16]!;
}

/**
 * Whether cell `c` of an `n` grid lies on an upwind side: the wind (`w`, one
 * component per axis; y is up) enters the domain there. Such a cell is
 * prescribed: the ambient wind and ambient T and q. Every other open side is
 * zero-gradient. Twin of `wind_inflow` in buoyancy.wgsl.
 */
export function windInflow(c: readonly number[], n: readonly number[], w: readonly number[]): boolean {
  for (let a = 0; a < n.length; a++) {
    if (a === 1) continue;
    if ((c[a] === 0 && w[a]! > 0) || (c[a] === n[a]! - 1 && w[a]! < 0)) return true;
  }
  return false;
}

/**
 * The sponge of a zero-gradient side cell: `v`, the normal velocity copied
 * from inside, loses 8 % of its departure from the ambient component `w`.
 * Twin of the side copy in buoyancy.wgsl.
 */
export function edgeSponge(v: number, w: number): number {
  return w === 0 ? v * EDGE_KEEP : w + EDGE_KEEP * (v - w);
}

/**
 * Velocity damping toward the ambient wind (buoyancy.wgsl): u ← w + (u − w)(1 − damp dt).
 */
export function dampToward(u: number, w: number, damp: number, dt: number): number {
  return w + (u - w) * (1 - damp * dt);
}

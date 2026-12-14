import { PHYS } from '../physics/constants';
import { qSat } from '../physics/params';

/**
 * Closed-form estimates the measured diagnostics are shown against. Each uses
 * the solver's own constants and saturation curve (`q_sat` in common.wgsl,
 * `qSat` here), so a mismatch is the flow, not the thermodynamics.
 */

/** Gravity (m/s²): `G_ACC` in src/shaders/common.wgsl (test/analysis/theory.test.ts checks it). */
export const G_ACC = 9.81;

/**
 * Froude numbers U / √(g′h) of a gravity current. Benjamin (1968): an
 * energy-conserving current filling half a channel moves at 1/√2; the limit
 * of a thin current under a deep ambient is √2 (von Kármán 1940). Observed
 * thunderstorm outflows and lab currents mostly fall between, near 0.7–1.
 */
export const FROUDE_BENJAMIN = Math.SQRT1_2;
export const FROUDE_DEEP = Math.SQRT2;

/**
 * Wet-bulb temperature (°C) of air at `tC` °C and `rhPct` % at sea-level
 * pressure: the T_w where evaporating water to saturation absorbs exactly the
 * air's sensible heat, c_p (T − T_w) = L_v (q_sat(T_w) − q). The coldest air
 * evaporative cooling alone can make; the spray's cold pool cannot be colder.
 */
export function wetBulb(tC: number, rhPct: number): number {
  const q = (Math.max(0, Math.min(100, rhPct)) / 100) * qSat(tC);
  const f = (tw: number) => PHYS.CP_AIR * (tC - tw) - PHYS.L_VAP * (qSat(tw) - q);
  // f decreases in T_w; f(T) = −L_v (q_sat(T) − q) ≤ 0 and f(T − 80) > 0.
  let lo = tC - 80;
  let hi = tC;
  for (let i = 0; i < 80; i++) {
    const mid = 0.5 * (lo + hi);
    if (f(mid) > 0) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

/** Density-current front speed U = k √(g′ h) (m/s); 0 when g′h ≤ 0. */
export function densityCurrentSpeed(gPrime: number, depth: number, k: number): number {
  const gh = gPrime * depth;
  return gh > 0 ? k * Math.sqrt(gh) : 0;
}

/** Reduced gravity g′ = g ΔT_v / T_v (m/s²) for a virtual-temperature deficit `dTv` (K) below `tvAmbK`. */
export function reducedGravity(dTv: number, tvAmbK: number): number {
  return (G_ACC * dTv) / tvAmbK;
}

/** Virtual temperature (K): `virt_temp` in common.wgsl. */
export function virtualTemperature(tC: number, q: number): number {
  return (tC + 273.15) * (1 + 0.61 * q);
}

/**
 * Least-squares slope dy/dt over the samples within `window` seconds of the
 * last one (m/s for a front position). Null until the window holds at least
 * `minSamples` points spanning half the window, or when y is not finite.
 */
export function slope(
  t: ArrayLike<number>,
  y: ArrayLike<number | null>,
  window: number,
  minSamples = 4,
): number | null {
  const n = t.length;
  if (n < minSamples) return null;
  const tEnd = t[n - 1]!;
  let st = 0, sy = 0, stt = 0, sty = 0, m = 0;
  let tFirst = tEnd;
  for (let i = n - 1; i >= 0; i--) {
    const ti = t[i]!;
    if (tEnd - ti > window) break;
    const yi = y[i];
    if (yi === null || yi === undefined || !Number.isFinite(yi)) return null;
    const dt = ti - tEnd;
    st += dt; sy += yi; stt += dt * dt; sty += dt * yi; m++;
    tFirst = ti;
  }
  if (m < minSamples || tEnd - tFirst < 0.5 * window) return null;
  const den = m * stt - st * st;
  if (den <= 0) return null;
  return (m * sty - st * sy) / den;
}

/** Latent heat (J) taken up by evaporating `kg` of water. */
export function latentHeat(kg: number): number {
  return PHYS.L_VAP * kg;
}

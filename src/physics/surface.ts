import { PHYS } from './constants';
import { qSat } from './params';

/**
 * Surface energy balance of a thin ground skin (lawn + the top millimetres of
 * soil), CPU twin of `surface_energy` in apply_scatter.wgsl and of
 * ref/wind_ref.cpp. Temperatures in °C, fluxes in W/m².
 *
 *   C dT_s/dt = SW − LW(T_s) − H − G − L·E
 *   SW = (1 − α) (S cos i · τ + f_dif S sin e)       absorbed sunlight (CPU, per column)
 *   LW = ε σ (T_s⁴ − (T_amb − ΔT_sky)⁴)              net longwave
 *   H  = (h_free + h_forced |u|) (T_s − T_air)        sensible heat into the air cell above
 *   G  = λ (T_s − T_amb)                              conduction into the soil
 *   E  = ρ v_e w (q_sat(T_s) − q_air)⁺               evaporation from wet ground (kg/m²/s)
 */
const K0 = 273.15;

export function longwaveNet(tsC: number, tAmbC: number): number {
  const ts = tsC + K0;
  const sky = tAmbC - PHYS.SEB_SKY_DEPRESSION + K0;
  return PHYS.SEB_EMISSIVITY * PHYS.SIGMA_SB * (ts * ts * ts * ts - sky * sky * sky * sky);
}

export function heatTransferCoeff(speed: number): number {
  return PHYS.SEB_H_FREE + PHYS.SEB_H_FORCED * speed;
}

/** Absorbed shortwave (W/m²) for direct irradiance `flux` hitting at cos i, with transmittance τ. */
export function absorbedShortwave(flux: number, cosIncidence: number, transmittance: number, sinElevation: number): number {
  return (1 - PHYS.SEB_ALBEDO)
    * (flux * Math.max(0, cosIncidence) * transmittance + PHYS.SEB_DIFFUSE * flux * Math.max(0, sinElevation));
}

export interface SkinStep {
  /** New skin temperature (°C). */
  ts: number;
  /** Sensible heat into the air (W/m²), with the new T_s. */
  h: number;
  /** Evaporation (kg/m²/s). */
  e: number;
}

/** One semi-implicit step (LW linearized about T_s; H and G implicit). */
export function skinStep(
  ts: number, sw: number, ta: number, qa: number, wet: number, speed: number, tAmb: number, dt: number,
): SkinStep {
  const tk = ts + K0;
  const a = 4 * PHYS.SEB_EMISSIVITY * PHYS.SIGMA_SB * tk * tk * tk;
  const lw = longwaveNet(ts, tAmb);
  const hc = heatTransferCoeff(speed);
  const e = PHYS.RHO_AIR * PHYS.WET_EVAP_VEL * wet * Math.max(0, qSat(ts) - qa);
  const cdt = PHYS.SEB_SKIN_C / dt;
  const next = (cdt * ts + sw - lw + a * ts + hc * ta + PHYS.SEB_SOIL_G * tAmb - PHYS.L_VAP * e)
    / (cdt + a + hc + PHYS.SEB_SOIL_G);
  return { ts: next, h: hc * (next - ta), e };
}

/**
 * Dry skin in still air at T_air = T_amb, in equilibrium with `sw`:
 * SW − LW(T_s) − (h_free + λ)(T_s − T_amb) = 0 (Newton). The skin starts here
 * on reset: the afternoon has been going on for hours.
 */
export function skinEquilibrium(sw: number, tAmb: number): number {
  const k = PHYS.SEB_H_FREE + PHYS.SEB_SOIL_G;
  let t = tAmb;
  for (let i = 0; i < 50; i++) {
    const tk = t + K0;
    const f = sw - longwaveNet(t, tAmb) - k * (t - tAmb);
    const df = -4 * PHYS.SEB_EMISSIVITY * PHYS.SIGMA_SB * tk * tk * tk - k;
    const step = f / df;
    t -= step;
    if (Math.abs(step) < 1e-12) break;
  }
  return t;
}

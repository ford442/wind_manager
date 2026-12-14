import { PHYS } from './constants';

/**
 * Canopy physics, CPU twin of the canopy terms in buoyancy.wgsl (drag),
 * droplets.wgsl (interception) and apply_scatter.wgsl (`canopy_evaporate`),
 * and of ref/wind_ref.cpp. LAD is the one-sided leaf area density (m²/m³).
 */

/** Porous drag force per unit mass F = −C_d · LAD · |u| u (m/s²). */
export function canopyDragForce(u: readonly number[], cd: number, lad: number): number[] {
  const s = Math.hypot(...u);
  return u.map((c) => -cd * lad * s * c);
}

/** Semi-implicit drag step: u ← u / (1 + dt · C_d · LAD · |u|). Returns the factor. */
export function canopyDragFactor(speed: number, cd: number, lad: number, dt: number): number {
  return 1 / (1 + dt * cd * lad * speed);
}

/** Two-sided leaf boundary-layer conductance for vapour (m/s), g_v = LEAF_GV √(|u| / d). */
export function leafConductance(speed: number): number {
  return PHYS.LEAF_GV * Math.sqrt(Math.max(speed, PHYS.LEAF_U_MIN) / PHYS.LEAF_SIZE);
}

/** Probability that a drop moving at `speed` through foliage is caught in dt: 1 − exp(−G · LAD · |v| · dt). */
export function interceptionProbability(lad: number, speed: number, dt: number): number {
  return 1 - Math.exp(-PHYS.LEAF_G * lad * speed * dt);
}

/** Water the leaves of one m³ of crown hold (kg/m³): LEAF_WATER_CAP kg per m² of leaf. */
export function leafWaterCapacity(lad: number): number {
  return PHYS.LEAF_WATER_CAP * lad;
}

/**
 * One step of wet-leaf evaporation into air with saturation deficit
 * `deficit` (kg/kg): dq = deficit · (1 − exp(−LAD · g_v · f_wet · dt)),
 * f_wet = (W / W_max)^(2/3), at most the water held (W / ρ_air).
 */
export function canopyEvaporation(lad: number, water: number, speed: number, deficit: number, dt: number): number {
  const cap = leafWaterCapacity(lad);
  if (cap <= 0) return 0;
  const w = Math.min(water, cap);
  const fWet = Math.pow(w / cap, 2 / 3);
  const dq = deficit * (1 - Math.exp(-lad * leafConductance(speed) * fWet * dt));
  return Math.min(dq, w / PHYS.RHO_AIR);
}

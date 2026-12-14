/**
 * Physical constants the CPU side of the extended physics needs. Each is the
 * `const NAME : f32` of the same name in src/shaders/common.wgsl, and
 * `check:ref` (scripts/check-ref-parity.mjs) fails if one drifts from it (or
 * from ref/wind_ref.hpp, where the reference restates it).
 */
export const PHYS = {
  RHO_AIR: 1.2,
  CP_AIR: 1005.0,
  L_VAP: 2.45e6,
  // Turbulence (Smagorinsky LES)
  PR_T: 0.7,
  NU_T_CFL: 0.3,
  // Canopy
  LEAF_G: 0.5,
  LEAF_WATER_CAP: 0.2,
  LEAF_SIZE: 0.05,
  LEAF_GV: 0.0071,
  LEAF_U_MIN: 0.1,
  // Surface energy balance
  SIGMA_SB: 5.670374e-8,
  SEB_EMISSIVITY: 0.95,
  SEB_SKY_DEPRESSION: 18.0,
  SEB_H_FREE: 5.7,
  SEB_H_FORCED: 3.8,
  SEB_SOIL_G: 10.0,
  SEB_SKIN_C: 4000.0,
  SEB_ALBEDO: 0.23,
  SEB_DIFFUSE: 0.15,
  WET_EVAP_VEL: 0.005,
} as const;

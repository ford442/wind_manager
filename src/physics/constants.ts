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
  // Soil column (loam: Clapp & Hornberger 1978; Green–Ampt ψ_f: Rawls et al. 1983)
  RHO_W: 1000.0,
  CP_WATER: 4180.0,
  SOIL_THETA_S: 0.45,
  SOIL_THETA_FC: 0.31,
  SOIL_THETA_WP: 0.15,
  SOIL_B: 5.4,
  SOIL_PSI_S: 0.48,
  SOIL_KSAT: 7.0e-6,
  SOIL_PSI_F: 0.09,
  SOIL_POND_RET: 0.5,
  SOIL_POND_MAX: 2.0,
  SOIL_DZ_TOP: 0.01,
  SOIL_DZ_RATIO: 3.0,
  SOIL_C_DRY: 1.2e6,
  SOIL_LAMBDA_DRY: 0.25,
  SOIL_LAMBDA_SAT: 1.6,
  SOIL_DAY: 86400.0,
  SCALE_RAIN: 1.0e9,
} as const;

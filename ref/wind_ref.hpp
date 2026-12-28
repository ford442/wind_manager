// wind_ref: CPU reference for the scalar formulas docs/physics.md documents.
//
// This is NOT a second simulator. The solver lives in src/shaders/*.wgsl and runs
// on the GPU; this library only restates the handful of closed-form scalars so CI
// can pin them to known numbers without a GPU:
//
//   q_sat       saturation mixing ratio          common.wgsl `q_sat`, params.ts `qSat`
//   virt_temp   virtual temperature              common.wgsl `virt_temp`
//   d2_step     one d^2 radius step + dm         droplets.wgsl `update`
//   latent_dT   latent-heat temperature change   droplets.wgsl `update`
//
// and the extended physics (docs/physics.md "Extended physics"):
//
//   smagorinsky_nu, strain_rate_magnitude,       advect.wgsl, src/physics/turbulence.ts
//     filter_width, eddy_viscosity_limit,
//     confinement_force
//   canopy_drag_force, canopy_drag_factor,        buoyancy.wgsl, droplets.wgsl,
//     interception_probability, leaf_conductance,   apply_scatter.wgsl, src/physics/canopy.ts
//     canopy_evaporation
//   erfinv_approx, probit, lognormal_quantile,    droplets.wgsl `sample_radius`,
//     rosin_rammler_quantile, *_moment              src/physics/dropsize.ts
//   collision_kernel, coalescence_probability,    coalesce.wgsl, src/physics/coalescence.ts
//     coalesced_radius
//   longwave_net, heat_transfer_coeff,            apply_scatter.wgsl `surface_energy`,
//     absorbed_shortwave, skin_step,                src/physics/surface.ts
//     skin_equilibrium
//   soil_conductivity, soil_diffusivity,          apply_scatter.wgsl `soil_column`,
//     soil_beta, infiltration_capacity,             src/physics/soil.ts
//     soil_thermal_conductivity,
//     soil_heat_capacity, soil_step,
//     soil_skin_equilibrium, soil_init
//   terrain_height                                src/sim/terrain.ts (slice; CPU only)
//
// Double precision here, f32 on the GPU: agreement is to ~1e-6 relative, which is
// far inside the golden tolerance used by wind_ref_test.cpp.
//
// The constants below are textually mirrored from src/shaders/common.wgsl.
// scripts/check-ref-parity.mjs fails CI if they (or the pinned formulas) drift.
#pragma once

namespace wind_ref {

// --- Mirrored from common.wgsl (keep `constexpr double NAME = value;` on one line) ---
constexpr double PI = 3.14159265359;  // truncated exactly as in WGSL; not M_PI
constexpr double L_VAP = 2.45e6;      // J/kg, latent heat of vaporisation
constexpr double CP_AIR = 1005.0;     // J/(kg K)
constexpr double RHO_AIR = 1.2;       // kg/m^3
constexpr double RHO_W = 1000.0;      // kg/m^3
constexpr double NU_AIR = 1.5e-5;     // m^2/s, kinematic viscosity
constexpr double DV_H2O = 2.5e-5;     // m^2/s, vapour diffusivity
constexpr double SC_AIR = 0.6;        // Schmidt number
// Extended physics (also mirrored by src/physics/constants.ts).
constexpr double PR_T = 0.7;                 // turbulent Prandtl / Schmidt number
constexpr double NU_T_CFL = 0.3;             // share of the explicit diffusion limit nu_t may use
constexpr double LEAF_G = 0.5;               // leaf projection (spherical leaf angles)
constexpr double LEAF_WATER_CAP = 0.2;       // kg of water per m^2 of leaf
constexpr double LEAF_SIZE = 0.05;           // m, leaf width
constexpr double LEAF_GV = 0.0071;           // m/s, leaf vapour conductance coefficient
constexpr double LEAF_U_MIN = 0.1;           // m/s, wind floor of the leaf conductance
constexpr double SIGMA_SB = 5.670374e-8;     // W/(m^2 K^4)
constexpr double SEB_EMISSIVITY = 0.95;      // lawn emissivity
constexpr double SEB_SKY_DEPRESSION = 18.0;  // K, clear sky below ambient
constexpr double SEB_H_FREE = 5.7;           // W/(m^2 K), still-air convection
constexpr double SEB_H_FORCED = 3.8;         // W/(m^2 K) per m/s
constexpr double SEB_SOIL_G = 10.0;          // W/(m^2 K), conduction into the soil
constexpr double SEB_SKIN_C = 4000.0;        // J/(m^2 K), skin heat capacity
constexpr double SEB_ALBEDO = 0.23;          // lawn albedo
constexpr double SEB_DIFFUSE = 0.15;         // diffuse sky light, share of the direct beam
constexpr double WET_EVAP_VEL = 0.005;       // m/s, wet-ground transfer velocity
constexpr double CP_WATER = 4180.0;          // J/(kg K), liquid water
constexpr double SOIL_THETA_S = 0.45;        // m^3/m^3, saturated water content (loam porosity)
constexpr double SOIL_THETA_FC = 0.31;       // m^3/m^3, field capacity
constexpr double SOIL_THETA_WP = 0.15;       // m^3/m^3, wilting point (evaporation stops)
constexpr double SOIL_B = 5.4;               // Clapp-Hornberger b (loam)
constexpr double SOIL_PSI_S = 0.48;          // m, saturated suction head (loam)
constexpr double SOIL_KSAT = 7.0e-6;         // m/s, saturated hydraulic conductivity (loam)
constexpr double SOIL_PSI_F = 0.09;          // m, Green-Ampt wetting-front suction (loam)
constexpr double SOIL_POND_RET = 0.5;        // kg/m^2, surface water grass holds (no infiltration below)
constexpr double SOIL_POND_MAX = 2.0;        // kg/m^2, surface water before runoff
constexpr double SOIL_DZ_TOP = 0.01;         // m, top layer
constexpr double SOIL_DZ_RATIO = 3.0;        // each layer this much thicker than the one above
constexpr double SOIL_C_DRY = 1.2e6;         // J/(m^3 K), dry loam
constexpr double SOIL_LAMBDA_DRY = 0.25;     // W/(m K), dry loam
constexpr double SOIL_LAMBDA_SAT = 1.6;      // W/(m K), saturated loam
constexpr double SOIL_DAY = 86400.0;         // s, period of the wave the starting column follows

// Saturation mixing ratio [kg/kg] at t_c [deg C], 1013.25 hPa (Magnus form).
// Like params.ts (not common.wgsl) returns 0 at/below -243 C, where the formula is singular.
double q_sat(double t_c);

// Virtual temperature [K] from t_c [deg C] and mixing ratio q [kg/kg].
double virt_temp(double t_c, double q);

// Result of one d^2 step for a single droplet.
struct D2Step {
  double re;       // Reynolds number 2 r |u_rel| / nu
  double sh;       // Sherwood number 2 + 0.6 sqrt(Re) Sc^(1/3)
  double deficit;  // max(0, q_sat(T) - q) [kg/kg]
  double dr2;      // d(r^2)/dt = -(2 D sh rho_air / rho_w) * deficit [m^2/s]
  double r_new;    // sqrt(max(0, r^2 + dr2 dt)) [m]
  double dm;       // rho_w 4/3 pi (r^3 - r_new^3), clamped >= 0 [kg]
};

// One explicit d^2 step. `radius` [m] (the sim stores radius, not diameter),
// `rel_speed` = |u_air - u_drop| [m/s], `t_c` and `q` are the air at the drop,
// `dt` [s] is the substep (params.dt).
D2Step d2_step(double radius, double rel_speed, double t_c, double q, double dt);

// Air mass of one grid cell per unit depth [kg]: rho_air * h * h.
double cell_mass(double h);

// Temperature change [K] of a cell that receives evaporated mass dm [kg]:
//   dT = -L_v dm / (m_cell c_p)  when latent heat is on, exactly 0 when off.
double latent_dT(double dm, double m_cell, bool latent_on);

// --- Smagorinsky LES ------------------------------------------------------------
// `grad[a][b]` = du_b/dx_a over the first `dim` axes (dim = 2 or 3).

// Filter width (prod h_a)^(1/dim) [m].
double filter_width(const double* h, int dim);
// |S| = sqrt(2 S_ij S_ij), S_ij = (du_i/dx_j + du_j/dx_i) / 2 [1/s].
double strain_rate_magnitude(const double grad[3][3], int dim);
// nu_t = (C_s Delta)^2 |S| [m^2/s].
double smagorinsky_nu(double cs, double delta, double s_mag);
// Largest stable nu_t of the explicit eddy diffusion: NU_T_CFL / (dt sum 1/h_a^2).
double eddy_viscosity_limit(double dt, const double* h, int dim);
// Vorticity confinement (a non-physical visual knob): f = eps delta (N x omega),
// N = grad|omega| / |grad|omega||; zero where |grad|omega|| <= 1e-6.
void confinement_force(double eps, double delta, const double grad_abs_omega[3], const double omega[3],
                       double out[3]);

// --- Terrain (slice) --------------------------------------------------------------

// Ground height [m] of profile `kind` (0 flat, 1 slope, 2 hill, 3 valley) with total
// rise `rise` over a domain `w` wide, at x: a slope rises linearly over the middle
// 80 %, a hill / valley is a smoothstep bump / trough over the middle 70 %.
double terrain_height(int kind, double rise, double w, double x);

// --- Canopy ---------------------------------------------------------------------

// One component of F = -C_d LAD |u| u [m/s^2].
double canopy_drag_force(double u_component, double speed, double cd, double lad);
// Semi-implicit drag step factor 1 / (1 + dt C_d LAD |u|).
double canopy_drag_factor(double speed, double cd, double lad, double dt);
// Chance foliage catches a drop that travels `dist` m through it: 1 - exp(-G LAD dist).
double interception_probability(double lad, double dist);
// Leaf vapour conductance LEAF_GV sqrt(max(|u|, LEAF_U_MIN) / LEAF_SIZE) [m/s].
double leaf_conductance(double speed);
// Vapour [kg/kg] wet leaves (`water` kg/m^3) give in dt:
// deficit (1 - exp(-LAD g_v f_wet dt)), f_wet = (W / W_max)^(2/3), at most W / rho_air.
double canopy_evaporation(double lad, double water, double speed, double deficit, double dt);

// --- Drop-size distributions ------------------------------------------------------

// Giles' single-precision erf^-1 polynomial (the GPU's; not the exact inverse).
double erfinv_approx(double x);
// Standard normal quantile sqrt(2) erfinv_approx(2u - 1).
double probit(double u);
// Log-normal quantile r_med sigma_g^probit(u) [m].
double lognormal_quantile(double u, double r_med, double sigma_g);
// Rosin-Rammler quantile X (-ln(1 - u))^(1/n) [m].
double rosin_rammler_quantile(double u, double x, double n);
// Raw moments E[r^k] of the untruncated distributions [m^k].
double lognormal_moment(double k, double r_med, double sigma_g);
double rosin_rammler_moment(double k, double x, double n);

// --- Collision-coalescence (Shima et al. 2009) ----------------------------------

// K = E pi (r1 + r2)^2 |dv| [m^3/s].
double collision_kernel(double r1, double r2, double dv, double eff);
// p = xi_max K dt / dV * [n(n-1)/2] / floor(n/2): one sampled pair of n drops.
double coalescence_probability(double kern, double xi_max, double dt, double cell_volume, double n);
// (g r_a^3 + r_b^3)^(1/3) [m].
double coalesced_radius(double r_a, double r_b, double g);

// --- Surface energy balance (ground skin; temperatures in deg C) -----------------

// Net longwave loss eps sigma (T_s^4 - (T_amb - dT_sky)^4) [W/m^2].
double longwave_net(double ts_c, double t_amb_c);
// h_free + h_forced |u| [W/(m^2 K)].
double heat_transfer_coeff(double speed);
// (1 - albedo) (S max(0, cos i) tau + f_dif S max(0, sin e)) [W/m^2].
double absorbed_shortwave(double flux, double cos_incidence, double transmittance, double sin_elevation);

struct SkinStep {
  double ts;  // new skin temperature [C]
  double h;   // sensible heat into the air with the new T_s [W/m^2]
  double e;   // evaporation [kg/(m^2 s)]
};
// One semi-implicit step of C dT_s/dt = SW - LW - H - G - L E.
SkinStep skin_step(double ts, double sw, double ta, double qa, double wet, double speed, double t_amb,
                   double dt);
// Dry skin in still air at ambient: SW = LW(T_s) + (h_free + G)(T_s - T_amb) (Newton).
double skin_equilibrium(double sw, double t_amb);

// --- Soil column under the skin (docs/physics.md "Soil column") -----------------------------

constexpr int SOIL_LAYERS = 4;
// Thickness of layer i [m]: SOIL_DZ_TOP * SOIL_DZ_RATIO^i.
double soil_dz(int i);
// Depth of layer i's centre [m].
double soil_depth(int i);
// K_s (theta/theta_s)^(2b+3) [m/s].
double soil_conductivity(double theta);
// b K_s psi_s / theta_s (theta/theta_s)^(b+2) [m^2/s].
double soil_diffusivity(double theta);
// clamp((theta - theta_wp) / (theta_fc - theta_wp), 0, 1).
double soil_beta(double theta);
// K_s (1 + psi_f (1 - theta/theta_s) / (dz_1/2)) [m/s].
double infiltration_capacity(double theta);
// lambda_dry + (lambda_sat - lambda_dry) theta/theta_s [W/(m K)].
double soil_thermal_conductivity(double theta);
// C_dry + rho_w c_w theta [J/(m^3 K)].
double soil_heat_capacity(double theta);

struct SoilColumn {
  double ts;                    // skin temperature [C]
  double pond;                  // surface water [kg/m^2]
  double theta[SOIL_LAYERS];    // volumetric water content [m^3/m^3]
  double temp[SOIL_LAYERS];     // layer temperature [C]
};
struct SoilStep {
  SoilColumn col;
  double e;             // evaporation into the air cell [kg/(m^2 s)]
  double h;             // sensible heat into the air with the new T_s [W/m^2]
  double g;             // skin -> top layer with the new temperatures [W/m^2]
  double infiltration;  // [kg/m^2] this step
  double runoff;        // [kg/m^2]
  double drainage;      // out of the bottom layer [kg/m^2]
};
// One step: rain, evaporation, infiltration, runoff, layer exchange, drainage,
// then one backward-Euler step of skin + layer temperatures (Thomas algorithm).
SoilStep soil_step(const SoilColumn& c, double sw, double ta, double qa, double speed, double t_amb,
                   double rain, double dz_air, double dt);
// SW - LW(T_s) - (h_free + G)(T_s - T_amb) - L rho v_e beta (q_sat(T_s) - q_amb)^+ = 0 (Newton).
double soil_skin_equilibrium(double sw, double t_amb, double q_amb, double beta);
// The starting column: theta0 everywhere, the skin at soil_skin_equilibrium, the layers below.
SoilColumn soil_init(double sw, double t_amb, double q_amb, double theta0);

}  // namespace wind_ref

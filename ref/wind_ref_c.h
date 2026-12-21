// Flat C API over wind_ref (see wind_ref_c.cpp). Every argument and result is a
// double so the golden table runs unchanged in C++ and, through Emscripten, in
// Vitest.
#pragma once

#if defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#define WR_API EMSCRIPTEN_KEEPALIVE
#else
#define WR_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

WR_API double wr_q_sat(double t_c);
WR_API double wr_virt_temp(double t_c, double q);
WR_API double wr_cell_mass(double h);
WR_API double wr_latent_dT(double dm, double m_cell, double latent_on);
WR_API double wr_d2_step_re(double r, double speed, double t_c, double q, double dt);
WR_API double wr_d2_step_sh(double r, double speed, double t_c, double q, double dt);
WR_API double wr_d2_step_deficit(double r, double speed, double t_c, double q, double dt);
WR_API double wr_d2_step_dr2(double r, double speed, double t_c, double q, double dt);
WR_API double wr_d2_step_r_new(double r, double speed, double t_c, double q, double dt);
WR_API double wr_d2_step_dm(double r, double speed, double t_c, double q, double dt);
WR_API double wr_filter_width(double dim, double h0, double h1, double h2);
WR_API double wr_strain_rate_magnitude(double dim, double g00, double g01, double g02, double g10, double g11, double g12, double g20, double g21, double g22);
WR_API double wr_smagorinsky_nu(double cs, double delta, double s_mag);
WR_API double wr_eddy_viscosity_limit(double dt, double dim, double h0, double h1, double h2);
WR_API double wr_confinement_force_x(double eps, double delta, double gx, double gy, double gz, double wx, double wy, double wz);
WR_API double wr_confinement_force_y(double eps, double delta, double gx, double gy, double gz, double wx, double wy, double wz);
WR_API double wr_confinement_force_z(double eps, double delta, double gx, double gy, double gz, double wx, double wy, double wz);
WR_API double wr_terrain_height(double kind, double rise, double w, double x);
WR_API double wr_canopy_drag_force(double u_component, double speed, double cd, double lad);
WR_API double wr_canopy_drag_factor(double speed, double cd, double lad, double dt);
WR_API double wr_interception_probability(double lad, double dist);
WR_API double wr_leaf_conductance(double speed);
WR_API double wr_canopy_evaporation(double lad, double water, double speed, double deficit, double dt);
WR_API double wr_erfinv_approx(double x);
WR_API double wr_probit(double u);
WR_API double wr_lognormal_quantile(double u, double r_med, double sigma_g);
WR_API double wr_rosin_rammler_quantile(double u, double x, double n);
WR_API double wr_lognormal_moment(double k, double r_med, double sigma_g);
WR_API double wr_rosin_rammler_moment(double k, double x, double n);
WR_API double wr_collision_kernel(double r1, double r2, double dv, double eff);
WR_API double wr_coalescence_probability(double kern, double xi_max, double dt, double cell_volume, double n);
WR_API double wr_coalesced_radius(double r_a, double r_b, double g);
WR_API double wr_longwave_net(double ts_c, double t_amb_c);
WR_API double wr_heat_transfer_coeff(double speed);
WR_API double wr_absorbed_shortwave(double flux, double cos_incidence, double transmittance, double sin_elevation);
WR_API double wr_skin_step_ts(double ts, double sw, double ta, double qa, double wet, double speed, double t_amb, double dt);
WR_API double wr_skin_step_h(double ts, double sw, double ta, double qa, double wet, double speed, double t_amb, double dt);
WR_API double wr_skin_step_e(double ts, double sw, double ta, double qa, double wet, double speed, double t_amb, double dt);
WR_API double wr_skin_equilibrium(double sw, double t_amb);
WR_API double wr_soil_conductivity(double theta);
WR_API double wr_soil_diffusivity(double theta);
WR_API double wr_soil_beta(double theta);
WR_API double wr_infiltration_capacity(double theta);
WR_API double wr_soil_thermal_conductivity(double theta);
WR_API double wr_soil_heat_capacity(double theta);
WR_API double wr_soil_skin_equilibrium(double sw, double t_amb, double q_amb, double beta);
// field: 0 T_s, 1..4 T_1..T_4 of the starting column.
WR_API double wr_soil_init(double field, double sw, double t_amb, double q_amb, double theta0);
// field: 0 T_s, 1 pond, 2-5 theta, 6-9 T, 10 E, 11 H, 12 G, 13 infiltration, 14 runoff, 15 drainage.
WR_API double wr_soil_step(double field, double ts, double pond, double th0, double th1, double th2, double th3,
                           double t0, double t1, double t2, double t3, double sw, double ta, double qa,
                           double speed, double t_amb, double rain, double dz_air, double dt);

#ifdef __cplusplus
}  // extern "C"
#endif

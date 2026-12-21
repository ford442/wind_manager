// Flat C API over wind_ref: every function takes and returns doubles, so the
// golden table (goldens.inc) can call it from C++ (wind_ref_test.cpp) and the
// WebAssembly build can export it to Vitest (test/ref/goldens.test.ts) without
// glue. Struct results (d2_step, skin_step) get one function per field, or a
// leading `field` index (soil_init, soil_step); array
// arguments (spacing, velocity gradient) are spelled out, padded with zeros.

#include "wind_ref_c.h"

#include "wind_ref.hpp"

using namespace wind_ref;

extern "C" {

// --- core ---------------------------------------------------------------------

WR_API double wr_q_sat(double t_c) { return q_sat(t_c); }
WR_API double wr_virt_temp(double t_c, double q) { return virt_temp(t_c, q); }
WR_API double wr_cell_mass(double h) { return cell_mass(h); }
WR_API double wr_latent_dT(double dm, double m_cell, double latent_on) {
  return latent_dT(dm, m_cell, latent_on != 0.0);
}

WR_API double wr_d2_step_re(double r, double speed, double t_c, double q, double dt) {
  return d2_step(r, speed, t_c, q, dt).re;
}
WR_API double wr_d2_step_sh(double r, double speed, double t_c, double q, double dt) {
  return d2_step(r, speed, t_c, q, dt).sh;
}
WR_API double wr_d2_step_deficit(double r, double speed, double t_c, double q, double dt) {
  return d2_step(r, speed, t_c, q, dt).deficit;
}
WR_API double wr_d2_step_dr2(double r, double speed, double t_c, double q, double dt) {
  return d2_step(r, speed, t_c, q, dt).dr2;
}
WR_API double wr_d2_step_r_new(double r, double speed, double t_c, double q, double dt) {
  return d2_step(r, speed, t_c, q, dt).r_new;
}
WR_API double wr_d2_step_dm(double r, double speed, double t_c, double q, double dt) {
  return d2_step(r, speed, t_c, q, dt).dm;
}

// --- Smagorinsky LES ------------------------------------------------------------

WR_API double wr_filter_width(double dim, double h0, double h1, double h2) {
  const double h[3] = {h0, h1, h2};
  return filter_width(h, static_cast<int>(dim));
}

WR_API double wr_strain_rate_magnitude(double dim, double g00, double g01, double g02, double g10,
                                       double g11, double g12, double g20, double g21, double g22) {
  const double g[3][3] = {{g00, g01, g02}, {g10, g11, g12}, {g20, g21, g22}};
  return strain_rate_magnitude(g, static_cast<int>(dim));
}

WR_API double wr_smagorinsky_nu(double cs, double delta, double s_mag) {
  return smagorinsky_nu(cs, delta, s_mag);
}

WR_API double wr_eddy_viscosity_limit(double dt, double dim, double h0, double h1, double h2) {
  const double h[3] = {h0, h1, h2};
  return eddy_viscosity_limit(dt, h, static_cast<int>(dim));
}

namespace {
double confinement(int axis, double eps, double delta, double gx, double gy, double gz, double wx, double wy,
                   double wz) {
  const double g[3] = {gx, gy, gz};
  const double w[3] = {wx, wy, wz};
  double f[3];
  confinement_force(eps, delta, g, w, f);
  return f[axis];
}
}  // namespace

WR_API double wr_confinement_force_x(double eps, double delta, double gx, double gy, double gz, double wx,
                                     double wy, double wz) {
  return confinement(0, eps, delta, gx, gy, gz, wx, wy, wz);
}
WR_API double wr_confinement_force_y(double eps, double delta, double gx, double gy, double gz, double wx,
                                     double wy, double wz) {
  return confinement(1, eps, delta, gx, gy, gz, wx, wy, wz);
}
WR_API double wr_confinement_force_z(double eps, double delta, double gx, double gy, double gz, double wx,
                                     double wy, double wz) {
  return confinement(2, eps, delta, gx, gy, gz, wx, wy, wz);
}

// --- Terrain ----------------------------------------------------------------------

WR_API double wr_terrain_height(double kind, double rise, double w, double x) {
  return terrain_height(static_cast<int>(kind), rise, w, x);
}

// --- Canopy ---------------------------------------------------------------------

WR_API double wr_canopy_drag_force(double u_component, double speed, double cd, double lad) {
  return canopy_drag_force(u_component, speed, cd, lad);
}
WR_API double wr_canopy_drag_factor(double speed, double cd, double lad, double dt) {
  return canopy_drag_factor(speed, cd, lad, dt);
}
WR_API double wr_interception_probability(double lad, double dist) {
  return interception_probability(lad, dist);
}
WR_API double wr_leaf_conductance(double speed) { return leaf_conductance(speed); }
WR_API double wr_canopy_evaporation(double lad, double water, double speed, double deficit, double dt) {
  return canopy_evaporation(lad, water, speed, deficit, dt);
}

// --- Drop-size distributions ------------------------------------------------------

WR_API double wr_erfinv_approx(double x) { return erfinv_approx(x); }
WR_API double wr_probit(double u) { return probit(u); }
WR_API double wr_lognormal_quantile(double u, double r_med, double sigma_g) {
  return lognormal_quantile(u, r_med, sigma_g);
}
WR_API double wr_rosin_rammler_quantile(double u, double x, double n) {
  return rosin_rammler_quantile(u, x, n);
}
WR_API double wr_lognormal_moment(double k, double r_med, double sigma_g) {
  return lognormal_moment(k, r_med, sigma_g);
}
WR_API double wr_rosin_rammler_moment(double k, double x, double n) {
  return rosin_rammler_moment(k, x, n);
}

// --- Collision-coalescence ---------------------------------------------------------

WR_API double wr_collision_kernel(double r1, double r2, double dv, double eff) {
  return collision_kernel(r1, r2, dv, eff);
}
WR_API double wr_coalescence_probability(double kern, double xi_max, double dt, double cell_volume,
                                         double n) {
  return coalescence_probability(kern, xi_max, dt, cell_volume, n);
}
WR_API double wr_coalesced_radius(double r_a, double r_b, double g) {
  return coalesced_radius(r_a, r_b, g);
}

// --- Surface energy balance -----------------------------------------------------

WR_API double wr_longwave_net(double ts_c, double t_amb_c) { return longwave_net(ts_c, t_amb_c); }
WR_API double wr_heat_transfer_coeff(double speed) { return heat_transfer_coeff(speed); }
WR_API double wr_absorbed_shortwave(double flux, double cos_incidence, double transmittance,
                                    double sin_elevation) {
  return absorbed_shortwave(flux, cos_incidence, transmittance, sin_elevation);
}
WR_API double wr_skin_step_ts(double ts, double sw, double ta, double qa, double wet, double speed,
                              double t_amb, double dt) {
  return skin_step(ts, sw, ta, qa, wet, speed, t_amb, dt).ts;
}
WR_API double wr_skin_step_h(double ts, double sw, double ta, double qa, double wet, double speed,
                             double t_amb, double dt) {
  return skin_step(ts, sw, ta, qa, wet, speed, t_amb, dt).h;
}
WR_API double wr_skin_step_e(double ts, double sw, double ta, double qa, double wet, double speed,
                             double t_amb, double dt) {
  return skin_step(ts, sw, ta, qa, wet, speed, t_amb, dt).e;
}
WR_API double wr_skin_equilibrium(double sw, double t_amb) { return skin_equilibrium(sw, t_amb); }

// --- Soil column ------------------------------------------------------------------

WR_API double wr_soil_conductivity(double theta) { return soil_conductivity(theta); }
WR_API double wr_soil_diffusivity(double theta) { return soil_diffusivity(theta); }
WR_API double wr_soil_beta(double theta) { return soil_beta(theta); }
WR_API double wr_infiltration_capacity(double theta) { return infiltration_capacity(theta); }
WR_API double wr_soil_thermal_conductivity(double theta) { return soil_thermal_conductivity(theta); }
WR_API double wr_soil_heat_capacity(double theta) { return soil_heat_capacity(theta); }
WR_API double wr_soil_skin_equilibrium(double sw, double t_amb, double q_amb, double beta) {
  return soil_skin_equilibrium(sw, t_amb, q_amb, beta);
}
WR_API double wr_soil_init(double field, double sw, double t_amb, double q_amb, double theta0) {
  const SoilColumn c = soil_init(sw, t_amb, q_amb, theta0);
  const int f = static_cast<int>(field);
  return f == 0 ? c.ts : c.temp[f - 1];
}
WR_API double wr_soil_step(double field, double ts, double pond, double th0, double th1, double th2, double th3,
                           double t0, double t1, double t2, double t3, double sw, double ta, double qa,
                           double speed, double t_amb, double rain, double dz_air, double dt) {
  const SoilColumn c{ts, pond, {th0, th1, th2, th3}, {t0, t1, t2, t3}};
  const SoilStep s = soil_step(c, sw, ta, qa, speed, t_amb, rain, dz_air, dt);
  switch (static_cast<int>(field)) {
    case 0: return s.col.ts;
    case 1: return s.col.pond;
    case 2: case 3: case 4: case 5: return s.col.theta[static_cast<int>(field) - 2];
    case 6: case 7: case 8: case 9: return s.col.temp[static_cast<int>(field) - 6];
    case 10: return s.e;
    case 11: return s.h;
    case 12: return s.g;
    case 13: return s.infiltration;
    case 14: return s.runoff;
    default: return s.drainage;
  }
}

}  // extern "C"

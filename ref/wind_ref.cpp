#include "wind_ref.hpp"

#include <algorithm>
#include <cmath>

namespace wind_ref {

double q_sat(double t_c) {
  if (t_c <= -243.0) return 0.0;
  const double es = 610.94 * std::exp(17.625 * t_c / (t_c + 243.04));
  const double p = 101325.0;
  return 0.622 * es / (p - 0.378 * es);
}

double virt_temp(double t_c, double q) {
  return (t_c + 273.15) * (1.0 + 0.61 * q);
}

D2Step d2_step(double radius, double rel_speed, double t_c, double q, double dt) {
  D2Step s{};
  s.re = 2.0 * radius * rel_speed / NU_AIR;
  s.sh = 2.0 + 0.6 * std::sqrt(s.re) * std::pow(SC_AIR, 1.0 / 3.0);
  s.deficit = std::max(0.0, q_sat(t_c) - q);
  s.dr2 = -(2.0 * DV_H2O * s.sh * RHO_AIR / RHO_W) * s.deficit;
  s.r_new = std::sqrt(std::max(0.0, radius * radius + s.dr2 * dt));
  s.dm = RHO_W * (4.0 / 3.0) * PI *
         std::max(0.0, radius * radius * radius - s.r_new * s.r_new * s.r_new);
  return s;
}

double cell_mass(double h) {
  return RHO_AIR * h * h;
}

double latent_dT(double dm, double m_cell, bool latent_on) {
  if (!latent_on) return 0.0;
  return -(L_VAP * dm) / (m_cell * CP_AIR);
}

// --- Smagorinsky LES ------------------------------------------------------------

double filter_width(const double* h, int dim) {
  double v = 1.0;
  for (int a = 0; a < dim; ++a) v *= h[a];
  return std::pow(v, 1.0 / dim);
}

double strain_rate_magnitude(const double grad[3][3], int dim) {
  double s2 = 0.0;
  for (int a = 0; a < dim; ++a) {
    for (int b = 0; b < dim; ++b) {
      const double s = 0.5 * (grad[a][b] + grad[b][a]);
      s2 += s * s;
    }
  }
  return std::sqrt(2.0 * s2);
}

double smagorinsky_nu(double cs, double delta, double s_mag) {
  return (cs * delta) * (cs * delta) * s_mag;
}

double eddy_viscosity_limit(double dt, const double* h, int dim) {
  double s = 0.0;
  for (int a = 0; a < dim; ++a) s += 1.0 / (h[a] * h[a]);
  return NU_T_CFL / (dt * s);
}

void confinement_force(double eps, double delta, const double grad_abs_omega[3], const double omega[3],
                       double out[3]) {
  const double* g = grad_abs_omega;
  const double len = std::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
  if (len <= 1e-6) {
    out[0] = out[1] = out[2] = 0.0;
    return;
  }
  const double n[3] = {g[0] / len, g[1] / len, g[2] / len};
  const double s = eps * delta;
  out[0] = s * (n[1] * omega[2] - n[2] * omega[1]);
  out[1] = s * (n[2] * omega[0] - n[0] * omega[2]);
  out[2] = s * (n[0] * omega[1] - n[1] * omega[0]);
}

// --- Terrain ----------------------------------------------------------------------

namespace {
double smoothstep01(double t) {
  const double u = std::max(0.0, std::min(1.0, t));
  return u * u * (3.0 - 2.0 * u);
}
}  // namespace

double terrain_height(int kind, double rise, double w, double x) {
  const double t = x / w;
  switch (kind) {
    case 1:
      return rise * std::max(0.0, std::min(1.0, (t - 0.1) / 0.8));
    case 2:
      return rise * (1.0 - smoothstep01(std::fabs(t - 0.5) / 0.35));
    case 3:
      return rise * smoothstep01(std::fabs(t - 0.5) / 0.35);
    default:
      return 0.0;
  }
}

// --- Canopy ---------------------------------------------------------------------

double canopy_drag_force(double u_component, double speed, double cd, double lad) {
  return -cd * lad * speed * u_component;
}

double canopy_drag_factor(double speed, double cd, double lad, double dt) {
  return 1.0 / (1.0 + dt * cd * lad * speed);
}

double interception_probability(double lad, double dist) {
  return 1.0 - std::exp(-LEAF_G * lad * dist);
}

double leaf_conductance(double speed) {
  return LEAF_GV * std::sqrt(std::max(speed, LEAF_U_MIN) / LEAF_SIZE);
}

double canopy_evaporation(double lad, double water, double speed, double deficit, double dt) {
  const double cap = LEAF_WATER_CAP * lad;
  if (cap <= 0.0) return 0.0;
  const double w = std::min(water, cap);
  const double f_wet = std::pow(w / cap, 2.0 / 3.0);
  const double dq = deficit * (1.0 - std::exp(-lad * leaf_conductance(speed) * f_wet * dt));
  return std::min(dq, w / RHO_AIR);
}

// --- Drop-size distributions ------------------------------------------------------

double erfinv_approx(double x) {
  double w = -std::log((1.0 - x) * (1.0 + x));
  double p;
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
    w = std::sqrt(w) - 3.0;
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

double probit(double u) {
  return std::sqrt(2.0) * erfinv_approx(2.0 * u - 1.0);
}

double lognormal_quantile(double u, double r_med, double sigma_g) {
  return r_med * std::exp(std::log(sigma_g) * probit(u));
}

double rosin_rammler_quantile(double u, double x, double n) {
  return x * std::pow(-std::log(1.0 - u), 1.0 / n);
}

double lognormal_moment(double k, double r_med, double sigma_g) {
  const double s = std::log(sigma_g);
  return std::pow(r_med, k) * std::exp(0.5 * k * k * s * s);
}

double rosin_rammler_moment(double k, double x, double n) {
  return std::pow(x, k) * std::tgamma(1.0 + k / n);
}

// --- Collision-coalescence ---------------------------------------------------------

double collision_kernel(double r1, double r2, double dv, double eff) {
  const double rs = r1 + r2;
  return eff * PI * rs * rs * dv;
}

double coalescence_probability(double kern, double xi_max, double dt, double cell_volume, double n) {
  const double pairs = std::max(std::floor(0.5 * n), 1.0);
  return xi_max * kern * dt / cell_volume * (0.5 * n * (n - 1.0)) / pairs;
}

double coalesced_radius(double r_a, double r_b, double g) {
  return std::cbrt(g * r_a * r_a * r_a + r_b * r_b * r_b);
}

// --- Surface energy balance -----------------------------------------------------

namespace {
constexpr double K0 = 273.15;
constexpr double PI_EXACT = 3.14159265358979323846;  // soil_init only (CPU-side, like soil.ts)
}

double longwave_net(double ts_c, double t_amb_c) {
  const double ts = ts_c + K0;
  const double sky = t_amb_c - SEB_SKY_DEPRESSION + K0;
  return SEB_EMISSIVITY * SIGMA_SB * (ts * ts * ts * ts - sky * sky * sky * sky);
}

double heat_transfer_coeff(double speed) {
  return SEB_H_FREE + SEB_H_FORCED * speed;
}

double absorbed_shortwave(double flux, double cos_incidence, double transmittance, double sin_elevation) {
  return (1.0 - SEB_ALBEDO) * (flux * std::max(0.0, cos_incidence) * transmittance +
                               SEB_DIFFUSE * flux * std::max(0.0, sin_elevation));
}

SkinStep skin_step(double ts, double sw, double ta, double qa, double wet, double speed, double t_amb,
                   double dt) {
  const double tk = ts + K0;
  const double a = 4.0 * SEB_EMISSIVITY * SIGMA_SB * tk * tk * tk;
  const double lw = longwave_net(ts, t_amb);
  const double hc = heat_transfer_coeff(speed);
  const double e = RHO_AIR * WET_EVAP_VEL * wet * std::max(0.0, q_sat(ts) - qa);
  const double cdt = SEB_SKIN_C / dt;
  const double next = (cdt * ts + sw - lw + a * ts + hc * ta + SEB_SOIL_G * t_amb - L_VAP * e) /
                      (cdt + a + hc + SEB_SOIL_G);
  return SkinStep{next, hc * (next - ta), e};
}

double skin_equilibrium(double sw, double t_amb) {
  const double k = SEB_H_FREE + SEB_SOIL_G;
  double t = t_amb;
  for (int i = 0; i < 50; ++i) {
    const double tk = t + K0;
    const double f = sw - longwave_net(t, t_amb) - k * (t - t_amb);
    const double df = -4.0 * SEB_EMISSIVITY * SIGMA_SB * tk * tk * tk - k;
    const double step = f / df;
    t -= step;
    if (std::fabs(step) < 1e-12) break;
  }
  return t;
}

// --- Soil column -----------------------------------------------------------------

double soil_dz(int i) { return SOIL_DZ_TOP * std::pow(SOIL_DZ_RATIO, i); }

double soil_depth(int i) {
  double z = 0.0;
  for (int j = 0; j < i; ++j) z += soil_dz(j);
  return z + 0.5 * soil_dz(i);
}

double soil_conductivity(double theta) {
  return SOIL_KSAT * std::pow(std::max(0.0, theta) / SOIL_THETA_S, 2.0 * SOIL_B + 3.0);
}

double soil_diffusivity(double theta) {
  return SOIL_B * SOIL_KSAT * SOIL_PSI_S / SOIL_THETA_S *
         std::pow(std::max(0.0, theta) / SOIL_THETA_S, SOIL_B + 2.0);
}

double soil_beta(double theta) {
  return std::min(1.0, std::max(0.0, (theta - SOIL_THETA_WP) / (SOIL_THETA_FC - SOIL_THETA_WP)));
}

double infiltration_capacity(double theta) {
  return SOIL_KSAT * (1.0 + SOIL_PSI_F * (1.0 - theta / SOIL_THETA_S) / (0.5 * soil_dz(0)));
}

double soil_thermal_conductivity(double theta) {
  return SOIL_LAMBDA_DRY + (SOIL_LAMBDA_SAT - SOIL_LAMBDA_DRY) * theta / SOIL_THETA_S;
}

double soil_heat_capacity(double theta) { return SOIL_C_DRY + RHO_W * CP_WATER * theta; }

namespace {
double mix_water(double t, double cap, double m, double t_in) {
  return (cap * t + CP_WATER * m * t_in) / (cap + CP_WATER * m);
}
}  // namespace

SoilStep soil_step(const SoilColumn& c, double sw, double ta, double qa, double speed, double t_amb,
                   double rain_in, double dz_air, double dt) {
  double dz[SOIL_LAYERS], th[SOIL_LAYERS], tl[SOIL_LAYERS];
  for (int i = 0; i < SOIL_LAYERS; ++i) {
    dz[i] = soil_dz(i);
    th[i] = c.theta[i];
    tl[i] = c.temp[i];
  }
  // 1. rain
  const double rain = std::max(0.0, rain_in);
  const double cs0 = SEB_SKIN_C + CP_WATER * c.pond;
  double pond = c.pond + rain;
  const double ts_mix = mix_water(c.ts, cs0, rain, ta);
  // 2. evaporation
  const double e_wet = RHO_AIR * WET_EVAP_VEL * std::max(0.0, q_sat(ts_mix) - qa);
  const double air_cap = RHO_AIR * dz_air * std::max(0.0, q_sat(ta) - qa);
  const double ev_pond = std::min(std::min(e_wet * dt, pond), air_cap);
  const double ev_soil =
      std::min(std::min(soil_beta(th[0]) * (e_wet * dt - ev_pond), RHO_W * th[0] * dz[0]), air_cap - ev_pond);
  pond -= ev_pond;
  th[0] -= ev_soil / (RHO_W * dz[0]);
  const double e = (ev_pond + ev_soil) / dt;
  // 3. infiltration
  const double infil = std::min(std::min(std::max(0.0, pond - SOIL_POND_RET),
                                         RHO_W * infiltration_capacity(th[0]) * dt),
                                RHO_W * (SOIL_THETA_S - th[0]) * dz[0]);
  tl[0] = mix_water(tl[0], soil_heat_capacity(th[0]) * dz[0], infil, ts_mix);
  th[0] += infil / (RHO_W * dz[0]);
  pond -= infil;
  // 4. runoff
  const double runoff = std::max(0.0, pond - SOIL_POND_MAX);
  pond -= runoff;
  // 5. between layers
  for (int i = 0; i + 1 < SOIL_LAYERS; ++i) {
    const double a = th[i], b = th[i + 1];
    const double dzc = 0.5 * (dz[i] + dz[i + 1]);
    const double mg = RHO_W * soil_conductivity(a) * dt;
    const double md = RHO_W * (a - b) *
                      std::min(soil_diffusivity(0.5 * (a + b)) * dt / dzc, dz[i] * dz[i + 1] / (dz[i] + dz[i + 1]));
    const double down = std::min(RHO_W * a * dz[i], RHO_W * (SOIL_THETA_S - b) * dz[i + 1]);
    const double up = std::min(RHO_W * b * dz[i + 1], RHO_W * (SOIL_THETA_S - a) * dz[i]);
    const double m = std::min(down, std::max(-up, mg + md));
    if (m > 0.0) {
      tl[i + 1] = mix_water(tl[i + 1], soil_heat_capacity(b) * dz[i + 1], m, tl[i]);
    } else if (m < 0.0) {
      tl[i] = mix_water(tl[i], soil_heat_capacity(a) * dz[i], -m, tl[i + 1]);
    }
    th[i] = a - m / (RHO_W * dz[i]);
    th[i + 1] = b + m / (RHO_W * dz[i + 1]);
  }
  // 6. free drainage
  constexpr int last = SOIL_LAYERS - 1;
  const double drain = std::min(RHO_W * soil_conductivity(th[last]) * dt, RHO_W * th[last] * dz[last]);
  th[last] -= drain / (RHO_W * dz[last]);
  for (double& v : th) v = std::min(SOIL_THETA_S, std::max(0.0, v));
  pond = std::min(SOIL_POND_MAX, std::max(0.0, pond));
  // 7. heat: backward Euler on the increments of [T_s, T_1..T_n]
  constexpr int n = SOIL_LAYERS + 1;
  double t[n], k[n], sub[n] = {}, diag[n] = {}, sup[n] = {}, rhs[n] = {};
  t[0] = ts_mix;
  for (int i = 0; i < SOIL_LAYERS; ++i) t[i + 1] = tl[i];
  k[0] = soil_thermal_conductivity(th[0]) / (0.5 * dz[0]);
  for (int i = 0; i + 1 < SOIL_LAYERS; ++i) {
    k[i + 1] = 1.0 / (0.5 * dz[i] / soil_thermal_conductivity(th[i]) +
                      0.5 * dz[i + 1] / soil_thermal_conductivity(th[i + 1]));
  }
  k[n - 1] = 0.0;
  const double tk = ts_mix + K0;
  const double lw_a = 4.0 * SEB_EMISSIVITY * SIGMA_SB * tk * tk * tk;
  const double hc = heat_transfer_coeff(speed);
  const double cs = SEB_SKIN_C + CP_WATER * pond;
  diag[0] = cs / dt + lw_a + hc + k[0];
  sup[0] = -k[0];
  rhs[0] = sw - longwave_net(ts_mix, t_amb) - hc * (ts_mix - ta) - k[0] * (ts_mix - t[1]) - L_VAP * e;
  for (int i = 1; i < n; ++i) {
    const double cap = soil_heat_capacity(th[i - 1]) * dz[i - 1];
    sub[i] = -k[i - 1];
    diag[i] = cap / dt + k[i - 1] + k[i];
    sup[i] = -k[i];
    rhs[i] = k[i - 1] * (t[i - 1] - t[i]) + (i + 1 < n ? k[i] * (t[i + 1] - t[i]) : 0.0);
  }
  for (int i = 1; i < n; ++i) {
    const double w = sub[i] / diag[i - 1];
    diag[i] -= w * sup[i - 1];
    rhs[i] -= w * rhs[i - 1];
  }
  double xs[n];
  xs[n - 1] = rhs[n - 1] / diag[n - 1];
  for (int i = n - 2; i >= 0; --i) xs[i] = (rhs[i] - sup[i] * xs[i + 1]) / diag[i];

  SoilStep out{};
  out.col.ts = ts_mix + xs[0];
  out.col.pond = pond;
  for (int i = 0; i < SOIL_LAYERS; ++i) {
    out.col.theta[i] = th[i];
    out.col.temp[i] = tl[i] + xs[i + 1];
  }
  out.e = e;
  out.h = hc * (out.col.ts - ta);
  out.g = k[0] * (out.col.ts - out.col.temp[0]);
  out.infiltration = infil;
  out.runoff = runoff;
  out.drainage = drain;
  return out;
}

double soil_skin_equilibrium(double sw, double t_amb, double q_amb, double beta) {
  const double k = SEB_H_FREE + SEB_SOIL_G;
  const double ev = L_VAP * RHO_AIR * WET_EVAP_VEL * beta;
  double t = t_amb;
  for (int i = 0; i < 60; ++i) {
    const double tk = t + K0;
    const double qs = q_sat(t);
    const double wet = qs > q_amb ? 1.0 : 0.0;
    const double es = 610.94 * std::exp(17.625 * t / (t + 243.04));
    const double des = es * 17.625 * 243.04 / ((t + 243.04) * (t + 243.04));
    const double dqs = 0.622 * 101325.0 * des / ((101325.0 - 0.378 * es) * (101325.0 - 0.378 * es));
    const double f = sw - longwave_net(t, t_amb) - k * (t - t_amb) - ev * wet * (qs - q_amb);
    const double df = -4.0 * SEB_EMISSIVITY * SIGMA_SB * tk * tk * tk - k - ev * wet * dqs;
    const double step = f / df;
    t -= step;
    if (std::fabs(step) < 1e-12) break;
  }
  return t;
}

SoilColumn soil_init(double sw, double t_amb, double q_amb, double theta0) {
  SoilColumn c{};
  c.pond = 0.0;
  for (int i = 0; i < SOIL_LAYERS; ++i) c.theta[i] = theta0;
  if (sw < 0.0) {
    c.ts = t_amb;
    for (double& v : c.temp) v = t_amb;
    return c;
  }
  c.ts = soil_skin_equilibrium(sw, t_amb, q_amb, soil_beta(theta0));
  const double t1 = c.ts - SEB_SOIL_G * (c.ts - t_amb) / (soil_thermal_conductivity(theta0) / (0.5 * soil_dz(0)));
  const double kappa = soil_thermal_conductivity(theta0) / soil_heat_capacity(theta0);
  const double d = std::sqrt(2.0 * kappa / (2.0 * PI_EXACT / SOIL_DAY));
  for (int i = 0; i < SOIL_LAYERS; ++i) c.temp[i] = t_amb + (t1 - t_amb) * std::exp(-(soil_depth(i) - soil_depth(0)) / d);
  return c;
}

}  // namespace wind_ref

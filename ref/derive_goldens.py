#!/usr/bin/env python3
"""Derive ref/goldens.inc: the golden values every wind_ref build is checked against.

Each value is a 50-digit mpmath evaluation of the formula as docs/physics.md and the
WGSL state it (src/shaders/{common,droplets,advect,apply_scatter,coalesce}.wgsl),
written here from scratch. Nothing calls into ref/, so a golden checks the C++
instead of echoing it. Values are rounded to 17 significant digits.

goldens.inc is an X-macro table, one case per line:

    G("label", fn, want, rel_tol, arg0, arg1, ...)

`fn` names `wr_<fn>` in ref/wind_ref_c.h. rel_tol is 1e-9 for formula checks
(see ref/wind_ref_test.cpp for why), 0 for "must be exactly this", and a
looser value only for rows that compare an approximation with the exact
mathematical function (marked "vs exact"). The C++ test expands the table
directly; Vitest (test/ref/goldens.test.ts) parses it and runs it against the
TypeScript twins and, when built, the WebAssembly build of ref/.

Run from the repo root (needs mpmath):  python3 ref/derive_goldens.py
"""

from decimal import Decimal
from pathlib import Path

import mpmath as mp

mp.mp.dps = 50
M = mp.mpf

OUT = Path(__file__).with_name("goldens.inc")
REL = 1e-9

# --- constants, as common.wgsl writes them -----------------------------------------

PI = mp.pi
L_VAP = M("2.45e6")
CP_AIR = M("1005.0")
RHO_AIR = M("1.2")
RHO_W = M("1000.0")
NU_AIR = M("1.5e-5")
DV_H2O = M("2.5e-5")
SC_AIR = M("0.6")
PR_T = M("0.7")
NU_T_CFL = M("0.3")
LEAF_G = M("0.5")
LEAF_WATER_CAP = M("0.2")
LEAF_SIZE = M("0.05")
LEAF_GV = M("0.0071")
LEAF_U_MIN = M("0.1")
SIGMA_SB = M("5.670374e-8")
SEB_EMISSIVITY = M("0.95")
SEB_SKY_DEPRESSION = M("18.0")
SEB_H_FREE = M("5.7")
SEB_H_FORCED = M("3.8")
SEB_SOIL_G = M("10.0")
SEB_SKIN_C = M("4000.0")
SEB_ALBEDO = M("0.23")
SEB_DIFFUSE = M("0.15")
WET_EVAP_VEL = M("0.005")
# Soil constants enter as the doubles the C++/TS/WGSL hold (x() is defined below), so that
# bounds such as theta_s - theta meet exactly at saturation, as they do in every build.
CP_WATER = float("4180.0")
SOIL_THETA_S = float("0.45")
SOIL_THETA_FC = float("0.31")
SOIL_THETA_WP = float("0.15")
SOIL_B = float("5.4")
SOIL_PSI_S = float("0.48")
SOIL_KSAT = float("7.0e-6")
SOIL_PSI_F = float("0.09")
SOIL_POND_RET = float("0.5")
SOIL_POND_MAX = float("2.0")
SOIL_DZ_TOP = float("0.01")
SOIL_DZ_RATIO = float("3.0")
SOIL_C_DRY = float("1.2e6")
SOIL_LAMBDA_DRY = float("0.25")
SOIL_LAMBDA_SAT = float("1.6")
SOIL_DAY = float("86400.0")
SOIL_LAYERS = 4
K0 = M("273.15")


def x(v):
    """The exact value of the double the C++ / JS side receives for literal v."""
    return M(float(v))


CP_WATER, SOIL_THETA_S, SOIL_THETA_FC, SOIL_THETA_WP, SOIL_B, SOIL_PSI_S, SOIL_KSAT, SOIL_PSI_F = map(
    x, (CP_WATER, SOIL_THETA_S, SOIL_THETA_FC, SOIL_THETA_WP, SOIL_B, SOIL_PSI_S, SOIL_KSAT, SOIL_PSI_F))
SOIL_POND_RET, SOIL_POND_MAX, SOIL_DZ_TOP, SOIL_DZ_RATIO, SOIL_C_DRY, SOIL_LAMBDA_DRY, SOIL_LAMBDA_SAT, SOIL_DAY = map(
    x, (SOIL_POND_RET, SOIL_POND_MAX, SOIL_DZ_TOP, SOIL_DZ_RATIO, SOIL_C_DRY, SOIL_LAMBDA_DRY, SOIL_LAMBDA_SAT,
        SOIL_DAY))

# --- formulas -------------------------------------------------------------------------


def q_sat(t):
    if t <= -243:
        return M(0)
    es = M("610.94") * mp.exp(M("17.625") * t / (t + M("243.04")))
    p = M("101325.0")
    return M("0.622") * es / (p - M("0.378") * es)


def virt_temp(t, q):
    return (t + K0) * (1 + M("0.61") * q)


def d2_step(r, speed, t, q, dt):
    re = 2 * r * speed / NU_AIR
    sh = 2 + M("0.6") * mp.sqrt(re) * mp.cbrt(SC_AIR)
    deficit = max(M(0), q_sat(t) - q)
    dr2 = -(2 * DV_H2O * sh * RHO_AIR / RHO_W) * deficit
    r_new = mp.sqrt(max(M(0), r * r + dr2 * dt))
    dm = RHO_W * M(4) / 3 * PI * max(M(0), r**3 - r_new**3)
    return dict(re=re, sh=sh, deficit=deficit, dr2=dr2, r_new=r_new, dm=dm)


def latent_dT(dm, m_cell, on):
    return -(L_VAP * dm) / (m_cell * CP_AIR) if on else M(0)


def filter_width(h):
    return mp.fprod(h) ** (M(1) / len(h))


def strain_rate_magnitude(g):
    d = len(g)
    s2 = mp.fsum((g[a][b] + g[b][a]) ** 2 / 4 for a in range(d) for b in range(d))
    return mp.sqrt(2 * s2)


def smagorinsky_nu(cs, delta, s):
    return (cs * delta) ** 2 * s


def eddy_viscosity_limit(dt, h):
    return NU_T_CFL / (dt * mp.fsum(1 / (a * a) for a in h))


def confinement_force(eps, delta, g, w):
    ln = mp.sqrt(mp.fsum(c * c for c in g))
    if ln <= M("1e-6"):
        return [M(0)] * 3
    n = [c / ln for c in g]
    s = eps * delta
    return [s * (n[1] * w[2] - n[2] * w[1]), s * (n[2] * w[0] - n[0] * w[2]), s * (n[0] * w[1] - n[1] * w[0])]


def smoothstep01(t):
    u = max(M(0), min(M(1), t))
    return u * u * (3 - 2 * u)


def terrain_height(kind, rise, w, xp):
    t = xp / w
    if kind == 1:
        return rise * max(M(0), min(M(1), (t - M("0.1")) / M("0.8")))
    if kind == 2:
        return rise * (1 - smoothstep01(abs(t - M("0.5")) / M("0.35")))
    if kind == 3:
        return rise * smoothstep01(abs(t - M("0.5")) / M("0.35"))
    return M(0)


def leaf_conductance(speed):
    return LEAF_GV * mp.sqrt(max(speed, LEAF_U_MIN) / LEAF_SIZE)


def canopy_evaporation(lad, water, speed, deficit, dt):
    cap = LEAF_WATER_CAP * lad
    if cap <= 0:
        return M(0)
    w = min(water, cap)
    f_wet = (w / cap) ** (M(2) / 3)
    dq = deficit * (1 - mp.exp(-lad * leaf_conductance(speed) * f_wet * dt))
    return min(dq, w / RHO_AIR)


# Giles (2010), "Approximating the erfinv function", single-precision branch:
# the coefficients exactly as droplets.wgsl writes them.
ERFINV_A = ["2.81022636e-8", "3.43273939e-7", "-3.5233877e-6", "-4.39150654e-6", "0.00021858087",
            "-0.00125372503", "-0.00417768164", "0.246640727", "1.50140941"]
ERFINV_B = ["-0.000200214257", "0.000100950558", "0.00134934322", "-0.00367342844", "0.00573950773",
            "-0.0076224613", "0.00943887047", "1.00167406", "2.83297682"]


def erfinv_approx(v):
    w = -mp.log((1 - v) * (1 + v))
    if w < 5:
        w, cs = w - M("2.5"), ERFINV_A
    else:
        w, cs = mp.sqrt(w) - 3, ERFINV_B
    p = M(cs[0])
    for c in cs[1:]:
        p = M(c) + p * w
    return p * v


def probit(u):
    return mp.sqrt(2) * erfinv_approx(2 * u - 1)


def lognormal_quantile(u, r_med, sg):
    return r_med * mp.exp(mp.log(sg) * probit(u))


def rosin_rammler_quantile(u, xs, n):
    return xs * (-mp.log(1 - u)) ** (1 / n)


def lognormal_moment(k, r_med, sg):
    return r_med**k * mp.exp(k * k * mp.log(sg) ** 2 / 2)


def rosin_rammler_moment(k, xs, n):
    return xs**k * mp.gamma(1 + k / n)


def collision_kernel(r1, r2, dv, eff):
    return eff * PI * (r1 + r2) ** 2 * dv


def coalescence_probability(kern, xi, dt, dv, n):
    pairs = max(mp.floor(n / 2), M(1))
    return xi * kern * dt / dv * (n * (n - 1) / 2) / pairs


def coalesced_radius(ra, rb, g):
    return mp.cbrt(g * ra**3 + rb**3)


def longwave_net(ts, t_amb):
    return SEB_EMISSIVITY * SIGMA_SB * ((ts + K0) ** 4 - (t_amb - SEB_SKY_DEPRESSION + K0) ** 4)


def heat_transfer_coeff(speed):
    return SEB_H_FREE + SEB_H_FORCED * speed


def absorbed_shortwave(flux, cos_i, tau, sin_e):
    return (1 - SEB_ALBEDO) * (flux * max(M(0), cos_i) * tau + SEB_DIFFUSE * flux * max(M(0), sin_e))


def skin_step(ts, sw, ta, qa, wet, speed, t_amb, dt):
    # C (T' - T)/dt = SW - [LW(T) + 4 eps sigma T^3 (T' - T)] - hc (T' - Ta) - G (T' - Tamb) - L E(T)
    a = 4 * SEB_EMISSIVITY * SIGMA_SB * (ts + K0) ** 3
    hc = heat_transfer_coeff(speed)
    e = RHO_AIR * WET_EVAP_VEL * wet * max(M(0), q_sat(ts) - qa)
    c = SEB_SKIN_C / dt
    nxt = (c * ts + sw - longwave_net(ts, t_amb) + a * ts + hc * ta + SEB_SOIL_G * t_amb - L_VAP * e) / (
        c + a + hc + SEB_SOIL_G)
    return dict(ts=nxt, h=hc * (nxt - ta), e=e)


def skin_equilibrium(sw, t_amb):
    k = SEB_H_FREE + SEB_SOIL_G
    return mp.findroot(lambda t: sw - longwave_net(t, t_amb) - k * (t - t_amb), t_amb)


# --- soil column (docs/physics.md "Soil column") ----------------------------------------------
# Written from docs/physics.md's statement of the model, not from ref/ or the shaders.

SOIL_DZ = [SOIL_DZ_TOP * SOIL_DZ_RATIO**i for i in range(SOIL_LAYERS)]


def soil_depth(i):
    return mp.fsum(SOIL_DZ[:i]) + SOIL_DZ[i] / 2


def soil_conductivity(th):
    return SOIL_KSAT * (max(M(0), th) / SOIL_THETA_S) ** (2 * SOIL_B + 3)


def soil_diffusivity(th):
    return SOIL_B * SOIL_KSAT * SOIL_PSI_S / SOIL_THETA_S * (max(M(0), th) / SOIL_THETA_S) ** (SOIL_B + 2)


def soil_beta(th):
    return min(M(1), max(M(0), (th - SOIL_THETA_WP) / (SOIL_THETA_FC - SOIL_THETA_WP)))


def infiltration_capacity(th):
    return SOIL_KSAT * (1 + SOIL_PSI_F * (1 - th / SOIL_THETA_S) / (SOIL_DZ[0] / 2))


def soil_lambda(th):
    return SOIL_LAMBDA_DRY + (SOIL_LAMBDA_SAT - SOIL_LAMBDA_DRY) * th / SOIL_THETA_S


def soil_cv(th):
    return SOIL_C_DRY + RHO_W * CP_WATER * th


def soil_mix(t, cap, m, t_in):
    return (cap * t + CP_WATER * m * t_in) / (cap + CP_WATER * m)


def soil_step(ts, pond, th, tl, sw, ta, qa, speed, t_amb, rain, dz_air, dt):
    th, tl, dz = list(th), list(tl), SOIL_DZ
    # 1. rain mixes into the surface water and the skin at the air temperature
    cs0 = SEB_SKIN_C + CP_WATER * pond
    p = pond + rain
    tsm = soil_mix(ts, cs0, rain, ta)
    # 2. evaporation: open water first, then beta(theta_1) of the remaining demand; at most what the air takes
    e_wet = RHO_AIR * WET_EVAP_VEL * max(M(0), q_sat(tsm) - qa)
    cap_air = RHO_AIR * dz_air * max(M(0), q_sat(ta) - qa)
    ev_p = min(e_wet * dt, p, cap_air)
    ev_s = min(soil_beta(th[0]) * (e_wet * dt - ev_p), RHO_W * th[0] * dz[0], cap_air - ev_p)
    p -= ev_p
    th[0] -= ev_s / (RHO_W * dz[0])
    e = (ev_p + ev_s) / dt
    # 3. infiltration of what the surface holds beyond the retention
    inf = min(max(M(0), p - SOIL_POND_RET), RHO_W * infiltration_capacity(th[0]) * dt,
              RHO_W * (SOIL_THETA_S - th[0]) * dz[0])
    tl[0] = soil_mix(tl[0], soil_cv(th[0]) * dz[0], inf, tsm)
    th[0] += inf / (RHO_W * dz[0])
    p -= inf
    # 4. runoff
    off = max(M(0), p - SOIL_POND_MAX)
    p -= off
    # 5. between layers, top down
    for i in range(SOIL_LAYERS - 1):
        a, b = th[i], th[i + 1]
        dzc = (dz[i] + dz[i + 1]) / 2
        mg = RHO_W * soil_conductivity(a) * dt
        md = RHO_W * (a - b) * min(soil_diffusivity((a + b) / 2) * dt / dzc, dz[i] * dz[i + 1] / (dz[i] + dz[i + 1]))
        down = min(RHO_W * a * dz[i], RHO_W * (SOIL_THETA_S - b) * dz[i + 1])
        up = min(RHO_W * b * dz[i + 1], RHO_W * (SOIL_THETA_S - a) * dz[i])
        m = min(down, max(-up, mg + md))
        if m > 0:
            tl[i + 1] = soil_mix(tl[i + 1], soil_cv(b) * dz[i + 1], m, tl[i])
        elif m < 0:
            tl[i] = soil_mix(tl[i], soil_cv(a) * dz[i], -m, tl[i + 1])
        th[i] = a - m / (RHO_W * dz[i])
        th[i + 1] = b + m / (RHO_W * dz[i + 1])
    # 6. free drainage below
    j = SOIL_LAYERS - 1
    dr = min(RHO_W * soil_conductivity(th[j]) * dt, RHO_W * th[j] * dz[j])
    th[j] -= dr / (RHO_W * dz[j])
    th = [min(SOIL_THETA_S, max(M(0), v)) for v in th]
    p = min(SOIL_POND_MAX, max(M(0), p))
    # 7. backward Euler for [T_s, T_1..T_4], solved as a dense system (not the Thomas algorithm)
    n = SOIL_LAYERS + 1
    k = [soil_lambda(th[0]) / (dz[0] / 2)]
    k += [1 / (dz[i] / (2 * soil_lambda(th[i])) + dz[i + 1] / (2 * soil_lambda(th[i + 1]))) for i in range(SOIL_LAYERS - 1)]
    k += [M(0)]
    cap = [SEB_SKIN_C + CP_WATER * p] + [soil_cv(th[i]) * dz[i] for i in range(SOIL_LAYERS)]
    a_lw = 4 * SEB_EMISSIVITY * SIGMA_SB * (tsm + K0) ** 3
    hc = heat_transfer_coeff(speed)
    A = mp.matrix(n, n)
    rhs = mp.matrix(n, 1)
    told = [tsm] + tl
    for r in range(n):
        A[r, r] = cap[r] / dt
        rhs[r] = cap[r] / dt * told[r]
    A[0, 0] += a_lw + hc
    rhs[0] += sw - longwave_net(tsm, t_amb) + a_lw * tsm + hc * ta - L_VAP * e
    for r in range(n - 1):
        A[r, r] += k[r]
        A[r + 1, r + 1] += k[r]
        A[r, r + 1] -= k[r]
        A[r + 1, r] -= k[r]
    x = mp.lu_solve(A, rhs)
    ts_new = x[0]
    temp = [x[i + 1] for i in range(SOIL_LAYERS)]
    return dict(ts=ts_new, pond=p, th=th, tl=temp, e=e, h=hc * (ts_new - ta), g=k[0] * (ts_new - temp[0]),
                infiltration=inf, runoff=off, drainage=dr)


SOIL_FIELDS = ["ts", "pond", "th0", "th1", "th2", "th3", "t0", "t1", "t2", "t3", "e", "h", "g", "infiltration",
               "runoff", "drainage"]


def soil_field(s, name):
    if name.startswith("th"):
        return s["th"][int(name[2])]
    if name in ("t0", "t1", "t2", "t3"):
        return s["tl"][int(name[1])]
    return s[name]


def soil_skin_equilibrium(sw, t_amb, q_amb, beta):
    k = SEB_H_FREE + SEB_SOIL_G
    ev = L_VAP * RHO_AIR * WET_EVAP_VEL * beta
    return mp.findroot(lambda t: sw - longwave_net(t, t_amb) - k * (t - t_amb) - ev * max(M(0), q_sat(t) - q_amb), t_amb)


def soil_init(sw, t_amb, q_amb, th0):
    ts = soil_skin_equilibrium(sw, t_amb, q_amb, soil_beta(th0))
    t1 = ts - SEB_SOIL_G * (ts - t_amb) / (soil_lambda(th0) / (SOIL_DZ[0] / 2))
    d = mp.sqrt(2 * (soil_lambda(th0) / soil_cv(th0)) / (2 * mp.pi / SOIL_DAY))
    return [ts] + [t_amb + (t1 - t_amb) * mp.exp(-(soil_depth(i) - soil_depth(0)) / d) for i in range(SOIL_LAYERS)]


# --- formatting -------------------------------------------------------------------------


def fmt_want(v):
    if v == 0:
        return "0.0"
    s = f"{Decimal(mp.nstr(v, 30, strip_zeros=False)):.16e}"
    mant, exp = s.split("e")
    return f"{mant}e{int(exp)}"


def fmt_arg(v):
    return repr(float(v))


rows = []


def G(label, fn, want, *args, tol=REL):
    assert '"' not in label
    rows.append(f'G("{label}", {fn}, {fmt_want(want)}, {tol!r}, {", ".join(fmt_arg(a) for a in args)})')


def section(title):
    rows.append("")
    rows.append(f"// --- {title} " + "-" * max(0, 76 - len(title)))


# --- scenario: the slice's defaults (ref/wind_ref_test.cpp SCENARIO_*) ---------------

T_AMB = x(30.0)
DT = x(1.0 / 120.0)
H = x(32.0 / 512.0)
Q_AMB = x(float(M("0.2") * q_sat(T_AMB)))  # what the sim computes, as a double
M_CELL = RHO_AIR * H * H

# --- core ------------------------------------------------------------------------------

section("core: saturation humidity, virtual temperature, cell mass")
for t in (-10.0, 0.0, 20.0, 30.0):
    G(f"q_sat({t:g} C)", "q_sat", q_sat(x(t)), t)
G("q_sat(-243 C) guard", "q_sat", M(0), -243.0, tol=0.0)
G("virt_temp(30 C, q=0)", "virt_temp", virt_temp(T_AMB, M(0)), 30.0, 0.0)
G("virt_temp(30 C, q_amb)", "virt_temp", virt_temp(T_AMB, Q_AMB), 30.0, Q_AMB)
QS30 = x(float(q_sat(T_AMB)))
G("virt_temp(30 C, q_sat)", "virt_temp", virt_temp(T_AMB, QS30), 30.0, QS30)
G("cell_mass(h=0.0625)", "cell_mass", M_CELL, H)

section("core: d^2 evaporation step of a 100 um drop, latent cooling")
R = x(100e-6)
for tag, speed, dt in (("still", 0.0, DT), ("1 m/s", 1.0, DT), ("clamp", 0.0, x(10.0))):
    s = d2_step(R, x(speed), T_AMB, Q_AMB, dt)
    args = (R, speed, T_AMB, Q_AMB, dt)
    for field in ("re", "sh", "deficit", "dr2", "r_new", "dm"):
        exact = (tag != "1 m/s" and field in ("re", "sh")) or (tag == "clamp" and field == "r_new")
        G(f"{tag}: {field}", f"d2_step_{field}", s[field], *args, tol=0.0 if exact else REL)
    dm = x(float(s["dm"]))
    G(f"{tag}: dT latent ON", "latent_dT", latent_dT(dm, M_CELL, True), dm, float(M_CELL), 1.0)
    G(f"{tag}: dT latent OFF", "latent_dT", M(0), dm, float(M_CELL), 0.0, tol=0.0)
# "Saturated" sits a hair above q_sat(30 C): a double rounded from the exact
# q_sat can be an ulp below what the code computes, which would leave a 1e-17
# deficit; the guard under test is "no deficit, no evaporation".
QSAT_UP = x(float(q_sat(T_AMB) * (1 + M("1e-12"))))
for field in ("deficit", "dm"):
    G(f"saturated: {field}", f"d2_step_{field}", M(0), R, 0.0, T_AMB, QSAT_UP, DT, tol=0.0)
G("saturated: r_new == r", "d2_step_r_new", R, R, 0.0, T_AMB, QSAT_UP, DT, tol=0.0)
G("supersaturated: dm (no growth)", "d2_step_dm", M(0), R, 0.0, T_AMB, x(float(2 * QS30)), DT, tol=0.0)

# --- Smagorinsky LES -----------------------------------------------------------------

section("Smagorinsky LES: filter width, |S|, nu_t, stability limit")
G("filter_width slice (h, h)", "filter_width", filter_width([H, H]), 2, H, H, 0.0)
HV = [x(0.25), x(0.3125), x(0.25)]
DV = filter_width(HV)
G("filter_width volume (0.25, 0.3125, 0.25)", "filter_width", DV, 3, *HV)
SHEAR = [[M(0), M(0)], [M(4), M(0)]]  # du/dy = 4 1/s
G("|S| 2D shear du/dy = 4", "strain_rate_magnitude", strain_rate_magnitude(SHEAR), 2, 0, 0, 0, 4, 0, 0, 0, 0, 0)
G3 = [[0.3, -1.2, 0.5], [2.0, -0.1, 0.7], [-0.4, 1.1, -0.2]]
S3 = strain_rate_magnitude([[x(v) for v in r] for r in G3])
G("|S| 3D general gradient", "strain_rate_magnitude", S3, 3, *[v for r in G3 for v in r])
G("|S| 2D rotation (no strain)", "strain_rate_magnitude", M(0), 2, 0, -2.5, 0, 2.5, 0, 0, 0, 0, 0, tol=0.0)
CS = x(0.17)
G("nu_t slice: C_s .17, |S| 4", "smagorinsky_nu", smagorinsky_nu(CS, H, M(4)), CS, H, 4.0)
DVd, S3d = x(float(DV)), x(float(S3))
G("nu_t volume: C_s .17, 3D |S|", "smagorinsky_nu", smagorinsky_nu(CS, DVd, S3d), CS, DVd, S3d)
G("nu_t limit slice", "eddy_viscosity_limit", eddy_viscosity_limit(DT, [H, H]), DT, 2, H, H, 0.0)
G("nu_t limit volume", "eddy_viscosity_limit", eddy_viscosity_limit(DT, HV), DT, 3, *HV)

section("vorticity confinement (non-physical): f = eps delta (N x omega)")
EPS = x(0.4)
for tag, g, w in (("2D", (0.5, 2.0, 0.0), (0.0, 0.0, 3.0)), ("3D", (-1.5, 0.25, 0.8), (0.7, -2.0, 1.1))):
    f = confinement_force(EPS, H, [x(c) for c in g], [x(c) for c in w])
    for axis, comp in zip("xyz", f):
        exact = tag == "2D" and axis == "z"
        G(f"confinement {tag}: f_{axis}", f"confinement_force_{axis}", comp, EPS, H, *g, *w, tol=0.0 if exact else REL)
G("confinement: flat |omega| (no force)", "confinement_force_x", M(0), EPS, H, 1e-7, 0.0, 0.0, 0.0, 0.0, 3.0, tol=0.0)

# --- terrain (slice) ------------------------------------------------------------------

section("terrain profiles (slice): z(x) over a 32 m domain")
for kind, name, rise, xs in ((1, "slope", 2.0, (1.0, 10.0, 16.0, 31.0)), (2, "hill", 3.0, (16.0, 10.0, 24.5, 2.0)),
                             (3, "valley", 1.5, (16.0, 12.3, 30.0)), (0, "flat", 2.0, (12.0,))):
    for xp in xs:
        z = terrain_height(kind, x(rise), M(32), x(xp))
        exact = z == 0 or z == x(rise) or (kind == 1 and xp == 16.0)
        G(f"terrain {name} rise {rise:g} at x={xp:g}", "terrain_height", z, float(kind), rise, 32.0, xp,
          tol=0.0 if exact else REL)

# --- canopy ----------------------------------------------------------------------------

section("canopy: drag, interception, wet-leaf evaporation")
CD, LAD = x(0.2), x(2.0)
G("drag force u = 3 m/s", "canopy_drag_force", -CD * LAD * 3 * 3, 3.0, 3.0, CD, LAD)
SP = mp.sqrt(13)
G("drag force u_x = 2 of (2, 3)", "canopy_drag_force", -CD * LAD * x(float(SP)) * 2, 2.0, float(SP), CD, LAD)
G("drag factor 3 m/s, dt", "canopy_drag_factor", 1 / (1 + DT * CD * LAD * 3), 3.0, CD, LAD, DT)
G("drag factor still air", "canopy_drag_factor", M(1), 0.0, CD, LAD, DT, tol=0.0)
G("interception LAD 2, 5 cm", "interception_probability", 1 - mp.exp(-LEAF_G * LAD * x(0.05)), LAD, 0.05)
G("interception LAD 0", "interception_probability", M(0), 0.0, 0.05, tol=0.0)
G("leaf conductance 1 m/s", "leaf_conductance", leaf_conductance(M(1)), 1.0)
G("leaf conductance floor (0.02 m/s)", "leaf_conductance", leaf_conductance(x(0.02)), 0.02)
DEF = x(float(q_sat(T_AMB) - Q_AMB))
G("leaf evaporation half-wet", "canopy_evaporation", canopy_evaporation(LAD, x(0.2), M(1), DEF, DT),
  LAD, 0.2, 1.0, DEF, DT)
G("leaf evaporation saturated film", "canopy_evaporation", canopy_evaporation(LAD, x(0.5), M(1), DEF, DT),
  LAD, 0.5, 1.0, DEF, DT)
G("leaf evaporation limited by water", "canopy_evaporation",
  canopy_evaporation(LAD, x(1e-9), M(1), DEF, x(1e4)), LAD, 1e-9, 1.0, DEF, 1e4)
G("leaf evaporation no foliage", "canopy_evaporation", M(0), 0.0, 0.2, 1.0, DEF, DT, tol=0.0)

# --- drop-size distributions -------------------------------------------------------------

section("drop sizes: erf^-1 polynomial, quantiles, moments")
for v in (0.5, 0.9, -0.3, 0.999):
    G(f"erfinv_approx({v:g})", "erfinv_approx", erfinv_approx(x(v)), v)
# How far Giles' polynomial is from the true erf^-1: it is a float32 fit.
for v in (0.5, 0.999):
    G(f"erfinv_approx({v:g}) vs exact", "erfinv_approx", mp.erfinv(x(v)), v, tol=1e-7)
G("probit(0.5)", "probit", M(0), 0.5, tol=0.0)
G("probit(0.975)", "probit", probit(x(0.975)), 0.975)
G("probit(0.975) vs exact", "probit", mp.sqrt(2) * mp.erfinv(2 * x(0.975) - 1), 0.975, tol=1e-7)
for u, rm, sg in ((0.975, 200e-6, 2.0), (0.1, 100e-6, 1.5)):
    G(f"lognormal quantile u={u:g} r_med={rm * 1e6:g}um sg={sg:g}", "lognormal_quantile",
      lognormal_quantile(x(u), x(rm), x(sg)), u, rm, sg)
for u, xs, n in ((0.5, 200e-6, 2.0), (0.9, 300e-6, 3.5)):
    G(f"Rosin-Rammler quantile u={u:g} X={xs * 1e6:g}um n={n:g}", "rosin_rammler_quantile",
      rosin_rammler_quantile(x(u), x(xs), x(n)), u, xs, n)
for k in (2.0, 3.0):
    G(f"lognormal E[r^{k:g}] (200um, 2)", "lognormal_moment", lognormal_moment(x(k), x(200e-6), x(2.0)),
      k, 200e-6, 2.0)
    for n in (2.0, 3.5):
        G(f"Rosin-Rammler E[r^{k:g}] (200um, {n:g})", "rosin_rammler_moment",
          rosin_rammler_moment(x(k), x(200e-6), x(n)), k, 200e-6, n)

# --- collision-coalescence ---------------------------------------------------------------

section("coalescence: kernel, pair probability, merged radius")
K1 = collision_kernel(x(500e-6), x(100e-6), x(2.0), M(1))
G("kernel 500um + 100um, 2 m/s", "collision_kernel", K1, 500e-6, 100e-6, 2.0, 1.0)
G("kernel 200um + 50um, 1.3 m/s, E .8", "collision_kernel",
  collision_kernel(x(200e-6), x(50e-6), x(1.3), x(0.8)), 200e-6, 50e-6, 1.3, 0.8)
K1d = x(float(K1))
VS = H * H  # slice cell volume per metre of depth
for n in (5.0, 2.0):
    G(f"pair probability n={n:g}, xi 1000", "coalescence_probability",
      coalescence_probability(K1d, M(1000), DT, VS, x(n)), K1d, 1000.0, DT, float(VS), n)
G("pair probability n=1", "coalescence_probability", M(0), K1d, 1000.0, DT, float(VS), 1.0, tol=0.0)
G("merged radius 3 x 100um + 500um", "coalesced_radius", coalesced_radius(x(100e-6), x(500e-6), M(3)),
  100e-6, 500e-6, 3.0)
G("merged radius 50um + 50um", "coalesced_radius", coalesced_radius(x(50e-6), x(50e-6), M(1)),
  50e-6, 50e-6, 1.0)

# --- surface energy balance --------------------------------------------------------------

section("surface energy balance: longwave, convection, sunlight, skin step")
for ts in (30.0, 45.0):
    G(f"longwave_net(T_s {ts:g}, T_amb 30)", "longwave_net", longwave_net(x(ts), T_AMB), ts, 30.0)
G("longwave_net at sky temperature", "longwave_net", M(0), 12.0, 30.0, tol=0.0)
G("h still air", "heat_transfer_coeff", SEB_H_FREE, 0.0)
G("h at 2.5 m/s", "heat_transfer_coeff", heat_transfer_coeff(x(2.5)), 2.5)
SW = absorbed_shortwave(M(800), x(0.8), M(1), x(0.6))
G("SW sunlit (800, cos i .8, sin e .6)", "absorbed_shortwave", SW, 800.0, 0.8, 1.0, 0.6)
G("SW tree shade (tau 0)", "absorbed_shortwave", absorbed_shortwave(M(800), x(0.8), M(0), x(0.6)),
  800.0, 0.8, 0.0, 0.6)
G("SW facing away (cos i < 0)", "absorbed_shortwave", absorbed_shortwave(M(800), x(-0.2), M(1), x(0.6)),
  800.0, -0.2, 1.0, 0.6)
G("SW sun below horizon", "absorbed_shortwave", M(0), 800.0, -0.1, 1.0, -0.1, tol=0.0)
SWd = x(float(SW))
for tag, wet in (("dry", 0.0), ("wet", 1.0)):
    s = skin_step(x(45.0), SWd, T_AMB, Q_AMB, x(wet), M(1), T_AMB, DT)
    args = (45.0, SWd, 30.0, Q_AMB, wet, 1.0, 30.0, DT)
    G(f"skin step {tag}: T_s", "skin_step_ts", s["ts"], *args)
    G(f"skin step {tag}: H", "skin_step_h", s["h"], *args)
    G(f"skin step {tag}: E", "skin_step_e", s["e"], *args, tol=0.0 if wet == 0 else REL)
G("skin equilibrium, sunlit", "skin_equilibrium", skin_equilibrium(SWd, T_AMB), SWd, 30.0)
G("skin equilibrium, night", "skin_equilibrium", skin_equilibrium(M(0), T_AMB), 0.0, 30.0)

# --- soil column ---------------------------------------------------------------------

section("soil column: loam closures")
for th in (0.0, 0.135, 0.31, 0.45):
    G(f"K(theta {th:g})", "soil_conductivity", soil_conductivity(x(th)), th, tol=0.0 if th == 0 else REL)
    G(f"D(theta {th:g})", "soil_diffusivity", soil_diffusivity(x(th)), th, tol=0.0 if th == 0 else REL)
    G(f"lambda(theta {th:g})", "soil_thermal_conductivity", soil_lambda(x(th)), th)
    G(f"C_v(theta {th:g})", "soil_heat_capacity", soil_cv(x(th)), th)
    G(f"f_cap(theta {th:g})", "infiltration_capacity", infiltration_capacity(x(th)), th)
for th, want in ((0.1, M(0)), (0.15, M(0)), (0.2, None), (0.31, M(1)), (0.4, M(1))):
    G(f"beta(theta {th:g})", "soil_beta", soil_beta(x(th)) if want is None else want, th,
      tol=REL if want is None else 0.0)

section("soil column: skin equilibrium and the starting column")
QA = Q_AMB
for beta in (0.0, 0.5, 1.0):
    G(f"skin equilibrium SW {float(SWd):g}, beta {beta:g}", "soil_skin_equilibrium",
      soil_skin_equilibrium(SWd, T_AMB, QA, x(beta)), SWd, 30.0, QA, beta)
G("skin equilibrium, night, beta 1", "soil_skin_equilibrium", soil_skin_equilibrium(M(0), T_AMB, QA, M(1)),
  0.0, 30.0, QA, 1.0)
for th in (0.135, 0.45):
    col = soil_init(SWd, T_AMB, QA, x(th))
    for i, v in enumerate(col):
        G(f"init theta {th:g}: {'T_s' if i == 0 else f'T_{i}'}", "soil_init", v, float(i), SWd, 30.0, QA, th)

section("soil column: one step (field: 0 T_s, 1 pond, 2-5 theta, 6-9 T, 10 E, 11 H, 12 G, 13-15 infil/runoff/drain)")
SOIL_CASES = [
    # label, ts, pond, theta[4], temp[4], sw, ta, qa, speed, rain, dz, dt
    ("dry sunlit lawn, still air", 53.09, 0.0, (0.135,) * 4, (51.33, 49.0, 41.2, 31.63),
     float(SWd), 30.0, QA, 0.0, 0.0, float(H), float(DT)),
    ("hose on a wetted lawn", 44.0, 0.6, (0.2, 0.15, 0.135, 0.135), (50.0, 48.0, 40.0, 31.6),
     float(SWd), 24.0, 0.009, 1.0, 0.07 * float(DT), float(H), float(DT)),
    ("saturated, ponded: runoff and drainage", 34.0, 1.99, (0.45,) * 4, (34.0, 33.5, 32.0, 30.5),
     float(SWd), 29.0, QA, 2.0, 0.05, float(H), float(DT)),
    ("dry crust over wet soil: capillary rise", 40.0, 0.0, (0.12, 0.35, 0.3, 0.25), (39.0, 35.0, 32.0, 30.0),
     200.0, 31.0, QA, 0.5, 0.0, 0.25, 1.0),
    ("one hour step: every bound", 45.0, 1.5, (0.4, 0.44, 0.3, 0.2), (44.0, 40.0, 35.0, 31.0),
     float(SWd), 30.0, QA, 1.0, 3.0, 0.3125, 3600.0),
]
for label, ts, pond, th, tl, sw, ta, qa, speed, rain, dz_air, dt in SOIL_CASES:
    args = (ts, pond, *th, *tl, sw, ta, qa, speed, 30.0, rain, dz_air, dt)
    s = soil_step(*[x(v) for v in (ts, pond)], [x(v) for v in th], [x(v) for v in tl], x(sw), x(ta), x(qa),
                  x(speed), T_AMB, x(rain), x(dz_air), x(dt))
    for fi, name in enumerate(SOIL_FIELDS):
        want = soil_field(s, name)
        # A zero here can be a store emptied by a transfer of all it held: compare it absolutely.
        G(f"{label}: {name}", "soil_step", want, float(fi), *args, tol=1e-15 if want == 0 else REL)

header = __doc__.strip().splitlines()[0]
text = "\n".join([
    "// GENERATED by ref/derive_goldens.py; do not edit by hand. Re-derive instead.",
    f"// {header}",
    "// G(label, fn, want, rel_tol, args...): see ref/derive_goldens.py.",
    *rows,
    "",
])
OUT.write_text(text)
print(f"wrote {OUT} ({sum(r.startswith('G(') for r in rows)} cases)")

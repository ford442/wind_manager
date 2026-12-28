#!/usr/bin/env node
// @ts-check
// Tie ref/ (the C++ scalar reference) to the code it claims to mirror.
//
// ref/wind_ref_test.cpp pins the C++ numbers to golden values, but on its own it
// cannot notice someone editing `L_VAP` in common.wgsl: the C++ would stay green
// while the shader (and docs/physics.md) moved. This script closes that loop:
//
//   1. Every `constexpr double NAME = value;` in ref/wind_ref.hpp must exist in
//      src/shaders/common.wgsl as `const NAME : f32 = value;` with the same value,
//      and so must every entry of `PHYS` in src/physics/constants.ts (the CPU
//      twins' constants).
//   2. The formulas ref/ re-implements must still appear verbatim (whitespace
//      collapsed) in the shaders, the TypeScript twins and docs/physics.md; and the
//      coefficients of Giles' erf^-1 polynomial must be the same list in
//      droplets.wgsl, src/physics/dropsize.ts, ref/wind_ref.cpp and
//      ref/derive_goldens.py.
//   3. The test scenario (`SCENARIO_*` in ref/wind_ref_test.cpp) must be the
//      slice's defaults, read from src/physics/params.ts (the shared physics
//      schema) and src/sim/params.ts through Vite's module runner.
//
// Step 2 is a tripwire, not a proof: it fails when a pinned expression changes
// *or is merely reformatted*. When it fires, update ref/wind_ref.cpp, change the
// formula in ref/derive_goldens.py and re-run it (it rewrites ref/goldens.inc),
// then update the pin here. The goldens themselves run in ctest (C++) and in
// Vitest (test/ref/goldens.test.ts: the TypeScript twins and, when built, the
// WebAssembly build of ref/).
//
// Run: npm run check:ref  (also part of the CI `ref` job)

import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { runnerImport } from 'vite';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
/** @param {string} rel */
const read = (rel) => readFileSync(join(ROOT, rel), 'utf8');
/** @param {string} s */
const collapse = (s) => s.replace(/\s+/g, ' ');

/** @type {string[]} */
const problems = [];

/**
 * `NAME → value` for every match whose second group is a number.
 * @param {string} text
 * @param {RegExp} pattern two capture groups: name, value
 * @returns {[string, number][]}
 */
function constants(text, pattern) {
  return [...text.matchAll(pattern)].map((m) => [m[1] ?? '', Number((m[2] ?? '').trim())]);
}

// --- 1. constants --------------------------------------------------------------

const wgsl = new Map(constants(read('src/shaders/common.wgsl'), /^const\s+(\w+)\s*:\s*f32\s*=\s*([^;]+);/gm));
const cpp = constants(read('ref/wind_ref.hpp'), /^constexpr\s+double\s+(\w+)\s*=\s*([^;]+);/gm);

if (cpp.length === 0) problems.push('found no `constexpr double NAME = value;` lines in ref/wind_ref.hpp');
for (const [name, value] of cpp) {
  if (!wgsl.has(name)) problems.push(`ref/wind_ref.hpp defines ${name}, but src/shaders/common.wgsl has no \`const ${name} : f32\``);
  else if (wgsl.get(name) !== value) problems.push(`${name}: ref/wind_ref.hpp has ${value}, common.wgsl has ${wgsl.get(name)}`);
  else console.log(`ok   const ${name.padEnd(8)} = ${value}`);
}

const load = async (/** @type {string} */ rel) =>
  (await runnerImport(join(ROOT, rel), { configFile: false, logLevel: 'silent' })).module;

const physConsts = /** @type {{ PHYS: Record<string, number> }} */ (await load('src/physics/constants.ts')).PHYS;
for (const [name, value] of Object.entries(physConsts)) {
  if (!wgsl.has(name)) problems.push(`src/physics/constants.ts PHYS.${name} has no \`const ${name} : f32\` in src/shaders/common.wgsl`);
  else if (wgsl.get(name) !== value) problems.push(`PHYS.${name}: src/physics/constants.ts has ${value}, common.wgsl has ${wgsl.get(name)}`);
  else console.log(`ok   PHYS.${name.padEnd(18)} = ${value} (src/physics/constants.ts)`);
}

// --- 2. pinned formulas --------------------------------------------------------

/** [file, expression that must appear (whitespace-insensitive), what ref/ function mirrors it] */
/** @type {[file: string, expression: string, owner: string][]} */
const PINS = [
  ['src/shaders/common.wgsl', 'let es = 610.94 * exp(17.625 * t_c / (t_c + 243.04));', 'q_sat'],
  ['src/shaders/common.wgsl', 'let p = 101325.0;', 'q_sat'],
  ['src/shaders/common.wgsl', 'return 0.622 * es / (p - 0.378 * es);', 'q_sat'],
  ['src/shaders/common.wgsl', 'return (t_c + 273.15) * (1.0 + 0.61 * q);', 'virt_temp'],
  ['src/physics/params.ts', 'const es = 610.94 * Math.exp((17.625 * tC) / (tC + 243.04));', 'q_sat (TS twin)'],
  ['src/physics/params.ts', 'const p = 101325.0;', 'q_sat (TS twin)'],
  ['src/physics/params.ts', 'return (0.622 * es) / (p - 0.378 * es);', 'q_sat (TS twin)'],
  ['src/physics/params.ts', 'return (p.rhAmb / 100) * qSat(p.tAmb);', 'q_amb'],
  ['src/shaders/droplets.wgsl', 'let re = 2.0 * radius * rel / NU_AIR;', 'd2_step'],
  ['src/shaders/droplets.wgsl', 'let sh = 2.0 + 0.6 * sqrt(re) * pow(SC_AIR, 1.0 / 3.0);', 'd2_step'],
  ['src/shaders/droplets.wgsl', 'let deficit = max(0.0, q_sat(ta) - qa);', 'd2_step'],
  ['src/shaders/droplets.wgsl', 'let dr2 = -(2.0 * DV_H2O * sh * RHO_AIR / RHO_W) * deficit;', 'd2_step'],
  ['src/shaders/droplets.wgsl', 'let r_new = sqrt(max(0.0, radius * radius + dr2 * P.dt));', 'd2_step'],
  [
    'src/shaders/droplets.wgsl',
    'let dm = RHO_W * (4.0 / 3.0) * PI * max(0.0, radius * radius * radius - r_new * r_new * r_new);',
    'd2_step',
  ],
  // cell_mass: RHO_AIR times every cell spacing (h² per metre of depth in the slice).
  ['src/shaders/droplets.wgsl', 'let mcell = cell_air_mass();', 'cell_mass'],
  ['src/shaders/solver.wgsl', 'var m = RHO_AIR; for (var a = 0u; a < DIM; a++) { m *= h[a]; }', 'cell_mass'],
  // latent_dT per real drop; a slice drop is one real drop (mult = 1).
  ['src/shaders/droplets.wgsl', 'if (P.latent_on > 0.5) { dtemp = -(L_VAP * mult * dm) / (mcell * CP_AIR); }', 'latent_dT'],
  ['src/shaders/dim2.wgsl', 'fn drop_mult(d: Droplet) -> f32 { return 1.0; }', 'latent_dT (slice)'],
  // docs/physics.md states these numbers; keep the prose and the code from parting ways.
  ['docs/physics.md', 'L_v ≈ 2.45 MJ/kg', 'L_VAP'],
  ['docs/physics.md', 'ΔT = −L_v · dm / (m_cell · c_p)', 'latent_dT'],
  ['docs/physics.md', 'T_v = (T + 273.15) · (1 + 0.61 · q)', 'virt_temp'],

  // --- Extended physics (docs/physics.md "Extended physics") ---
  // Smagorinsky LES
  ['src/shaders/advect.wgsl', 'return pow(cell_volume(), 1.0 / f32(DIM));', 'filter_width'],
  ['src/shaders/advect.wgsl', 'let s = 0.5 * (g[a][b] + g[b][a]); s2 += s * s;', 'strain_rate_magnitude'],
  ['src/shaders/advect.wgsl', 'return sqrt(2.0 * s2);', 'strain_rate_magnitude'],
  ['src/shaders/advect.wgsl', 'return (cs * delta) * (cs * delta) * s_mag;', 'smagorinsky_nu'],
  ['src/shaders/advect.wgsl', 'return NU_T_CFL / (P.dt * s);', 'eddy_viscosity_limit'],
  [
    'src/shaders/advect.wgsl',
    'nu = min(smagorinsky_nu(P.les_cs, filter_width(), strain_rate_magnitude(g)), eddy_viscosity_limit());',
    'smagorinsky_nu, eddy_viscosity_limit',
  ],
  ['src/shaders/advect.wgsl', 't_new += P.dt * dtt / PR_T; q_new += P.dt * dqq / PR_T;', 'PR_T'],
  ['src/physics/turbulence.ts', 'return (cs * delta) * (cs * delta) * sMag;', 'smagorinsky_nu (TS twin)'],
  ['docs/physics.md', 'ν_t = (C_s Δ)² |S|, |S| = √(2 S_ij S_ij), S_ij = ½ (∂u_i/∂x_j + ∂u_j/∂x_i), Δ = (Π h_a)^(1/DIM)', 'smagorinsky_nu'],
  ['docs/physics.md', 'Pr_t = 0.7', 'PR_T'],
  ['docs/physics.md', '(NU_T_CFL = 0.3;', 'NU_T_CFL'],
  // Vorticity confinement (non-physical)
  ['src/shaders/advect.wgsl', 'if (len > 1.0e-6) {', 'confinement_force'],
  ['src/shaders/advect.wgsl', 'let f = P.vort_eps * filter_width() * cross(gw / len, w);', 'confinement_force'],
  ['src/physics/turbulence.ts', 'if (len <= 1e-6) return [0, 0, 0];', 'confinement_force'],
  ['src/physics/turbulence.ts', 'const s = eps * delta;', 'confinement_force'],
  ['docs/physics.md', 'f = ε Δ (N × ω),   N = ∇|ω| / |∇|ω||,   ω = ∇ × u', 'confinement_force'],
  // Terrain profiles (slice)
  ['src/sim/terrain.ts', 'return rise * Math.max(0, Math.min(1, (t - 0.1) / 0.8));', 'terrain_height'],
  ['src/sim/terrain.ts', 'const d = Math.abs(t - 0.5) / 0.35;', 'terrain_height'],
  ['src/sim/terrain.ts', 'return rise * (1 - smooth(d));', 'terrain_height'],
  ['src/sim/terrain.ts', 'return rise * smooth(d);', 'terrain_height'],
  ['src/sim/terrain.ts', 'return u * u * (3 - 2 * u);', 'terrain_height'],
  ['docs/physics.md', 'slope:   z(x) = H · clamp((x/W − 0.1) / 0.8, 0, 1)', 'terrain_height'],
  ['docs/physics.md', 'hill:    z(x) = H · (1 − smoothstep(|x/W − 0.5| / 0.35))', 'terrain_height'],
  ['docs/physics.md', 'valley:  z(x) = H · smoothstep(|x/W − 0.5| / 0.35)', 'terrain_height'],
  // Ambient wind (docs/physics.md "Ambient wind"; CPU twins only, no ref/ function)
  ['src/shaders/buoyancy.wgsl', 'v = w + (v - w) * (1.0 - P.damp * P.dt);', 'dampToward (CPU only)'],
  ['src/physics/wind.ts', 'return w + (u - w) * (1 - damp * dt);', 'dampToward (CPU only)'],
  ['src/shaders/buoyancy.wgsl', 'return select(w + 0.92 * (v - w), v * 0.92, w == 0.0);', 'edgeSponge (CPU only)'],
  ['src/physics/wind.ts', 'export const EDGE_KEEP = 0.92;', 'edgeSponge (CPU only)'],
  ['src/shaders/buoyancy.wgsl', 'if ((c[a] == 0 && w[a] > 0.0) || (c[a] == n[a] - 1 && w[a] < 0.0)) { return true; }', 'windInflow (CPU only)'],
  ['src/physics/wind.ts', 'if ((c[a] === 0 && w[a]! > 0) || (c[a] === n[a]! - 1 && w[a]! < 0)) return true;', 'windInflow (CPU only)'],
  ['src/shaders/pressure.wgsl', 'return wx * side_rows(upwind, c.y % 2) / side_rows(c.x, c.y % 2);', 'sideFlux (CPU only)'],
  ['src/sim/pressure.ts', 'return (windX * rows(upwind)) / rows(i);', 'sideFlux (CPU only)'],
  ['src/shaders/pressure.wgsl', 'd += select(-2.0, 2.0, c.x == 0) * side_flux(c, wx);', 'divergenceField (CPU only)'],
  ['src/sim/pressure.ts', 'sum += (x === 0 ? 2 : -2) * sideFlux(freeX, nx, ny, windX, x, y);', 'divergenceField (CPU only)'],
  ['src/physics/wind.ts', 'return { x: snap(-Math.sin(r)), z: snap(Math.cos(r)) };', 'windVector (CPU only)'],
  ['docs/physics.md', 'u = (−V sin θ, 0, V cos θ)', 'windVector (CPU only)'],
  ['docs/physics.md', 'u ← w + (u − w)(1 − damp · dt)', 'dampToward (CPU only)'],
  // Canopy
  ['src/shaders/buoyancy.wgsl', 'v = v / (1.0 + P.dt * P.canopy_cd * lad * length(v));', 'canopy_drag_factor'],
  ['src/shaders/droplets.wgsl', 'return 1.0 - exp(-LEAF_G * lad * dist);', 'interception_probability'],
  ['src/shaders/droplets.wgsl', 'if (rand01(&iseed) < interception_probability(lad, length(vel_new) * P.dt)) {', 'interception_probability'],
  ['src/shaders/apply_scatter.wgsl', 'return LEAF_GV * sqrt(max(speed, LEAF_U_MIN) / LEAF_SIZE);', 'leaf_conductance'],
  ['src/shaders/apply_scatter.wgsl', 'let cap = LEAF_WATER_CAP * lad;', 'canopy_evaporation'],
  ['src/shaders/apply_scatter.wgsl', 'let f_wet = pow(w / cap, 2.0 / 3.0);', 'canopy_evaporation'],
  ['src/shaders/apply_scatter.wgsl', 'let dq = deficit * (1.0 - exp(-lad * leaf_conductance(speed) * f_wet * dt));', 'canopy_evaporation'],
  ['src/shaders/apply_scatter.wgsl', 'return min(dq, w / RHO_AIR);', 'canopy_evaporation'],
  ['docs/physics.md', 'F = −C_d · LAD · |u| u porous drag, applied as u ← u / (1 + dt · C_d · LAD · |u|)', 'canopy_drag_force, canopy_drag_factor'],
  ['docs/physics.md', 'P = 1 − exp(−G · LAD · |v| dt) chance that leaves catch a drop in dt (G = 0.5)', 'interception_probability'],
  ['docs/physics.md', 'W ≤ W_max = 0.2 kg/m² · LAD', 'LEAF_WATER_CAP'],
  ['docs/physics.md', 'g_v = 0.0071 · √(max(|u|, 0.1 m/s) / 0.05 m)', 'leaf_conductance'],
  ['docs/physics.md', 'Δq = (q_sat(T) − q) · (1 − exp(−LAD · g_v · f_wet · dt)), f_wet = (W / W_max)^(2/3)', 'canopy_evaporation'],
  // Drop-size distributions (the erf^-1 coefficients are compared below)
  ['src/shaders/droplets.wgsl', 'return 1.41421356 * erfinv_approx(2.0 * u - 1.0);', 'probit'],
  ['src/shaders/droplets.wgsl', 'return r_med * exp(log(sigma_g) * probit(u));', 'lognormal_quantile'],
  ['src/shaders/droplets.wgsl', 'return x * pow(-log(1.0 - u), 1.0 / n);', 'rosin_rammler_quantile'],
  ['src/shaders/droplets.wgsl', 'return em.r_min * pow(em.r_max / em.r_min, u);', 'log-uniform sampler (unchanged)'],
  ['docs/physics.md', 'r = r_med · σ_g^Φ⁻¹(U′)', 'lognormal_quantile'],
  ['docs/physics.md', 'r = X · (−ln(1 − U′))^(1/n), F(r) = 1 − exp(−(r/X)^n)', 'rosin_rammler_quantile'],
  ['docs/physics.md', 'E[r^k] = r_med^k · exp(k² ln²σ_g / 2)', 'lognormal_moment'],
  ['docs/physics.md', 'E[r^k] = X^k · Γ(1 + k/n)', 'rosin_rammler_moment'],
  // Collision-coalescence
  ['src/shaders/coalesce.wgsl', 'let rs = r1 + r2; return eff * PI * rs * rs * dv;', 'collision_kernel'],
  ['src/shaders/coalesce.wgsl', 'let pairs = max(floor(0.5 * n), 1.0);', 'coalescence_probability'],
  ['src/shaders/coalesce.wgsl', 'return xi_max * kern * dt / dv * (0.5 * n * (n - 1.0)) / pairs;', 'coalescence_probability'],
  ['src/shaders/coalesce.wgsl', 'return pow(g * r_a * r_a * r_a + r_b * r_b * r_b, 1.0 / 3.0);', 'coalesced_radius'],
  ['docs/physics.md', 'K = E · π (r₁ + r₂)² · |v₁ − v₂|', 'collision_kernel'],
  ['docs/physics.md', 'p = ξ_j K dt / ΔV · [n (n − 1) / 2] / ⌊n/2⌋', 'coalescence_probability'],
  ['docs/physics.md', 'r′ = (γ r_j³ + r_k³)^(1/3)', 'coalesced_radius'],
  // Surface energy balance
  ['src/shaders/apply_scatter.wgsl', 'const K0 : f32 = 273.15;', 'longwave_net, skin_step'],
  ['src/shaders/apply_scatter.wgsl', 'let sky = t_amb - SEB_SKY_DEPRESSION + K0;', 'longwave_net'],
  ['src/shaders/apply_scatter.wgsl', 'return SEB_EMISSIVITY * SIGMA_SB * (tk * tk * tk * tk - sky * sky * sky * sky);', 'longwave_net'],
  ['src/shaders/apply_scatter.wgsl', 'return SEB_H_FREE + SEB_H_FORCED * speed;', 'heat_transfer_coeff'],
  ['src/shaders/apply_scatter.wgsl', 'let a = 4.0 * SEB_EMISSIVITY * SIGMA_SB * tk * tk * tk;', 'skin_step'],
  ['src/shaders/apply_scatter.wgsl', 'let e = RHO_AIR * WET_EVAP_VEL * wet_frac * max(0.0, q_sat(ts) - qa);', 'skin_step'],
  ['src/shaders/apply_scatter.wgsl', 'let cdt = SEB_SKIN_C / dt;', 'skin_step'],
  [
    'src/shaders/apply_scatter.wgsl',
    'let next = (cdt * ts + sw - lw + a * ts + hc * ta + SEB_SOIL_G * t_amb - L_VAP * e) / (cdt + a + hc + SEB_SOIL_G);',
    'skin_step',
  ],
  ['src/shaders/apply_scatter.wgsl', 'return vec3f(next, hc * (next - ta), e);', 'skin_step'],
  ['src/physics/surface.ts', '* (flux * Math.max(0, cosIncidence) * transmittance + PHYS.SEB_DIFFUSE * flux * Math.max(0, sinElevation));', 'absorbed_shortwave (CPU only)'],
  ['docs/physics.md', 'C dT_s/dt = SW − LW − H − G − L_v E', 'skin_step'],
  ['docs/physics.md', 'SW = (1 − α) (S cos i · τ + f_dif · S · sin e)', 'absorbed_shortwave'],
  ['docs/physics.md', 'LW = ε σ (T_s⁴ − (T_amb − ΔT_sky)⁴)', 'longwave_net'],
  ['docs/physics.md', 'H = (h_free + h_forced |u|) (T_s − T_air)', 'heat_transfer_coeff'],
  ['docs/physics.md', 'G = λ (T_s − T_amb)', 'skin_step'],
  ['docs/physics.md', 'E = ρ v_e w (q_sat(T_s) − q_air)⁺', 'skin_step'],
  [
    'docs/physics.md',
    'α = 0.23, f_dif = 0.15, ε = 0.95, ΔT_sky = 18 K, h_free = 5.7 W/(m²·K), h_forced = 3.8 W/(m²·K) per m/s, λ = 10 W/(m²·K), C = 4000 J/(m²·K) and v_e = 5 mm/s',
    'SEB_* constants',
  ],
  // Soil column (docs/physics.md "Soil column")
  ['src/shaders/common.wgsl', 'const SOIL_LAYERS : u32 = 4u;', 'SOIL_LAYERS'],
  ['ref/wind_ref.hpp', 'constexpr int SOIL_LAYERS = 4;', 'SOIL_LAYERS'],
  ['src/physics/soil.ts', 'export const SOIL_LAYERS = 4;', 'SOIL_LAYERS (TS twin)'],
  ['src/shaders/apply_scatter.wgsl', 'return SOIL_DZ_TOP * vec4f(1.0, r, r * r, r * r * r);', 'soil_dz'],
  ['src/shaders/apply_scatter.wgsl', 'return SOIL_KSAT * soil_rel_pow(theta, 2.0 * SOIL_B + 3.0);', 'soil_conductivity'],
  [
    'src/shaders/apply_scatter.wgsl',
    'return SOIL_B * SOIL_KSAT * SOIL_PSI_S / SOIL_THETA_S * soil_rel_pow(theta, SOIL_B + 2.0);',
    'soil_diffusivity',
  ],
  ['src/shaders/apply_scatter.wgsl', 'return clamp((theta - SOIL_THETA_WP) / (SOIL_THETA_FC - SOIL_THETA_WP), 0.0, 1.0);', 'soil_beta'],
  [
    'src/shaders/apply_scatter.wgsl',
    'return SOIL_KSAT * (1.0 + SOIL_PSI_F * (1.0 - theta / SOIL_THETA_S) / (0.5 * dz_top));',
    'infiltration_capacity',
  ],
  ['src/shaders/apply_scatter.wgsl', 'return SOIL_LAMBDA_DRY + (SOIL_LAMBDA_SAT - SOIL_LAMBDA_DRY) * theta / SOIL_THETA_S;', 'soil_thermal_conductivity'],
  ['src/shaders/apply_scatter.wgsl', 'return SOIL_C_DRY + RHO_W * CP_WATER * theta;', 'soil_heat_capacity'],
  ['src/shaders/apply_scatter.wgsl', 'return (cap * t + CP_WATER * m * t_in) / (cap + CP_WATER * m);', 'soil_step (water carries its heat)'],
  ['src/shaders/apply_scatter.wgsl', 'let ev_pond = min(min(e_wet * dt, pond), air_cap);', 'soil_step'],
  [
    'src/shaders/apply_scatter.wgsl',
    'let ev_soil = min(min(soil_beta(th.x) * (e_wet * dt - ev_pond), RHO_W * th.x * dz.x), air_cap - ev_pond);',
    'soil_step',
  ],
  ['src/shaders/apply_scatter.wgsl', 'let m = min(down, max(-up, mg + md));', 'soil_step'],
  ['src/shaders/apply_scatter.wgsl', 'let drain = min(RHO_W * soil_conductivity(th.w) * dt, RHO_W * th.w * dz.w);', 'soil_step'],
  [
    'src/shaders/apply_scatter.wgsl',
    'rhs[0] = sw - longwave_net(ts_mix, t_amb) - hc * (ts_mix - ta) - k[0] * (ts_mix - t[1]) - L_VAP * e;',
    'soil_step',
  ],
  ['src/physics/soil.ts', 'const m = Math.min(down, Math.max(-up, mg + md));', 'soil_step (TS twin)'],
  ['src/physics/soil.ts', 'rhs[0] = f.sw - longwaveNet(tsMix, f.tAmb) - hc * (tsMix - f.ta) - k[0]! * (tsMix - t[1]!) - PHYS.L_VAP * e;', 'soil_step (TS twin)'],
  ['src/shaders/droplets.wgsl', 'atomicAdd(&acc_wet[skin_slot(f)], fixed_pt(min(kg_m2, 1.0) * SCALE_RAIN));', 'deposit_rain'],
  ['src/shaders/apply_scatter.wgsl', 'let rain = f32(atomicExchange(&acc_wet[skin_slot(f)], 0)) / SCALE_RAIN;', 'deposit_rain'],
  ['docs/physics.md', '**4 layers** 1, 3, 9 and 27 cm thick (40 cm in all; Δz_i = 1 cm · 3^i)', 'SOIL_LAYERS, soil_dz'],
  ['docs/physics.md', 'K(θ) = K_s (θ/θ_s)^(2b+3)', 'soil_conductivity'],
  ['docs/physics.md', 'D(θ) = b K_s ψ_s / θ_s · (θ/θ_s)^(b+2)', 'soil_diffusivity'],
  ['docs/physics.md', 'β(θ) = clamp((θ − θ_wp) / (θ_fc − θ_wp), 0, 1)', 'soil_beta'],
  ['docs/physics.md', 'f(θ₁) = K_s (1 + ψ_f (1 − θ₁/θ_s) / (Δz₁/2))', 'infiltration_capacity'],
  ['docs/physics.md', 'λ(θ) = λ_dry + (λ_sat − λ_dry) θ/θ_s', 'soil_thermal_conductivity'],
  ['docs/physics.md', 'C_v(θ) = C_dry + ρ_w c_w θ', 'soil_heat_capacity'],
  [
    'docs/physics.md',
    'θ_s = 0.45, θ_fc = 0.31, θ_wp = 0.15, b = 5.4, ψ_s = 0.48 m, K_s = 7 µm/s, ψ_f = 9 cm, λ_dry = 0.25 and λ_sat = 1.6 W/(m·K), C_dry = 1.2 MJ/(m³·K), c_w = 4180 J/(kg·K); grass holds P_ret = 0.5 kg/m² before any infiltrates, and P_max = 2 kg/m²',
    'SOIL_* constants',
  ],
  ['docs/physics.md', 'T_s ← (C_s T_s + c_w R T_air) / (C_s + c_w R), C_s = C + c_w P', 'soil_step (water carries its heat)'],
  ['docs/physics.md', '`E_P = min(E_pot dt, P, cap)`, `E_θ = min(β(θ₁)(E_pot dt − E_P), ρ_w θ₁ Δz₁, cap − E_P)`', 'soil_step'],
  ['docs/physics.md', '`I = min((P − P_ret)⁺, ρ_w f(θ₁) dt, ρ_w (θ_s − θ₁) Δz₁)`', 'soil_step'],
  ['docs/physics.md', '`m = min(down, max(−up, gravity + diffusion))`', 'soil_step'],
  ['docs/physics.md', '`C_s dT_s/dt = SW − LW − H − G₀₁ − L_v E`', 'soil_step'],
];

/** @type {Map<string, string>} */
const cache = new Map();
for (const [file, expr, owner] of PINS) {
  const text = cache.get(file) ?? collapse(read(file));
  cache.set(file, text);
  if (text.includes(collapse(expr))) console.log(`ok   ${file}: ${owner}`);
  else problems.push(`${file} no longer contains\n      ${expr}\n    (mirrored by ref/ ${owner}). Update ref/, re-derive the goldens, then update PINS.`);
}

// Giles' erf^-1 polynomial: one list of 18 coefficients (two branches of 9), in
// the same order in every file that evaluates it.
const POLY_LINE = /^\s*p = ([-\d.e]+)(?: \+ p \* w)?;/gm;
/** @param {string} rel */
const polyCoeffs = (rel) => [...read(rel).matchAll(POLY_LINE)].map((m) => Number(m[1]));
const derive = read('ref/derive_goldens.py');
/** @param {string} name */
const pyList = (name) =>
  [...(derive.match(new RegExp(`${name} = \\[([^\\]]*)\\]`))?.[1] ?? '').matchAll(/"([^"]+)"/g)].map((m) => Number(m[1]));
/** @type {[file: string, coefficients: number[]][]} */
const ERFINV = [
  ['src/shaders/droplets.wgsl', polyCoeffs('src/shaders/droplets.wgsl')],
  ['src/physics/dropsize.ts', polyCoeffs('src/physics/dropsize.ts')],
  ['ref/wind_ref.cpp', polyCoeffs('ref/wind_ref.cpp')],
  ['ref/derive_goldens.py', [...pyList('ERFINV_A'), ...pyList('ERFINV_B')]],
];
const [erfRef, erfWant] = /** @type {[string, number[]]} */ (ERFINV[0]);
if (erfWant.length !== 18) problems.push(`${erfRef}: expected 18 erf^-1 coefficients, found ${erfWant.length}`);
for (const [file, list] of ERFINV.slice(1)) {
  if (list.length !== erfWant.length || list.some((v, i) => v !== erfWant[i])) {
    problems.push(`${file}: the erf^-1 coefficients [${list.join(', ')}] differ from ${erfRef} [${erfWant.join(', ')}]`);
  } else console.log(`ok   ${file}: erf^-1 polynomial (${list.length} coefficients)`);
}

// --- 3. scenario ---------------------------------------------------------------

/** @param {string} expr `a` or `a / b` (numbers only) */
function evalLiteral(expr) {
  const parts = expr.split('/').map((x) => Number(x.trim()));
  if (parts.some((x) => !Number.isFinite(x)) || parts.length > 2) return Number.NaN;
  return parts.length === 2 ? (parts[0] ?? 0) / (parts[1] ?? 1) : (parts[0] ?? Number.NaN);
}

const scenario = new Map(
  [...read('ref/wind_ref_test.cpp').matchAll(/^constexpr\s+double\s+(SCENARIO_\w+)\s*=\s*([^;]+);/gm)]
    .map((m) => [m[1] ?? '', evalLiteral(m[2] ?? '')]),
);
const physics = /** @type {{ physicsDefaults: (app: string) => Record<string, number> }} */ (await load('src/physics/params.ts'));
const slice = /** @type {{ defaultParams: () => Record<string, number> }} */ (await load('src/sim/params.ts'));
const defs = physics.physicsDefaults('slice');
const sliceDefs = slice.defaultParams();
/** @type {[name: string, value: number | undefined, source: string][]} */
const SCENARIO = [
  ['SCENARIO_T_AMB', defs.tAmb, "physicsDefaults('slice').tAmb"],
  ['SCENARIO_RH_AMB', defs.rhAmb, "physicsDefaults('slice').rhAmb"],
  ['SCENARIO_DT', defs.dt, "physicsDefaults('slice').dt"],
  ['SCENARIO_H', (sliceDefs.domainW ?? Number.NaN) / (sliceDefs.nx ?? Number.NaN), 'defaultParams() domainW / nx'],
];
for (const [name, want, source] of SCENARIO) {
  const got = scenario.get(name);
  if (got === undefined) problems.push(`ref/wind_ref_test.cpp has no \`constexpr double ${name} = …;\``);
  else if (want === undefined || Math.abs(got - want) > 1e-12 * Math.max(1, Math.abs(want))) {
    problems.push(`${name} = ${got} in ref/wind_ref_test.cpp, but ${source} is ${want}: re-derive the goldens for the new default, or keep the scenario`);
  } else console.log(`ok   ${name.padEnd(15)} = ${got} (${source})`);
}

if (problems.length) {
  console.error(`\n${problems.length} parity problem(s):\n`);
  for (const p of problems) console.error(`- ${p}\n`);
  process.exit(1);
}
console.log(`\nref/ agrees with the shaders, the TypeScript twins and docs/physics.md (${cpp.length} constants, ${Object.keys(physConsts).length} PHYS constants, ${PINS.length} pinned expressions, erf^-1 coefficients, ${SCENARIO.length} scenario values).`);

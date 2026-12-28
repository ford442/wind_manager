import { PHYS } from './constants';
import { qSat } from './params';
import { longwaveNet, heatTransferCoeff } from './surface';

/**
 * Soil column under the ground skin (docs/physics.md "Soil column"): CPU twin of
 * `soil_step` in apply_scatter.wgsl and of ref/wind_ref.cpp. One column per
 * floor slot: a surface-water store (kg/m²) and SOIL_LAYERS layers of loam,
 * each with a volumetric water content θ (m³/m³) and a temperature (°C).
 *
 *   layers      Δz_i = Δz_top · r^i  (1, 3, 9, 27 cm: 40 cm), insulated below
 *   K(θ)        = K_s (θ/θ_s)^(2b+3)                    hydraulic conductivity (m/s)
 *   D(θ)        = b K_s ψ_s / θ_s · (θ/θ_s)^(b+2)       hydraulic diffusivity (m²/s)
 *   β(θ)        = clamp((θ − θ_wp) / (θ_fc − θ_wp), 0, 1)  evaporation efficiency of the top layer
 *   f(θ₁)       = K_s (1 + ψ_f (1 − θ₁/θ_s) / (Δz₁/2))   infiltration capacity (m/s)
 *   λ(θ)        = λ_dry + (λ_sat − λ_dry) θ/θ_s          thermal conductivity (W/m/K)
 *   C_v(θ)      = C_dry + ρ_w c_w θ                      volumetric heat capacity (J/m³/K)
 *
 * Every exchange is explicit and bounded: no transfer takes more water than
 * its source holds or than its destination has room for, so θ stays in
 * [0, θ_s] and the surface water in [0, POND_MAX] at any dt. Water carries its
 * sensible heat (c_w T) wherever it goes; the skin and the layers then take
 * one backward-Euler step together, which is stable at any dt.
 */
export const SOIL_LAYERS = 4;
const K0 = 273.15;

/** Thickness (m) of layer i (0 = top). */
export const soilDz = (i: number): number => PHYS.SOIL_DZ_TOP * PHYS.SOIL_DZ_RATIO ** i;
/** Depth (m) of layer i's centre. */
export function soilDepth(i: number): number {
  let z = 0;
  for (let j = 0; j < i; j++) z += soilDz(j);
  return z + 0.5 * soilDz(i);
}

export function soilConductivity(theta: number): number {
  return PHYS.SOIL_KSAT * Math.pow(Math.max(0, theta) / PHYS.SOIL_THETA_S, 2 * PHYS.SOIL_B + 3);
}

export function soilDiffusivity(theta: number): number {
  return PHYS.SOIL_B * PHYS.SOIL_KSAT * PHYS.SOIL_PSI_S / PHYS.SOIL_THETA_S
    * Math.pow(Math.max(0, theta) / PHYS.SOIL_THETA_S, PHYS.SOIL_B + 2);
}

export function soilBeta(theta: number): number {
  return Math.min(1, Math.max(0, (theta - PHYS.SOIL_THETA_WP) / (PHYS.SOIL_THETA_FC - PHYS.SOIL_THETA_WP)));
}

export function infiltrationCapacity(theta: number): number {
  return PHYS.SOIL_KSAT * (1 + PHYS.SOIL_PSI_F * (1 - theta / PHYS.SOIL_THETA_S) / (0.5 * soilDz(0)));
}

export function soilThermalConductivity(theta: number): number {
  return PHYS.SOIL_LAMBDA_DRY + (PHYS.SOIL_LAMBDA_SAT - PHYS.SOIL_LAMBDA_DRY) * theta / PHYS.SOIL_THETA_S;
}

export function soilHeatCapacity(theta: number): number {
  return PHYS.SOIL_C_DRY + PHYS.RHO_W * PHYS.CP_WATER * theta;
}

/** Conductance (W/m²/K) from the skin to the top layer's centre. */
export const skinSoilConductance = (theta0: number): number =>
  soilThermalConductivity(theta0) / (0.5 * soilDz(0));

/** Conductance (W/m²/K) between the centres of layers i and i + 1 (two half-layers in series). */
export function layerConductance(i: number, thetaUpper: number, thetaLower: number): number {
  return 1 / (0.5 * soilDz(i) / soilThermalConductivity(thetaUpper)
    + 0.5 * soilDz(i + 1) / soilThermalConductivity(thetaLower));
}

/** State of one column. Temperatures °C, water kg/m², θ m³/m³. */
export interface SoilColumn {
  /** Skin temperature (the surface energy balance's T_s). */
  ts: number;
  /** Surface water: grass film and puddles (kg/m² = mm). */
  pond: number;
  theta: number[];
  temp: number[];
}

/** What one step needs from the air cell above and the substep. */
export interface SoilForcing {
  /** Absorbed sunlight (W/m²). */
  sw: number;
  /** Air temperature (°C) and humidity (kg/kg) of the cell above. */
  ta: number;
  qa: number;
  /** Wind speed in that cell (m/s). */
  speed: number;
  tAmb: number;
  /** Water that landed this step (kg/m²). */
  rain: number;
  /** Height of the air cell above (m): it can take at most ρ dz (q_sat(T_a) − q_a) of vapour. */
  dz: number;
  dt: number;
}

export interface SoilStepResult extends SoilColumn {
  /** Sensible heat into the air (W/m²), with the new T_s. */
  h: number;
  /** Evaporation (kg/m²/s): what the air cell receives. */
  e: number;
  /** Heat from the skin into the top layer (W/m²), with the new temperatures. */
  g: number;
  /** Skin temperature after the rain mixed in: the LW linearization point and the evaporation's (°C). */
  tsMix: number;
  /** Water moved this step (kg/m²): into the top layer, run off, drained out of the bottom. */
  infiltration: number;
  runoff: number;
  drainage: number;
  /** Sensible heat the water carried in minus out (J/m², c_w T at 0 °C reference). */
  waterHeat: number;
}

/** Water held by the column (kg/m²): surface water plus every layer. */
export function columnWater(c: Pick<SoilColumn, 'pond' | 'theta'>): number {
  let w = c.pond;
  for (let i = 0; i < SOIL_LAYERS; i++) w += PHYS.RHO_W * c.theta[i]! * soilDz(i);
  return w;
}

/** Heat content (J/m², 0 °C reference): skin and surface water at T_s, then every layer. */
export function columnHeat(c: SoilColumn): number {
  let q = (PHYS.SEB_SKIN_C + PHYS.CP_WATER * c.pond) * c.ts;
  for (let i = 0; i < SOIL_LAYERS; i++) q += soilHeatCapacity(c.theta[i]!) * soilDz(i) * c.temp[i]!;
  return q;
}

/** Mix `m` kg/m² of water at `tIn` into a layer of heat capacity `cap` (J/m²/K) at `t`. */
const mix = (t: number, cap: number, m: number, tIn: number): number =>
  (cap * t + PHYS.CP_WATER * m * tIn) / (cap + PHYS.CP_WATER * m);

/**
 * One step of the column (see the file comment for the closures):
 *
 * 1. rain joins the surface water and mixes into the skin at the air's temperature;
 * 2. evaporation at the mixed skin temperature: surface water first (as open
 *    water), the rest of the demand × β(θ₁) from the top layer; at most what
 *    the air cell can take;
 * 3. surface water beyond SOIL_POND_RET (what grass and the surface hold)
 *    infiltrates the top layer, up to f(θ₁) dt and the room there;
 * 4. surface water beyond SOIL_POND_MAX runs off;
 * 5. top down, each pair of layers exchanges gravity drainage K(θ_upper) and
 *    capillary diffusion D (never past equal θ), bounded by what the layers
 *    hold and have room for;
 * 6. the bottom layer drains freely, K(θ₄);
 * 7. skin and layers: one backward-Euler step of
 *    C_s dT_s/dt = SW − LW − H − G − L E (LW linearized, H and G implicit)
 *    and C_i dT_i/dt = heat conducted in − out (Thomas algorithm).
 */
export function soilStep(c: SoilColumn, f: SoilForcing): SoilStepResult {
  const { RHO_W, CP_WATER: CW, SOIL_THETA_S: TS } = PHYS;
  const dz = [0, 1, 2, 3].map(soilDz);
  const th = c.theta.slice(0, SOIL_LAYERS);
  const tl = c.temp.slice(0, SOIL_LAYERS);
  const dt = f.dt;
  let waterHeat = 0;

  // 1. Rain.
  const cs0 = PHYS.SEB_SKIN_C + CW * c.pond;
  const rain = Math.max(0, f.rain);
  let pond = c.pond + rain;
  const tsMix = mix(c.ts, cs0, rain, f.ta);
  waterHeat += CW * rain * f.ta;

  // 2. Evaporation.
  const eWet = PHYS.RHO_AIR * PHYS.WET_EVAP_VEL * Math.max(0, qSat(tsMix) - f.qa);
  const airCap = PHYS.RHO_AIR * f.dz * Math.max(0, qSat(f.ta) - f.qa);
  const evPond = Math.min(eWet * dt, pond, airCap);
  const evSoil = Math.min(soilBeta(th[0]!) * (eWet * dt - evPond), RHO_W * th[0]! * dz[0]!, airCap - evPond);
  pond -= evPond;
  th[0] = th[0]! - evSoil / (RHO_W * dz[0]!);
  waterHeat -= CW * (evPond * tsMix + evSoil * tl[0]!);
  const e = (evPond + evSoil) / dt;

  // 3. Infiltration.
  const infiltration = Math.min(
    Math.max(0, pond - PHYS.SOIL_POND_RET),
    RHO_W * infiltrationCapacity(th[0]!) * dt,
    RHO_W * (TS - th[0]!) * dz[0]!,
  );
  tl[0] = mix(tl[0]!, soilHeatCapacity(th[0]!) * dz[0]!, infiltration, tsMix);
  th[0] = th[0]! + infiltration / (RHO_W * dz[0]!);
  pond -= infiltration;

  // 4. Runoff.
  const runoff = Math.max(0, pond - PHYS.SOIL_POND_MAX);
  pond -= runoff;
  waterHeat -= CW * runoff * tsMix;

  // 5. Between layers.
  for (let i = 0; i < SOIL_LAYERS - 1; i++) {
    const a = th[i]!;
    const b = th[i + 1]!;
    const dzc = 0.5 * (dz[i]! + dz[i + 1]!);
    const mg = RHO_W * soilConductivity(a) * dt;
    const md = RHO_W * (a - b) * Math.min(soilDiffusivity(0.5 * (a + b)) * dt / dzc, dz[i]! * dz[i + 1]! / (dz[i]! + dz[i + 1]!));
    const down = Math.min(RHO_W * a * dz[i]!, RHO_W * (TS - b) * dz[i + 1]!);
    const up = Math.min(RHO_W * b * dz[i + 1]!, RHO_W * (TS - a) * dz[i]!);
    const m = Math.min(down, Math.max(-up, mg + md));
    if (m > 0) tl[i + 1] = mix(tl[i + 1]!, soilHeatCapacity(b) * dz[i + 1]!, m, tl[i]!);
    else if (m < 0) tl[i] = mix(tl[i]!, soilHeatCapacity(a) * dz[i]!, -m, tl[i + 1]!);
    th[i] = a - m / (RHO_W * dz[i]!);
    th[i + 1] = b + m / (RHO_W * dz[i + 1]!);
  }

  // 6. Free drainage out of the bottom layer.
  const last = SOIL_LAYERS - 1;
  const drainage = Math.min(RHO_W * soilConductivity(th[last]!) * dt, RHO_W * th[last]! * dz[last]!);
  th[last] = th[last]! - drainage / (RHO_W * dz[last]!);
  waterHeat -= CW * drainage * tl[last]!;

  for (let i = 0; i < SOIL_LAYERS; i++) th[i] = Math.min(TS, Math.max(0, th[i]!));
  pond = Math.min(PHYS.SOIL_POND_MAX, Math.max(0, pond));

  // 7. Heat. Unknowns: the increments [ΔT_s, ΔT_1 … ΔT_4] (the same backward
  // Euler step as for the temperatures themselves, but f32 on the GPU keeps
  // the small per-substep changes instead of losing them to C/dt · T).
  // Tridiagonal: sub-diagonal `sub`, diagonal `diag`, super-diagonal `sup`.
  const n = SOIL_LAYERS + 1;
  const t = [tsMix, ...tl];
  const sub = new Array<number>(n).fill(0);
  const diag = new Array<number>(n).fill(0);
  const sup = new Array<number>(n).fill(0);
  const rhs = new Array<number>(n).fill(0);
  const cs = PHYS.SEB_SKIN_C + CW * pond;
  const tk = tsMix + K0;
  const lwA = 4 * PHYS.SEB_EMISSIVITY * PHYS.SIGMA_SB * tk * tk * tk;
  const hc = heatTransferCoeff(f.speed);
  // k[i]: conductance between unknowns i and i + 1 (k[0]: skin → top layer); none below the bottom layer.
  const k = [skinSoilConductance(th[0]!)];
  for (let i = 0; i < SOIL_LAYERS - 1; i++) k.push(layerConductance(i, th[i]!, th[i + 1]!));
  k.push(0);
  diag[0] = cs / dt + lwA + hc + k[0]!;
  sup[0] = -k[0]!;
  rhs[0] = f.sw - longwaveNet(tsMix, f.tAmb) - hc * (tsMix - f.ta) - k[0]! * (tsMix - t[1]!) - PHYS.L_VAP * e;
  for (let i = 1; i < n; i++) {
    const cap = soilHeatCapacity(th[i - 1]!) * dz[i - 1]!;
    sub[i] = -k[i - 1]!;
    diag[i] = cap / dt + k[i - 1]! + k[i]!;
    sup[i] = -k[i]!;
    rhs[i] = k[i - 1]! * (t[i - 1]! - t[i]!) + (i + 1 < n ? k[i]! * (t[i + 1]! - t[i]!) : 0);
  }
  // Thomas algorithm (diagonally dominant: no pivoting needed).
  for (let i = 1; i < n; i++) {
    const w = sub[i]! / diag[i - 1]!;
    diag[i] = diag[i]! - w * sup[i - 1]!;
    rhs[i] = rhs[i]! - w * rhs[i - 1]!;
  }
  const x = new Array<number>(n).fill(0);
  x[n - 1] = rhs[n - 1]! / diag[n - 1]!;
  for (let i = n - 2; i >= 0; i--) x[i] = (rhs[i]! - sup[i]! * x[i + 1]!) / diag[i]!;

  const ts = tsMix + x[0]!;
  const temp = tl.map((v, i) => v + x[i + 1]!);
  return {
    ts, pond, theta: th, temp,
    h: hc * (ts - f.ta),
    e,
    g: k[0]! * (ts - temp[0]!),
    tsMix, infiltration, runoff, drainage, waterHeat,
  };
}

/**
 * The skin in equilibrium with `sw` in still air at ambient (T_amb, q_amb),
 * conducting λ (T_s − T_amb) into the ground (SEB_SOIL_G, the skin-only
 * model's sink) and evaporating at β (Newton):
 *
 *   SW − LW(T_s) − (h_free + λ)(T_s − T_amb) − L ρ v_e β (q_sat(T_s) − q_amb)⁺ = 0
 *
 * With β = 0 this is skinEquilibrium (src/physics/surface.ts).
 */
export function soilSkinEquilibrium(sw: number, tAmb: number, qAmb: number, beta: number): number {
  const k = PHYS.SEB_H_FREE + PHYS.SEB_SOIL_G;
  const ev = PHYS.L_VAP * PHYS.RHO_AIR * PHYS.WET_EVAP_VEL * beta;
  let t = tAmb;
  for (let i = 0; i < 60; i++) {
    const tk = t + K0;
    const qs = qSat(t);
    const wet = qs > qAmb ? 1 : 0;
    // dq_sat/dT of the Magnus form.
    const es = 610.94 * Math.exp((17.625 * t) / (t + 243.04));
    const des = es * 17.625 * 243.04 / ((t + 243.04) * (t + 243.04));
    const dqs = 0.622 * 101325.0 * des / ((101325.0 - 0.378 * es) * (101325.0 - 0.378 * es));
    const fn = sw - longwaveNet(t, tAmb) - k * (t - tAmb) - ev * wet * (qs - qAmb);
    const df = -4 * PHYS.SEB_EMISSIVITY * PHYS.SIGMA_SB * tk * tk * tk - k - ev * wet * dqs;
    const step = fn / df;
    t -= step;
    if (Math.abs(step) < 1e-12) break;
  }
  return t;
}

/** Damping depth (m) of the daily temperature wave in soil of water content θ: √(2κ/ω). */
export function dampingDepth(theta: number): number {
  const kappa = soilThermalConductivity(theta) / soilHeatCapacity(theta);
  return Math.sqrt(2 * kappa / (2 * Math.PI / PHYS.SOIL_DAY));
}

/**
 * The column at the start: every layer at θ₀, no surface water, the skin in
 * equilibrium (soilSkinEquilibrium at β(θ₀)) and the ground taking the heat
 * the skin-only model sends it, G₀ = λ (T_s − T_amb): the top layer sits
 * G₀ / k₀₁ below the skin, and deeper layers relax toward T_amb with the
 * damping depth of the daily wave. So T_s starts with dT_s/dt = 0 (still air
 * at ambient); slots without a skin (`sw < 0`) start at T_amb.
 */
export function soilInitColumn(sw: number, tAmb: number, qAmb: number, theta0: number): SoilColumn {
  const theta = new Array<number>(SOIL_LAYERS).fill(theta0);
  if (sw < 0) return { ts: tAmb, pond: 0, theta, temp: new Array<number>(SOIL_LAYERS).fill(tAmb) };
  const ts = soilSkinEquilibrium(sw, tAmb, qAmb, soilBeta(theta0));
  const t1 = ts - PHYS.SEB_SOIL_G * (ts - tAmb) / skinSoilConductance(theta0);
  const d = dampingDepth(theta0);
  const z1 = soilDepth(0);
  const temp = theta.map((_, i) => tAmb + (t1 - tAmb) * Math.exp(-(soilDepth(i) - z1) / d));
  return { ts, pond: 0, theta, temp };
}

/**
 * The `wet` buffer's soil slots (src/physics/cellData.ts): after the skin,
 * SOIL_FIELDS planes of F floor slots each — surface water, θ of each layer,
 * then the temperature of each layer.
 */
export const SOIL_FIELDS = 1 + 2 * SOIL_LAYERS;

/** Visual wetness of the ground (0–1): surface water against what grass holds, or a top layer above field capacity. */
export function soilSurfaceWetness(pond: number, theta0: number): number {
  return Math.max(
    Math.min(1, pond / PHYS.SOIL_POND_RET),
    Math.min(1, Math.max(0, (theta0 - PHYS.SOIL_THETA_FC) / (PHYS.SOIL_THETA_S - PHYS.SOIL_THETA_FC))),
  );
}

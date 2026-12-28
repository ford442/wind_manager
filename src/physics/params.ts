import type { UniformWriter } from '../sim/uniformWriter';
import { compassPoint, windVector } from './wind';
import { PRESSURE_CYCLES_DEFAULT } from '../sim/pressure';
import { VOL_PRESSURE_CYCLES } from '../volume/pressure';

/**
 * The physical and solver parameters both apps share, as one schema: label,
 * unit, range, slider step, default and display format per parameter. It
 * feeds
 *
 * - the defaults of both apps (`physicsDefaults`, spread into
 *   `defaultParams` / `defaultVolumeParams`);
 * - the UI sliders (`bindPhysicsRange` in src/ui/physicsRange.ts sets each
 *   input's range and step and formats its value);
 * - the saved-state / share-link decode (`decodePhysics`: type check with
 *   defaults) and the sanitizer (`clampPhysics`: range, integer rounding);
 * - the `Params` uniform writer (`writePhysicsUniform`, both layouts);
 * - `check:ref`, which requires the C++ reference's test scenario to be the
 *   slice's defaults.
 *
 * Why no schema library (valibot, zod): the decode path is a type check per
 * key with a fallback, and the clamp is a min/max per key, both a few lines
 * over this table; what the table mostly carries (units, slider steps,
 * formats, per-app defaults) is UI and physics metadata such a library would
 * not model. A dependency would add bundle weight for no check we lack.
 */
export type AppId = 'slice' | 'volume';

interface NumberSpec {
  readonly kind: 'number';
  readonly label: string;
  /** SI-style unit ('' for counts). */
  readonly unit: string;
  readonly min: number;
  readonly max: number;
  readonly step: number;
  readonly integer: boolean;
  /** An angle in degrees: out of range wraps around instead of clamping. */
  readonly wrap?: boolean;
  readonly default: number;
  /** Where an app's default differs from `default`. */
  readonly appDefault?: Partial<Record<AppId, number>>;
  readonly format: (v: number) => string;
  readonly doc: string;
}

interface BooleanSpec {
  readonly kind: 'boolean';
  readonly label: string;
  readonly default: boolean;
  readonly doc: string;
}

export type PhysicsSpec = NumberSpec | BooleanSpec;

/** Up to `digits` decimals, without trailing zeros (0.5 → "0.5", 30 → "30"). */
const trim = (v: number, digits: number) => String(Number(v.toFixed(digits)));

const number = (s: Omit<NumberSpec, 'kind' | 'integer'> & { integer?: boolean }): NumberSpec =>
  ({ kind: 'number', integer: false, ...s });

export const PHYSICS_SCHEMA = {
  tAmb: number({
    label: 'Ambient temperature', unit: '°C', min: 5, max: 45, step: 0.5,
    default: 30, appDefault: { volume: 32 },
    format: (v) => `${trim(v, 1)} °C`,
    doc: 'Air temperature far from the spray; T relaxes toward it.',
  }),
  rhAmb: number({
    label: 'Ambient humidity', unit: '%', min: 5, max: 95, step: 1,
    default: 20, appDefault: { volume: 18 },
    format: (v) => `${trim(v, 0)} %`,
    doc: 'Relative humidity far from the spray; q relaxes toward q_amb = RH · q_sat(T_amb).',
  }),
  windSpeed: number({
    label: 'Wind speed', unit: 'm/s', min: 0, max: 10, step: 0.1, default: 0,
    format: (v) => (v > 0 ? `${trim(v, 1)} m/s` : 'calm'),
    doc: 'Uniform ambient wind: enters at the upwind sides with ambient air. 0: still air.',
  }),
  windFromDeg: number({
    label: 'Wind from', unit: '°', min: 0, max: 360, step: 1, default: 270, wrap: true,
    format: (v) => `${trim(v, 0)}° ${compassPoint(v)}`,
    doc: 'Direction the wind blows from, clockwise from north (x is east, z south).',
  }),
  latentOn: {
    kind: 'boolean', label: 'Latent heat', default: true,
    doc: 'Evaporation cools the air (ΔT = −L_v · dm / (m_cell · c_p)); off: humidity only.',
  } satisfies BooleanSpec,
  solidObstacles: {
    kind: 'boolean', label: 'Solid obstacles', default: true,
    doc: 'Houses and tree trunks block the flow and catch spray.',
  } satisfies BooleanSpec,
  dt: number({
    label: 'Timestep', unit: 's', min: 1 / 480, max: 1 / 40, step: 1 / 480, default: 1 / 120,
    format: (v) => `${trim(v * 1000, 1)} ms`,
    doc: 'Solver substep; a simulation frame runs `substeps` of them.',
  }),
  substeps: number({
    label: 'Substeps', unit: '', min: 1, max: 8, step: 1, integer: true, default: 2,
    format: (v) => `${v}`,
    doc: 'Substeps per simulation frame.',
  }),
  pressureCycles: number({
    label: 'Pressure cycles', unit: '', min: 1, max: 4, step: 1, integer: true,
    default: PRESSURE_CYCLES_DEFAULT, appDefault: { volume: VOL_PRESSURE_CYCLES },
    format: (v) => `${v}`,
    doc: 'Multigrid V-cycles per substep.',
  }),
  relax: number({
    label: 'T/q relaxation', unit: '1/s', min: 0.002, max: 0.1, step: 0.002, default: 1 / 120,
    format: (v) => `${v.toFixed(3)} /s`,
    doc: 'Rate at which T and q relax toward ambient.',
  }),
  damp: number({
    label: 'Damping', unit: '1/s', min: 0, max: 0.12, step: 0.005, default: 0.02,
    format: (v) => v.toFixed(3),
    doc: 'Velocity damping rate (u ← u · (1 − damp · dt)).',
  }),

  // --- Extended physics (docs/physics.md "Extended physics"). Every term is off by
  // default, so a state or preset that does not name it runs as before.
  turbulence: {
    kind: 'boolean', label: 'Smagorinsky LES', default: false,
    doc: 'Eddy viscosity ν_t = (C_s Δ)² |S| diffuses u, and ν_t / Pr_t diffuses T and q.',
  } satisfies BooleanSpec,
  smagorinskyCs: number({
    label: 'Smagorinsky C_s', unit: '', min: 0.05, max: 0.3, step: 0.01, default: 0.17,
    format: (v) => v.toFixed(2),
    doc: 'Smagorinsky constant (0.17: Lilly, isotropic turbulence).',
  }),
  vortConfinement: {
    kind: 'boolean', label: 'Vorticity confinement (non-physical)', default: false,
    doc: 'Visual knob, not physics: f = ε Δ (N × ω) re-injects vorticity the grid diffuses away.',
  } satisfies BooleanSpec,
  vortEps: number({
    label: 'Confinement ε (non-physical)', unit: '', min: 0.05, max: 2, step: 0.05, default: 0.4,
    format: (v) => v.toFixed(2),
    doc: 'Strength ε of the vorticity confinement force.',
  }),
  canopyDrag: {
    kind: 'boolean', label: 'Canopy drag', default: false,
    doc: 'Porous drag F = −C_d · LAD · |u| u in tree crowns; crowns catch spray and wet leaves evaporate.',
  } satisfies BooleanSpec,
  canopyCd: number({
    label: 'Canopy C_d', unit: '', min: 0.05, max: 0.5, step: 0.01, default: 0.2,
    format: (v) => v.toFixed(2),
    doc: 'Canopy drag coefficient (0.1–0.3 for tree crowns).',
  }),
  canopyLad: number({
    label: 'Leaf area density', unit: 'm²/m³', min: 0.2, max: 3, step: 0.1, default: 1,
    format: (v) => `${trim(v, 1)} m²/m³`,
    doc: 'One-sided leaf area per unit crown volume (LAD).',
  }),
  coalescence: {
    kind: 'boolean', label: 'Collision–coalescence', default: false,
    doc: 'Drops in one cell collide in random pairs with the kernel K = E π (r₁ + r₂)² |v₁ − v₂|.',
  } satisfies BooleanSpec,
  coalescenceEff: number({
    label: 'Coalescence efficiency E', unit: '', min: 0.1, max: 1, step: 0.05, default: 0.8,
    format: (v) => v.toFixed(2),
    doc: 'Collision × coalescence efficiency in the kernel.',
  }),
  surfaceEnergy: {
    kind: 'boolean', label: 'Sun-heated ground', default: false,
    doc: 'Surface energy balance: a ground skin heated by the sun (and shaded by houses and crowns) warms the air above it.',
  } satisfies BooleanSpec,
  sunFlux: number({
    label: 'Direct sun', unit: 'W/m²', min: 0, max: 1100, step: 10, default: 850,
    format: (v) => `${trim(v, 0)} W/m²`,
    doc: 'Clear-sky direct irradiance normal to the beam.',
  }),
  soilColumn: {
    kind: 'boolean', label: 'Soil column', default: false,
    doc: 'Under the sun-heated skin: 40 cm of loam in four layers that store water and heat; spray soaks in and evaporates from there.',
  } satisfies BooleanSpec,
  soilMoisture: number({
    label: 'Soil moisture', unit: '% sat.', min: 5, max: 100, step: 5, default: 30,
    format: (v) => `${trim(v, 0)} % sat.`,
    doc: 'Starting water content of every layer, as a share of saturation (θ = θ_s · share; loam θ_s = 0.45).',
  }),
} as const;

export type PhysicsKey = keyof typeof PHYSICS_SCHEMA;
export type NumericPhysicsKey = {
  [K in PhysicsKey]: (typeof PHYSICS_SCHEMA)[K] extends NumberSpec ? K : never;
}[PhysicsKey];

export type PhysicsParams = {
  -readonly [K in PhysicsKey]: (typeof PHYSICS_SCHEMA)[K]['default'] extends boolean ? boolean : number;
};

export const PHYSICS_KEYS = Object.keys(PHYSICS_SCHEMA) as PhysicsKey[];

/** The extended-physics keys (docs/physics.md "Extended physics"): every term's toggle and coefficients. */
export const EXTENDED_PHYSICS_KEYS = [
  'turbulence', 'smagorinskyCs', 'vortConfinement', 'vortEps', 'canopyDrag', 'canopyCd', 'canopyLad',
  'coalescence', 'coalescenceEff', 'surfaceEnergy', 'sunFlux', 'soilColumn', 'soilMoisture',
] as const satisfies readonly PhysicsKey[];
export type ExtendedPhysicsKey = (typeof EXTENDED_PHYSICS_KEYS)[number];

const spec = (k: PhysicsKey): PhysicsSpec => PHYSICS_SCHEMA[k];

export function physicsDefault(key: PhysicsKey, app: AppId): number | boolean {
  const s = spec(key);
  return s.kind === 'number' ? (s.appDefault?.[app] ?? s.default) : s.default;
}

export function physicsDefaults(app: AppId): PhysicsParams {
  const out: Record<string, number | boolean> = {};
  for (const k of PHYSICS_KEYS) out[k] = physicsDefault(k, app);
  return out as PhysicsParams;
}

/**
 * Read the shared parameters from untrusted data (a saved state, a share
 * link): a value of the wrong type or a non-finite number becomes the app's
 * default. Ranges are `clampPhysics`'s job, so it can report what it changed.
 */
export function decodePhysics(raw: Readonly<Record<string, unknown>>, app: AppId): PhysicsParams {
  const out: Record<string, number | boolean> = {};
  for (const k of PHYSICS_KEYS) {
    const v = raw[k];
    const ok = spec(k).kind === 'number'
      ? typeof v === 'number' && Number.isFinite(v)
      : typeof v === 'boolean';
    out[k] = ok ? (v as number | boolean) : physicsDefault(k, app);
  }
  return out as PhysicsParams;
}

/**
 * Pull every numeric parameter into its range (integers rounded; non-finite
 * values to the default) and return one message per change.
 */
export function clampPhysics(p: PhysicsParams, app: AppId): string[] {
  const adjusted: string[] = [];
  for (const k of PHYSICS_KEYS) {
    const s = spec(k);
    if (s.kind !== 'number') continue;
    const key = k as NumericPhysicsKey;
    const v = p[key];
    let next: number;
    let why: string;
    if (!Number.isFinite(v)) {
      next = physicsDefault(k, app) as number;
      why = 'reset to';
    } else if (s.wrap && (v < s.min || v > s.max)) {
      next = ((v % s.max) + s.max) % s.max;
      why = 'wrapped to';
    } else {
      next = Math.max(s.min, Math.min(s.max, s.integer ? Math.round(v) : v));
      why = v > s.max ? 'capped at' : v < s.min ? 'raised to' : 'set to';
    }
    if (next !== v) {
      p[key] = next;
      adjusted.push(`${s.label} ${why} ${s.format(next)}`);
    }
  }
  return adjusted;
}

// --- thermodynamics -------------------------------------------------------------

/** Saturation specific humidity (kg/kg) at `tC` °C, sea-level pressure. Twin of `q_sat` in common.wgsl. */
export function qSat(tC: number): number {
  if (tC <= -243.0) return 0;
  const es = 610.94 * Math.exp((17.625 * tC) / (tC + 243.04));
  const p = 101325.0;
  return (0.622 * es) / (p - 0.378 * es);
}

/** Ambient specific humidity q_amb = RH · q_sat(T_amb). */
export function ambientHumidity(p: Pick<PhysicsParams, 'tAmb' | 'rhAmb'>): number {
  return (p.rhAmb / 100) * qSat(p.tAmb);
}

// --- uniform --------------------------------------------------------------------

/**
 * The extended-physics block of both apps' `Params` (dim2.wgsl, dim3.wgsl):
 * the same byte offsets in both, after their 64-byte cores. Each value is
 * the term's coefficient, or 0 when the term is off, so a kernel tests
 * `P.les_cs > 0.0` and the arithmetic of a disabled term never runs.
 *
 * | Offset | WGSL field | Source                                          |
 * |-------:|------------|-------------------------------------------------|
 * |     64 | les_cs     | `turbulence ? smagorinskyCs : 0`                |
 * |     68 | vort_eps   | `vortConfinement ? vortEps : 0`                 |
 * |     72 | canopy_cd  | `canopyDrag ? canopyCd : 0`                     |
 * |     76 | coal_eff   | `coalescence ? coalescenceEff : 0`              |
 * |     80 | seb_on     | `surfaceEnergy ? 1 : 0`                         |
 * |     84 | soil_on    | `surfaceEnergy && soilColumn ? 1 : 0`           |
 * |     88 | wind_x     | ambient wind, east (`windVector`)               |
 * |     92 | wind_z     | ambient wind, south (the slice ignores it)      |
 */
export const PHYSICS_EXT_LAYOUT = {
  lesCs: 64,
  vortEps: 68,
  canopyCd: 72,
  coalEff: 76,
  sebOn: 80,
  soilOn: 84,
  windX: 88,
  windZ: 92,
  /** End of the block: both `Params` structs are this long. */
  END: 96,
} as const;

/** Byte offsets of the shared fields in an app's `Params` uniform. */
export interface PhysicsUniformLayout {
  readonly dt: number;
  readonly tAmb: number;
  readonly qAmb: number;
  readonly latentOn: number;
  readonly relax: number;
  readonly damp: number;
  readonly lesCs: number;
  readonly vortEps: number;
  readonly canopyCd: number;
  readonly coalEff: number;
  readonly sebOn: number;
  readonly soilOn: number;
  readonly windX: number;
  readonly windZ: number;
}

/** Each extended term's coefficient as the kernels read it (0: off). */
export function physicsCoefficients(p: PhysicsParams): {
  lesCs: number; vortEps: number; canopyCd: number; coalEff: number; sebOn: number; soilOn: number;
} {
  return {
    lesCs: p.turbulence ? p.smagorinskyCs : 0,
    vortEps: p.vortConfinement ? p.vortEps : 0,
    canopyCd: p.canopyDrag ? p.canopyCd : 0,
    coalEff: p.coalescence ? p.coalescenceEff : 0,
    sebOn: p.surfaceEnergy ? 1 : 0,
    // The soil column lies under the skin: it needs the surface energy balance.
    soilOn: p.surfaceEnergy && p.soilColumn ? 1 : 0,
  };
}

/** Which optional solver passes a substep records (src/solver/solver.ts). */
export interface PhysicsPasses {
  /** `eddy_viscosity` (LES or vorticity confinement). */
  readonly eddy: boolean;
  /** `coal_clear`, `coal_pair`, `coal_collide`. */
  readonly coalescence: boolean;
  /** `canopy_evaporate`. */
  readonly canopy: boolean;
  /** `surface_energy` (the skin alone). */
  readonly surfaceEnergy: boolean;
  /** `soil_column` (the skin over the soil column; replaces `surface_energy`). */
  readonly soil: boolean;
}

export function physicsPasses(p: PhysicsParams): PhysicsPasses {
  return {
    eddy: p.turbulence || p.vortConfinement,
    coalescence: p.coalescence,
    canopy: p.canopyDrag,
    surfaceEnergy: p.surfaceEnergy && !p.soilColumn,
    soil: p.surfaceEnergy && p.soilColumn,
  };
}

/** Write the shared fields of one `Params` uniform (both apps' layouts carry them). */
export function writePhysicsUniform(w: UniformWriter, base: number, L: PhysicsUniformLayout, p: PhysicsParams): void {
  w.f32(base + L.dt, p.dt);
  w.f32(base + L.tAmb, p.tAmb);
  w.f32(base + L.qAmb, ambientHumidity(p));
  w.f32(base + L.latentOn, p.latentOn ? 1 : 0);
  w.f32(base + L.relax, p.relax);
  w.f32(base + L.damp, p.damp);
  const c = physicsCoefficients(p);
  w.f32(base + L.lesCs, c.lesCs);
  w.f32(base + L.vortEps, c.vortEps);
  w.f32(base + L.canopyCd, c.canopyCd);
  w.f32(base + L.coalEff, c.coalEff);
  w.f32(base + L.sebOn, c.sebOn);
  w.f32(base + L.soilOn, c.soilOn);
  const wind = windVector(p);
  w.f32(base + L.windX, wind.x);
  w.f32(base + L.windZ, wind.z);
}

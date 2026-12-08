import type { UniformWriter } from '../sim/uniformWriter';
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
    doc: 'Solver substep; a frame runs `substeps` of them.',
  }),
  substeps: number({
    label: 'Substeps', unit: '', min: 1, max: 8, step: 1, integer: true, default: 2,
    format: (v) => `${v}`,
    doc: 'Substeps per rendered frame.',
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
} as const;

export type PhysicsKey = keyof typeof PHYSICS_SCHEMA;
export type NumericPhysicsKey = {
  [K in PhysicsKey]: (typeof PHYSICS_SCHEMA)[K] extends NumberSpec ? K : never;
}[PhysicsKey];

export type PhysicsParams = {
  -readonly [K in PhysicsKey]: (typeof PHYSICS_SCHEMA)[K]['default'] extends boolean ? boolean : number;
};

export const PHYSICS_KEYS = Object.keys(PHYSICS_SCHEMA) as PhysicsKey[];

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

/** Byte offsets of the shared fields in an app's `Params` uniform. */
export interface PhysicsUniformLayout {
  readonly dt: number;
  readonly tAmb: number;
  readonly qAmb: number;
  readonly latentOn: number;
  readonly relax: number;
  readonly damp: number;
}

/** Write the shared fields of one `Params` uniform (both apps' layouts carry them). */
export function writePhysicsUniform(w: UniformWriter, base: number, L: PhysicsUniformLayout, p: PhysicsParams): void {
  w.f32(base + L.dt, p.dt);
  w.f32(base + L.tAmb, p.tAmb);
  w.f32(base + L.qAmb, ambientHumidity(p));
  w.f32(base + L.latentOn, p.latentOn ? 1 : 0);
  w.f32(base + L.relax, p.relax);
  w.f32(base + L.damp, p.damp);
}

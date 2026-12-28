// ref/goldens.inc in Vitest: the golden table the C++ reference is tested
// against (ref/derive_goldens.py derives it with mpmath), run here
//
//   1. against the TypeScript twins (src/physics/*): every `npm test`;
//   2. against ref/ itself, compiled to WebAssembly by Emscripten
//      (`npm run build:ref-wasm`): when build/ref-wasm/wind_ref.mjs exists, and
//      always in CI (WIND_REF_WASM=require turns a missing build into a failure).
//
// One table, three implementations (C++ native, C++ in WASM, TS), so a twin
// cannot quietly drift from the reference or from the formula in docs/physics.md.
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { describe, expect, it } from 'vitest';
import { absorbedShortwave, heatTransferCoeff, longwaveNet, skinEquilibrium, skinStep } from '../../src/physics/surface';
import { canopyDragFactor, canopyDragForce, canopyEvaporation, interceptionProbability, leafConductance } from '../../src/physics/canopy';
import { coalescedRadius, coalescenceProbability, collisionKernel } from '../../src/physics/coalescence';
import {
  erfinvApprox,
  lognormalMoment,
  lognormalQuantile,
  probit,
  rosinRammlerMoment,
  rosinRammlerQuantile,
} from '../../src/physics/dropsize';
import { qSat } from '../../src/physics/params';
import {
  infiltrationCapacity, soilBeta, soilConductivity, soilDiffusivity, soilHeatCapacity, soilInitColumn,
  soilSkinEquilibrium, soilStep, soilThermalConductivity, type SoilStepResult,
} from '../../src/physics/soil';
import {
  confinementForce, eddyViscosityLimit, filterWidth, smagorinskyNu, strainRateMagnitude,
} from '../../src/physics/turbulence';
import { terrainHeight, type TerrainKind } from '../../src/sim/terrain';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');

interface Golden {
  label: string;
  fn: string;
  want: number;
  tol: number;
  args: number[];
}

function parseGoldens(text: string): Golden[] {
  const rows: Golden[] = [];
  for (const line of text.split('\n')) {
    if (!line.startsWith('G(')) continue;
    const m = /^G\("([^"]*)", (\w+), ([^,]+), ([^,]+), (.*)\)$/.exec(line);
    if (!m) throw new Error(`unparsable golden: ${line}`);
    const num = (s: string): number => {
      const v = Number(s.trim());
      if (!Number.isFinite(v)) throw new Error(`not a number: ${s} in ${line}`);
      return v;
    };
    rows.push({ label: m[1]!, fn: m[2]!, want: num(m[3]!), tol: num(m[4]!), args: m[5]!.split(',').map(num) });
  }
  return rows;
}

const GOLDENS = parseGoldens(readFileSync(join(ROOT, 'ref', 'goldens.inc'), 'utf8'));

function expectGolden(g: Golden, got: number): void {
  if (g.tol === 0) {
    expect(got, g.label).toBe(g.want);
    return;
  }
  expect(Number.isFinite(got), `${g.label}: finite`).toBe(true);
  const rel = g.want !== 0 ? Math.abs(got - g.want) / Math.abs(g.want) : Math.abs(got);
  expect(rel, `${g.label}: got ${got}, want ${g.want}`).toBeLessThanOrEqual(g.tol);
}

type Fn = (...a: number[]) => number;
const a = (args: number[], i: number): number => args[i]!;
const grad = (args: number[]): number[][] => {
  const d = a(args, 0);
  const g = [args.slice(1, 4), args.slice(4, 7), args.slice(7, 10)];
  return g.slice(0, d).map((r) => r.slice(0, d));
};
const spacing = (args: number[], from: number): number[] => args.slice(from + 1, from + 1 + a(args, from));
const skin = (args: number[]) =>
  skinStep(a(args, 0), a(args, 1), a(args, 2), a(args, 3), a(args, 4), a(args, 5), a(args, 6), a(args, 7));

/** The TypeScript twin of each `wr_<fn>`, adapted to the flat C signature. */
/** wr_soil_step's field index (ref/wind_ref_c.h) on the twin's result. */
const SOIL_STEP_FIELDS: ((r: SoilStepResult) => number)[] = [
  (r) => r.ts, (r) => r.pond,
  (r) => r.theta[0]!, (r) => r.theta[1]!, (r) => r.theta[2]!, (r) => r.theta[3]!,
  (r) => r.temp[0]!, (r) => r.temp[1]!, (r) => r.temp[2]!, (r) => r.temp[3]!,
  (r) => r.e, (r) => r.h, (r) => r.g, (r) => r.infiltration, (r) => r.runoff, (r) => r.drainage,
];
const soil = (args: number[]): number => {
  const [field, ts, pond, th0, th1, th2, th3, t0, t1, t2, t3, sw, ta, qa, speed, tAmb, rain, dz, dt] = args as [
    number, number, number, number, number, number, number, number, number, number, number, number, number,
    number, number, number, number, number, number];
  const r = soilStep(
    { ts, pond, theta: [th0, th1, th2, th3], temp: [t0, t1, t2, t3] },
    { sw, ta, qa, speed, tAmb, rain, dz, dt },
  );
  return SOIL_STEP_FIELDS[field]!(r);
};
const soilInit = (field: number, sw: number, tAmb: number, qAmb: number, theta0: number): number => {
  const c = soilInitColumn(sw, tAmb, qAmb, theta0);
  return field === 0 ? c.ts : c.temp[field - 1]!;
};
const vc = (args: number[]) => confinementForce(a(args, 0), a(args, 1), args.slice(2, 5), args.slice(5, 8));

/** The C ABI passes the terrain kind as its index: ref/wind_ref.hpp terrain_height. */
const TERRAIN_KINDS: readonly TerrainKind[] = ['flat', 'slope', 'hill', 'valley'];

const TS_TWINS: Record<string, Fn> = {
  q_sat: (t) => qSat(t),
  filter_width: (...args) => filterWidth(spacing(args, 0)),
  strain_rate_magnitude: (...args) => strainRateMagnitude(grad(args)),
  smagorinsky_nu: smagorinskyNu,
  confinement_force_x: (...args) => vc(args)[0],
  confinement_force_y: (...args) => vc(args)[1],
  confinement_force_z: (...args) => vc(args)[2],
  terrain_height: (kind, rise, w, x) => terrainHeight(TERRAIN_KINDS[kind]!, rise, w, x),
  eddy_viscosity_limit: (dt, ...rest) => eddyViscosityLimit(dt, spacing(rest, 0)),
  // A vector whose first component is `u` and whose length is `speed`.
  canopy_drag_force: (u, speed, cd, lad) =>
    canopyDragForce([u, Math.sqrt(Math.max(0, speed * speed - u * u))], cd, lad)[0]!,
  canopy_drag_factor: canopyDragFactor,
  interception_probability: (lad, dist) => interceptionProbability(lad, dist, 1),
  leaf_conductance: leafConductance,
  canopy_evaporation: canopyEvaporation,
  erfinv_approx: erfinvApprox,
  probit,
  lognormal_quantile: lognormalQuantile,
  rosin_rammler_quantile: rosinRammlerQuantile,
  lognormal_moment: lognormalMoment,
  rosin_rammler_moment: rosinRammlerMoment,
  collision_kernel: collisionKernel,
  coalescence_probability: coalescenceProbability,
  coalesced_radius: coalescedRadius,
  longwave_net: longwaveNet,
  heat_transfer_coeff: heatTransferCoeff,
  absorbed_shortwave: absorbedShortwave,
  skin_step_ts: (...args) => skin(args).ts,
  skin_step_h: (...args) => skin(args).h,
  skin_step_e: (...args) => skin(args).e,
  skin_equilibrium: skinEquilibrium,
  soil_conductivity: soilConductivity,
  soil_diffusivity: soilDiffusivity,
  soil_beta: soilBeta,
  infiltration_capacity: infiltrationCapacity,
  soil_thermal_conductivity: soilThermalConductivity,
  soil_heat_capacity: soilHeatCapacity,
  soil_skin_equilibrium: soilSkinEquilibrium,
  soil_init: soilInit,
  soil_step: (...args) => soil(args),
};

/** Reference functions the TS side has no standalone twin of (the GPU inlines them). */
const WASM_ONLY = new Set([
  'virt_temp', 'cell_mass', 'latent_dT',
  'd2_step_re', 'd2_step_sh', 'd2_step_deficit', 'd2_step_dr2', 'd2_step_r_new', 'd2_step_dm',
]);

describe('ref/goldens.inc', () => {
  it('parses, and every function is covered', () => {
    expect(GOLDENS.length).toBeGreaterThan(90);
    for (const fn of new Set(GOLDENS.map((g) => g.fn))) {
      expect(fn in TS_TWINS || WASM_ONLY.has(fn), `${fn}: add a TS twin or list it as WASM_ONLY`).toBe(true);
    }
  });
});

describe('goldens: TypeScript twins (src/physics)', () => {
  const rows = GOLDENS.filter((g) => g.fn in TS_TWINS);
  it.each(rows.map((g) => [g.label, g] as const))('%s', (_label, g) => {
    expectGolden(g, TS_TWINS[g.fn]!(...g.args));
  });
});

const WASM_PATH = join(ROOT, 'build', 'ref-wasm', 'wind_ref.mjs');
const WASM_REQUIRED = process.env.WIND_REF_WASM === 'require';
const haveWasm = existsSync(WASM_PATH);

describe.skipIf(!haveWasm && !WASM_REQUIRED)('goldens: ref/ compiled to WebAssembly', () => {
  it('is built (npm run build:ref-wasm)', () => {
    expect(haveWasm, `${WASM_PATH} is missing`).toBe(true);
  });

  it.runIf(haveWasm)('every golden matches the C++ reference', async () => {
    const mod = (await import(/* @vite-ignore */ pathToFileURL(WASM_PATH).href)) as {
      default: () => Promise<Record<string, unknown>>;
    };
    const ref = await mod.default();
    for (const g of GOLDENS) {
      const f = ref[`_wr_${g.fn}`];
      expect(typeof f, `wr_${g.fn} is exported`).toBe('function');
      expectGolden(g, (f as Fn)(...g.args));
    }
  });
});

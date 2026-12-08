#!/usr/bin/env node
// @ts-check
// Tie ref/ (the C++ scalar reference) to the code it claims to mirror.
//
// ref/wind_ref_test.cpp pins the C++ numbers to golden values, but on its own it
// cannot notice someone editing `L_VAP` in common.wgsl: the C++ would stay green
// while the shader (and the README) moved. This script closes that loop:
//
//   1. Every `constexpr double NAME = value;` in ref/wind_ref.hpp must exist in
//      src/shaders/common.wgsl as `const NAME : f32 = value;` with the same value.
//   2. The formulas ref/ re-implements must still appear verbatim (whitespace
//      collapsed) in common.wgsl, droplets.wgsl, solver.wgsl and
//      src/physics/params.ts.
//   3. The test scenario (`SCENARIO_*` in ref/wind_ref_test.cpp) must be the
//      slice's defaults, read from src/physics/params.ts (the shared physics
//      schema) and src/sim/params.ts through Vite's module runner.
//
// Step 2 is a tripwire, not a proof: it fails when a pinned expression changes
// *or is merely reformatted*. When it fires, update ref/wind_ref.cpp and the
// golden values in ref/wind_ref_test.cpp (re-derive them; see that file), then
// update the pin here.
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
  // The README states these numbers; keep the prose and the code from parting ways.
  ['README.md', 'L_v ≈ 2.45 MJ/kg', 'L_VAP'],
  ['README.md', 'ΔT = −L_v · dm / (m_cell · c_p)', 'latent_dT'],
  ['README.md', 'T_v = (T + 273.15) · (1 + 0.61 · q)', 'virt_temp'],
];

/** @type {Map<string, string>} */
const cache = new Map();
for (const [file, expr, owner] of PINS) {
  const text = cache.get(file) ?? collapse(read(file));
  cache.set(file, text);
  if (text.includes(collapse(expr))) console.log(`ok   ${file}: ${owner}`);
  else problems.push(`${file} no longer contains\n      ${expr}\n    (mirrored by ref/ ${owner}). Update ref/, re-derive the goldens, then update PINS.`);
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
const load = async (/** @type {string} */ rel) =>
  (await runnerImport(join(ROOT, rel), { configFile: false, logLevel: 'silent' })).module;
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
console.log(`\nref/ agrees with the shaders, src/physics/params.ts and README.md (${cpp.length} constants, ${PINS.length} pinned expressions, ${SCENARIO.length} scenario values).`);

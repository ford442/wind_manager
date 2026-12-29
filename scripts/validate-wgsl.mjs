#!/usr/bin/env node
// @ts-check
// Validate every WGSL shader module exactly as the apps assemble it, with Naga.
//
// No WGSL file is compiled on its own: each module is a list of parts joined
// with "\n" (compileShaderModule in src/gpu/shader.ts), e.g. a solver stage
// is generated prelude + common + dim2|dim3 + grid + solver + <stage>.wgsl,
// built once per variant (slice, volume). That list lives in one place,
// src/shaders/modules.ts; this script loads that TypeScript module through
// Vite's module runner and validates the very same text, so the app and the
// check cannot drift apart. It loads the module through the production build's
// comment stripper (tools/wgslStripPlugin.ts), so what Naga sees is what ships;
// stripping keeps every line break, so error lines match the source files.
// It needs no GPU and no browser.
//
// Run: npm run check:wgsl      Needs `naga` on PATH (or NAGA=/path/to/naga):
//      cargo install naga-cli --version 30.0.2 --locked
//
// Naga is not Tint (Chrome). Passing here means Naga accepts the module, which
// also covers Firefox's WebGPU; it does not prove Chrome accepts it. Runtime
// getCompilationInfo() in compileShaderModule remains the check for that.

import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { runnerImport } from 'vite';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const SHADER_DIR = join(ROOT, 'src', 'shaders');

/**
 * @typedef {{ name: string, code: string }} Part
 * @typedef {{ name: string, parts: Part[], entryPoints: string[] }} ShaderModule
 */

const VITE = /** @type {const} */ ({ configFile: false, logLevel: 'silent' });
const { module: stripper } = await runnerImport(join(ROOT, 'tools', 'wgslStripPlugin.ts'), VITE);
const { stripWgsl, wgslStripPlugin } = /** @type {typeof import('../tools/wgslStripPlugin.ts')} */ (stripper);

/** @returns {Promise<ShaderModule[]>} */
async function loadModules() {
  const { module } = await runnerImport(join(SHADER_DIR, 'modules.ts'), { ...VITE, plugins: [wgslStripPlugin()] });
  return /** @type {{ allShaderModules: () => ShaderModule[] }} */ (module).allShaderModules();
}

/** @param {string} path */
const read = (path) => readFileSync(path, 'utf8');
/** @type {string[]} */
const problems = [];
/** @param {string} msg */
const fail = (msg) => problems.push(msg);

// --- Manifest <-> repository consistency --------------------------------------

/** @param {ShaderModule[]} modules */
function checkManifest(modules) {
  const onDisk = readdirSync(SHADER_DIR).filter((f) => f.endsWith('.wgsl')).sort();
  const used = new Set(modules.flatMap((m) => m.parts.map((p) => p.name)));
  for (const f of onDisk) if (!used.has(f)) fail(`src/shaders/${f} is in no module (src/shaders/modules.ts); it would ship unvalidated`);

  // The text to validate must be the text the build ships.
  const shipped = new Map(modules.flatMap((m) => m.parts.map((p) => [p.name, p.code])));
  for (const f of onDisk) {
    const code = shipped.get(f);
    if (code !== undefined && code !== stripWgsl(read(join(SHADER_DIR, f)))) {
      fail(`src/shaders/${f} did not load through the production stripper (tools/wgslStripPlugin.ts)`);
    }
  }

  // compileShaderModule joins parts with "\n"; this script must do the same.
  if (!/\.join\('\\n'\)/.test(read(join(ROOT, 'src/gpu/shader.ts')))) {
    fail("compileShaderModule in src/gpu/shader.ts no longer joins parts with '\\n'; update compose() here");
  }
}

// --- Composition + Naga --------------------------------------------------------

/**
 * The module text, joined with "\n" as compileShaderModule does.
 * @param {ShaderModule} m
 */
function compose(m) {
  return { parts: m.parts, code: m.parts.map((p) => p.code).join('\n') };
}

/** @param {string} s */
const lineCount = (s) => s.split('\n').length;

/**
 * 1-based line in the joined module -> `part:line` (mirror of locate() in src/gpu/shader.ts).
 * @param {{ name: string, code: string }[]} parts
 * @param {number} line
 */
function locate(parts, line) {
  let start = 1;
  for (const p of parts) {
    const n = lineCount(p.code);
    if (line < start + n) return `${p.name}:${line - start + 1}`;
    start += n;
  }
  return `${parts.at(-1)?.name}:${line}`;
}

function findNaga() {
  const bin = process.env.NAGA || 'naga';
  const r = spawnSync(bin, ['--version'], { encoding: 'utf8' });
  if (r.error || r.status !== 0) {
    console.error(
      `error: could not run \`${bin} --version\`.\n` +
        '  Install the validator:  cargo install naga-cli --version 30.0.2 --locked\n' +
        '  or point NAGA=/path/to/naga at an existing binary.',
    );
    process.exit(2);
  }
  return { bin, version: r.stdout.trim() };
}

/**
 * @param {{ bin: string }} naga
 * @param {string} dir
 * @param {ShaderModule} m
 * @param {{ parts: { name: string, code: string }[], code: string }} composed
 */
function runNaga(naga, dir, m, composed) {
  const file = join(dir, `${m.name.replace(/\W+/g, '_')}.module.wgsl`);
  writeFileSync(file, composed.code);
  const r = spawnSync(naga.bin, [file], { encoding: 'utf8', env: { ...process.env, NO_COLOR: '1' } });
  if (r.status === 0) return;

  const out = `${r.stdout}${r.stderr}`.replaceAll(dir, '<module>');
  // Naga prints `┌─ <file>:<line>:<col>`; translate to the source file Naga cannot see.
  const where = [...out.matchAll(/(?:┌─|-->)\s+\S*?\.module\.wgsl:(\d+):(\d+)/g)].map((x) => locate(composed.parts, Number(x[1])));
  fail(
    `${m.name}: Naga rejected the concatenated module (exit ${r.status})\n` +
      out.trimEnd().split('\n').map((l) => `    ${l}`).join('\n') +
      (where.length ? `\n    => ${[...new Set(where)].join(', ')}` : ''),
  );
}

// --- Entry points --------------------------------------------------------------

/**
 * Entry points declared in WGSL source: `@compute|@vertex|@fragment ... fn name`.
 * @param {string} src
 */
function declaredEntryPoints(src) {
  const noComments = src.replace(/\/\/[^\n]*/g, '');
  return [...noComments.matchAll(/@(?:compute|vertex|fragment)\b[^{;]*?\bfn\s+(\w+)/g)].map((x) => x[1] ?? '');
}

/** @param {ShaderModule[]} modules */
function checkEntryPoints(modules) {
  const known = new Set();
  for (const m of modules) {
    const declared = declaredEntryPoints(compose(m).code);
    for (const e of m.entryPoints) {
      if (!declared.includes(e)) fail(`${m.name}: expected entry point \`${e}\` is not declared (missing @compute/@vertex/@fragment?)`);
      known.add(e);
    }
    for (const e of declared) {
      if (!m.entryPoints.includes(e)) fail(`${m.name} declares entry point \`${e}\` that src/shaders/modules.ts does not list`);
    }
  }
  // Pipelines are created from string names; a rename on one side only is a runtime error.
  for (const file of tsFiles(join(ROOT, 'src'))) {
    const ts = read(file);
    const used = [...ts.matchAll(/\bentry(?:Point)?:\s*'(\w+)'/g)].map((x) => x[1]);
    for (const e of used) if (!known.has(e)) fail(`${relative(ROOT, file)} creates a pipeline for entry point '${e}', which no shader module declares`);
  }
}

/** @param {string} dir @returns {string[]} */
function tsFiles(dir) {
  return readdirSync(dir, { withFileTypes: true }).flatMap((d) =>
    d.isDirectory() ? tsFiles(join(dir, d.name)) : d.name.endsWith('.ts') ? [join(dir, d.name)] : []);
}

// --- Main ----------------------------------------------------------------------

const modules = await loadModules();
checkManifest(modules);
checkEntryPoints(modules);

const naga = findNaga();
console.log(naga.version);
const dir = mkdtempSync(join(tmpdir(), 'wind-wgsl-'));
try {
  for (const m of modules) {
    const before = problems.length;
    runNaga(naga, dir, m, compose(m));
    console.log(`${problems.length === before ? 'ok  ' : 'FAIL'} ${m.name.padEnd(24)} (${m.parts.map((p) => p.name).join(' + ')})`);
  }
} finally {
  rmSync(dir, { recursive: true, force: true });
}

if (problems.length) {
  console.error(`\n${problems.length} problem(s):\n`);
  for (const p of problems) console.error(`- ${p}\n`);
  process.exit(1);
}
console.log(`\nAll ${modules.length} shader modules validate.`);

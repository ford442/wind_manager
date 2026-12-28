// The solver's single-source shader build: each stage compiles for both
// variants, the generated prelude carries the policy table, and the module
// manifest is what both apps (and check:wgsl) compile.
import { describe, expect, it } from 'vitest';
import {
  F16_COARSE_PRESSURE,
  F16_FINE_PRESSURE,
  SLICE_VARIANT,
  SOLVER_VARIANTS,
  VOLUME_VARIANT,
  solverPrelude,
  wgslFloat,
} from '../../src/solver/variant';
import { SOLVER_STAGES, allShaderModules, solverModule, type SolverStage } from '../../src/shaders/modules';
import { MAX_EMITTERS } from '../../src/sim/emitters';
import { PRESSURE_OMEGA } from '../../src/sim/pressure';

const preludeConst = (src: string, name: string): string | undefined =>
  new RegExp(`const ${name} : \\w+ = ([^;]+);`).exec(src)?.[1];

describe('wgslFloat', () => {
  it('always writes a float literal', () => {
    expect(wgslFloat(1)).toBe('1.0');
    expect(wgslFloat(1.8)).toBe('1.8');
    expect(wgslFloat(1e-7)).toBe('1e-7');
    expect(() => wgslFloat(Number.NaN)).toThrow();
  });
  it('rounds to the same f32 as the literal the slice used to hard-code', () => {
    expect(Math.fround(Number(wgslFloat(PRESSURE_OMEGA)))).toBe(Math.fround(2 / 3));
  });
});

describe('solverPrelude', () => {
  it('declares the dimension, workgroup and emitter capacity', () => {
    for (const v of SOLVER_VARIANTS) {
      const p = solverPrelude(v);
      expect(preludeConst(p, 'DIM')).toBe(`${v.dim}u`);
      expect(preludeConst(p, 'MAX_EMITTERS')).toBe(`${MAX_EMITTERS}u`);
      expect(v.workgroup.map((_, i) => preludeConst(p, `WG_${'XYZ'[i]}`))).toEqual(v.workgroup.map((w) => `${w}u`));
    }
  });
  it('turns every policy into a bool const', () => {
    const names: Record<keyof typeof SLICE_VARIANT.policies, string> = {
      splashVaporizes: 'SPLASH_VAPORIZES',
      relaxInAdvect: 'RELAX_IN_ADVECT',
      advectFluidMean: 'ADVECT_FLUID_MEAN',
      buoyancyYSpread: 'BUOYANCY_Y_SPREAD',
      edgeNearestInterior: 'EDGE_NEAREST_INTERIOR',
    };
    for (const v of SOLVER_VARIANTS) {
      for (const [key, name] of Object.entries(names)) {
        expect(preludeConst(solverPrelude(v), name)).toBe(String(v.policies[key as keyof typeof names]));
      }
    }
  });
  it('slice and volume differ in every policy (each names a real divergence)', () => {
    for (const key of Object.keys(SLICE_VARIANT.policies) as (keyof typeof SLICE_VARIANT.policies)[]) {
      expect(SLICE_VARIANT.policies[key]).not.toBe(VOLUME_VARIANT.policies[key]);
    }
  });
  it('2D runs 8×8 tiles, 3D 4×4×4', () => {
    expect(SLICE_VARIANT.workgroup).toEqual([8, 8, 1]);
    expect(VOLUME_VARIANT.workgroup).toEqual([4, 4, 4]);
  });
});

describe('pressure precision', () => {
  it('f32 by default: no enable f16, both aliases f32', () => {
    const p = solverPrelude(VOLUME_VARIANT);
    expect(p).not.toContain('enable f16;');
    expect(p).toContain('alias LevelScalar = f32;');
    expect(p).toContain('alias CoarseScalar = f32;');
  });
  it('f16 below the fine level, or on every level of a coarse module', () => {
    const fine = solverPrelude(SLICE_VARIANT, F16_FINE_PRESSURE);
    expect(fine.startsWith('enable f16;')).toBe(true);
    expect(fine).toContain('alias LevelScalar = f32;');
    expect(fine).toContain('alias CoarseScalar = f16;');
    const coarse = solverPrelude(SLICE_VARIANT, F16_COARSE_PRESSURE);
    expect(coarse).toContain('alias LevelScalar = f16;');
    expect(coarse).toContain('alias CoarseScalar = f16;');
  });
});

describe('shader modules', () => {
  const stages = Object.keys(SOLVER_STAGES) as SolverStage[];

  it('builds every stage from one source for both variants', () => {
    for (const stage of stages) {
      const [a, b] = SOLVER_VARIANTS.map((v) => solverModule(v, stage));
      expect(a!.parts.at(-1)).toEqual(b!.parts.at(-1));
      expect(a!.parts.at(-1)!.name).toBe(`${stage}.wgsl`);
      expect(a!.parts.map((p) => p.name)).toEqual(['generated', 'common.wgsl', 'dim2.wgsl', 'grid.wgsl', 'solver.wgsl', `${stage}.wgsl`]);
      expect(b!.parts[2]!.name).toBe('dim3.wgsl');
    }
  });
  it('lists every solver module for both variants, plus the renderers', () => {
    const names = allShaderModules().map((m) => m.name);
    expect(new Set(names).size).toBe(names.length);
    const renderers = ['tracers', 'environment', 'render', 'yard_sim', 'yard_mist', 'yard_cull', 'vol_scene', 'yard_post', 'voxelize'];
    expect(names).toEqual(expect.arrayContaining(['droplets (slice)', 'droplets (volume)', 'pressure (volume)', ...renderers]));
    // Plus the shader-f16 pressure modules (fine level / coarse levels) of each variant.
    expect(names.filter((n) => n.startsWith('pressure ') && n.includes('f16'))).toHaveLength(4);
    expect(names).toHaveLength(stages.length * 2 + 4 + renderers.length);
  });
  it('declares the entry points it lists', () => {
    for (const m of allShaderModules()) {
      const src = m.parts.map((p) => p.code).join('\n').replace(/\/\/[^\n]*/g, '');
      const declared = [...src.matchAll(/@(?:compute|vertex|fragment)\b[^{;]*?\bfn\s+(\w+)/g)].map((x) => x[1]);
      expect([...declared].sort()).toEqual([...m.entryPoints].sort());
    }
  });
});

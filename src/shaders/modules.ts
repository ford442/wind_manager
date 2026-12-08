import type { WgslPart } from '../gpu/shader';
import { MAX_EMITTERS } from '../sim/emitters';
import { solverPrelude, SOLVER_VARIANTS, VOLUME_VARIANT, type SolverVariant } from '../solver/variant';

import commonSrc from './common.wgsl?raw';
import dim2Src from './dim2.wgsl?raw';
import dim3Src from './dim3.wgsl?raw';
import gridSrc from './grid.wgsl?raw';
import solverSrc from './solver.wgsl?raw';
import dropletsSrc from './droplets.wgsl?raw';
import applyScatterSrc from './apply_scatter.wgsl?raw';
import advectSrc from './advect.wgsl?raw';
import buoyancySrc from './buoyancy.wgsl?raw';
import pressureSrc from './pressure.wgsl?raw';
import tracersSrc from './tracers.wgsl?raw';
import environmentSrc from './environment.wgsl?raw';
import renderSrc from './render.wgsl?raw';
import volSceneSrc from './vol_scene.wgsl?raw';

/**
 * Every WGSL module the two apps compile, as the exact list of parts joined
 * with `\n` (compileShaderModule). This file is the single description:
 * the consumers compile `spec.parts`, and `scripts/validate-wgsl.mjs` loads
 * this module and validates the same text with Naga, so the two can never
 * disagree about what a module contains.
 */
export interface ShaderModuleSpec<E extends string = string> {
  /** Module label (also the name in compile errors and `check:wgsl`). */
  readonly name: string;
  readonly parts: readonly WgslPart[];
  /** Every entry point the module declares; pipelines name one of these. */
  readonly entryPoints: readonly E[];
}

const part = (name: string, code: string): WgslPart => ({ name, code });
const COMMON = part('common.wgsl', commonSrc);
const DIM_LAYER = { 2: part('dim2.wgsl', dim2Src), 3: part('dim3.wgsl', dim3Src) } as const;
const GRID = part('grid.wgsl', gridSrc);
const SOLVER = part('solver.wgsl', solverSrc);
const maxEmittersPrelude = (): WgslPart =>
  part('generated', `const MAX_EMITTERS : u32 = ${MAX_EMITTERS}u;`);

/** The solver stages: one WGSL source each, compiled once per variant. */
export const SOLVER_STAGES = {
  droplets: { src: dropletsSrc, entryPoints: ['emit', 'update', 'air_inject'] },
  apply_scatter: { src: applyScatterSrc, entryPoints: ['apply', 'apply_wet', 'apply_wet_evaporate'] },
  advect: { src: advectSrc, entryPoints: ['advect'] },
  buoyancy: { src: buoyancySrc, entryPoints: ['buoyancy', 'boundaries'] },
  pressure: {
    src: pressureSrc,
    entryPoints: [
      'divergence_centred', 'project_centred', 'divergence_face', 'project_face',
      'pressure_smooth', 'restrict_residual', 'prolongate',
    ],
  },
} as const;

export type SolverStage = keyof typeof SOLVER_STAGES;
export type SolverEntry<S extends SolverStage = SolverStage> =
  (typeof SOLVER_STAGES)[S]['entryPoints'][number];

/**
 * `generated + common + dim2|dim3 + grid + solver + <stage>`: the generated
 * prelude carries DIM and the variant's policies (src/solver/variant.ts).
 */
export function solverModule<S extends SolverStage>(
  v: SolverVariant,
  stage: S,
): ShaderModuleSpec<SolverEntry<S>> {
  const { src, entryPoints } = SOLVER_STAGES[stage];
  return {
    name: `${stage} (${v.name})`,
    parts: [
      part('generated', solverPrelude(v)),
      COMMON,
      DIM_LAYER[v.dim],
      GRID,
      SOLVER,
      part(`${stage}.wgsl`, src),
    ],
    entryPoints,
  };
}

/** The yard renderer: the volume's prelude and grid helpers, no solver bindings. */
export function volumeSceneModule(): ShaderModuleSpec {
  return {
    name: 'vol_scene',
    parts: [part('generated', solverPrelude(VOLUME_VARIANT)), COMMON, DIM_LAYER[3], GRID, part('vol_scene.wgsl', volSceneSrc)],
    entryPoints: [
      'scene_update', 'vs_full', 'fs_sky', 'vs_ground', 'fs_ground', 'vs_grass', 'fs_grass', 'vs_boxes', 'fs_boxes',
      'vs_blobs', 'fs_blobs', 'vs_drops', 'fs_drops', 'fs_volume', 'fs_side',
    ],
  };
}

/** The slice's field / drop / tracer overlays (reads the slice's `Droplet`). */
export function sliceRenderModule(): ShaderModuleSpec {
  return {
    name: 'render',
    parts: [COMMON, DIM_LAYER[2], part('render.wgsl', renderSrc)],
    entryPoints: [
      'vs_fullscreen', 'fs_overlay', 'vs_arrows', 'fs_arrows', 'vs_drops', 'fs_drops',
      'vs_emitter', 'fs_emitter', 'vs_tracer_streaks', 'vs_tracer_dots', 'fs_tracers',
    ],
  };
}

export function tracersModule(): ShaderModuleSpec {
  return {
    name: 'tracers',
    parts: [COMMON, part('tracers.wgsl', tracersSrc)],
    entryPoints: ['seed_tracers', 'update_tracers'],
  };
}

export function environmentModule(): ShaderModuleSpec {
  return {
    name: 'environment',
    parts: [maxEmittersPrelude(), COMMON, part('environment.wgsl', environmentSrc)],
    entryPoints: [
      'env_update', 'vs_env_backdrop', 'fs_env_backdrop', 'vs_env_shapes', 'fs_env_shapes',
      'vs_env_strokes', 'fs_env_strokes',
    ],
  };
}

/** Every module either app compiles (what `check:wgsl` validates). */
export function allShaderModules(): ShaderModuleSpec[] {
  const stages = Object.keys(SOLVER_STAGES) as SolverStage[];
  return [
    ...SOLVER_VARIANTS.flatMap((v) => stages.map((s) => solverModule(v, s))),
    tracersModule(),
    environmentModule(),
    sliceRenderModule(),
    volumeSceneModule(),
  ];
}

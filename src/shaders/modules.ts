import type { WgslPart } from '../gpu/shader';
import { MAX_EMITTERS } from '../sim/emitters';
import {
  F16_COARSE_PRESSURE, F16_FINE_PRESSURE, F32_PRESSURE, solverPrelude, SOLVER_VARIANTS, VOLUME_VARIANT,
  type PressurePrecision, type SolverVariant,
} from '../solver/variant';

import commonSrc from './common.wgsl?raw';
import dim2Src from './dim2.wgsl?raw';
import dim3Src from './dim3.wgsl?raw';
import gridSrc from './grid.wgsl?raw';
import solverSrc from './solver.wgsl?raw';
import dropletsSrc from './droplets.wgsl?raw';
import applyScatterSrc from './apply_scatter.wgsl?raw';
import advectSrc from './advect.wgsl?raw';
import buoyancySrc from './buoyancy.wgsl?raw';
import coalesceSrc from './coalesce.wgsl?raw';
import pressureSrc from './pressure.wgsl?raw';
import instrumentsSrc from './instruments.wgsl?raw';
import tracersSrc from './tracers.wgsl?raw';
import environmentSrc from './environment.wgsl?raw';
import environmentShapesSrc from './environment_shapes.wgsl?raw';
import renderSrc from './render.wgsl?raw';
import paletteSrc from './palette.wgsl?raw';
import volSceneSrc from './vol_scene.wgsl?raw';
import volScenePlantsSrc from './vol_scene_plants.wgsl?raw';
import volSceneCompositeSrc from './vol_scene_composite.wgsl?raw';
import yardCommonSrc from './yard_common.wgsl?raw';
import yardBindSrc from './yard_bind.wgsl?raw';
import yardSimSrc from './yard_sim.wgsl?raw';
import yardMistSrc from './yard_mist.wgsl?raw';
import yardPostSrc from './yard_post.wgsl?raw';
import yardFoliageSrc from './yard_foliage.wgsl?raw';
import yardCullSrc from './yard_cull.wgsl?raw';
import voxelizeSrc from './voxelize.wgsl?raw';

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
const PALETTE = part('palette.wgsl', paletteSrc);
const FOLIAGE = part('yard_foliage.wgsl', yardFoliageSrc);
const SOLVER = part('solver.wgsl', solverSrc);
const maxEmittersPrelude = (): WgslPart =>
  part('generated', `const MAX_EMITTERS : u32 = ${MAX_EMITTERS}u;`);

/** The solver stages: one WGSL source each, compiled once per variant. */
export const SOLVER_STAGES = {
  droplets: { src: dropletsSrc, entryPoints: ['emit', 'update', 'air_inject'] },
  apply_scatter: {
    src: applyScatterSrc,
    entryPoints: ['apply', 'apply_wet', 'apply_wet_evaporate', 'canopy_evaporate', 'surface_energy', 'soil_column'],
  },
  coalesce: { src: coalesceSrc, entryPoints: ['coal_clear', 'coal_pair', 'coal_collide'] },
  advect: { src: advectSrc, entryPoints: ['advect', 'eddy_viscosity'] },
  buoyancy: { src: buoyancySrc, entryPoints: ['buoyancy', 'boundaries'] },
  pressure: {
    src: pressureSrc,
    entryPoints: [
      'divergence_centred', 'project_centred', 'divergence_face', 'project_face',
      'pressure_smooth', 'restrict_residual', 'prolongate',
    ],
  },
  // Not a physics stage: the evaporation budget the solver records in each
  // substep, and the frame's probes and diagnostics (src/instruments/).
  instruments: {
    src: instrumentsSrc,
    entryPoints: ['budget_partial', 'budget_total', 'cells_partial', 'columns_partial', 'finalize', 'sample_hover'],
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
  precision: PressurePrecision = F32_PRESSURE,
): ShaderModuleSpec<SolverEntry<S>> {
  const { src, entryPoints } = SOLVER_STAGES[stage];
  const f16 = precision === F32_PRESSURE ? '' : `, f16 ${precision.level === 'f16' ? 'coarse levels' : 'below the fine level'}`;
  return {
    name: `${stage} (${v.name}${f16})`,
    parts: [
      part('generated', solverPrelude(v, precision)),
      COMMON,
      DIM_LAYER[v.dim],
      GRID,
      SOLVER,
      part(`${stage}.wgsl`, src),
    ],
    entryPoints,
  };
}

/**
 * The yard renderer (src/volume/scene.ts): the volume's prelude and grid
 * helpers (Droplet, q_sat, cell_idx), the yard's uniform and light
 * (yard_common.wgsl) and its single bind group (yard_bind.wgsl), then one
 * stage file per module, after the parts only some of them share (`extra`);
 * a long stage goes on in the `rest` files.
 */
function yardModule<E extends string>(
  name: string, src: string, entryPoints: readonly E[], extra: readonly WgslPart[] = [], rest: readonly WgslPart[] = [],
): ShaderModuleSpec<E> {
  return {
    name,
    parts: [
      part('generated', solverPrelude(VOLUME_VARIANT)), COMMON, DIM_LAYER[3], GRID,
      part('yard_common.wgsl', yardCommonSrc), part('yard_bind.wgsl', yardBindSrc), PALETTE, ...extra, part(`${name}.wgsl`, src), ...rest,
    ],
    entryPoints,
  };
}

export const YARD_SIM_ENTRIES = [
  'bake', 'bake_diag', 'tree_sway_update', 'grass_update', 'particles_update', 'splat_drops', 'splat_dust', 'mist_resolve', 'sun_volume',
] as const;
export const YARD_MIST_ENTRIES = ['mist_march', 'mist_temporal'] as const;
export const YARD_CULL_ENTRIES = ['cull_grass', 'cull_leaves', 'cull_drops', 'cull_scan', 'cull_compact'] as const;
export const YARD_SCENE_ENTRIES = [
  'vs_shadow_mesh', 'vs_shadow_cores', 'vs_shadow_leaves',
  'vs_full', 'vs_sky', 'fs_sky', 'vs_ground', 'fs_ground', 'vs_mesh', 'fs_mesh', 'vs_blobs', 'fs_blobs', 'vs_leaves', 'fs_leaves',
  'vs_grass', 'vs_grass_far', 'fs_grass', 'fs_resolve', 'fs_composite', 'vs_drops', 'fs_drops', 'vs_tracers', 'fs_tracers',
] as const;
export const YARD_POST_ENTRIES = [
  'vs_full', 'fs_bloom_prefilter', 'fs_bloom_down', 'fs_bloom_up', 'fs_output', 'fs_side',
  'vs_slice', 'fs_slice', 'cs_side_extent',
] as const;

export const yardSimModule = () => yardModule('yard_sim', yardSimSrc, YARD_SIM_ENTRIES);
export const yardMistModule = () => yardModule('yard_mist', yardMistSrc, YARD_MIST_ENTRIES);
export const yardCullModule = () => yardModule('yard_cull', yardCullSrc, YARD_CULL_ENTRIES, [FOLIAGE]);
export const volumeSceneModule = () => yardModule('vol_scene', volSceneSrc, YARD_SCENE_ENTRIES, [FOLIAGE], [
  part('vol_scene_plants.wgsl', volScenePlantsSrc), part('vol_scene_composite.wgsl', volSceneCompositeSrc),
]);
export const yardPostModule = () => yardModule('yard_post', yardPostSrc, YARD_POST_ENTRIES);

/** The yard renderer's uniform struct source (test/volume/yardUniform.test.ts checks its layout). */
export const YARD_COMMON_WGSL = yardCommonSrc;

/** Collider triangles and the ground → the volume's solid mask (src/volume/voxelize.ts). */
export function voxelizeModule(): ShaderModuleSpec {
  return {
    name: 'voxelize',
    parts: [part('generated', solverPrelude(VOLUME_VARIANT)), COMMON, DIM_LAYER[3], GRID, part('voxelize.wgsl', voxelizeSrc)],
    entryPoints: ['voxelize_volume', 'voxelize_surface', 'voxelize_terrain'],
  };
}

/** The slice's field / drop / tracer overlays (reads the slice's `Droplet`). */
export function sliceRenderModule(): ShaderModuleSpec {
  return {
    name: 'render',
    parts: [COMMON, DIM_LAYER[2], PALETTE, part('render.wgsl', renderSrc)],
    entryPoints: [
      'vs_fullscreen', 'fs_overlay', 'fs_pressure', 'cs_extent', 'vs_arrows', 'fs_arrows', 'vs_drops', 'fs_drops',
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
    parts: [
      maxEmittersPrelude(), COMMON, part('environment.wgsl', environmentSrc),
      part('environment_shapes.wgsl', environmentShapesSrc),
    ],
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
    // The shader-f16 pressure modules (mixed-precision multigrid), validated
    // like the f32 ones although they only run on devices with shader-f16.
    ...SOLVER_VARIANTS.flatMap((v) => [
      solverModule(v, 'pressure', F16_FINE_PRESSURE),
      solverModule(v, 'pressure', F16_COARSE_PRESSURE),
    ]),
    tracersModule(),
    environmentModule(),
    sliceRenderModule(),
    yardSimModule(),
    yardMistModule(),
    yardCullModule(),
    volumeSceneModule(),
    yardPostModule(),
    voxelizeModule(),
  ];
}

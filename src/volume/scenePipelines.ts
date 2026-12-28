import { compileShaderModule, withValidationScope } from '../gpu/shader';
import {
  volumeSceneModule, yardCullModule, yardMistModule, yardPostModule, yardSimModule,
  type YARD_CULL_ENTRIES, type YARD_MIST_ENTRIES, type YARD_POST_ENTRIES, type YARD_SCENE_ENTRIES, type YARD_SIM_ENTRIES,
} from '../shaders/modules';
import { MESH_VERTEX_BYTES } from './yardScene';

/** The yard renderer's pipelines (src/volume/scene.ts records them). */

/** Optional feature: the 4-sample colour target takes half the memory with it. */
export const PACKED_COLOR_FEATURE: GPUFeatureName = 'rg11b10ufloat-renderable';
export const HDR: GPUTextureFormat = 'rgba16float';
export const DEPTH: GPUTextureFormat = 'depth32float';
/** The shadow map: its depth range is the yard's plus some room (sunShadow.ts), so a step is about 1 mm. */
export const SHADOW_DEPTH: GPUTextureFormat = 'depth16unorm';

type SimEntry = (typeof YARD_SIM_ENTRIES)[number];
type MistEntry = (typeof YARD_MIST_ENTRIES)[number];
type CullEntry = (typeof YARD_CULL_ENTRIES)[number];
type SceneEntry = (typeof YARD_SCENE_ENTRIES)[number];
type PostEntry = (typeof YARD_POST_ENTRIES)[number];

/**
 * Bindings (yard_bind.wgsl) each pipeline's entry points statically use.
 * Every yard pipeline has layout 'auto', whose group 0 holds exactly these;
 * a bind group with one more or one fewer is a validation error.
 */
export const USES = {
  bake: [0, 20, 21, 32, 33, 34, 35, 36],
  bake_diag: [0, 32, 33, 34, 35, 47, 48],
  tree_sway_update: [0, 1, 2, 7, 19, 24],
  grass_update: [0, 1, 2, 19, 25],
  particles_update: [0, 1, 2, 3, 19, 26],
  splat_drops: [0, 17, 27],
  splat_dust: [0, 16, 27],
  mist_resolve: [0, 1, 3, 22, 28],
  sun_volume: [0, 1, 3, 4, 7, 8, 19, 23],
  mist_march: [0, 1, 2, 4, 5, 6, 9, 29, 30],
  mist_temporal: [0, 1, 10, 11, 12, 31],
  cull_grass: [0, 1, 3, 15, 19, 40, 41],
  cull_leaves: [0, 1, 2, 7, 8, 40, 41],
  cull_drops: [0, 17, 40, 41],
  cull_scan: [0, 41, 43],
  cull_compact: [0, 40, 41, 42],
  shadow_mesh: [0, 7, 8, 18],
  shadow_cores: [0, 7, 8],
  shadow_leaves: [0, 1, 2, 7, 8],
  sky: [0],
  ground: [0, 1, 3, 5, 15, 19, 38, 39],
  mesh: [0, 1, 5, 7, 8, 18, 19, 38, 39],
  blobs: [0, 1, 5, 7, 8, 38, 39],
  leaves: [0, 1, 2, 5, 7, 8, 37, 38, 39],
  grass: [0, 1, 3, 5, 15, 19, 37, 38, 39],
  grass_far: [0, 1, 3, 5, 15, 19, 37, 38, 39],
  resolve: [0, 44, 45],
  composite: [0, 9, 11, 12],
  drops: [0, 1, 5, 17, 37],
  tracers: [0, 16],
  prefilter: [0, 1, 13],
  down: [1, 14],
  up: [1, 14],
  output: [0, 1, 6, 13, 14],
  side: [0, 1, 2, 3, 19, 46],
  slice_plane: [0, 1, 2, 3, 9, 46],
  cs_side_extent: [0, 1, 2, 3, 46, 49],
} as const satisfies Record<string, readonly number[]>;
export type PipeName = keyof typeof USES;
/** Drawn in the opaque pass: a pipeline each for 1 and for 4 samples per pixel. */
export type OpaqueName = Extract<PipeName, 'mesh' | 'blobs' | 'leaves' | 'grass' | 'grass_far' | 'ground' | 'sky'>;


export type YardPipelines = Awaited<ReturnType<typeof createYardPipelines>>['pipes'];

export async function createYardPipelines(device: GPUDevice, outFormat: GPUTextureFormat) {
  const specs = [yardSimModule(), yardMistModule(), yardCullModule(), volumeSceneModule(), yardPostModule()];
  const [simMod, mistMod, cullMod, sceneMod, postMod] = await Promise.all(
    specs.map((s) => compileShaderModule(device, s.name, s.parts)),
  ) as [GPUShaderModule, GPUShaderModule, GPUShaderModule, GPUShaderModule, GPUShaderModule];
  const packed = device.features.has(PACKED_COLOR_FEATURE);
  const msFormat: GPUTextureFormat = packed ? 'rg11b10ufloat' : HDR;

  // --- Pipelines ---------------------------------------------------------------------
  const compute = (entry: SimEntry | MistEntry | CullEntry | PostEntry, module: GPUShaderModule) =>
    device.createComputePipelineAsync({ label: entry, layout: 'auto', compute: { module, entryPoint: entry } });
  const depthState = (write: boolean, compare: GPUCompareFunction = 'less'): GPUDepthStencilState =>
    ({ format: DEPTH, depthWriteEnabled: write, depthCompare: compare });
  const over: GPUBlendState = {
    color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
    alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
  };
  // dst · T + in-scatter: the composite writes (radiance, transmittance).
  const attenuate: GPUBlendState = {
    color: { srcFactor: 'one', dstFactor: 'src-alpha' },
    alpha: { srcFactor: 'zero', dstFactor: 'one' },
  };
  const add: GPUBlendState = { color: { srcFactor: 'one', dstFactor: 'one' }, alpha: { srcFactor: 'one', dstFactor: 'one' } };
  const meshBuffers: GPUVertexBufferLayout[] = [{
    arrayStride: MESH_VERTEX_BYTES,
    attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' },
      { shaderLocation: 1, offset: 12, format: 'float32x3' },
      { shaderLocation: 2, offset: 24, format: 'uint32' },
    ],
  }];
  const render = (
    label: string, module: GPUShaderModule, vs: SceneEntry | PostEntry, fs: SceneEntry | PostEntry,
    o: {
      format?: GPUTextureFormat; depth?: GPUDepthStencilState; blend?: GPUBlendState; strip?: boolean;
      buffers?: GPUVertexBufferLayout[]; samples?: number;
    } = {},
  ) => device.createRenderPipelineAsync({
    label,
    layout: 'auto',
    vertex: { module, entryPoint: vs, ...(o.buffers && { buffers: o.buffers }) },
    fragment: { module, entryPoint: fs, targets: [{ format: o.format ?? HDR, ...(o.blend && { blend: o.blend }) }] },
    primitive: { topology: o.strip ? 'triangle-strip' : 'triangle-list', cullMode: 'none' },
    ...(o.depth && { depthStencil: o.depth }),
    ...(o.samples && { multisample: { count: o.samples } }),
  });
  /** A depth-only pipeline of the shadow pass. */
  const caster = (label: string, vs: SceneEntry, buffers?: GPUVertexBufferLayout[]) => device.createRenderPipelineAsync({
    label,
    layout: 'auto',
    vertex: { module: sceneMod, entryPoint: vs, ...(buffers && { buffers }) },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: {
      format: SHADOW_DEPTH, depthWriteEnabled: true, depthCompare: 'less', depthBias: 1, depthBiasSlopeScale: 1.5,
    },
  });
  /** The opaque pass's pipelines at one sample count. */
  const opaquePipes = async (samples: 1 | 4): Promise<Record<OpaqueName, GPURenderPipeline>> => {
    const o = { samples, format: samples > 1 ? msFormat : HDR, depth: depthState(true) };
    const label = (name: OpaqueName) => `${name} x${samples}`;
    const [mesh, blobs, leaves, grass, grass_far, ground, sky] = await Promise.all([
      render(label('mesh'), sceneMod, 'vs_mesh', 'fs_mesh', { ...o, buffers: meshBuffers }),
      render(label('blobs'), sceneMod, 'vs_blobs', 'fs_blobs', o),
      render(label('leaves'), sceneMod, 'vs_leaves', 'fs_leaves', o),
      render(label('grass'), sceneMod, 'vs_grass', 'fs_grass', { ...o, strip: true }),
      render(label('grass_far'), sceneMod, 'vs_grass_far', 'fs_grass', o),
      render(label('ground'), sceneMod, 'vs_ground', 'fs_ground', o),
      render(label('sky'), sceneMod, 'vs_sky', 'fs_sky', { ...o, depth: depthState(false, 'less-equal') }),
    ]);
    return { mesh, blobs, leaves, grass, grass_far, ground, sky };
  };

  const pipes = await withValidationScope(device, 'yard pipelines', async () => {
    const [
      bake, tree_sway_update, grass_update, particles_update, splat_drops, splat_dust, mist_resolve, sun_volume,
      mist_march, mist_temporal,
      cull_grass, cull_leaves, cull_drops, cull_scan, cull_compact,
      shadow_mesh, shadow_cores, shadow_leaves,
      opaque1, opaque4, resolve, composite, drops, tracers,
      prefilter, down, up, output, side, slice_plane, bake_diag, cs_side_extent,
    ] = await Promise.all([
      compute('bake', simMod), compute('tree_sway_update', simMod), compute('grass_update', simMod),
      compute('particles_update', simMod), compute('splat_drops', simMod), compute('splat_dust', simMod),
      compute('mist_resolve', simMod), compute('sun_volume', simMod),
      compute('mist_march', mistMod), compute('mist_temporal', mistMod),
      compute('cull_grass', cullMod), compute('cull_leaves', cullMod), compute('cull_drops', cullMod),
      compute('cull_scan', cullMod), compute('cull_compact', cullMod),
      caster('shadow mesh', 'vs_shadow_mesh', meshBuffers), caster('shadow cores', 'vs_shadow_cores'),
      caster('shadow leaves', 'vs_shadow_leaves'),
      opaquePipes(1), opaquePipes(4),
      render('resolve', sceneMod, 'vs_full', 'fs_resolve', { depth: depthState(true, 'always') }),
      render('composite', sceneMod, 'vs_full', 'fs_composite', { depth: depthState(false, 'always'), blend: attenuate }),
      render('drops', sceneMod, 'vs_drops', 'fs_drops', { depth: depthState(false), blend: over }),
      render('tracers', sceneMod, 'vs_tracers', 'fs_tracers', { depth: depthState(false), blend: over }),
      render('bloom prefilter', postMod, 'vs_full', 'fs_bloom_prefilter'),
      render('bloom down', postMod, 'vs_full', 'fs_bloom_down'),
      render('bloom up', postMod, 'vs_full', 'fs_bloom_up', { blend: add }),
      render('output', postMod, 'vs_full', 'fs_output', { format: outFormat }),
      render('side', postMod, 'vs_full', 'fs_side', { format: outFormat }),
      // Over the finished yard view, straight alpha.
      render('slice_plane', postMod, 'vs_slice', 'fs_slice', {
        format: outFormat,
        blend: {
          color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
          alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
        },
      }),
      compute('bake_diag', simMod), compute('cs_side_extent', postMod),
    ]);
    return {
      bake, tree_sway_update, grass_update, particles_update, splat_drops, splat_dust, mist_resolve, sun_volume,
      mist_march, mist_temporal, cull_grass, cull_leaves, cull_drops, cull_scan, cull_compact,
      shadow_mesh, shadow_cores, shadow_leaves, resolve, composite, drops, tracers,
      prefilter, down, up, output, side, slice_plane, bake_diag, cs_side_extent,
      opaque: { 1: opaque1, 4: opaque4 },
    };
  });
  return { pipes, packed, msFormat };
}

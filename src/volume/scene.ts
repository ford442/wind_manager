import { MAX_EMITTERS } from '../sim/emitters';
import { viewPrefs } from '../ui/viewPrefs';
import { UniformWriter } from '../sim/uniformWriter';
import { compileShaderModule, withValidationScope } from '../gpu/shader';
import { passTimestamps, type PassTiming } from '../gpu/profiler';
import {
  volumeSceneModule, yardCullModule, yardMistModule, yardPostModule, yardSimModule,
  type YARD_CULL_ENTRIES, type YARD_MIST_ENTRIES, type YARD_POST_ENTRIES, type YARD_SCENE_ENTRIES, type YARD_SIM_ENTRIES,
} from '../shaders/modules';
import type { VolumeFields } from './fields';
import { VOLUME_DOMAIN, spacing, type VolumeGrid } from './grid';
import type { VolumeParams } from './params';
import type { YardCamera } from './camera';
import { MAX_TREES, MESH_VERTEX_BYTES, packYardMeshes, type YardScene } from './yardScene';
import { emitterWorldY } from './terrain';
import { windVector } from '../physics/wind';
import { crownBoxes, meshBoxes, sunView } from './sunShadow';
import {
  CULL_LISTS, DRAW_ARGS_BYTES, QUALITY, YARD_FLAGS, YARD_LAYOUT, bladeCount, cullSizes, mistDims, sunSky,
  type CullList, type QualityTier,
} from './yardUniform';
import { BLUE_NOISE_SIZE, blueNoiseTexels } from './blueNoise';

/**
 * The yard renderer: HDR, lit, first-person-capable (src/shaders/yard_*.wgsl,
 * vol_scene.wgsl). Nothing is read back; every pass reads the solver's
 * buffers through textures baked at the start of the frame.
 *
 * Per frame, recorded after the solver into the caller's encoder (GPU
 * profiler span in brackets):
 *
 * 1. [wind]   bake velocity / ΔT and RH / solid / wetness into 3D rgba16float
 *             textures; tree sway; lawn spring–dampers; tracers and dust.
 * 2. [mist]   splat drops and dust into the mist grid, add humidity haze,
 *             then the sun / sky transmittance volume.
 * 3. [cull]   which blades, leaves and drops are in view → index lists and
 *             drawIndirect arguments (yard_cull.wgsl).
 * 4. [shadow] the sun's depth map of the meshes, crown cores and leaves.
 * 5. [opaque] glTF meshes, crowns, leaves, grass, ground, sky → colour + depth,
 *             4 samples per pixel from medium quality up.
 * 6. [resolve] those 4 samples → rgba16float + depth, one sample each.
 * 7. [volume] half-res single-scattering march, temporal reprojection, then
 *             the depth-aware composite, lit drops and tracer streaks.
 * 8. [post]   bloom mip chain, tonemap (AgX / ACES), extended range on an
 *             HDR canvas, sRGB encode; the side view.
 */
export interface YardRenderer {
  /** Zero the tree sway, lawn and particles and drop the mist history (sim reset). */
  reset: () => void;
  draw: (args: DrawArgs) => void;
  /** Tree sway (4 floats per tree: trunk x, z, crown x, z); the probe reads the hero tree's. */
  state: GPUBuffer;
  /** Draw this yard from now on (the asset placed on new terrain, src/volume/terrain.ts). */
  setYard: (yard: YardScene) => void;
  /** Harness: the last frame's depth (yard view), row by row; null before a yard view was drawn. */
  readDepth: () => Promise<{ width: number; height: number; data: Float32Array } | null>;
  destroy: () => void;
}

/** Profiler spans the renderer writes, in frame order (after the solver's). */
export const YARD_SPANS = ['wind', 'mist', 'cull', 'shadow', 'opaque', 'resolve', 'volume', 'post'] as const;
export type YardSpan = (typeof YARD_SPANS)[number];
/** Those whose cost follows the number of pixels drawn (the render scale's lever). */
export const YARD_PIXEL_SPANS: readonly YardSpan[] = ['opaque', 'resolve', 'volume', 'post'];

/** Optional feature: the 4-sample colour target takes half the memory with it. */
export const PACKED_COLOR_FEATURE: GPUFeatureName = 'rg11b10ufloat-renderable';

export interface DrawArgs {
  enc: GPUCommandEncoder;
  /** The canvas (or harness) colour target. */
  target: GPUTextureView;
  width: number;
  height: number;
  fields: VolumeFields;
  params: VolumeParams;
  camera: YardCamera;
  /** Scene step (s): grass, sway, particles and the scene clock advance by it; 0 freezes them. */
  dt: number;
  /** Display headroom over SDR white on an extended-range canvas; 1 otherwise. */
  headroom: number;
  timing: (span: YardSpan) => PassTiming | undefined;
}

export interface Viewports {
  yard: [number, number, number, number] | null;
  side: [number, number, number, number] | null;
}

/** Split the canvas: yard above, side slice below (4:1 strip), or one of them. */
export function viewports(p: VolumeParams, w: number, h: number): Viewports {
  if (p.viewMode === 'yard') return { yard: [0, 0, w, h], side: null };
  if (p.viewMode === 'side') return { yard: null, side: [0, 0, w, h] };
  const sideH = Math.max(1, Math.round(Math.min(h * 0.34, w / 4)));
  return { yard: [0, 0, w, Math.max(1, h - sideH)], side: [0, h - sideH, w, sideH] };
}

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
const USES = {
  bake: [0, 20, 21, 32, 33, 34, 35, 36],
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
  side: [0, 1, 2, 3, 19],
} as const satisfies Record<string, readonly number[]>;
type PipeName = keyof typeof USES;
/** Drawn in the opaque pass: a pipeline each for 1 and for 4 samples per pixel. */
type OpaqueName = Extract<PipeName, 'mesh' | 'blobs' | 'leaves' | 'grass' | 'grass_far' | 'ground' | 'sky'>;

/** yard_foliage.wgsl `CROWN_BLOBS`, vol_scene.wgsl `DISC_VERTS`. */
const CROWN_BLOBS = 6;
const DISC_VERTS = 30;
const TREE_BYTES = 48;
const STATE_PER_TREE = 4;
const PARTICLE_BYTES = 32;
const HDR: GPUTextureFormat = 'rgba16float';
const DEPTH: GPUTextureFormat = 'depth32float';
/** The shadow map: its depth range is the yard's plus some room (sunShadow.ts), so a step is about 1 mm. */
const SHADOW_DEPTH: GPUTextureFormat = 'depth16unorm';
/** Narrowest blade (px): a sample apart at 4 samples per pixel, a pixel at 1. */
const MIN_BLADE_PX = { 1: 1, 4: 0.7 } as const;
/** Bloom threshold (scene radiance) and the dust puff cross-section (m²). */
const BLOOM_THRESHOLD = 1.6;
const DUST_AREA = 0.004;
/** Tracer streak: the path over the last 0.8 s (capped at 1 m in the shader). */
const STREAK_SECONDS = 0.8;
/** Humidity haze: σ0 (1/m) and the Hänel growth exponent; background fog (1/m). */
const HAZE_SIGMA0 = 0.002;
const HAZE_GAMMA = 0.65;
const FOG = 0.0011;
const LAWN: [number, number, number] = [0.06, 0.12, 0.032];

type Res = GPUBuffer | GPUTextureView | GPUSampler;

/** Vertices of the ground draw: one quad on flat ground, the terrain's node grid otherwise (vol_scene.wgsl `vs_ground`). */
export const groundVertices = (g: VolumeGrid, terrain: boolean): number => (terrain ? (g.nx + 3) * (g.nz + 3) * 6 : 6);

export async function createYardRenderer(device: GPUDevice, outFormat: GPUTextureFormat, initialYard: YardScene): Promise<YardRenderer> {
  let yard = initialYard;
  let meshCasters = meshBoxes(yard);
  const specs = [yardSimModule(), yardMistModule(), yardCullModule(), volumeSceneModule(), yardPostModule()];
  const [simMod, mistMod, cullMod, sceneMod, postMod] = await Promise.all(
    specs.map((s) => compileShaderModule(device, s.name, s.parts)),
  ) as [GPUShaderModule, GPUShaderModule, GPUShaderModule, GPUShaderModule, GPUShaderModule];
  const packed = device.features.has(PACKED_COLOR_FEATURE);
  const msFormat: GPUTextureFormat = packed ? 'rg11b10ufloat' : HDR;

  // --- Pipelines ---------------------------------------------------------------------
  const compute = (entry: SimEntry | MistEntry | CullEntry, module: GPUShaderModule) =>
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
      prefilter, down, up, output, side,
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
    ]);
    return {
      bake, tree_sway_update, grass_update, particles_update, splat_drops, splat_dust, mist_resolve, sun_volume,
      mist_march, mist_temporal, cull_grass, cull_leaves, cull_drops, cull_scan, cull_compact,
      shadow_mesh, shadow_cores, shadow_leaves, resolve, composite, drops, tracers,
      prefilter, down, up, output, side,
      opaque: { 1: opaque1, 4: opaque4 },
    };
  });
  type Pipes = typeof pipes;
  type SingleName = Exclude<PipeName, OpaqueName>;
  type ComputeName = { [K in SingleName]: Pipes[K] extends GPUComputePipeline ? K : never }[SingleName];
  type RenderName = { [K in SingleName]: Pipes[K] extends GPURenderPipeline ? K : never }[SingleName];

  // --- Static resources ---------------------------------------------------------------
  const owned: (GPUBuffer | GPUTexture)[] = [];
  const buffer = (label: string, size: number, usage: number) => {
    const b = device.createBuffer({ label, size: Math.max(16, Math.ceil(size / 4) * 4), usage });
    owned.push(b);
    return b;
  };
  const STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
  const uniform = buffer('yard uniform', YARD_LAYOUT.BYTE_LENGTH, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  const state = buffer('yard tree state', MAX_TREES * STATE_PER_TREE * 4, STORAGE | GPUBufferUsage.COPY_SRC);
  const treeBuf = buffer('yard trees', MAX_TREES * TREE_BYTES, STORAGE);
  const writeTrees = () => {
    const trees = new Float32Array(MAX_TREES * TREE_BYTES / 4);
    yard.trees.forEach((t, i) => trees.set([
      ...t.crown, t.crownRadius, t.trunkTau, t.foliageTau, t.windAmp, t.phase, t.height, t.depth, t.trunkRadius, t.base,
    ], i * TREE_BYTES / 4));
    device.queue.writeBuffer(treeBuf, 0, trees);
  };
  writeTrees();

  // The meshes: rebuilt when the yard is placed on other ground (setYard).
  interface Meshes { vbo: GPUBuffer; ibo: GPUBuffer; rows: GPUBuffer; indexCount: number }
  const uploadMeshes = (): Meshes => {
    const meshes = packYardMeshes(yard.objects);
    const mk = (label: string, size: number, usage: number) =>
      device.createBuffer({ label, size: Math.max(16, Math.ceil(size / 4) * 4), usage });
    const m: Meshes = {
      vbo: mk('yard mesh vertices', meshes.vertices.byteLength, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST),
      ibo: mk('yard mesh indices', meshes.indices.byteLength, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST),
      rows: mk('yard mesh rows', meshes.table.byteLength, STORAGE),
      indexCount: meshes.indices.length,
    };
    device.queue.writeBuffer(m.vbo, 0, meshes.vertices);
    device.queue.writeBuffer(m.ibo, 0, meshes.indices);
    device.queue.writeBuffer(m.rows, 0, meshes.table);
    return m;
  };
  let mesh = uploadMeshes();
  const destroyMeshes = (m: Meshes) => { m.vbo.destroy(); m.ibo.destroy(); m.rows.destroy(); };

  const noise = device.createTexture({
    label: 'yard blue noise', size: [BLUE_NOISE_SIZE, BLUE_NOISE_SIZE], format: 'r8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  owned.push(noise);
  device.queue.writeTexture({ texture: noise }, blueNoiseTexels(), { bytesPerRow: BLUE_NOISE_SIZE }, [BLUE_NOISE_SIZE, BLUE_NOISE_SIZE]);
  const noiseView = noise.createView();
  const samp = device.createSampler({
    label: 'yard linear', magFilter: 'linear', minFilter: 'linear',
    addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge',
  });
  const shadowSamp = device.createSampler({
    label: 'yard shadow', compare: 'less-equal', magFilter: 'linear', minFilter: 'linear',
  });

  // --- Grid- and quality-sized resources ------------------------------------------------
  interface Volumes {
    key: string;
    n: [number, number, number];
    mist: [number, number, number];
    sun: [number, number, number];
    vel: GPUTextureView; aux: GPUTextureView; mistV: GPUTextureView; sunV: GPUTextureView;
    acc: GPUBuffer; grass: GPUBuffer; particles: GPUBuffer;
    particleSlots: number;
    all: (GPUBuffer | GPUTexture)[];
  }
  let vol: Volumes | null = null;
  function ensureVolumes(g: VolumeGrid, tier: QualityTier): Volumes {
    const key = `${g.nx}x${g.ny}x${g.nz}:${tier.mistScale}:${tier.tracers + tier.dust}`;
    if (vol?.key === key) return vol;
    vol?.all.forEach((r) => r.destroy());
    const n: [number, number, number] = [g.nx, g.ny, g.nz];
    const mist = mistDims(n, tier);
    const sun = mist.map((m) => Math.ceil(m / 2)) as [number, number, number];
    const all: (GPUBuffer | GPUTexture)[] = [];
    const tex3 = (label: string, size: [number, number, number]) => {
      const t = device.createTexture({
        label, size, dimension: '3d', format: HDR,
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
      });
      all.push(t);
      return t.createView({ dimension: '3d' });
    };
    const buf = (label: string, size: number) => {
      const b = device.createBuffer({ label, size: Math.max(16, size), usage: STORAGE });
      all.push(b);
      return b;
    };
    const slots = tier.tracers + tier.dust;
    vol = {
      key, n, mist, sun,
      vel: tex3('yard velocity', n), aux: tex3('yard aux', n), mistV: tex3('yard mist', mist), sunV: tex3('yard sun', sun),
      acc: buf('yard mist splat', mist[0] * mist[1] * mist[2] * 8),
      grass: buf('yard lawn', g.nx * 2 * g.nz * 2 * 16),
      particles: buf('yard particles', slots * PARTICLE_BYTES),
      particleSlots: slots,
      all,
    };
    groups.clear();
    historyValid = false;
    return vol;
  }

  /** The cull pass's buffers, for the most a tier can draw; and the shadow map. */
  interface Draws {
    key: string;
    masks: GPUBuffer; offsets: GPUBuffer; visible: GPUBuffer; args: GPUBuffer;
    shadow: GPUTextureView;
    all: (GPUBuffer | GPUTexture)[];
  }
  let draws: Draws | null = null;
  function ensureDraws(tier: QualityTier, drops: number): Draws {
    const max = cullSizes(bladeCount(tier), yard.trees.length * tier.leavesPerTree, drops);
    const key = `${max.total}:${max.entries}:${tier.shadowSize}`;
    if (draws?.key === key) return draws;
    draws?.all.forEach((r) => r.destroy());
    const all: (GPUBuffer | GPUTexture)[] = [];
    const buf = (label: string, size: number, usage = 0) => {
      const b = device.createBuffer({ label, size: Math.max(16, size), usage: GPUBufferUsage.STORAGE | usage });
      all.push(b);
      return b;
    };
    const shadow = device.createTexture({
      label: 'yard shadow map', size: [tier.shadowSize, tier.shadowSize], format: SHADOW_DEPTH,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    all.push(shadow);
    draws = {
      key,
      masks: buf('yard cull masks', max.total * 16),
      offsets: buf('yard cull offsets', max.total * 4),
      visible: buf('yard visible', max.entries * 4),
      args: buf('yard draw arguments', CULL_LISTS.length * DRAW_ARGS_BYTES, GPUBufferUsage.INDIRECT),
      shadow: shadow.createView(),
      all,
    };
    groups.clear();
    return draws;
  }

  interface Screen {
    w: number; h: number; hw: number; hh: number; levels: number;
    hdr: GPUTextureView; depth: GPUTextureView; depthTex: GPUTexture;
    samples: 1 | 4;
    /** The opaque pass's 4-sample targets; null when it draws to `hdr` and `depth`. */
    ms: { color: GPUTextureView; depth: GPUTextureView } | null;
    marchA: GPUTextureView; marchB: GPUTextureView; history: [GPUTextureView, GPUTextureView];
    bloom: GPUTextureView[];
    all: GPUTexture[];
  }
  let scr: Screen | null = null;
  function ensureScreen(w: number, h: number, levels: number, samples: 1 | 4): Screen {
    if (scr && scr.w === w && scr.h === h && scr.levels === levels && scr.samples === samples) return scr;
    scr?.all.forEach((t) => t.destroy());
    const all: GPUTexture[] = [];
    const tex = (label: string, size: [number, number], format: GPUTextureFormat, usage: number, mips = 1, sampleCount = 1) => {
      const t = device.createTexture({ label, size, format, usage, mipLevelCount: mips, sampleCount });
      all.push(t);
      return t;
    };
    const RT = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    const ST = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;
    const hw = Math.max(1, Math.ceil(w / 2));
    const hh = Math.max(1, Math.ceil(h / 2));
    const mips = Math.max(1, Math.min(levels, Math.floor(Math.log2(Math.min(hw, hh))) - 1));
    const bloomTex = tex('yard bloom', [hw, hh], HDR, RT, mips);
    // COPY_SRC: the harness reads the depth back (readDepth).
    const depthTex = tex('yard depth', [w, h], DEPTH, RT | GPUTextureUsage.COPY_SRC);
    scr = {
      w, h, hw, hh, levels,
      hdr: tex('yard hdr', [w, h], HDR, RT).createView(),
      depth: depthTex.createView(),
      depthTex,
      samples,
      ms: samples > 1 ? {
        color: tex('yard color x4', [w, h], msFormat, RT, 1, samples).createView(),
        depth: tex('yard depth x4', [w, h], DEPTH, RT, 1, samples).createView(),
      } : null,
      marchA: tex('yard march radiance', [hw, hh], HDR, ST).createView(),
      marchB: tex('yard march depth', [hw, hh], HDR, ST).createView(),
      history: [tex('yard mist history 0', [hw, hh], HDR, ST).createView(), tex('yard mist history 1', [hw, hh], HDR, ST).createView()],
      bloom: Array.from({ length: mips }, (_, i) => bloomTex.createView({ baseMipLevel: i, mipLevelCount: 1 })),
      all,
    };
    groups.clear();
    historyValid = false;
    return scr;
  }

  // --- Bind groups: one per (pipeline, resources), cached ----------------------------
  const ids = new WeakMap<object, number>();
  let nextId = 1;
  const idOf = (o: object) => {
    let id = ids.get(o);
    if (id === undefined) ids.set(o, (id = nextId++));
    return id;
  };
  const groups = new Map<string, GPUBindGroup>();
  function group(name: PipeName, resolve: (binding: number) => Res, pipe?: GPURenderPipeline): GPUBindGroup {
    const layoutOf = pipe ?? pipes[name as SingleName];
    const entries = USES[name].map((b) => [b, resolve(b)] as const);
    const key = `${idOf(layoutOf)}|${entries.map(([b, r]) => `${b}:${idOf(r)}`).join(',')}`;
    let g = groups.get(key);
    if (!g) {
      if (groups.size > 512) groups.clear();
      g = device.createBindGroup({
        label: `yard ${name}`,
        layout: layoutOf.getBindGroupLayout(0),
        entries: entries.map(([binding, r]) => ({ binding, resource: r instanceof GPUBuffer ? { buffer: r } : r })),
      });
      groups.set(key, g);
    }
    return g;
  }

  // --- Per-frame state -----------------------------------------------------------------
  const writer = new UniformWriter(YARD_LAYOUT.BYTE_LENGTH);
  let frame = 0;
  let parity = 0;
  let historyValid = false;
  let prevViewProj: Float32Array | null = null;
  /** Scene clock (s): advances by each frame's scene step, so it stops while paused. */
  let clock = 0;

  function reset(): void {
    device.queue.writeBuffer(state, 0, new Float32Array(MAX_TREES * STATE_PER_TREE));
    if (vol) {
      device.queue.writeBuffer(vol.grass, 0, new Float32Array(vol.n[0] * 2 * vol.n[2] * 2 * 4));
      device.queue.writeBuffer(vol.particles, 0, new Float32Array(vol.particleSlots * PARTICLE_BYTES / 4));
    }
    historyValid = false;
  }

  /** What a frame draws. */
  interface FrameCounts { blades: number; leaves: number; drops: number; tracers: number; dust: number; march: boolean; sunlit: boolean }

  function writeUniform(a: DrawArgs, vp: Viewports, v: Volumes, s: Screen | null, tier: QualityTier): FrameCounts {
    const L = YARD_LAYOUT;
    const p = a.params;
    const g = a.fields.grid;
    const yardRect = vp.yard ?? [0, 0, 1, 1];
    const cam = a.camera.viewProj(yardRect[2] / Math.max(1, yardRect[3]));
    const vpm = Float32Array.from(cam.viewProj);
    const f32 = (off: number, vals: readonly number[]) => vals.forEach((x, i) => writer.f32(off + i * 4, x));
    const u32 = (off: number, vals: readonly number[]) => vals.forEach((x, i) => writer.u32(off + i * 4, x));
    f32(L.view_proj, [...vpm]);
    f32(L.inv_view_proj, [...cam.invViewProj]);
    f32(L.prev_view_proj, [...(prevViewProj ?? vpm)]);
    prevViewProj = vpm;
    f32(L.cam_pos, cam.eye);
    clock += a.dt;
    writer.f32(L.time, clock);
    f32(L.domain, [VOLUME_DOMAIN.w, VOLUME_DOMAIN.h, VOLUME_DOMAIN.d]);
    writer.f32(L.t_amb, p.tAmb);
    f32(L.h, spacing(g));
    writer.f32(L.dt, a.dt);
    u32(L.n, [g.nx, g.ny, g.nz]);
    u32(L.mist_n, v.mist);
    writer.u32(L.frame, frame);
    const sun = sunSky(p.sunElevationDeg, p.sunAzimuthDeg);
    f32(L.sun_dir, sun.dir);
    writer.f32(L.exposure, 2 ** p.exposureEv);
    f32(L.sun_color, sun.color);
    writer.f32(L.mist_gain, p.showVolume ? p.mistGain : 0);
    f32(L.sky_zenith, sun.zenith);
    writer.f32(L.haze_gain, p.showVolume ? p.hazeGain : 0);
    f32(L.sky_horizon, sun.horizon);
    writer.f32(L.contrast, Math.max(0.2, p.volumeContrast));
    f32(L.ground_color, LAWN);
    const blades = p.showGrass ? bladeCount(tier) : 0;
    writer.u32(L.n_blades, blades);
    f32(L.screen, s ? [s.w, s.h, s.hw, s.hh] : [1, 1, 1, 1]);
    f32(L.yard_rect, yardRect);
    f32(L.side_rect, vp.side ?? [0, 0, 1, 1]);
    f32(L.side, [p.sideZ, p.sideField === 'speed' ? 1 : 0, a.width, a.height]);
    const ems = p.emitters.slice(0, MAX_EMITTERS);
    const tracers = p.showTracers ? tier.tracers : 0;
    const dust = p.showDust ? tier.dust : 0;
    u32(L.counts, [p.maxDroplets, ems.length, tracers, dust]);
    f32(L.post, [p.bloom, BLOOM_THRESHOLD, p.tonemap === 'agx' ? 0 : p.tonemap === 'aces' ? 1 : 2, a.headroom]);
    f32(L.wind_vis, [1, p.dustThreshold, DUST_AREA, STREAK_SECONDS]);
    u32(L.march, [tier.marchSteps, Math.min(MAX_TREES, yard.trees.length), tier.leavesPerTree, tier.sunSteps]);
    f32(L.haze, [HAZE_SIGMA0, HAZE_GAMMA, p.rhAmb / 100, FOG]);
    // The blade patch: ahead of the walker; between the orbit target and the eye.
    const eye = cam.eye;
    const fwd = a.camera.forward();
    const fl = Math.hypot(fwd[0], fwd[2]) || 1;
    const centre = a.camera.mode === 'walk'
      ? [eye[0] + (fwd[0] / fl) * tier.grassRadius * 0.45, eye[2] + (fwd[2] / fl) * tier.grassRadius * 0.45]
      : [(a.camera.target[0] + eye[0]) / 2, (a.camera.target[2] + eye[2]) / 2];
    f32(L.grass, [centre[0]!, centre[1]!, tier.grassSpacing, tier.grassRadius]);
    const sv = sunView(sun.dir, [...meshCasters, ...crownBoxes(yard, windVector(p))]);
    f32(L.sun_view_proj, [...sv.viewProj]);
    f32(L.shadow, [tier.shadowSize, Math.max(...sv.extent) / tier.shadowSize, tier.shadowTaps, 0]);
    f32(L.lod, [yardRect[3] / 2 / Math.tan(a.camera.fovY / 2), tier.bladeErrorPx, MIN_BLADE_PX[tier.samples], 0]);
    ems.forEach((em, i) => f32(L.emitters + i * 16, [em.x, emitterWorldY(a.fields.ground, em), em.z, em.type === 'air' ? 1 : 0]));

    // The march draws the mist and the dust: either one needs it.
    const march = p.showVolume || dust > 0;
    let flags = YARD_FLAGS.shadow;
    if (march) flags |= YARD_FLAGS.volume;
    if (p.showDroplets) flags |= YARD_FLAGS.drops;
    if (p.showGrass) flags |= YARD_FLAGS.grass;
    if (p.showLeaves) flags |= YARD_FLAGS.leaves;
    if (p.showThermal) flags |= YARD_FLAGS.thermal;
    if (tracers) flags |= YARD_FLAGS.tracers;
    if (dust) flags |= YARD_FLAGS.dust;
    if (historyValid) flags |= YARD_FLAGS.history;
    if (viewPrefs.palette === 'cvd') flags |= YARD_FLAGS.cvd;
    if (!a.fields.ground.flat) flags |= YARD_FLAGS.terrain;
    if (tier.samples > 1) {
      flags |= YARD_FLAGS.msaa;
      if (packed) flags |= YARD_FLAGS.packed;
    }
    writer.u32(L.flags, flags);
    device.queue.writeBuffer(uniform, 0, writer.buffer);
    return {
      blades, tracers, dust, march,
      leaves: p.showLeaves ? yard.trees.length * tier.leavesPerTree : 0,
      drops: p.showDroplets ? p.maxDroplets : 0,
      sunlit: sun.color.some((c) => c > 0),
    };
  }

  const ceil = (a: number, b: number) => Math.ceil(a / b);

  function draw(a: DrawArgs): void {
    const p = a.params;
    const f = a.fields;
    const tier = QUALITY[p.quality];
    const v = ensureVolumes(f.grid, tier);
    const vp = viewports(p, a.width, a.height);
    const s = vp.yard ? ensureScreen(vp.yard[2], vp.yard[3], tier.bloomLevels, tier.samples) : null;
    const d = ensureDraws(tier, p.maxDroplets);
    const u = writeUniform(a, vp, v, s, tier);
    frame++;
    const [nx, ny, nz] = v.n;
    const readHistory = s ? s.history[parity]! : null;
    const writeHistory = s ? s.history[1 - parity]! : null;

    // Binding → resource for this frame (passes override the few that vary).
    const base = (b: number): Res => {
      switch (b) {
        case 0: return uniform;
        case 1: return samp;
        case 2: case 20: return v.vel;
        case 3: case 21: return v.aux;
        case 4: case 22: return v.mistV;
        case 5: case 23: return v.sunV;
        case 6: return noiseView;
        case 7: return treeBuf;
        case 8: case 24: return state;
        case 9: return s!.depth;
        case 10: case 29: return s!.marchA;
        case 11: case 30: return s!.marchB;
        case 12: return readHistory!;
        case 13: return s!.hdr;
        case 14: return s!.bloom[0]!;
        case 15: case 25: return v.grass;
        case 16: case 26: return v.particles;
        case 17: return f.drops;
        case 18: return mesh.rows;
        case 19: return f.groundHeights;
        case 27: case 28: return v.acc;
        case 31: return writeHistory!;
        case 32: return f.vel0;
        case 33: return f.T0;
        case 34: return f.q0;
        case 35: return f.solid;
        case 36: return f.wet;
        case 37: case 42: return d.visible;
        case 38: return d.shadow;
        case 39: return shadowSamp;
        case 40: return d.masks;
        case 41: return d.offsets;
        case 43: return d.args;
        case 44: return s!.ms!.color;
        case 45: return s!.ms!.depth;
        default: throw new Error(`yard: no resource for binding ${b}`);
      }
    };
    const enc = a.enc;
    const cpass = (label: string, timing: PassTiming | undefined, first: boolean, last: boolean) => {
      const ts = passTimestamps(timing, first, last);
      return enc.beginComputePass({ label, ...(ts && { timestampWrites: ts }) });
    };
    const dispatch = (pass: GPUComputePassEncoder, name: ComputeName, x: number, y = 1, z = 1) => {
      if (x <= 0 || y <= 0 || z <= 0) return;
      pass.setPipeline(pipes[name]);
      pass.setBindGroup(0, group(name, base));
      pass.dispatchWorkgroups(x, y, z);
    };

    // 1. Wind: textures, trees, lawn, particles.
    const wind = cpass('yard wind', a.timing('wind'), true, true);
    dispatch(wind, 'bake', ceil(nx, 4), ceil(ny, 4), ceil(nz, 4));
    // Trees sway whether or not the yard is on screen (the probe reads the hero tree).
    dispatch(wind, 'tree_sway_update', 1);
    if (s) {
      if (u.blades) dispatch(wind, 'grass_update', ceil(nx * 2, 8), ceil(nz * 2, 8));
      if (u.tracers + u.dust) dispatch(wind, 'particles_update', ceil(u.tracers + u.dust, 64));
    }
    wind.end();

    if (!s) {
      output(a, vp, null, base);
      return;
    }

    // 2. Mist grid and the sun volume.
    enc.clearBuffer(v.acc);
    const mist = cpass('yard mist', a.timing('mist'), true, true);
    if (p.showVolume) dispatch(mist, 'splat_drops', ceil(p.maxDroplets, 128));
    if (u.dust) dispatch(mist, 'splat_dust', ceil(u.dust, 64));
    dispatch(mist, 'mist_resolve', ceil(v.mist[0], 4), ceil(v.mist[1], 4), ceil(v.mist[2], 4));
    dispatch(mist, 'sun_volume', ceil(v.sun[0], 4), ceil(v.sun[1], 4), ceil(v.sun[2], 4));
    mist.end();

    // 3. What is in view: lists of blades, leaves and drops, and their draw arguments.
    const { groups: per, total } = cullSizes(u.blades, u.leaves, u.drops);
    const cull = cpass('yard cull', a.timing('cull'), true, true);
    dispatch(cull, 'cull_grass', per.grass);
    dispatch(cull, 'cull_leaves', per.leaves);
    dispatch(cull, 'cull_drops', per.drops);
    dispatch(cull, 'cull_scan', CULL_LISTS.length);
    dispatch(cull, 'cull_compact', total);
    cull.end();
    const drawVisible = (pass: GPURenderPassEncoder, list: CullList) =>
      pass.drawIndirect(d.args, CULL_LISTS.indexOf(list) * DRAW_ARGS_BYTES);
    const drawMeshes = (pass: GPURenderPassEncoder) => {
      pass.setVertexBuffer(0, mesh.vbo);
      pass.setIndexBuffer(mesh.ibo, 'uint32');
      pass.drawIndexed(mesh.indexCount);
    };
    const use = (pass: GPURenderPassEncoder, name: RenderName) => {
      pass.setPipeline(pipes[name]);
      pass.setBindGroup(0, group(name, base));
    };

    // 4. The sun's shadow map: everything that casts one, in view or not.
    const tShadow = passTimestamps(a.timing('shadow'), true, true);
    const shadow = enc.beginRenderPass({
      label: 'yard shadow',
      colorAttachments: [],
      depthStencilAttachment: { view: d.shadow, depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 1 },
      ...(tShadow && { timestampWrites: tShadow }),
    });
    if (u.sunlit) {
      use(shadow, 'shadow_mesh');
      drawMeshes(shadow);
      if (u.leaves) {
        use(shadow, 'shadow_cores');
        shadow.draw(DISC_VERTS, yard.trees.length * CROWN_BLOBS);
        use(shadow, 'shadow_leaves');
        shadow.draw(6, u.leaves);
      }
    }
    shadow.end();

    // 5. Opaque surfaces, near ones first, the sky where nothing else is.
    const tOpaque = passTimestamps(a.timing('opaque'), true, true);
    const opaque = enc.beginRenderPass({
      label: 'yard opaque',
      colorAttachments: [{ view: s.ms?.color ?? s.hdr, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      depthStencilAttachment: { view: s.ms?.depth ?? s.depth, depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 1 },
      ...(tOpaque && { timestampWrites: tOpaque }),
    });
    const useOpaque = (name: OpaqueName) => {
      const pipe = pipes.opaque[tier.samples][name];
      opaque.setPipeline(pipe);
      opaque.setBindGroup(0, group(name, base, pipe));
    };
    useOpaque('mesh');
    drawMeshes(opaque);
    useOpaque('blobs');
    opaque.draw(6, MAX_TREES * CROWN_BLOBS + MAX_EMITTERS);
    if (u.leaves) {
      useOpaque('leaves');
      drawVisible(opaque, 'leaves');
    }
    if (u.blades) {
      useOpaque('grass');
      drawVisible(opaque, 'grass');
      useOpaque('grass_far');
      drawVisible(opaque, 'grass_far');
    }
    useOpaque('ground');
    opaque.draw(groundVertices(f.grid, !f.ground.flat));
    useOpaque('sky');
    opaque.draw(3);
    opaque.end();

    // 6. One sample per pixel.
    if (s.ms) {
      const tResolve = passTimestamps(a.timing('resolve'), true, true);
      const resolve = enc.beginRenderPass({
        label: 'yard resolve',
        colorAttachments: [{ view: s.hdr, loadOp: 'clear', storeOp: 'store' }],
        depthStencilAttachment: { view: s.depth, depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 1 },
        ...(tResolve && { timestampWrites: tResolve }),
      });
      use(resolve, 'resolve');
      resolve.draw(3);
      resolve.end();
    }

    // 7. Mist: march, reproject, composite; drops and streaks over it.
    const tVol = a.timing('volume');
    const march = cpass('yard mist march', tVol, true, false);
    if (u.march) {
      dispatch(march, 'mist_march', ceil(s.hw, 8), ceil(s.hh, 8));
      dispatch(march, 'mist_temporal', ceil(s.hw, 8), ceil(s.hh, 8));
    }
    march.end();
    const tComp = passTimestamps(tVol, false, true);
    const comp = enc.beginRenderPass({
      label: 'yard composite',
      colorAttachments: [{ view: s.hdr, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: { view: s.depth, depthReadOnly: true },
      ...(tComp && { timestampWrites: tComp }),
    });
    if (u.march) {
      // The composite reads the history just written.
      comp.setPipeline(pipes.composite);
      comp.setBindGroup(0, group('composite', (b) => (b === 12 ? writeHistory! : base(b))));
      comp.draw(3);
    }
    if (u.drops) {
      use(comp, 'drops');
      drawVisible(comp, 'drops');
    }
    if (u.tracers) {
      use(comp, 'tracers');
      comp.draw(6, u.tracers);
    }
    comp.end();
    historyValid = u.march;
    if (u.march) parity = 1 - parity;

    // 8. Bloom, tonemap, side view.
    output(a, vp, s, base);
  }

  function output(a: DrawArgs, vp: Viewports, s: Screen | null, base: (b: number) => Res): void {
    const enc = a.enc;
    const tPost = a.timing('post');
    const bloomOn = Boolean(s) && a.params.bloom > 0;
    const full = (view: GPUTextureView, name: RenderName, resolve: (b: number) => Res, first: boolean, blend = false) => {
      const timestampWrites = passTimestamps(tPost, first, false);
      const pass = enc.beginRenderPass({
        label: `yard ${name}`,
        colorAttachments: [{ view, loadOp: blend ? 'load' : 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
        ...(timestampWrites && { timestampWrites }),
      });
      pass.setPipeline(pipes[name]);
      pass.setBindGroup(0, group(name, resolve));
      pass.draw(3);
      pass.end();
    };
    if (s && bloomOn) {
      const mips = s.bloom;
      full(mips[0]!, 'prefilter', base, true);
      for (let i = 1; i < mips.length; i++) full(mips[i]!, 'down', (b) => (b === 14 ? mips[i - 1]! : base(b)), false);
      for (let i = mips.length - 2; i >= 0; i--) full(mips[i]!, 'up', (b) => (b === 14 ? mips[i + 1]! : base(b)), false, true);
    }
    const tOutput = passTimestamps(tPost, !bloomOn, true);
    const pass = enc.beginRenderPass({
      label: 'yard output',
      colorAttachments: [{ view: a.target, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0.03, g: 0.04, b: 0.06, a: 1 } }],
      ...(tOutput && { timestampWrites: tOutput }),
    });
    if (s && vp.yard) {
      pass.setViewport(...vp.yard, 0, 1);
      pass.setPipeline(pipes.output);
      pass.setBindGroup(0, group('output', base));
      pass.draw(3);
    }
    if (vp.side) {
      pass.setViewport(...vp.side, 0, 1);
      pass.setPipeline(pipes.side);
      pass.setBindGroup(0, group('side', base));
      pass.draw(3);
    }
    pass.end();
  }

  reset();
  return {
    state,
    reset,
    draw,
    setYard(next) {
      if (next === yard) return;
      yard = next;
      meshCasters = meshBoxes(yard);
      writeTrees();
      destroyMeshes(mesh);
      mesh = uploadMeshes();
      groups.clear();
      historyValid = false;
    },
    async readDepth() {
      if (!scr) return null;
      const { w, h, depthTex } = scr;
      const bytesPerRow = Math.ceil((w * 4) / 256) * 256;
      const staging = device.createBuffer({ label: 'yard depth readback', size: bytesPerRow * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = device.createCommandEncoder({ label: 'yard depth readback' });
      enc.copyTextureToBuffer({ texture: depthTex, aspect: 'depth-only' }, { buffer: staging, bytesPerRow }, [w, h]);
      device.queue.submit([enc.finish()]);
      try {
        await staging.mapAsync(GPUMapMode.READ);
        const src = new Float32Array(staging.getMappedRange());
        const data = new Float32Array(w * h);
        for (let y = 0; y < h; y++) data.set(src.subarray((y * bytesPerRow) / 4, (y * bytesPerRow) / 4 + w), y * w);
        return { width: w, height: h, data };
      } finally {
        staging.destroy();
      }
    },
    destroy() {
      destroyMeshes(mesh);
      for (const r of owned) r.destroy();
      vol?.all.forEach((r) => r.destroy());
      scr?.all.forEach((t) => t.destroy());
      draws?.all.forEach((r) => r.destroy());
      groups.clear();
    },
  };
}

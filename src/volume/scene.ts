import { MAX_EMITTERS } from '../sim/emitters';
import { UniformWriter } from '../sim/uniformWriter';
import { passTimestamps, type PassTiming } from '../gpu/profiler';
import type { VolumeFields } from './fields';
import type { VolumeGrid } from './grid';
import type { VolumeParams } from './params';
import type { YardCamera } from './camera';
import { MAX_TREES, packYardMeshes, type YardScene } from './yardScene';
import { meshBoxes } from './sunShadow';
import { DEPTH, HDR, SHADOW_DEPTH, USES, createYardPipelines, type OpaqueName, type PipeName, type YardPipelines } from './scenePipelines';
import { packYardUniform, type SceneMotion } from './sceneUniform';
import {
  CULL_LISTS, DRAW_ARGS_BYTES, QUALITY, YARD_LAYOUT, bladeCount, cullSizes, mistDims,
  type CullList, type QualityTier,
} from './yardUniform';
import { BLUE_NOISE_SIZE, blueNoiseTexels } from './blueNoise';
import { ReadbackRing } from '../gpu/readbackRing';
import { decodeExtent, shaderUnit, type Extent, type ScaleFieldId } from '../scale/fields';
import { needsDiag } from './sideSlice';

/**
 * The yard renderer: HDR, lit, first-person-capable (src/shaders/yard_*.wgsl,
 * vol_scene.wgsl). Every pass reads the solver's buffers through textures
 * baked at the start of the frame; only the slice's extent (for an automatic
 * colour range) is read back, a frame or two later and without waiting.
 *
 * Per frame, recorded after the solver into the caller's encoder (GPU
 * profiler span in brackets):
 *
 * 1. [wind]   bake velocity / ΔT and RH / solid / wetness into 3D rgba16float
 *             textures (and, while the slice shows one, ΔT_v / vorticity /
 *             pressure); the slice's extent; tree sway; lawn spring–dampers;
 *             tracers and dust.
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
 *             HDR canvas, sRGB encode; the side view and the slice in the yard.
 */
export interface YardRenderer {
  /** Zero the tree sway, lawn, particles and scene clock and drop the mist history (sim reset). */
  reset: () => void;
  draw: (args: DrawArgs) => void;
  /** After the frame is submitted: deliver the extents `draw` asked for. */
  collect: () => void;
  /** Extents of the slice's field over its fluid cells (null: none), in the field's display unit. */
  onExtent: ((field: ScaleFieldId, extent: Extent | null) => void) | null;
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
  /** The slice's colour range (display unit), and whether to measure its field's extent. */
  scale: { lo: number; hi: number; measure: boolean };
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

/** yard_foliage.wgsl `CROWN_BLOBS`, vol_scene.wgsl `DISC_VERTS`. */
const CROWN_BLOBS = 6;
const DISC_VERTS = 30;
const TREE_BYTES = 48;
const STATE_PER_TREE = 4;
const PARTICLE_BYTES = 32;
type Res = GPUBuffer | GPUTextureView | GPUSampler;

/** Vertices of the ground draw: one quad on flat ground, the terrain's node grid otherwise (vol_scene.wgsl `vs_ground`). */
export const groundVertices = (g: VolumeGrid, terrain: boolean): number => (terrain ? (g.nx + 3) * (g.nz + 3) * 6 : 6);

export async function createYardRenderer(device: GPUDevice, outFormat: GPUTextureFormat, initialYard: YardScene): Promise<YardRenderer> {
  let yard = initialYard;
  let meshCasters = meshBoxes(yard);
  const { pipes, packed, msFormat } = await createYardPipelines(device, outFormat);
  type SingleName = Exclude<PipeName, OpaqueName>;
  type ComputeName = { [K in SingleName]: YardPipelines[K] extends GPUComputePipeline ? K : never }[SingleName];
  type RenderName = { [K in SingleName]: YardPipelines[K] extends GPURenderPipeline ? K : never }[SingleName];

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
  const extentBuf = buffer('yard slice extent', 8, STORAGE | GPUBufferUsage.COPY_SRC);
  const extentRing = new ReadbackRing<ScaleFieldId>(device, 8, 3, 'yard slice extent');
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
    vel: GPUTextureView; aux: GPUTextureView; mistV: GPUTextureView; sunV: GPUTextureView; diag: GPUTextureView;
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
      diag: tex3('yard slice fields', n),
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
  const motion: SceneMotion = { clock: 0, prevViewProj: null };

  function reset(): void {
    device.queue.writeBuffer(state, 0, new Float32Array(MAX_TREES * STATE_PER_TREE));
    if (vol) {
      device.queue.writeBuffer(vol.grass, 0, new Float32Array(vol.n[0] * 2 * vol.n[2] * 2 * 4));
      device.queue.writeBuffer(vol.particles, 0, new Float32Array(vol.particleSlots * PARTICLE_BYTES / 4));
    }
    historyValid = false;
    // The jitter sequence and the scene clock start over too: the same run
    // draws the same frames on any page (replay links).
    frame = 0;
    parity = 0;
    motion.clock = 0;
    motion.prevViewProj = null;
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
    const u = packYardUniform(writer, a, vp, {
      yard, meshCasters, mist: v.mist, screen: s, tier, frame, historyValid, packed, range: a.scale,
    }, motion);
    /** The slice is on screen somewhere: its derived fields and extent are wanted. */
    const sliced = vp.side !== null || (p.sliceInScene && s !== null);
    const measure = sliced && a.scale.measure && extentRing.free;
    device.queue.writeBuffer(uniform, 0, writer.buffer);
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
        case 46: case 47: return v.diag;
        case 48: return f.pressure[0]!.p0;
        case 49: return extentBuf;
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
    if (measure) enc.clearBuffer(extentBuf);
    const wind = cpass('yard wind', a.timing('wind'), true, true);
    dispatch(wind, 'bake', ceil(nx, 4), ceil(ny, 4), ceil(nz, 4));
    if (sliced && needsDiag(p.sideField)) dispatch(wind, 'bake_diag', ceil(nx, 4), ceil(ny, 4), ceil(nz, 4));
    if (measure) dispatch(wind, 'cs_side_extent', ceil(p.sideAxis === 'x' ? nz : nx, 8), ceil(ny, 8));
    // Trees sway whether or not the yard is on screen (the probe reads the hero tree).
    dispatch(wind, 'tree_sway_update', 1);
    if (s) {
      if (u.blades) dispatch(wind, 'grass_update', ceil(nx * 2, 8), ceil(nz * 2, 8));
      if (u.tracers + u.dust) dispatch(wind, 'particles_update', ceil(u.tracers + u.dust, 64));
    }
    wind.end();
    if (measure) extentRing.copy(enc, extentBuf, p.sideField);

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
      if (a.params.sliceInScene) {
        pass.setPipeline(pipes.slice_plane);
        pass.setBindGroup(0, group('slice_plane', base));
        pass.draw(6);
      }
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
  const renderer: YardRenderer = {
    state,
    reset,
    draw,
    onExtent: null,
    collect() {
      extentRing.collect((data, field) => {
        const e = decodeExtent(new Uint32Array(data));
        const unit = shaderUnit(field);
        renderer.onExtent?.(field, e && { min: e.min * unit, max: e.max * unit });
      });
    },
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
      extentRing.destroy();
      groups.clear();
    },
  };
  return renderer;
}

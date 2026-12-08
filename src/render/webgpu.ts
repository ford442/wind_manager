/**
 * Render-side WebGPU helpers (blend states, pipeline wrappers, dispatch sizes).
 * Device, shader compilation, readback and canvas setup live in `src/gpu/`.
 *
 * Pipelines use `layout: 'auto'`; bind-group layouts are inferred from the first
 * `createBindGroup` call after pipeline creation.
 */

/** Standard alpha blending for particles, arrows, and emitter overlays. */
export function alphaBlendState(): GPUBlendState {
  return {
    color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
    alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
  };
}

export function opaqueColorTarget(format: GPUTextureFormat): GPUColorTargetState {
  return { format };
}

export function blendedColorTarget(format: GPUTextureFormat): GPUColorTargetState {
  return { format, blend: alphaBlendState() };
}

/** Create a compute pipeline with an auto-generated bind-group layout. */
export function computePipeline(
  device: GPUDevice,
  descriptor: GPUComputePipelineDescriptor,
): GPUComputePipeline {
  return device.createComputePipeline(descriptor);
}

/** Create a render pipeline with an auto-generated bind-group layout. */
export function renderPipeline(
  device: GPUDevice,
  descriptor: GPURenderPipelineDescriptor,
): GPURenderPipeline {
  return device.createRenderPipeline(descriptor);
}

export type Workgroup1D = number;
export type Workgroup2D = [workgroupCountX: number, workgroupCountY: number];

/** 1D dispatch size: `ceil(count / workgroupSize)`. */
export function workgroups1d(count: number, size: number): Workgroup1D {
  return Math.ceil(count / size);
}

/** 2D dispatch size for `8×8` (or custom) compute tiles over an `nx×ny` grid. */
export function workgroups2d(nx: number, ny: number, sx: number, sy: number): Workgroup2D {
  return [Math.ceil(nx / sx), Math.ceil(ny / sy)];
}

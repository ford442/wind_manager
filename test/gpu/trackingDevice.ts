import { vi } from 'vitest';

/**
 * A fake `GPUDevice` that only keeps books: which buffers and textures were
 * made and which were destroyed. Shaders, pipelines and passes are accepted
 * without being looked at (the browser checks validate those), so GPU resource
 * setup and teardown can run in Node.
 */

export interface Allocation {
  kind: 'buffer' | 'texture';
  label: string;
  destroyed: boolean;
}

/** The WebGPU namespace objects the setup code reads; call from `beforeAll`. */
export function installGpuConstants(): void {
  const flags = (...names: string[]) => Object.fromEntries(names.map((n, i) => [n, 1 << i]));
  vi.stubGlobal('GPUBufferUsage', flags(
    'MAP_READ', 'MAP_WRITE', 'COPY_SRC', 'COPY_DST', 'INDEX', 'VERTEX', 'UNIFORM', 'STORAGE', 'INDIRECT', 'QUERY_RESOLVE',
  ));
  vi.stubGlobal('GPUTextureUsage', flags('COPY_SRC', 'COPY_DST', 'TEXTURE_BINDING', 'STORAGE_BINDING', 'RENDER_ATTACHMENT'));
  vi.stubGlobal('GPUShaderStage', flags('VERTEX', 'FRAGMENT', 'COMPUTE'));
  vi.stubGlobal('GPUColorWrite', { RED: 1, GREEN: 2, BLUE: 4, ALPHA: 8, ALL: 15 });
}

export function trackingDevice(): { device: GPUDevice; allocations: Allocation[] } {
  const allocations: Allocation[] = [];
  const allocate = (kind: Allocation['kind'], label: string | undefined) => {
    const a: Allocation = { kind, label: label ?? '', destroyed: false };
    allocations.push(a);
    return a;
  };
  const pipeline = () => ({ getBindGroupLayout: () => ({}) });
  const pass = () => new Proxy({}, { get: () => () => undefined });
  const device = {
    features: new Set<string>(),
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
    createBuffer(d: GPUBufferDescriptor) {
      const a = allocate('buffer', d.label);
      return { label: a.label, size: d.size, usage: d.usage, destroy: () => { a.destroyed = true; } };
    },
    createTexture(d: GPUTextureDescriptor) {
      const a = allocate('texture', d.label);
      return { label: a.label, createView: () => ({}), destroy: () => { a.destroyed = true; } };
    },
    createSampler: () => ({}),
    createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
    createBindGroup: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createComputePipeline: pipeline,
    createComputePipelineAsync: async () => pipeline(),
    createRenderPipeline: pipeline,
    createRenderPipelineAsync: async () => pipeline(),
    createCommandEncoder: () => ({
      beginComputePass: pass,
      beginRenderPass: pass,
      copyBufferToBuffer() {},
      finish: () => ({}),
    }),
    pushErrorScope() {},
    popErrorScope: async () => null,
  };
  return { device: device as unknown as GPUDevice, allocations };
}

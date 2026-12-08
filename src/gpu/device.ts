/**
 * Adapter + device setup with explicit limits.
 *
 * Shared by both apps (see `GpuApp`, which calls it again after a device loss).
 * The shaders are written against specific limits (e.g. `droplets.wgsl`
 * `update` binds 8 storage buffers). We read `adapter.limits`, fail at startup
 * naming the first limit the adapter cannot meet, and request exactly what we
 * use so a device never silently runs on defaults that a later shader exceeds.
 *
 * Core WebGPU only — no `featureLevel: 'compatibility'`; the sim needs storage
 * atomics in compute and more storage buffers than compat guarantees.
 */

export interface GpuContext {
  adapter: GPUAdapter;
  device: GPUDevice;
  /** True when the device was created with `timestamp-query`. */
  timestampQuery: boolean;
}

/** Thrown when the adapter cannot satisfy a limit the shaders depend on. */
export class GpuLimitError extends Error {
  constructor(
    readonly limit: keyof GPUSupportedLimits & string,
    readonly required: number,
    readonly available: number,
  ) {
    super(
      `GPU adapter does not meet required limit ${limit}: needs ${required}, adapter supports ${available}.`,
    );
    this.name = 'GpuLimitError';
  }
}

export type NumericLimit =
  | 'maxStorageBuffersPerShaderStage'
  | 'maxStorageBufferBindingSize'
  | 'maxBufferSize'
  | 'maxUniformBuffersPerShaderStage'
  | 'maxBindingsPerBindGroup'
  | 'maxComputeWorkgroupsPerDimension'
  | 'maxComputeInvocationsPerWorkgroup'
  | 'maxComputeWorkgroupSizeX';

/**
 * Request an adapter and a device with exactly `want`, failing with
 * {@link GpuLimitError} on the first limit the adapter cannot meet. `check`
 * runs against the adapter's limits before the device is created (the yard
 * volume checks every buffer it will allocate there).
 */
export async function requestGpuDeviceWithLimits(
  want: Partial<Record<NumericLimit, number>>,
  check?: (adapterLimits: GPUSupportedLimits) => void,
): Promise<GpuContext> {
  if (!navigator.gpu) {
    throw new Error(
      'This browser does not expose WebGPU (navigator.gpu is missing). ' +
        'Use a recent Chrome/Edge, or enable WebGPU in your browser.',
    );
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) {
    throw new Error('No WebGPU adapter available on this machine.');
  }
  check?.(adapter.limits);

  const limits: Record<string, number> = {};
  for (const [name, required] of Object.entries(want) as [NumericLimit, number][]) {
    const available = adapter.limits[name];
    if (available < required) throw new GpuLimitError(name, required, available);
    limits[name] = required;
  }

  const requiredFeatures: GPUFeatureName[] = [];
  const timestampQuery = adapter.features.has('timestamp-query');
  if (timestampQuery) requiredFeatures.push('timestamp-query');

  const device = await adapter.requestDevice({
    label: 'wind_manager',
    requiredLimits: limits,
    requiredFeatures,
  });
  return { adapter, device, timestampQuery };
}

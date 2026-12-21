import { vi } from 'vitest';
import { CORE_DEFAULT_LIMITS } from '../../src/gpu/tiers';

/**
 * A minimal fake `navigator.gpu` for the device-creation contract (src/gpu/device.ts):
 * it records every `requestAdapter` / `requestDevice` call and, like a real
 * browser, REJECTS a device request that asks for a feature the adapter lacks,
 * a limit it does not know, or a limit above what it supports. A request the
 * code under test gets wrong therefore fails the test instead of passing
 * silently. It does not simulate shaders, buffers or queues: shader and runtime
 * validation stay with the browser acceptance (`npm run check:gpu`).
 */

/** A desktop-class core adapter: limits above the core minimum, every optional feature. */
export const DESKTOP_LIMITS: Readonly<Record<string, number>> = {
  ...CORE_DEFAULT_LIMITS,
  maxStorageBufferBindingSize: 2_147_483_647,
  maxBufferSize: 4_294_967_296,
  maxComputeInvocationsPerWorkgroup: 1024,
  maxComputeWorkgroupSizeX: 1024,
  maxComputeWorkgroupStorageSize: 32_768,
  maxTextureDimension2D: 16_384,
  maxTextureDimension3D: 2048,
};

export interface FakeAdapterOptions {
  limits?: Readonly<Record<string, number>>;
  features?: readonly string[];
  info?: Partial<GPUAdapterInfo>;
  /** Make `requestDevice` fail with this error (after the usual validation). */
  deviceError?: Error;
}

export interface DeviceRequest {
  label?: string | undefined;
  requiredLimits: Record<string, number>;
  requiredFeatures: string[];
}

export class FakeDevice {
  constructor(readonly request: DeviceRequest) {}
}

export class FakeAdapter {
  readonly limits: Record<string, number>;
  readonly features: Set<string>;
  readonly info: Partial<GPUAdapterInfo>;
  readonly deviceRequests: DeviceRequest[] = [];
  readonly requestDevice: (d?: GPUDeviceDescriptor) => Promise<FakeDevice>;

  constructor(readonly opts: FakeAdapterOptions = {}) {
    this.limits = { ...(opts.limits ?? DESKTOP_LIMITS) };
    this.features = new Set(opts.features ?? ['timestamp-query', 'shader-f16', 'core-features-and-limits']);
    this.info = { vendor: 'fake', architecture: 'test', description: 'fake adapter', isFallbackAdapter: false, ...opts.info };
    this.requestDevice = vi.fn(async (d: GPUDeviceDescriptor = {}) => {
      const request: DeviceRequest = {
        label: d.label,
        requiredLimits: { ...(d.requiredLimits as Record<string, number> | undefined) },
        requiredFeatures: [...(d.requiredFeatures ?? [])] as string[],
      };
      this.deviceRequests.push(request);
      for (const f of request.requiredFeatures) {
        if (!this.features.has(f)) throw new TypeError(`requestDevice: required feature "${f}" is not supported by the adapter`);
      }
      for (const [name, value] of Object.entries(request.requiredLimits)) {
        const supported = this.limits[name];
        if (supported === undefined) throw new TypeError(`requestDevice: unknown required limit "${name}"`);
        if (value > supported) {
          throw new TypeError(`requestDevice: required limit ${name}=${value} exceeds the adapter's ${supported}`);
        }
      }
      if (this.opts.deviceError) throw this.opts.deviceError;
      return new FakeDevice(request);
    });
  }
}

export interface FakeGpuOptions {
  /** Adapter returned for a request without `featureLevel` (null: none). */
  core?: FakeAdapter | null;
  /** Adapter returned for `featureLevel: 'compatibility'` (null: none). */
  compat?: FakeAdapter | null;
}

export class FakeGpu {
  readonly adapterRequests: GPURequestAdapterOptions[] = [];
  readonly core: FakeAdapter | null;
  readonly compat: FakeAdapter | null;

  constructor({ core = new FakeAdapter(), compat = null }: FakeGpuOptions = {}) {
    this.core = core;
    this.compat = compat;
  }

  readonly requestAdapter = async (options: GPURequestAdapterOptions = {}): Promise<FakeAdapter | null> => {
    this.adapterRequests.push({ ...options });
    return options.featureLevel === 'compatibility' ? this.compat : this.core;
  };
}

/** Install `gpu` as `navigator.gpu` (undefined: a browser without WebGPU); `mobile` feeds the UA client hint. */
export function installNavigator(gpu: FakeGpu | undefined, mobile = false): void {
  vi.stubGlobal('navigator', { gpu, userAgentData: { mobile } });
}

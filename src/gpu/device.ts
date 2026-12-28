import {
  GPU_PROFILES, GpuLimitError, applyProfile, chooseTier, requestableLimits, unmetLimit,
  type AdapterCaps, type FeatureLevel, type GpuProfile, type NumericLimit, type Tier, type TierNeeds,
} from './tiers';

export { GpuLimitError, type NumericLimit };

/**
 * Adapter + device setup with explicit limits, chosen per quality tier.
 *
 * Shared by both apps (see `GpuApp`, which calls it again after a device
 * loss). The shaders are written against specific limits (e.g. `droplets.wgsl`
 * `update` binds 8 storage buffers); each app states what each of its quality
 * tiers needs (src/gpu/tiers.ts), we read `adapter.limits`, pick the best tier
 * that fits and request exactly what that tier uses, so a device never
 * silently runs on defaults that a later shader exceeds. Only when even the
 * lowest tier does not fit does it fail, naming the limit.
 *
 * A core adapter is preferred. Where the browser offers none (an OpenGL ES or
 * D3D11 class GPU) and the page allows it, a `featureLevel: 'compatibility'`
 * adapter is tried: the slice's shaders validate in compatibility mode, given
 * enough storage buffers in the vertex and fragment stages (src/sim/tiers.ts).
 */

export interface GpuContext {
  adapter: GPUAdapter;
  device: GPUDevice;
  /** True when the device was created with `timestamp-query`. */
  timestampQuery: boolean;
  /** True when the device was created with `shader-f16` (the f16 storage path). */
  shaderF16?: boolean;
  /** 'compatibility' when the device lacks `core-features-and-limits`. */
  featureLevel?: FeatureLevel;
}

/** A device requested for a quality tier. */
export interface TieredGpuContext extends GpuContext {
  tier: Tier;
  /** Why a better tier was not taken. */
  tierNotes: string[];
  /** What the chooser saw (after any emulated profile). */
  caps: AdapterCaps;
}

export interface TierRequest {
  /** Limits each tier needs (a lower tier never needs more). */
  needs: (tier: Tier, caps: AdapterCaps) => TierNeeds;
  /**
   * Best tier to consider for this adapter, and whether to lower it by the
   * adapter class (src/gpu/tiers.ts `tierCeiling`). Called once the adapter
   * is known (a benchmark is remembered per adapter).
   */
  start: (caps: AdapterCaps) => { tier: Tier; heuristics: boolean };
  /** Try a compatibility-mode adapter when there is no core one. */
  compat: boolean;
  /** Ask for `shader-f16` when the adapter has it. */
  f16: boolean;
  /** Features to ask for when the adapter has them; the page works without. */
  optional?: readonly GPUFeatureName[];
  /** An emulated adapter (`?gpu=`), or null. */
  profile: GpuProfile | null;
}

const NO_WEBGPU =
  'This browser does not expose WebGPU (navigator.gpu is missing). ' +
  'Use a recent Chrome or Edge (desktop or Android), Safari 26+, or Firefox 141+ on Windows, ' +
  'or enable WebGPU in your browser.';

/** Every limit name the chooser reads, in addition to the ones apps request. */
const CAPS_LIMITS: readonly string[] = [
  'maxStorageBuffersPerShaderStage', 'maxStorageBuffersInVertexStage', 'maxStorageBuffersInFragmentStage',
  'maxStorageBufferBindingSize', 'maxBufferSize', 'maxUniformBuffersPerShaderStage', 'maxBindingsPerBindGroup',
  'maxComputeWorkgroupsPerDimension', 'maxComputeInvocationsPerWorkgroup', 'maxComputeWorkgroupSizeX',
  'maxComputeWorkgroupStorageSize', 'maxTextureDimension2D', 'maxTextureDimension3D',
];

/** A phone or tablet: the UA client hint where there is one, else a coarse primary pointer without a fine one. */
function isMobileDevice(): boolean {
  const hint = (navigator as Navigator & { userAgentData?: { mobile?: boolean } }).userAgentData?.mobile;
  if (typeof hint === 'boolean') return hint;
  if (typeof matchMedia !== 'function') return false;
  return matchMedia('(pointer: coarse)').matches && !matchMedia('(any-pointer: fine)').matches;
}

/** The adapter's limits and features as the tier chooser sees them. */
export function adapterCaps(adapter: GPUAdapter, featureLevel: FeatureLevel): AdapterCaps {
  const limits: Record<string, number> = {};
  const source = adapter.limits as unknown as Record<string, unknown>;
  for (const name of CAPS_LIMITS) {
    const v = source[name];
    if (typeof v === 'number') limits[name] = v;
  }
  const info = adapter.info as GPUAdapterInfo | undefined;
  const legacyFallback = (adapter as GPUAdapter & { isFallbackAdapter?: boolean }).isFallbackAdapter;
  return {
    featureLevel,
    limits,
    features: new Set([...adapter.features]),
    fallback: Boolean(info?.isFallbackAdapter ?? legacyFallback),
    mobile: isMobileDevice(),
    label: [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' ') || 'unknown adapter',
  };
}

/**
 * A core adapter, else (when `compat`) a compatibility-mode one. An emulated
 * compatibility profile asks for a compatibility adapter directly.
 */
export async function requestAdapter(
  compat: boolean,
  profile: GpuProfile | null,
): Promise<{ adapter: GPUAdapter; featureLevel: FeatureLevel }> {
  if (!navigator.gpu) throw new Error(NO_WEBGPU);
  if (profile?.featureLevel === 'compatibility' && !compat) {
    throw new Error('This page needs a core WebGPU adapter; the emulated adapter offers only compatibility mode.');
  }
  const powerPreference: GPUPowerPreference = 'high-performance';
  if (profile?.featureLevel !== 'compatibility') {
    const core = await navigator.gpu.requestAdapter({ powerPreference });
    if (core) return { adapter: core, featureLevel: 'core' };
    if (!compat) throw new Error('No WebGPU adapter available on this machine.');
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference, featureLevel: 'compatibility' });
  if (!adapter) throw new Error('No WebGPU adapter available on this machine (core or compatibility mode).');
  // A real compatibility adapter that can do core anyway: ask for core, unless emulating compat.
  const core = profile?.featureLevel !== 'compatibility' && adapter.features.has('core-features-and-limits');
  return { adapter, featureLevel: core ? 'core' : 'compatibility' };
}

/** `?gpu=<name>` → an emulated profile (unknown names are reported and ignored). */
export function profileFromName(name: string | null): GpuProfile | null {
  if (!name) return null;
  const p = GPU_PROFILES[name];
  if (!p) console.warn(`[wind_manager] unknown ?gpu profile "${name}"; known: ${Object.keys(GPU_PROFILES).join(', ')}`);
  return p ?? null;
}

/**
 * Request an adapter and a device for the best tier `req` allows (see
 * src/gpu/tiers.ts `chooseTier`), with exactly the limits that tier needs.
 */
export async function requestTieredDevice(req: TierRequest): Promise<TieredGpuContext> {
  const { adapter, featureLevel } = await requestAdapter(req.compat, req.profile);
  const caps = applyProfile(adapterCaps(adapter, featureLevel), req.profile);
  const start = req.start(caps);
  const choice = chooseTier((t) => req.needs(t, caps), caps, { start: start.tier, heuristics: start.heuristics });

  const requiredFeatures: GPUFeatureName[] = [];
  const timestampQuery = caps.features.has('timestamp-query');
  if (timestampQuery) requiredFeatures.push('timestamp-query');
  const shaderF16 = req.f16 && caps.features.has('shader-f16');
  if (shaderF16) requiredFeatures.push('shader-f16');
  requiredFeatures.push(...(req.optional ?? []).filter((f) => caps.features.has(f)));
  // A compatibility adapter that can do core gets a core device unless a compat profile is emulated.
  if (featureLevel === 'core' && adapter.features.has('core-features-and-limits')) {
    requiredFeatures.push('core-features-and-limits');
  }

  const device = await adapter.requestDevice({
    label: 'wind_manager',
    requiredLimits: choice.limits,
    requiredFeatures,
  });
  return {
    adapter, device, timestampQuery, shaderF16,
    featureLevel: caps.featureLevel,
    tier: choice.tier, tierNotes: choice.notes, caps,
  };
}

/**
 * Request an adapter and a device with exactly `want`, failing with
 * {@link GpuLimitError} on the first limit the adapter cannot meet (one tier,
 * no compatibility fallback). `check` runs against the adapter's limits
 * before the device is created.
 */
export async function requestGpuDeviceWithLimits(
  want: TierNeeds,
  check?: (adapterLimits: GPUSupportedLimits) => void,
): Promise<GpuContext> {
  const { adapter } = await requestAdapter(false, null);
  check?.(adapter.limits);
  const caps = adapterCaps(adapter, 'core');
  const unmet = unmetLimit(want, caps);
  if (unmet) throw new GpuLimitError(unmet.limit, unmet.required, unmet.available);
  const timestampQuery = caps.features.has('timestamp-query');
  const device = await adapter.requestDevice({
    label: 'wind_manager',
    requiredLimits: requestableLimits(want, caps),
    requiredFeatures: timestampQuery ? ['timestamp-query'] : [],
  });
  return { adapter, device, timestampQuery, featureLevel: 'core' };
}

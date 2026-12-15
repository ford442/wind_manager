/**
 * Quality tiers: what each app asks of the GPU, and how a tier is chosen.
 *
 * Both apps describe three tiers (`high`, `medium`, `low`) by what they build
 * (grid, droplet pool, renderer quality; src/sim/tiers.ts,
 * src/volume/tiers.ts) and by the device limits that build needs. A device is
 * then requested for the best tier that
 *
 *   1. fits the adapter's limits (a hard requirement: nothing else is tried
 *      when the low tier does not fit; the error names the limit),
 *   2. is not above the adapter class's ceiling (software or compatibility
 *      adapter: low; a phone or an adapter offering only WebGPU's guaranteed
 *      compute limits: medium), and
 *   3. survives a short benchmark at startup (src/gpu/app.ts): a few frames
 *      timed with `timestamp-query` (wall clock without it); a frame over the
 *      budget steps down one tier, rebuilt on the same device.
 *
 * `?tier=high|medium|low` (or the page's tier menu, kept in localStorage)
 * starts from that tier instead and skips the ceiling and the benchmark; the
 * limits still apply. `?gpu=<profile>` emulates a smaller adapter for tests
 * (GPU_PROFILES): the chooser sees the profile's limits and features, and the
 * device is requested with only what the chosen tier needs, so validation
 * runs against those limits for real.
 *
 * No DOM or GPU calls here: the unit tests load this file directly.
 */

export const TIERS = ['high', 'medium', 'low'] as const;
export type Tier = (typeof TIERS)[number];

export function isTier(x: unknown): x is Tier {
  return typeof x === 'string' && (TIERS as readonly string[]).includes(x);
}

/** The next tier down, or null at `low`. */
export function lowerTier(t: Tier): Tier | null {
  return TIERS[TIERS.indexOf(t) + 1] ?? null;
}

/** The worse (lower) of two tiers. */
export function minTier(a: Tier, b: Tier): Tier {
  return TIERS.indexOf(a) >= TIERS.indexOf(b) ? a : b;
}

export const TIER_LABEL: Readonly<Record<Tier, string>> = { high: 'High', medium: 'Medium', low: 'Low' };

/** Device limits an app requests by name. */
export type NumericLimit =
  | 'maxStorageBuffersPerShaderStage'
  | 'maxStorageBuffersInVertexStage'
  | 'maxStorageBuffersInFragmentStage'
  | 'maxStorageBufferBindingSize'
  | 'maxBufferSize'
  | 'maxUniformBuffersPerShaderStage'
  | 'maxBindingsPerBindGroup'
  | 'maxComputeWorkgroupsPerDimension'
  | 'maxComputeInvocationsPerWorkgroup'
  | 'maxComputeWorkgroupSizeX';

export type TierNeeds = Partial<Record<NumericLimit, number>>;

/** Thrown when the adapter cannot satisfy a limit the shaders depend on (at the lowest tier). */
export class GpuLimitError extends Error {
  constructor(
    readonly limit: string,
    readonly required: number,
    readonly available: number,
    detail = '',
  ) {
    super(
      `GPU adapter does not meet required limit ${limit}: needs ${required}, adapter supports ${available}.${detail}`,
    );
    this.name = 'GpuLimitError';
  }
}

export type FeatureLevel = 'core' | 'compatibility';

/** What the chooser knows about an adapter (its own values, or an emulated profile's). */
export interface AdapterCaps {
  featureLevel: FeatureLevel;
  /** Supported limits by name; a name the browser does not know is absent. */
  limits: Readonly<Record<string, number>>;
  features: ReadonlySet<string>;
  /** A software (CPU) adapter: `GPUAdapterInfo.isFallbackAdapter`. */
  fallback: boolean;
  /** The page runs on a phone or tablet (UA client hint or a coarse primary pointer). */
  mobile: boolean;
  /** `vendor architecture` for the HUD and the remembered benchmark. */
  label: string;
}

/** WebGPU's guaranteed core limits (every core adapter offers at least these). */
export const CORE_DEFAULT_LIMITS: Readonly<Record<NumericLimit, number>> = {
  maxStorageBuffersPerShaderStage: 8,
  maxStorageBuffersInVertexStage: 8,
  maxStorageBuffersInFragmentStage: 8,
  maxStorageBufferBindingSize: 134_217_728,
  maxBufferSize: 268_435_456,
  maxUniformBuffersPerShaderStage: 12,
  maxBindingsPerBindGroup: 1000,
  maxComputeWorkgroupsPerDimension: 65_535,
  maxComputeInvocationsPerWorkgroup: 256,
  maxComputeWorkgroupSizeX: 256,
};

/** The defaults of compatibility mode (an OpenGL ES 3.1 / D3D11 class adapter at its minimum). */
export const COMPAT_DEFAULT_LIMITS: Readonly<Record<NumericLimit, number>> = {
  ...CORE_DEFAULT_LIMITS,
  maxStorageBuffersInVertexStage: 0,
  maxStorageBuffersInFragmentStage: 4,
  maxUniformBuffersPerShaderStage: 11,
  maxComputeInvocationsPerWorkgroup: 128,
  maxComputeWorkgroupSizeX: 128,
};

/** An emulated adapter for `?gpu=<name>`: limits are clamped to it, features filtered. */
export interface GpuProfile {
  label: string;
  /** Request a compatibility-mode adapter (and device). */
  featureLevel?: FeatureLevel;
  limits?: Partial<Record<NumericLimit, number>>;
  /** Features to hide from the app. */
  dropFeatures?: readonly string[];
  mobile?: boolean;
  fallback?: boolean;
}

export const GPU_PROFILES: Readonly<Record<string, GpuProfile>> = {
  /** Exactly WebGPU's guaranteed core limits: what any core adapter offers. */
  baseline: { label: 'WebGPU core minimum limits', limits: CORE_DEFAULT_LIMITS },
  /** A phone: core minimum limits, a coarse pointer, no timestamp queries or f16. */
  mobile: {
    label: 'phone (core minimum limits, no timestamp-query or shader-f16)',
    limits: CORE_DEFAULT_LIMITS,
    dropFeatures: ['timestamp-query', 'shader-f16'],
    mobile: true,
  },
  /** A compatibility-mode device with the adapter's own limits. */
  compat: { label: 'compatibility mode', featureLevel: 'compatibility' },
  /** Compatibility mode at its default limits (no storage buffers in the vertex stage). */
  'compat-min': { label: 'compatibility mode, default limits', featureLevel: 'compatibility', limits: COMPAT_DEFAULT_LIMITS },
  /** A software adapter. */
  software: { label: 'software adapter', fallback: true },
};

/** Apply an emulated profile to real adapter caps: limits clamped, features filtered, device class replaced. */
export function applyProfile(caps: AdapterCaps, profile: GpuProfile | null): AdapterCaps {
  if (!profile) return caps;
  const limits: Record<string, number> = { ...caps.limits };
  for (const [name, value] of Object.entries(profile.limits ?? {})) {
    if (value === undefined) continue;
    limits[name] = Math.min(limits[name] ?? value, value);
  }
  const drop = new Set(profile.dropFeatures ?? []);
  return {
    ...caps,
    featureLevel: profile.featureLevel ?? caps.featureLevel,
    limits,
    features: new Set([...caps.features].filter((f) => !drop.has(f))),
    // The emulated device's class replaces the real one (a test on a software
    // adapter emulating a phone must see a phone).
    fallback: Boolean(profile.fallback),
    mobile: Boolean(profile.mobile),
    label: `${caps.label} as "${profile.label}"`,
  };
}

export interface UnmetLimit {
  limit: NumericLimit;
  required: number;
  available: number;
}

/**
 * The first limit in `want` the adapter does not offer, or null. A limit the
 * browser does not report (an older browser without the per-stage storage
 * limits) is taken as met: there the combined per-stage limit applies.
 */
export function unmetLimit(want: TierNeeds, caps: AdapterCaps): UnmetLimit | null {
  for (const [name, required] of Object.entries(want) as [NumericLimit, number | undefined][]) {
    if (required === undefined) continue;
    const available = caps.limits[name];
    if (available === undefined) continue;
    if (available < required) return { limit: name, required, available };
  }
  return null;
}

/** The limits to pass to `requestDevice`: `want`, without names the adapter does not report. */
export function requestableLimits(want: TierNeeds, caps: AdapterCaps): Record<string, number> {
  const out: Record<string, number> = {};
  for (const [name, value] of Object.entries(want)) {
    if (value !== undefined && caps.limits[name] !== undefined) out[name] = value;
  }
  return out;
}

/**
 * The best tier the adapter class suggests before anything is measured, and
 * why; null when nothing argues against `high`.
 *
 * Browsers bucket the limits they report, so these are coarse signals: an
 * adapter that offers no more than WebGPU's guaranteed compute limits
 * (256 invocations per workgroup, 128 MiB storage bindings) is a phone or a
 * low-power integrated GPU in practice.
 */
export function tierCeiling(caps: AdapterCaps): { tier: Tier; why: string } | null {
  if (caps.fallback) return { tier: 'low', why: 'software adapter' };
  if (caps.featureLevel === 'compatibility') return { tier: 'low', why: 'compatibility-mode adapter' };
  if (caps.mobile) return { tier: 'medium', why: 'phone or tablet' };
  const inv = caps.limits.maxComputeInvocationsPerWorkgroup ?? Infinity;
  const bind = caps.limits.maxStorageBufferBindingSize ?? Infinity;
  if (inv <= CORE_DEFAULT_LIMITS.maxComputeInvocationsPerWorkgroup &&
      bind <= CORE_DEFAULT_LIMITS.maxStorageBufferBindingSize) {
    return { tier: 'medium', why: 'adapter offers only the minimum compute limits' };
  }
  return null;
}

export interface TierChoice {
  tier: Tier;
  /** Limits requested for this tier (only names the adapter reports). */
  limits: Record<string, number>;
  /** Why a better tier was not taken, for the HUD and the console. */
  notes: string[];
}

export interface ChooseTierOptions {
  /** Start no higher than this tier (user choice, a remembered benchmark or a ceiling). */
  start?: Tier;
  /** Apply `tierCeiling` (off for a user's explicit tier and for the deterministic harness). */
  heuristics?: boolean;
}

/**
 * The best tier whose needs fit the adapter, starting from `start` (default
 * `high`, lowered by `tierCeiling` when `heuristics`). Throws
 * {@link GpuLimitError} naming the first unmet limit when even `low` does not fit.
 */
export function chooseTier(
  needs: (tier: Tier) => TierNeeds,
  caps: AdapterCaps,
  { start = 'high', heuristics = true }: ChooseTierOptions = {},
): TierChoice {
  const notes: string[] = [];
  let first = start;
  if (heuristics) {
    const ceiling = tierCeiling(caps);
    if (ceiling && minTier(first, ceiling.tier) !== first) {
      first = ceiling.tier;
      notes.push(`starting at ${first}: ${ceiling.why}`);
    }
  }
  let last: UnmetLimit | null = null;
  for (let t: Tier | null = first; t; t = lowerTier(t)) {
    const want = needs(t);
    const unmet = unmetLimit(want, caps);
    if (!unmet) return { tier: t, limits: requestableLimits(want, caps), notes };
    notes.push(`not ${t}: ${unmet.limit} needs ${unmet.required}, adapter offers ${unmet.available}`);
    last = unmet;
  }
  const u = last!;
  const hint = caps.featureLevel === 'compatibility'
    ? ' This is a compatibility-mode adapter (OpenGL ES / D3D11 class); a browser with core WebGPU on this machine may work.'
    : '';
  throw new GpuLimitError(u.limit, u.required, u.available, hint);
}

/** One benchmark: GPU (or wall-clock) milliseconds per frame. */
export interface BenchmarkResult {
  msPerFrame: number;
  source: 'timestamp' | 'wall';
  frames: number;
}

/**
 * Frame budget of the startup benchmark: GPU time per frame (timestamp
 * queries) or wall-clock time per frame (with submit and readback overhead).
 * Above it the app steps down a tier. Generous on purpose: 45 fps of GPU work
 * is still smooth, and a tier lower costs resolution for good.
 */
export const BENCHMARK_BUDGET_MS: Readonly<Record<BenchmarkResult['source'], number>> = {
  timestamp: 22,
  wall: 30,
};

/** The tier to try after a benchmark at `tier`, or null to keep it. */
export function benchmarkVerdict(tier: Tier, result: BenchmarkResult): Tier | null {
  if (result.msPerFrame <= BENCHMARK_BUDGET_MS[result.source]) return null;
  return lowerTier(tier);
}

/** Median of a non-empty list (robust to one slow frame, e.g. a pipeline warming up). */
export function median(xs: readonly number[]): number {
  if (xs.length === 0) return NaN;
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2;
}

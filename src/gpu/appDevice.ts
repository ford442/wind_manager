import type { GpuAppOptions, TierInfo } from './appTypes';
import { requestGpuDeviceWithLimits, requestTieredDevice, type GpuContext, type TierRequest, type TieredGpuContext } from './device';
import type { Tier } from './tiers';
import { readTierSettings, recalledBenchmark } from './tierSettings';

/** The device for one start or recovery of a {@link GpuApp}, and how its tier was chosen. */
export interface AppDevice {
  gpu: GpuContext;
  /** Benchmark the tier once its resources are built. */
  bench: boolean;
  /** Null without `tiers`. */
  tierInfo: TierInfo | null;
}

export async function requestAppDevice<R>(
  opts: GpuAppOptions<R>,
  run: {
    recovered: boolean;
    harness: boolean;
    /** The tier of the lost device, kept by a recovery. */
    previousTier: Tier | null;
  },
): Promise<AppDevice> {
  const { recovered, harness } = run;
  const t = opts.tiers;
  if (!t) {
    const gpu = await (opts.requestDevice?.(null) ??
      requestGpuDeviceWithLimits(opts.limits?.() ?? {}, opts.checkAdapter));
    return { gpu, bench: false, tierInfo: null };
  }
  const settings = readTierSettings(t.page, location.search, !harness);
  // A recovery keeps the tier it had; a harness stays deterministic (no
  // adapter-class ceiling, no benchmark) unless `?gpu` / `?bench` ask for them.
  const keep = recovered ? run.previousTier : null;
  const plan: { source: TierInfo['source']; bench: boolean } = { source: 'auto', bench: false };
  const req: TierRequest = {
    needs: t.needs,
    compat: t.compat ?? false,
    f16: settings.f16 ?? t.f16 ?? false,
    optional: t.features ?? [],
    profile: settings.profile,
    start: (caps) => {
      if (keep) {
        plan.source = 'recovered';
        return { tier: keep, heuristics: false };
      }
      if (settings.chosen) {
        plan.source = 'chosen';
        return { tier: settings.chosen, heuristics: false };
      }
      const recalled = harness || settings.bench === true ? null : recalledBenchmark(t.page, caps.label);
      if (recalled) {
        plan.source = 'remembered';
        return { tier: recalled, heuristics: false };
      }
      plan.bench = settings.bench ?? !harness;
      return { tier: 'high', heuristics: !harness || settings.profile !== null };
    },
  };
  const gpu = await (opts.requestDevice?.(req) ?? requestTieredDevice(req));
  const tiered = gpu as Partial<TieredGpuContext>;
  const tierInfo: TierInfo = {
    tier: tiered.tier ?? 'high',
    source: plan.source,
    notes: tiered.tierNotes ?? [],
    benchmarks: [],
    adapter: tiered.caps?.label ?? '',
    featureLevel: gpu.featureLevel ?? 'core',
    profile: settings.profile ? settings.profileName : null,
    shaderF16: Boolean(gpu.shaderF16),
  };
  if (tierInfo.notes.length) console.warn(`[${opts.label}] quality tier ${tierInfo.tier}: ${tierInfo.notes.join('; ')}`);
  return { gpu, bench: plan.bench, tierInfo };
}

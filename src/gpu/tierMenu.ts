import type { TierInfo } from './app';
import { TIERS, TIER_LABEL, isTier, type Tier } from './tiers';
import { readTierSettings } from './tierSettings';

/** One line for the HUD: tier, how it was chosen, the deciding benchmark. */
export function describeTier(info: TierInfo | null): string {
  if (!info) return '—';
  const how = info.source === 'chosen' ? 'chosen' : info.source === 'remembered' ? 'remembered for this GPU' :
    info.source === 'recovered' ? 'kept after device loss' : 'auto';
  const last = info.benchmarks[info.benchmarks.length - 1];
  const bench = last ? ` · ${last.result.msPerFrame.toFixed(1)} ms/frame` : '';
  const mode = info.featureLevel === 'compatibility' ? ' · compatibility mode' : '';
  const f16 = info.shaderF16 ? ' · f16' : '';
  return `${TIER_LABEL[info.tier]} (${how}${bench})${mode}${f16}`;
}

/** Everything known about the choice, for a tooltip and the console. */
export function tierDetails(info: TierInfo | null): string {
  if (!info) return '';
  const lines = [
    `Adapter: ${info.adapter || 'unknown'}${info.profile ? ` (emulating ?gpu=${info.profile})` : ''}`,
    `Feature level: ${info.featureLevel}${info.shaderF16 ? ', shader-f16' : ''}`,
    ...info.benchmarks.map((b) => `Benchmark at ${b.tier}: ${b.result.msPerFrame.toFixed(1)} ms/frame (${b.result.source}, ${b.result.frames} frames)`),
    ...info.notes,
  ];
  return lines.join('\n');
}

/**
 * The page's "Quality tier" menu: Auto, High, Medium, Low. Shows the current
 * choice (Auto unless one was chosen), and switches through `setTier`, which
 * restarts on a new device. `status` shows `describeTier`.
 */
export function bindTierMenu(
  select: HTMLSelectElement,
  status: HTMLElement,
  app: { setTier: (t: Tier | 'auto') => Promise<void>; tierInfo: TierInfo | null },
  page: string,
): () => void {
  if (select.options.length === 0) {
    select.add(new Option('Auto', 'auto'));
    for (const t of TIERS) select.add(new Option(TIER_LABEL[t], t));
  }
  select.addEventListener('change', () => {
    const v = select.value;
    void app.setTier(isTier(v) ? v : 'auto');
  });
  return () => {
    const chosen = readTierSettings(page, location.search).chosen;
    select.value = chosen ?? 'auto';
    status.textContent = describeTier(app.tierInfo);
    status.title = tierDetails(app.tierInfo);
  };
}

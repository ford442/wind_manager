import { isTier, type GpuProfile, type Tier } from './tiers';
import { profileFromName } from './device';
import { RENDER_SCALES } from './renderScale';

/**
 * Where a page's quality tier comes from, besides the adapter:
 *
 * - `?tier=high|medium|low` or the tier menu (stored per page in
 *   localStorage): start from that tier, no ceiling, no benchmark;
 * - a benchmark remembered for this adapter: start there, no new benchmark;
 * - `?gpu=<profile>`: emulate a smaller adapter (src/gpu/tiers.ts GPU_PROFILES);
 * - `?bench=1|0`: force the startup benchmark on (also in `?harness` pages,
 *   which otherwise skip it to stay deterministic) or off;
 * - `?f16=1|0`: ask for `shader-f16` (f16 storage on the coarse multigrid
 *   levels, src/solver/variant.ts) when the adapter has it, or don't.
 *
 * Storage may be unavailable (private windows, sandboxed frames): then nothing
 * is remembered and the page still starts.
 */

export interface TierSettings {
  /** A tier the user chose (URL first, then the menu); null = automatic. */
  chosen: Tier | null;
  profile: GpuProfile | null;
  profileName: string | null;
  /** `?bench=1` → true, `?bench=0` → false, absent → null (page default). */
  bench: boolean | null;
  /** `?f16=1` → true, `?f16=0` → false, absent → null (page default). */
  f16: boolean | null;
}

const storageKey = (page: string, what: string) => `wind_manager.${page}.${what}`;

function storage(): Storage | null {
  try {
    return typeof localStorage === 'undefined' ? null : localStorage;
  } catch {
    return null;
  }
}

/** The page's settings; `useStorage` false (harness pages) reads the URL only. */
export function readTierSettings(page: string, search: string, useStorage = true): TierSettings {
  const q = new URLSearchParams(search);
  const fromUrl = q.get('tier');
  let chosen: Tier | null = isTier(fromUrl) ? fromUrl : null;
  if (!chosen && fromUrl !== 'auto' && useStorage) {
    try {
      const saved = storage()?.getItem(storageKey(page, 'tier'));
      if (isTier(saved)) chosen = saved;
    } catch { /* unavailable */ }
  }
  const profileName = q.get('gpu');
  const bench = q.get('bench');
  const f16 = q.get('f16');
  const flag = (v: string | null) => (v === null ? null : v !== '0' && v !== 'false');
  return {
    chosen,
    profile: profileFromName(profileName),
    profileName,
    bench: flag(bench),
    f16: flag(f16),
  };
}

/** The tier menu's choice ('auto' clears it and the remembered benchmark). */
export function saveTierChoice(page: string, choice: Tier | 'auto'): void {
  try {
    const s = storage();
    if (!s) return;
    if (choice === 'auto') {
      s.removeItem(storageKey(page, 'tier'));
      s.removeItem(storageKey(page, 'bench'));
    } else {
      s.setItem(storageKey(page, 'tier'), choice);
    }
  } catch { /* unavailable */ }
}

/**
 * What the startup benchmark measures. Raise it when that changes: results of
 * another version are ignored, and the benchmark runs again.
 * 1 (not stored): from t = 0, with hardly any drops. 2: with as many as a run holds.
 */
const BENCHMARK_VERSION = 2;

/** The tier a previous benchmark settled on for this adapter, or null. */
export function recalledBenchmark(page: string, adapter: string): Tier | null {
  try {
    const raw = storage()?.getItem(storageKey(page, 'bench'));
    if (!raw) return null;
    const v = JSON.parse(raw) as { version?: unknown; adapter?: unknown; tier?: unknown };
    return v.version === BENCHMARK_VERSION && v.adapter === adapter && isTier(v.tier) ? v.tier : null;
  } catch {
    return null;
  }
}

export function rememberBenchmark(page: string, adapter: string, tier: Tier): void {
  try {
    storage()?.setItem(storageKey(page, 'bench'), JSON.stringify({ version: BENCHMARK_VERSION, adapter, tier }));
  } catch { /* unavailable */ }
}

/** The panel's render scale: 'auto' (src/gpu/renderScale.ts), or fixed. */
export type ScaleChoice = 'auto' | number;

export function parseScaleChoice(raw: unknown): ScaleChoice {
  const v = Number(raw);
  return RENDER_SCALES.some((s) => s === v) ? v : 'auto';
}

export function readScaleChoice(page: string): ScaleChoice {
  try {
    return parseScaleChoice(storage()?.getItem(storageKey(page, 'scale')));
  } catch {
    return 'auto';
  }
}

export function saveScaleChoice(page: string, choice: ScaleChoice): void {
  try {
    storage()?.setItem(storageKey(page, 'scale'), String(choice));
  } catch { /* unavailable */ }
}

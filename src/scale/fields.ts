/**
 * The overlay fields and their colour-scale ranges: what each colour means,
 * the fixed limits (today's default view), typed limits and the automatic
 * range. Both apps feed the limits resolved here into their shader uniforms
 * and their legends, so the two cannot disagree.
 *
 * Pure: no DOM, no GPU.
 */

import { PHYS } from '../physics/constants';
import type { RampKind } from './palette';

export const SCALE_FIELD_IDS = ['speed', 'temp', 'humidity', 'tvirt', 'vorticity', 'pressure'] as const;
export type ScaleFieldId = (typeof SCALE_FIELD_IDS)[number];
export const isScaleField = (v: string): v is ScaleFieldId => (SCALE_FIELD_IDS as readonly string[]).includes(v);

export interface ScaleFieldSpec {
  id: ScaleFieldId;
  /** "Wind speed", for the control and the legend title. */
  label: string;
  unit: string;
  /** The `pal_*` ramp that draws it. */
  ramp: RampKind;
  /** Zero at the middle of the ramp; typed and automatic limits straddle it. */
  diverging: boolean;
  /** The fixed range (the default). */
  fixed: readonly [number, number];
  /** What typed limits may reach. */
  bounds: readonly [number, number];
  /** Values that cannot occur below / above: their end needs no "≤" / "≥". */
  floor?: number;
  ceiling?: number;
  /** Narrowest automatic range (diverging: each side's reach). */
  autoFloor: number;
  /** Step of the limit inputs. */
  step: number;
  /** What the ends of the ramp mean, for screen readers. */
  meaning: (cvd: boolean) => string;
}

const warmName = (cvd: boolean) => (cvd ? 'yellow' : 'orange');

export const SCALE_FIELDS: Readonly<Record<ScaleFieldId, ScaleFieldSpec>> = {
  speed: {
    id: 'speed', label: 'Wind speed', unit: 'm/s', ramp: 'speed', diverging: false,
    fixed: [0, 3], bounds: [0, 100], floor: 0, autoFloor: 0.1, step: 0.1,
    meaning: () => 'dark is calm, pale is fast',
  },
  temp: {
    id: 'temp', label: 'Temperature − ambient', unit: 'K', ramp: 'temp', diverging: true,
    fixed: [-3, 3], bounds: [-80, 80], autoFloor: 0.2, step: 0.1,
    meaning: (cvd) => `blue is colder than ambient, ${warmName(cvd)} is warmer`,
  },
  humidity: {
    id: 'humidity', label: 'Relative humidity', unit: '%', ramp: 'rh', diverging: false,
    fixed: [0, 100], bounds: [0, 100], floor: 0, ceiling: 100, autoFloor: 1, step: 1,
    meaning: (cvd) => (cvd ? 'dark blue is dry, yellow is saturated' : 'dark is dry, pale blue is saturated'),
  },
  tvirt: {
    id: 'tvirt', label: 'Virtual temperature − ambient', unit: 'K', ramp: 'temp', diverging: true,
    fixed: [-3, 3], bounds: [-80, 80], autoFloor: 0.2, step: 0.1,
    meaning: (cvd) => `blue is denser than ambient air (sinks), ${warmName(cvd)} is lighter (rises)`,
  },
  vorticity: {
    id: 'vorticity', label: 'Vorticity', unit: 's⁻¹', ramp: 'temp', diverging: true,
    fixed: [-10, 10], bounds: [-1000, 1000], autoFloor: 0.5, step: 0.5,
    meaning: (cvd) => `blue turns clockwise, ${warmName(cvd)} anticlockwise, as drawn`,
  },
  pressure: {
    id: 'pressure', label: 'Pressure − ambient', unit: 'Pa', ramp: 'temp', diverging: true,
    fixed: [-10, 10], bounds: [-1000, 1000], autoFloor: 0.1, step: 0.5,
    meaning: (cvd) => `blue is below ambient pressure, ${warmName(cvd)} above`,
  },
};

/** The slice's overlay buttons (`Params.overlay`): the field each mode draws; 0 none and 4 ground moisture have no scale. */
const SLICE_OVERLAY_FIELDS: Readonly<Record<number, ScaleFieldId>> = {
  1: 'speed', 2: 'temp', 3: 'humidity', 5: 'tvirt', 6: 'vorticity', 7: 'pressure',
};
export const sliceOverlayField = (mode: number): ScaleFieldId | null => SLICE_OVERLAY_FIELDS[mode] ?? null;

/** Display units per unit of the shaders' value: RH is a fraction there, a percentage here. */
export const shaderUnit = (id: ScaleFieldId): number => (id === 'humidity' ? 100 : 1);

/**
 * Pa per unit of the solver's pressure buffer: the projection solves for
 * p = dt·P/ρ (v ← v − ∇p), so P = ρ p / dt with the substep dt.
 */
export const pressureScale = (dt: number): number => PHYS.RHO_AIR / dt;

// --- settings ----------------------------------------------------------------

export const RANGE_MODES = ['fixed', 'auto', 'typed'] as const;
export type RangeMode = (typeof RANGE_MODES)[number];
export const isRangeMode = (v: unknown): v is RangeMode => (RANGE_MODES as readonly unknown[]).includes(v);

export interface RangeSetting {
  mode: RangeMode;
  /** The typed limits (kept while another mode is on). */
  lo: number;
  hi: number;
}

/** One setting per field that is not on the default (a missing one: fixed). */
export type ScaleSettings = Partial<Record<ScaleFieldId, RangeSetting>>;

export function rangeSetting(s: ScaleSettings, id: ScaleFieldId): RangeSetting {
  const [lo, hi] = SCALE_FIELDS[id].fixed;
  return s[id] ?? { mode: 'fixed', lo, hi };
}

/** Why `lo` … `hi` cannot be this field's limits, or null. */
export function rangeProblem(spec: ScaleFieldSpec, lo: number, hi: number): string | null {
  const [min, max] = spec.bounds;
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return 'Both limits need a number.';
  if (lo < min || hi > max) return `Limits must be within ${min} … ${max} ${spec.unit}.`;
  if (spec.diverging && !(lo < 0 && hi > 0)) return 'The lower limit must be below zero and the upper above it.';
  if (!(hi - lo >= spec.step / 10)) return 'The upper limit must be above the lower.';
  return null;
}

/**
 * Read untrusted settings (a share link, a file): unknown fields and modes are
 * dropped, bad limits replaced by the field's fixed ones. `note` hears of
 * each change.
 */
export function parseScaleSettings(raw: unknown, note: (msg: string) => void = () => undefined): ScaleSettings {
  const out: ScaleSettings = {};
  if (raw === undefined) return out;
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    note('Colour-scale settings were invalid; using the fixed ranges');
    return out;
  }
  for (const [id, value] of Object.entries(raw)) {
    if (!isScaleField(id)) continue;
    const spec = SCALE_FIELDS[id];
    const v = (typeof value === 'object' && value !== null ? value : {}) as { mode?: unknown; lo?: unknown; hi?: unknown };
    if (!isRangeMode(v.mode)) {
      note(`${spec.label}: unknown range mode; using the fixed range`);
      continue;
    }
    let lo = typeof v.lo === 'number' ? v.lo : spec.fixed[0];
    let hi = typeof v.hi === 'number' ? v.hi : spec.fixed[1];
    if (rangeProblem(spec, lo, hi)) {
      note(`${spec.label}: invalid limits; using ${spec.fixed[0]} … ${spec.fixed[1]}`);
      [lo, hi] = spec.fixed;
    }
    out[id] = { mode: v.mode, lo, hi };
  }
  return out;
}

/** What a saved state holds: the fields away from the fixed default, or nothing. */
export function savedScales(s: ScaleSettings): ScaleSettings | undefined {
  const out: ScaleSettings = {};
  for (const id of SCALE_FIELD_IDS) {
    const r = s[id];
    if (r && r.mode !== 'fixed') out[id] = { ...r };
  }
  return Object.keys(out).length ? out : undefined;
}

/** Replace `target`'s settings with `next`'s, keeping the object (both A/B scenarios read it). */
export function assignScales(target: ScaleSettings, next: ScaleSettings | undefined): void {
  for (const id of SCALE_FIELD_IDS) delete target[id];
  Object.assign(target, structuredClone(next ?? {}));
}

// --- automatic range ---------------------------------------------------------

export interface Extent {
  min: number;
  max: number;
}

export function unionExtent(a: Extent | null, b: Extent | null): Extent | null {
  if (!a) return b;
  if (!b) return a;
  return { min: Math.min(a.min, b.min), max: Math.max(a.max, b.max) };
}

/** A u32 key of `order_key` in the shaders back to its float. */
function fromOrderKey(key: number): number {
  const bits = key >= 0x80000000 ? key - 0x80000000 : ~key >>> 0;
  return new Float32Array(new Uint32Array([bits]).buffer)[0]!;
}

/**
 * The two words `cs_extent` leaves: [max ~key(v), max key(v)] over the fluid
 * cells. Null when there was none (both still zero).
 */
export function decodeExtent(words: ArrayLike<number>): Extent | null {
  const a = words[0]!;
  const b = words[1]!;
  if (a === 0 && b === 0) return null;
  return { min: fromOrderKey(~a >>> 0), max: fromOrderKey(b) };
}

/** The limits the data asks for, before smoothing. */
export function autoTarget(spec: ScaleFieldSpec, e: Extent): [number, number] {
  const [bmin, bmax] = spec.bounds;
  const clampTo = (v: number) => Math.min(bmax, Math.max(bmin, v));
  if (spec.diverging) {
    // Symmetric: equal departures either way read equally strongly.
    const reach = clampTo(Math.max(Math.abs(e.min), Math.abs(e.max), spec.autoFloor));
    return [-reach, reach];
  }
  let lo = spec.id === 'speed' ? 0 : clampTo(e.min);
  let hi = clampTo(Math.max(e.max, lo + spec.autoFloor));
  if (hi - lo < spec.autoFloor) lo = clampTo(hi - spec.autoFloor);
  if (hi <= lo) hi = lo + spec.autoFloor;
  return [lo, hi];
}

/** Time constants (s) of a limit moving outward (more data to show) and inward. */
const WIDEN_TAU = 0.25;
const NARROW_TAU = 1.5;
/** A limit this close (share of the range) to where it is heading stays put. */
const SETTLED = 0.004;

/**
 * The automatic range of every field: the extents the GPU reports, smoothed in
 * time so the colours and the legend do not flicker. The first extent of a
 * field is taken as it is. `now` is seconds on any monotonic clock.
 */
export class AutoRange {
  private readonly fields = new Map<ScaleFieldId, { target: [number, number]; cur: [number, number]; at: number }>();

  setExtent(id: ScaleFieldId, extent: Extent, now: number): void {
    if (!Number.isFinite(extent.min) || !Number.isFinite(extent.max)) return;
    const target = autoTarget(SCALE_FIELDS[id], extent);
    const s = this.fields.get(id);
    if (!s) this.fields.set(id, { target, cur: [...target], at: now });
    else {
      this.advance(s, now);
      s.target = target;
    }
  }

  /** The current limits, or null before the first extent of the field. */
  range(id: ScaleFieldId, now: number): [number, number] | null {
    const s = this.fields.get(id);
    if (!s) return null;
    this.advance(s, now);
    return [s.cur[0], s.cur[1]];
  }

  clear(): void {
    this.fields.clear();
  }

  private advance(s: { target: [number, number]; cur: [number, number]; at: number }, now: number): void {
    const dt = Math.max(0, now - s.at);
    s.at = now;
    const span = s.target[1] - s.target[0];
    for (const i of [0, 1] as const) {
      const d = s.target[i] - s.cur[i];
      if (Math.abs(d) <= SETTLED * span) continue;
      const widening = i === 0 ? d < 0 : d > 0;
      s.cur[i] += d * (1 - Math.exp(-dt / (widening ? WIDEN_TAU : NARROW_TAU)));
    }
  }
}

export interface ResolvedRange {
  lo: number;
  hi: number;
  mode: RangeMode;
}

/** The limits to draw field `id` with now. Automatic with no data yet: the fixed range. */
export function resolveRange(s: ScaleSettings, id: ScaleFieldId, auto: AutoRange, now: number): ResolvedRange {
  const spec = SCALE_FIELDS[id];
  const setting = rangeSetting(s, id);
  if (setting.mode === 'typed') return { lo: setting.lo, hi: setting.hi, mode: 'typed' };
  const a = setting.mode === 'auto' ? auto.range(id, now) : null;
  const [lo, hi] = a ?? spec.fixed;
  return { lo, hi, mode: setting.mode };
}

// --- ambient markers ---------------------------------------------------------

export interface AmbientMark {
  value: number;
  label: string;
}

export function ambientMark(
  id: ScaleFieldId, p: { tAmb: number; rhAmb: number; windSpeed: number },
): AmbientMark {
  switch (id) {
    case 'speed':
      return p.windSpeed > 0
        ? { value: p.windSpeed, label: `ambient wind ${formatNumber(p.windSpeed, 1)} m/s` }
        : { value: 0, label: 'calm ambient' };
    case 'temp':
      return { value: 0, label: `ambient ${formatNumber(p.tAmb, 1)} °C` };
    case 'humidity':
      return { value: p.rhAmb, label: `ambient ${formatNumber(p.rhAmb, 0)} %` };
    case 'tvirt':
    case 'pressure':
      return { value: 0, label: 'ambient' };
    case 'vorticity':
      return { value: 0, label: 'no rotation' };
  }
}

// --- numbers -----------------------------------------------------------------

/** `v` with `digits` decimals and a true minus sign (no "−0"). */
export function formatNumber(v: number, digits: number): string {
  const s = v.toFixed(digits);
  return /^-0(\.0*)?$/.test(s) ? s.slice(1) : s.replace('-', '−');
}

/** Decimals that tell values `span` apart on a scale. */
export function decimalsFor(span: number): number {
  return Math.min(4, Math.max(0, 1 - Math.floor(Math.log10(Math.max(span, 1e-9) / 4))));
}

/** Round multiples of 1, 2 or 5 inside [lo, hi], at most `max` of them. */
export function niceTicks(lo: number, hi: number, max = 5): number[] {
  const span = hi - lo;
  if (!(span > 0)) return [];
  const raw = span / max;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? 10 * mag;
  const out: number[] = [];
  for (let k = Math.ceil(lo / step - 1e-9); k * step <= hi + step * 1e-9; k++) out.push(k * step === 0 ? 0 : k * step);
  return out;
}

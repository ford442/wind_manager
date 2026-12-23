/**
 * The instruments' GPU record (`out` in src/shaders/instruments.wgsl) and
 * uniform (`InstrumentParams`), and their decoding into numbers with units.
 * The WGSL constants are checked against these by test/instruments/layout.test.ts.
 */

export const MAX_PROBES = 16;
/** Workgroup size of every instruments pass (`IWG`). */
export const INSTRUMENT_WG = 128;

/** Index of each reduced value in the record (`VAL_*`). */
export const VAL = {
  bad: 0,
  minT: 1,
  maxT: 2,
  maxSpeed: 3,
  qExcess: 4,
  tDeficit: 5,
  coldCols: 6,
  depth: 7,
  maxDepth: 8,
  buoy: 9,
  outflow: 10,
  coldFront: 11,
  gustFront: 15,
} as const;
/** Reduced values per record (`NV`). */
export const NV = 19;
export const OUT_EVAP = 20;
export const OUT_PROBE = 32;
export const PROBE_WORDS = 8;
/** Words in `out`. */
export const OUT_WORDS = OUT_PROBE + MAX_PROBES * PROBE_WORDS;
export const OUT_BYTES = OUT_WORDS * 4;
/** `acc_qt`'s fixed-point scale for q (`SCALE_Q` in common.wgsl). */
export const SCALE_Q = 1e10;

/** Sectors of the fronts, in record order. The slice has only −x and +x. */
export const SECTORS = ['-x', '+x', '-z', '+z'] as const;
export type Sector = (typeof SECTORS)[number];

/** `InstrumentParams` byte layout (std140-like uniform rules). */
export const INSTRUMENT_PARAMS = {
  source: 0,
  coldDtv: 16,
  layerH: 20,
  frontSpeed: 24,
  probeCount: 28,
  probes: 32,
  BYTE_LENGTH: 32 + MAX_PROBES * 16,
} as const;

/** Bytes of `partials` for a grid of `cells` cells and `columns` ground columns. */
export function partialsBytes(cells: number, columns: number): number {
  const cg = Math.ceil(cells / INSTRUMENT_WG);
  const colg = Math.ceil(columns / INSTRUMENT_WG);
  return Math.max(16, (2 * cg + NV * cg + NV * colg) * 4);
}

export type ProbeKind = 'anemometer' | 'thermometer' | 'hygrometer';
export const PROBE_KINDS: readonly ProbeKind[] = ['anemometer', 'thermometer', 'hygrometer'];
export const isProbeKind = (v: string): v is ProbeKind => (PROBE_KINDS as readonly string[]).includes(v);

/** A probe placed in the scene (slice: z is ignored). */
export interface ProbeDef {
  id: string;
  kind: ProbeKind;
  x: number;
  y: number;
  z: number;
}

/** What a probe reads at one frame (interpolated at its position). */
export interface ProbeReading {
  u: number;
  v: number;
  w: number;
  speed: number;
  /** °C */
  T: number;
  /** kg/kg */
  q: number;
  /** % */
  rh: number;
  /** The probe sits inside a solid (its readings are the solid's frozen values). */
  inSolid: boolean;
}

/** The raw reduced record, in the GPU's units (see instruments.wgsl). */
export interface RawRecord {
  bad: number;
  minT: number;
  maxT: number;
  maxSpeed: number;
  /** Σ (q − q_amb) V, m³ (per metre of depth in the slice). */
  qExcess: number;
  /** Σ (T_amb − T) V, K·m³. */
  tDeficit: number;
  coldCols: number;
  sumDepth: number;
  maxDepth: number;
  /** Σ over cold columns of ∫ g ΔT_v / T_v dz (m²/s²). */
  sumBuoy: number;
  outflow: number;
  /** Per sector (−x, +x, −z, +z): distance (m), or −1 when none. */
  coldFront: [number, number, number, number];
  gustFront: [number, number, number, number];
  /** Σ raw acc_qt q since reset (fixed point, exact). */
  evapRaw: number;
  probes: ProbeReading[];
}

const NONE = -1e29;

/** Decode an `out` record (as copied back from the GPU). */
export function decodeRecord(words: Uint32Array, probeCount: number): RawRecord {
  const f = new Float32Array(words.buffer, words.byteOffset, words.length);
  const front = (base: number): [number, number, number, number] =>
    [0, 1, 2, 3].map((s) => (f[base + s]! > NONE ? f[base + s]! : -1)) as [number, number, number, number];
  const probes: ProbeReading[] = [];
  for (let i = 0; i < Math.min(probeCount, MAX_PROBES); i++) {
    const o = OUT_PROBE + i * PROBE_WORDS;
    probes.push({
      u: f[o]!, v: f[o + 1]!, w: f[o + 2]!, speed: f[o + 3]!,
      T: f[o + 4]!, q: f[o + 5]!, rh: f[o + 6]!, inSolid: words[o + 7] !== 0,
    });
  }
  const coldCols = f[VAL.coldCols]!;
  return {
    bad: f[VAL.bad]!,
    minT: f[VAL.minT]!,
    maxT: f[VAL.maxT]!,
    maxSpeed: Math.max(0, f[VAL.maxSpeed]!),
    qExcess: f[VAL.qExcess]!,
    tDeficit: f[VAL.tDeficit]!,
    coldCols,
    sumDepth: f[VAL.depth]!,
    maxDepth: coldCols > 0 ? f[VAL.maxDepth]! : 0,
    sumBuoy: f[VAL.buoy]!,
    outflow: Math.max(0, f[VAL.outflow]!),
    coldFront: front(VAL.coldFront),
    gustFront: front(VAL.gustFront),
    evapRaw: words[OUT_EVAP]! + words[OUT_EVAP + 1]! * 2 ** 32,
    probes,
  };
}

/** What the instruments measure, configured per run. */
export interface InstrumentSettings {
  /** ΔT_v (K) below ambient that counts as cold-pool air. */
  coldDtv: number;
  /** Ground layer (m) for the max outflow. */
  layerH: number;
  /** Outward ground speed (m/s) that marks the gust front. */
  frontSpeed: number;
  /** Froude number k in U = k √(g′h). */
  froudeK: number;
}

export const DEFAULT_INSTRUMENT_SETTINGS: InstrumentSettings = {
  coldDtv: 0.3,
  layerH: 0.5,
  frontSpeed: 0.15,
  froudeK: 0.7,
};

/** Pack `InstrumentParams` into `view` at offset 0. */
export function packInstrumentParams(
  view: DataView,
  source: readonly [number, number, number] | null,
  s: InstrumentSettings,
  probes: readonly ProbeDef[],
): void {
  const L = INSTRUMENT_PARAMS;
  const f = (o: number, v: number) => view.setFloat32(o, v, true);
  f(L.source, source?.[0] ?? 0);
  f(L.source + 4, source?.[1] ?? 0);
  f(L.source + 8, source?.[2] ?? 0);
  f(L.source + 12, source ? 1 : 0);
  f(L.coldDtv, s.coldDtv);
  f(L.layerH, s.layerH);
  f(L.frontSpeed, s.frontSpeed);
  const n = Math.min(probes.length, MAX_PROBES);
  view.setUint32(L.probeCount, n, true);
  for (let i = 0; i < MAX_PROBES; i++) {
    const p = probes[i];
    f(L.probes + i * 16, p?.x ?? 0);
    f(L.probes + i * 16 + 4, p?.y ?? 0);
    f(L.probes + i * 16 + 8, p?.z ?? 0);
    f(L.probes + i * 16 + 12, 0);
  }
}

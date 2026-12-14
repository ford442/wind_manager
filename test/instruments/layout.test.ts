// The instruments' record and uniform are described twice: in
// src/shaders/instruments.wgsl and in src/instruments/layout.ts. These pin
// the two together, then check decoding and packing.
import { describe, expect, it } from 'vitest';
import instrumentsSrc from '../../src/shaders/instruments.wgsl?raw';
import commonSrc from '../../src/shaders/common.wgsl?raw';
import {
  DEFAULT_INSTRUMENT_SETTINGS,
  INSTRUMENT_PARAMS,
  INSTRUMENT_WG,
  MAX_PROBES,
  NV,
  OUT_EVAP,
  OUT_PROBE,
  OUT_WORDS,
  PROBE_WORDS,
  SCALE_Q,
  VAL,
  decodeRecord,
  packInstrumentParams,
  partialsBytes,
} from '../../src/instruments/layout';
import { G_ACC } from '../../src/analysis/theory';

const wgslConst = (src: string, name: string): number => {
  const m = new RegExp(`const ${name}\\s*:\\s*\\w+\\s*=\\s*([-0-9.e]+)u?;`).exec(src);
  if (!m?.[1]) throw new Error(`no const ${name}`);
  return Number(m[1]);
};

describe('instruments layout', () => {
  it('matches the WGSL constants', () => {
    expect(wgslConst(instrumentsSrc, 'MAX_PROBES')).toBe(MAX_PROBES);
    expect(wgslConst(instrumentsSrc, 'IWG')).toBe(INSTRUMENT_WG);
    expect(wgslConst(instrumentsSrc, 'NV')).toBe(NV);
    expect(wgslConst(instrumentsSrc, 'OUT_EVAP')).toBe(OUT_EVAP);
    expect(wgslConst(instrumentsSrc, 'OUT_PROBE')).toBe(OUT_PROBE);
    expect(wgslConst(instrumentsSrc, 'PROBE_WORDS')).toBe(PROBE_WORDS);
    const names: Record<keyof typeof VAL, string> = {
      bad: 'VAL_BAD', minT: 'VAL_MIN_T', maxT: 'VAL_MAX_T', maxSpeed: 'VAL_MAX_SPEED', qExcess: 'VAL_Q_EXCESS',
      tDeficit: 'VAL_T_DEFICIT', coldCols: 'VAL_COLD_COLS', depth: 'VAL_DEPTH', maxDepth: 'VAL_MAX_DEPTH',
      buoy: 'VAL_BUOY', outflow: 'VAL_OUTFLOW', coldFront: 'VAL_COLD_FRONT', gustFront: 'VAL_GUST_FRONT',
    };
    for (const [k, name] of Object.entries(names)) expect(wgslConst(instrumentsSrc, name), name).toBe(VAL[k as keyof typeof VAL]);
    expect(VAL.gustFront + 4).toBe(NV);
    expect(OUT_EVAP).toBeGreaterThanOrEqual(NV);
    expect(OUT_PROBE).toBeGreaterThanOrEqual(OUT_EVAP + 2);
  });

  it('uses the shared constants of common.wgsl', () => {
    expect(wgslConst(commonSrc, 'SCALE_Q')).toBe(SCALE_Q);
    expect(wgslConst(commonSrc, 'G_ACC')).toBe(G_ACC);
  });

  it('lays out InstrumentParams as the WGSL struct', () => {
    const body = /struct InstrumentParams \{([\s\S]*?)\};/.exec(instrumentsSrc)?.[1] ?? '';
    const fields = [...body.matchAll(/^\s*(\w+)\s*:\s*([\w<>, ]+),/gm)].map((m) => [m[1], m[2]!.trim()]);
    expect(fields).toEqual([
      ['source', 'vec4f'], ['cold_dtv', 'f32'], ['layer_h', 'f32'], ['front_speed', 'f32'],
      ['probe_count', 'u32'], ['probes', 'array<vec4f, MAX_PROBES>'],
    ]);
    // vec4f aligns to 16: source 0, four scalars 16..28, probes at 32.
    expect([INSTRUMENT_PARAMS.coldDtv, INSTRUMENT_PARAMS.layerH, INSTRUMENT_PARAMS.frontSpeed, INSTRUMENT_PARAMS.probeCount])
      .toEqual([16, 20, 24, 28]);
    expect(INSTRUMENT_PARAMS.probes).toBe(32);
    expect(INSTRUMENT_PARAMS.BYTE_LENGTH).toBe(32 + 16 * MAX_PROBES);
  });

  it('sizes the partials for every pass', () => {
    // 2 budget words + NV per cell group, NV per column group.
    expect(partialsBytes(512 * 128, 512)).toBe((2 * 512 + NV * 512 + NV * 4) * 4);
    expect(partialsBytes(1, 1)).toBe((2 + NV + NV) * 4);
  });
});

describe('decodeRecord', () => {
  it('reads values, the 64-bit evaporation sum, fronts and probes', () => {
    const words = new Uint32Array(OUT_WORDS);
    const f = new Float32Array(words.buffer);
    f[VAL.bad] = 0;
    f[VAL.minT] = 21.5;
    f[VAL.maxT] = 30;
    f[VAL.maxSpeed] = 3.25;
    f[VAL.coldCols] = 4;
    f[VAL.depth] = 2;
    f[VAL.maxDepth] = 0.75;
    f[VAL.coldFront] = -1e30;
    f[VAL.coldFront + 1] = 6.5;
    f[VAL.gustFront + 1] = 8;
    words[OUT_EVAP] = 5;
    words[OUT_EVAP + 1] = 3;
    const o = OUT_PROBE + PROBE_WORDS;
    f[o] = 1; f[o + 1] = -2; f[o + 3] = Math.sqrt(5); f[o + 4] = 25; f[o + 5] = 0.01; f[o + 6] = 50;
    words[o + 7] = 1;
    const r = decodeRecord(words, 2);
    expect(r.minT).toBe(21.5);
    expect(r.maxSpeed).toBe(3.25);
    expect(r.coldCols).toBe(4);
    expect(r.sumDepth).toBe(2);
    expect(r.maxDepth).toBe(0.75);
    expect(r.coldFront[0]).toBe(-1);
    expect(r.coldFront[1]).toBe(6.5);
    expect(r.gustFront[1]).toBe(8);
    expect(r.evapRaw).toBe(5 + 3 * 2 ** 32);
    expect(r.probes).toHaveLength(2);
    expect(r.probes[1]).toMatchObject({ u: 1, v: -2, T: 25, rh: 50, inSolid: true });
    expect(r.probes[0]!.inSolid).toBe(false);
  });

  it('reports no cold pool depth without cold columns', () => {
    const words = new Uint32Array(OUT_WORDS);
    new Float32Array(words.buffer)[VAL.maxDepth] = -1e30;
    expect(decodeRecord(words, 0).maxDepth).toBe(0);
  });
});

describe('packInstrumentParams', () => {
  it('writes the source, settings and probes', () => {
    const view = new DataView(new ArrayBuffer(INSTRUMENT_PARAMS.BYTE_LENGTH));
    packInstrumentParams(view, [2, 0.5, 3], DEFAULT_INSTRUMENT_SETTINGS, [
      { id: 'a', kind: 'anemometer', x: 1, y: 2, z: 3 },
    ]);
    expect(view.getFloat32(0, true)).toBe(2);
    expect(view.getFloat32(12, true)).toBe(1);
    expect(view.getFloat32(INSTRUMENT_PARAMS.coldDtv, true)).toBeCloseTo(DEFAULT_INSTRUMENT_SETTINGS.coldDtv, 6);
    expect(view.getUint32(INSTRUMENT_PARAMS.probeCount, true)).toBe(1);
    expect(view.getFloat32(INSTRUMENT_PARAMS.probes + 4, true)).toBe(2);
    packInstrumentParams(view, null, DEFAULT_INSTRUMENT_SETTINGS, []);
    expect(view.getFloat32(12, true)).toBe(0);
    expect(view.getUint32(INSTRUMENT_PARAMS.probeCount, true)).toBe(0);
  });
});

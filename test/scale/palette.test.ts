/**
 * The legend's colours and limits are the shaders'. The WGSL functions that
 * colour the overlays are run here as they are written (they are componentwise,
 * so one channel at a time in JS) and compared with the TypeScript the legends
 * are drawn from; and every overlay must take its limits from the uniforms the
 * legend's range is written to.
 */

import { describe, expect, it } from 'vitest';
import paletteSrc from '../../src/shaders/palette.wgsl?raw';
import renderSrc from '../../src/shaders/render.wgsl?raw';
import yardPostSrc from '../../src/shaders/yard_post.wgsl?raw';
import { SCALE_FIELDS, SCALE_FIELD_IDS, sliceOverlayField, type ScaleFieldId } from '../../src/scale/fields';
import { buildLegend, RAMP_STOPS } from '../../src/scale/legend';
import {
  palCividis, palRh, palSpeed, palTemp, palViridis, rampColor, scaleDiv, scaleSeq, type Rgb,
} from '../../src/scale/palette';
import { SIDE_FIELD_CODES } from '../../src/volume/sideSlice';

/** The source of `fn name(...)`, braces matched. */
function wgslFn(src: string, name: string): string {
  const start = src.search(new RegExp(`fn ${name}\\s*\\(`));
  if (start < 0) throw new Error(`no fn ${name}`);
  let depth = 0;
  for (let i = src.indexOf('{', start); i < src.length; i++) {
    if (src[i] === '{') depth++;
    else if (src[i] === '}' && --depth === 0) return src.slice(start, i + 1);
  }
  throw new Error(`unterminated fn ${name}`);
}

/** The subset of WGSL the colour functions are written in, as JavaScript of one channel. */
function toJs(src: string): string {
  return src
    .replace(/\/\/.*$/gm, '')
    .replace(/fn (\w+)\s*\(([^)]*)\)\s*->\s*[\w<>]+/g, (_, name: string, args: string) =>
      `function ${name}(${args.split(',').map((a) => a.split(':')[0]!.trim()).join(', ')})`)
    .replace(/\b(let|var)\b/g, 'let')
    .replace(/(\d)u\b/g, '$1');
}

const PALETTE = ['pal_viridis', 'pal_cividis', 'pal_speed', 'pal_temp', 'pal_rh', 'scale_seq', 'scale_div'] as const;
type Channel = 0 | 1 | 2;

/** The WGSL colour functions, evaluated for one colour channel. */
function shaderPalette(channel: Channel) {
  const body = `
    const vec3f = (...v) => (v.length === 1 ? v[0] : v[${channel}]);
    const vec4f = (rgb) => rgb;
    const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
    const mix = (a, b, t) => a + (b - a) * t;
    const smoothstep = (e0, e1, x) => { const t = clamp((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t); };
    const select = (f, t, c) => (c ? t : f);
    ${toJs(PALETTE.map((n) => wgslFn(paletteSrc, n)).join('\n'))}
    return { ${PALETTE.join(', ')} };`;
  return new Function(body)() as Record<(typeof PALETTE)[number], (...a: (number | boolean)[]) => number>;
}

/** yard_post.wgsl `side_color`, evaluated: the colour the side view draws for `v`. */
function yardColor(channel: Channel, field: number, v: number, lo: number, hi: number, cvd: boolean): number {
  const pal = shaderPalette(channel);
  const source = toJs(wgslFn(yardPostSrc, 'side_color'))
    .replace(/u32\(U\.side\.y\)/g, 'FIELD')
    .replace(/has\(F_CVD\)/g, 'CVD')
    .replace(/U\.range\.x/g, 'LO')
    .replace(/U\.range\.y/g, 'HI');
  const body = `
    const abs = Math.abs;
    const vec4f = (rgb) => rgb;
    const { ${PALETTE.join(', ')} } = pal;
    ${source}
    return side_color(v);`;
  return new Function('pal', 'FIELD', 'CVD', 'LO', 'HI', 'v', body)(pal, field, cvd, lo, hi, v) as number;
}

const near = (a: Rgb, b: readonly number[]) => a.forEach((x, c) => expect(x).toBeCloseTo(b[c]!, 10));
const SAMPLES = Array.from({ length: 41 }, (_, i) => -0.1 + i * 0.03);

describe('the TypeScript ramps are the shader ramps', () => {
  const pal = [shaderPalette(0), shaderPalette(1), shaderPalette(2)];
  const rgb = (name: (typeof PALETTE)[number], ...args: (number | boolean)[]) => pal.map((p) => p[name](...args));

  it.each([false, true])('palettes (colour-blind safe: %s)', (cvd) => {
    for (const t of SAMPLES) {
      near(palViridis(t), rgb('pal_viridis', t));
      near(palCividis(t), rgb('pal_cividis', t));
      const unit = Math.min(1, Math.max(0, t));
      near(palSpeed(unit, cvd), rgb('pal_speed', unit, cvd));
      near(palRh(unit, cvd), rgb('pal_rh', unit, cvd));
      const signed = unit * 2 - 1;
      near(palTemp(signed, cvd), rgb('pal_temp', signed, cvd));
    }
  });

  it('value → ramp position', () => {
    for (const [lo, hi] of [[-3, 3], [-15, 2], [0, 3], [18, 41]] as const) {
      for (let v = lo - 4; v <= hi + 4; v += 0.37) {
        expect(scaleSeq(v, lo, hi)).toBeCloseTo(pal[0]!.scale_seq(v, lo, hi), 12);
        if (lo < 0) expect(scaleDiv(v, lo, hi)).toBeCloseTo(pal[0]!.scale_div(v, lo, hi), 12);
      }
    }
  });
});

describe('each overlay is drawn as its legend says', () => {
  /** Lower and upper limits to try: the fixed ones and a lopsided pair. */
  const limits = (id: ScaleFieldId): [number, number][] => {
    const spec = SCALE_FIELDS[id];
    return [[...spec.fixed], spec.diverging ? [-7, 2] : [1, 9]];
  };

  it.each(SCALE_FIELD_IDS)('yard side view: %s', (id) => {
    const spec = SCALE_FIELDS[id];
    for (const cvd of [false, true]) {
      for (const [lo, hi] of limits(id)) {
        for (let k = -2; k <= 22; k++) {
          const v = lo + ((hi - lo) * k) / 20;
          const drawn = ([0, 1, 2] as const).map((c) => yardColor(c, SIDE_FIELD_CODES[id], v, lo, hi, cvd));
          near(rampColor(spec.ramp, spec.diverging, v, lo, hi, cvd), drawn);
        }
      }
    }
  });

  const RAMP_OF = { ramp_speed: 'speed', ramp_temp: 'temp', ramp_rh: 'rh' } as const;

  /** The `ramp_x(scale_y(value, lo, hi))` call of a piece of render.wgsl. */
  function drawCall(code: string) {
    const m = /(ramp_speed|ramp_temp|ramp_rh)\((scale_seq|scale_div)\(.*?,\s*([\w.]+),\s*([\w.]+)\)\)/.exec(code);
    if (!m) throw new Error(`no ramp call in: ${code.slice(0, 200)}`);
    return { ramp: RAMP_OF[m[1] as keyof typeof RAMP_OF], diverging: m[2] === 'scale_div', limits: [m[3], m[4]] };
  }

  it.each([1, 2, 3, 5, 6, 7])('slice overlay mode %i', (mode) => {
    const spec = SCALE_FIELDS[sliceOverlayField(mode)!];
    let code: string;
    if (mode === 7) code = wgslFn(renderSrc, 'fs_pressure');
    else {
      const overlay = wgslFn(renderSrc, 'fs_overlay');
      const from = overlay.indexOf(`R.mode == ${mode}u`);
      expect(from).toBeGreaterThan(0);
      code = overlay.slice(from);
    }
    expect(drawCall(code)).toEqual({ ramp: spec.ramp, diverging: spec.diverging, limits: ['R.range_lo', 'R.range_hi'] });
  });

  it('no shader maps a value with limits of its own', () => {
    for (const [src, names] of [[renderSrc, 'R\\.range_lo, R\\.range_hi'], [yardPostSrc, 'U\\.range\\.x, U\\.range\\.y']] as const) {
      const calls = src.match(/scale_(seq|div)\([^;]*;/g) ?? [];
      expect(calls.length).toBeGreaterThan(1);
      for (const call of calls) expect(call).toMatch(new RegExp(`${names}\\)`));
    }
  });

  it('the legend paints the same colours from its lower to its upper limit', () => {
    for (const id of SCALE_FIELD_IDS) {
      const spec = SCALE_FIELDS[id];
      const [lo, hi] = spec.fixed;
      const model = buildLegend(id, { lo, hi, mode: 'fixed' }, false, { value: 0, label: 'ambient' });
      expect(model.stops).toHaveLength(RAMP_STOPS);
      near(model.stops[0]!, rampColor(spec.ramp, spec.diverging, lo, lo, hi, false));
      near(model.stops[RAMP_STOPS - 1]!, rampColor(spec.ramp, spec.diverging, hi, lo, hi, false));
      expect([model.ticks[0]!.at, model.ticks.at(-1)!.at]).toEqual([0, 1]);
    }
  });

  it('the fixed ranges are the views of before: ±3 K and 0 to 3 m/s', () => {
    expect(SCALE_FIELDS.temp.fixed).toEqual([-3, 3]);
    expect(SCALE_FIELDS.speed.fixed).toEqual([0, 3]);
    expect(SCALE_FIELDS.humidity.fixed).toEqual([0, 100]);
  });
});

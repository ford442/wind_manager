/**
 * The TypeScript twin of src/shaders/palette.wgsl: the colour ramps and the
 * two value → ramp-position maps, for the legends. test/scale/palette.test.ts
 * evaluates the WGSL source and compares, so the two cannot drift apart.
 *
 * Colours are linear combinations of the shader's constants in [0, 1]; the
 * shaders write them to the canvas as they are (no sRGB transfer), so a
 * legend that draws them with the same numbers shows the same colour.
 */

export type Rgb = [number, number, number];

/** Which `pal_*` function draws a field. */
export type RampKind = 'speed' | 'temp' | 'rh';

const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));
const mix = (a: Rgb, b: Rgb, t: number): Rgb => [
  a[0] + (b[0] - a[0]) * t,
  a[1] + (b[1] - a[1]) * t,
  a[2] + (b[2] - a[2]) * t,
];

const VIRIDIS: readonly Rgb[] = [
  [0.2777273272234177, 0.005407344544966578, 0.3340998053353061],
  [0.1050930431085774, 1.404613529898575, 1.384590162594685],
  [-0.3308618287255563, 0.214847559468213, 0.09509516302823659],
  [-4.634230498983486, -5.799100973351585, -19.33244095627987],
  [6.228269936347081, 14.17993336680509, 56.69055260068105],
  [4.776384997670288, -13.74514537774601, -65.35303263337234],
  [-5.435455855934631, 4.645852612178535, 26.3124352495832],
];

export function palViridis(t: number): Rgb {
  const x = clamp(t, 0, 1);
  const out: Rgb = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    let v = VIRIDIS[VIRIDIS.length - 1]![c]!;
    for (let i = VIRIDIS.length - 2; i >= 0; i--) v = VIRIDIS[i]![c]! + x * v;
    out[c] = clamp(v, 0, 1);
  }
  return out;
}

const CIVIDIS: readonly Rgb[] = [[0.0, 0.135, 0.304], [0.487, 0.482, 0.471], [0.995, 0.906, 0.215]];

export function palCividis(t: number): Rgb {
  const x = clamp(t, 0, 1);
  return x < 0.5 ? mix(CIVIDIS[0]!, CIVIDIS[1]!, x * 2) : mix(CIVIDIS[1]!, CIVIDIS[2]!, (x - 0.5) * 2);
}

const smoothstep = (e0: number, e1: number, x: number) => {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
};

export function palSpeed(t: number, cvd: boolean): Rgb {
  if (cvd) return mix([0.045, 0.06, 0.10], palViridis(t), smoothstep(0, 0.25, t));
  const c0: Rgb = [0.045, 0.06, 0.10];
  const c1: Rgb = [0.05, 0.42, 0.52];
  const c2: Rgb = [0.95, 0.92, 0.65];
  return t < 0.5 ? mix(c0, c1, t * 2) : mix(c1, c2, (t - 0.5) * 2);
}

export function palTemp(t: number, cvd: boolean): Rgb {
  const mid: Rgb = [0.055, 0.07, 0.11];
  const cold: Rgb = cvd ? [0.17, 0.42, 0.98] : [0.20, 0.50, 0.98];
  const warm: Rgb = cvd ? [1.00, 0.86, 0.25] : [0.95, 0.42, 0.13];
  return t < 0 ? mix(mid, cold, -t) : mix(mid, warm, t);
}

export function palRh(t: number, cvd: boolean): Rgb {
  if (cvd) return palCividis(t);
  const c0: Rgb = [0.05, 0.06, 0.10];
  const c1: Rgb = [0.10, 0.35, 0.45];
  const c2: Rgb = [0.75, 0.95, 1.0];
  return t < 0.5 ? mix(c0, c1, t * 2) : mix(c1, c2, (t - 0.5) * 2);
}

/** `scale_seq` of the shaders: [lo, hi] → [0, 1], clamped. */
export function scaleSeq(v: number, lo: number, hi: number): number {
  return clamp((v - lo) / (hi - lo), 0, 1);
}

/** `scale_div` of the shaders: lo < 0 < hi → [-1, 1], zero at 0, each side linear. */
export function scaleDiv(v: number, lo: number, hi: number): number {
  return clamp(v / (v < 0 ? -lo : hi), -1, 1);
}

/** The colour the shaders draw for value `v` on the range [lo, hi]. */
export function rampColor(ramp: RampKind, diverging: boolean, v: number, lo: number, hi: number, cvd: boolean): Rgb {
  const t = diverging ? scaleDiv(v, lo, hi) : scaleSeq(v, lo, hi);
  return ramp === 'speed' ? palSpeed(t, cvd) : ramp === 'temp' ? palTemp(t, cvd) : palRh(t, cvd);
}

export function cssColor(c: Rgb): string {
  return `rgb(${c.map((x) => Math.round(clamp(x, 0, 1) * 255)).join(', ')})`;
}

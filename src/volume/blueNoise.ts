/**
 * Blue-noise dither mask by void and cluster (Ulichney 1993): a 64 × 64
 * toroidal rank map whose thresholds are spread as evenly as possible, so
 * per-pixel jitter (the mist march's start offset, the output dither) reads
 * as fine grain instead of white-noise clumps and averages out in a few
 * frames of temporal accumulation. Built once at startup (~30 ms), no asset.
 */

export const BLUE_NOISE_SIZE = 64;

/** Deterministic PRNG (mulberry32). */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Rank of every pixel (0 … size² − 1, each exactly once), row-major.
 * `sigma` is the Gaussian energy filter's width in pixels (1.5 is Ulichney's).
 */
export function voidAndCluster(size = BLUE_NOISE_SIZE, sigma = 1.5, seed = 1): Uint32Array {
  const n = size * size;
  const r = Math.ceil(sigma * 4);
  const kw = 2 * r + 1;
  const kernel = new Float64Array(kw * kw);
  for (let y = -r; y <= r; y++) {
    for (let x = -r; x <= r; x++) kernel[(y + r) * kw + x + r] = Math.exp(-(x * x + y * y) / (2 * sigma * sigma));
  }
  const bits = new Uint8Array(n);
  const energy = new Float64Array(n);
  const splat = (p: number, sign: number) => {
    const px = p % size;
    const py = (p - px) / size;
    for (let y = -r; y <= r; y++) {
      const row = ((py + y + size) % size) * size;
      for (let x = -r; x <= r; x++) energy[row + ((px + x + size) % size)]! += sign * kernel[(y + r) * kw + x + r]!;
    }
  };
  const set = (p: number, v: 0 | 1) => {
    if (bits[p] === v) return;
    bits[p] = v;
    splat(p, v ? 1 : -1);
  };
  // Tightest cluster: the set pixel with the most energy; largest void: the
  // unset pixel with the least.
  const tightest = () => {
    let best = -1, e = -Infinity;
    for (let p = 0; p < n; p++) if (bits[p] && energy[p]! > e) { e = energy[p]!; best = p; }
    return best;
  };
  const largestVoid = () => {
    let best = -1, e = Infinity;
    for (let p = 0; p < n; p++) if (!bits[p] && energy[p]! < e) { e = energy[p]!; best = p; }
    return best;
  };

  // 1. Initial pattern: 10% random points, relaxed until moving the tightest
  //    cluster into the largest void changes nothing.
  const rand = mulberry32(seed);
  const ones = Math.max(1, Math.floor(n / 10));
  let placed = 0;
  while (placed < ones) {
    const p = Math.floor(rand() * n);
    if (!bits[p]) { set(p, 1); placed++; }
  }
  for (let guard = 0; guard < n; guard++) {
    const c = tightest();
    set(c, 0);
    const v = largestVoid();
    if (v === c) { set(c, 1); break; }
    set(v, 1);
  }
  const initial = bits.slice();
  const initialEnergy = energy.slice();

  // 2. Rank the initial points: remove tightest clusters, highest rank first.
  const rank = new Uint32Array(n);
  for (let k = ones - 1; k >= 0; k--) {
    const c = tightest();
    set(c, 0);
    rank[c] = k;
  }
  // 3. From the initial pattern, fill the largest voids in rank order.
  bits.set(initial);
  energy.set(initialEnergy);
  for (let k = ones; k < n; k++) {
    const v = largestVoid();
    set(v, 1);
    rank[v] = k;
  }
  return rank;
}

/** The mask as `r8unorm` texels: rank scaled to 0–255. */
export function blueNoiseTexels(size = BLUE_NOISE_SIZE): Uint8Array<ArrayBuffer> {
  const rank = voidAndCluster(size);
  const n = size * size;
  const out = new Uint8Array(n);
  for (let p = 0; p < n; p++) out[p] = Math.floor((rank[p]! * 256) / n);
  return out;
}

import { PHYS } from './constants';
import type { PhysicsParams } from './params';
import { SOIL_FIELDS, SOIL_LAYERS, soilInitColumn } from './soil';
import { absorbedShortwave, skinEquilibrium } from './surface';

/**
 * The solver's static per-cell data, for both apps (DIM = 2 or 3). It lives in
 * the buffer bound as `solid` (src/shaders/solver.wgsl), after the solid mask,
 * so the droplet `update` kernel can read it without a ninth storage binding:
 *
 * | Words (u32)              | Content                                             |
 * |--------------------------|-----------------------------------------------------|
 * | [0, n)                   | solid mask (0 fluid, id + 1)                        |
 * | [n, 2n)                  | leaf area density LAD (f32 bits, m²/m³)             |
 * | [2n, 2n + F)             | absorbed sunlight per floor slot (f32, W/m²; < 0: no skin) |
 * | [2n + F, 2n + 2F)        | ground row per floor slot (u32: first row above terrain) |
 *
 * `n` cells, `F` floor slots (nx in 2D, nx · nz in 3D, `floor_slot` order).
 * Every pre-existing reader of `solid` reads only [0, n).
 *
 * The surface state (`wet` binding) follows the same idea:
 *
 * | Slots (f32)               | Content                                            |
 * |---------------------------|----------------------------------------------------|
 * | [0, S)                    | surface wetness (0–1)                              |
 * | [S, S + n)                | canopy water (kg/m³)                               |
 * | [S + n, S + n + F)        | skin temperature (°C)                              |
 * | then SOIL_FIELDS planes of F | soil column: surface water (kg/m²), θ of each layer, T of each layer (°C) |
 *
 * Its accumulator (`acc_wet`) stops after the skin planes: [S | n | F], and
 * its skin slots gather the water reaching each floor slot's soil (kg/m²,
 * SCALE_RAIN). The soil planes cost SOIL_FIELDS · F floats whether or not the
 * column is on: 9 / ny of a float per cell.
 */
export interface CellGrid {
  /** [nx, ny] or [nx, ny, nz]. */
  readonly n: readonly number[];
  /** Spacing (m) per axis. */
  readonly h: readonly number[];
}

export const cellCountOf = (g: CellGrid): number => g.n.reduce((a, b) => a * b, 1);
export const floorSlotsOf = (g: CellGrid): number => g.n[0]! * (g.n[2] ?? 1);

/** u32 words of the `solid` buffer: mask + cell data. */
export const solidBufferWords = (g: CellGrid): number => 2 * cellCountOf(g) + 2 * floorSlotsOf(g);

/** f32 slots of the `wet` buffer, given the variant's surface wetness slots S. */
export const wetBufferSlots = (g: CellGrid, surfaceSlots: number): number =>
  surfaceSlots + cellCountOf(g) + (1 + SOIL_FIELDS) * floorSlotsOf(g);

/** i32 slots of the `acc_wet` accumulator: the `wet` layout up to and including the skin plane. */
export const accWetBufferSlots = (g: CellGrid, surfaceSlots: number): number =>
  surfaceSlots + cellCountOf(g) + floorSlotsOf(g);

/** Byte offset of the skin plane in `wet` (the soil planes follow it). */
export const skinByteOffset = (g: CellGrid, surfaceSlots: number): number =>
  (surfaceSlots + cellCountOf(g)) * 4;

/** Cell index: x fastest, then y, then z (grid.wgsl `cell_idx`). */
export function cellIndex(g: CellGrid, c: readonly number[]): number {
  let k = 0;
  for (let a = g.n.length - 1; a >= 0; a--) k = k * g.n[a]! + c[a]!;
  return k;
}

/** Floor slot f → (i, k): x fastest, then z (grid.wgsl `floor_slot`). */
const floorColumn = (g: CellGrid, f: number): [number, number] => [f % g.n[0]!, Math.floor(f / g.n[0]!)];

const cellAt = (g: CellGrid, i: number, j: number, k: number): number[] =>
  g.n.length === 2 ? [i, j] : [i, j, k];

export interface CellData {
  lad: Float32Array<ArrayBuffer>;
  /** Absorbed sunlight (W/m²) per floor slot; -1 where the ground is under a house or trunk. */
  sw: Float32Array<ArrayBuffer>;
  groundRow: Uint32Array<ArrayBuffer>;
}

/**
 * First row above terrain in each column: rows whose mask value is
 * `terrainValue` are ground. With no terrain (null) every column starts at 0.
 */
export function groundRows(g: CellGrid, mask: Uint32Array, terrainValue: number | null): Uint32Array<ArrayBuffer> {
  const rows = new Uint32Array(floorSlotsOf(g));
  if (terrainValue === null) return rows;
  const ny = g.n[1]!;
  for (let f = 0; f < rows.length; f++) {
    const [i, k] = floorColumn(g, f);
    let j = 0;
    while (j < ny && mask[cellIndex(g, cellAt(g, i, j, k))] === terrainValue) j++;
    rows[f] = j;
  }
  return rows;
}

export interface Sun {
  /** Unit vector toward the sun ([x, y] in 2D, [x, y, z] in 3D; y up). */
  readonly dir: readonly number[];
  /** Direct irradiance normal to the beam (W/m²). */
  readonly flux: number;
}

/**
 * Terrain in the mask: cells of mask value `value`, whose true surface is
 * `height(pos)` (m) above horizontal position `pos`. Rasterized terrain is a
 * staircase; the sunlight march treats it as the surface it approximates.
 */
export interface GroundSurface {
  readonly value: number;
  readonly height: (pos: readonly number[]) => number;
}

/**
 * Sunlight absorbed by the ground skin of each floor slot (W/m²): the beam is
 * marched from the ground toward the sun through the solid mask (blocked)
 * and the foliage (transmittance exp(−G ∫ LAD ds)); diffuse sky light reaches
 * everywhere. `normal(f)` is the ground's unit normal (terrain slope); the
 * default is up. Slots whose ground cell is solid (a house or trunk standing
 * there) get -1: no skin. With `ground`, the march starts on the terrain's
 * true surface and terrain cells block the beam only below it, so a sunlit
 * slope's steps do not shade the next column (other solids block as cells).
 */
export function absorbedSunlight(
  g: CellGrid, mask: Uint32Array, lad: Float32Array, groundRow: Uint32Array, sun: Sun,
  normal?: (f: number) => readonly number[], ground?: GroundSurface,
): Float32Array<ArrayBuffer> {
  const d = g.n.length;
  const out = new Float32Array(floorSlotsOf(g));
  const sinEl = sun.dir[1]!;
  const ds = 0.5 * Math.min(...g.h);
  const ext = g.n.map((n, a) => n * g.h[a]!);
  const maxSteps = Math.ceil(Math.hypot(...ext) / ds) + 2;
  for (let f = 0; f < out.length; f++) {
    const [i, k] = floorColumn(g, f);
    const j0 = groundRow[f]!;
    if (j0 >= g.n[1]! || mask[cellIndex(g, cellAt(g, i, j0, k))] !== 0) {
      out[f] = -1;
      continue;
    }
    const nrm = normal?.(f) ?? (d === 2 ? [0, 1] : [0, 1, 0]);
    let cosI = 0;
    for (let a = 0; a < d; a++) cosI += nrm[a]! * sun.dir[a]!;
    let tau = 0;
    if (sinEl > 0 && cosI > 0) {
      // Start on the ground face of the first air cell.
      const p = cellAt(g, i, j0, k).map((c, a) => (a === 1 ? c * g.h[a]! + 1e-4 : (c + 0.5) * g.h[a]!));
      if (ground) p[1] = Math.max(p[1]!, ground.height(p) + 1e-4);
      let optical = 0;
      let blocked = false;
      for (let s = 0; s < maxSteps; s++) {
        for (let a = 0; a < d; a++) p[a]! += sun.dir[a]! * ds;
        const c = p.map((x, a) => Math.floor(x / g.h[a]!));
        if (c.some((x, a) => x < 0 || x >= g.n[a]!)) break;
        const kk = cellIndex(g, c);
        const m = mask[kk]!;
        if (m !== 0 && !(ground && m === ground.value && p[1]! >= ground.height(p))) { blocked = true; break; }
        optical += PHYS.LEAF_G * lad[kk]! * ds;
      }
      tau = blocked ? 0 : Math.exp(-optical);
    }
    out[f] = absorbedShortwave(sun.flux, cosI, tau, sinEl);
  }
  return out;
}

/** Skin temperatures (°C) in equilibrium with `sw` (slots without a skin: ambient). */
export function skinInit(sw: Float32Array, tAmb: number): Float32Array<ArrayBuffer> {
  const out = new Float32Array(sw.length);
  // Many slots share a value (open lawn, full shade): solve each once.
  const memo = new Map<number, number>();
  for (let f = 0; f < sw.length; f++) {
    const s = sw[f]!;
    if (s < 0) { out[f] = tAmb; continue; }
    let t = memo.get(s);
    if (t === undefined) { t = skinEquilibrium(s, tAmb); memo.set(s, t); }
    out[f] = t;
  }
  return out;
}

/**
 * The skin plane followed by the soil planes (write at {@link skinByteOffset}):
 * every floor slot's column at its starting state (soilInitColumn,
 * src/physics/soil.ts) with every layer at θ₀ = θ_s · `moisture` / 100.
 */
export function soilColumnInit(sw: Float32Array, tAmb: number, qAmb: number, moisture: number): Float32Array<ArrayBuffer> {
  const fl = sw.length;
  const out = new Float32Array((1 + SOIL_FIELDS) * fl);
  const theta0 = PHYS.SOIL_THETA_S * Math.min(1, Math.max(0, moisture / 100));
  const memo = new Map<number, ReturnType<typeof soilInitColumn>>();
  for (let f = 0; f < fl; f++) {
    const s = sw[f]!;
    const key = s < 0 ? -1 : s;
    let c = memo.get(key);
    if (c === undefined) { c = soilInitColumn(s, tAmb, qAmb, theta0); memo.set(key, c); }
    out[f] = c.ts;
    out[fl + f] = c.pond;
    for (let i = 0; i < SOIL_LAYERS; i++) {
      out[(2 + i) * fl + f] = c.theta[i]!;
      out[(2 + SOIL_LAYERS + i) * fl + f] = c.temp[i]!;
    }
  }
  return out;
}

/**
 * What the skin and soil planes are set up for: 'off' (no surface energy
 * balance), 'skin' (the skin alone) or the soil column and its starting
 * moisture. When the key changes (or the sunlight does) the apps rewrite the
 * planes with {@link surfaceInit}.
 */
export const surfaceStateKey = (p: Pick<PhysicsParams, 'surfaceEnergy' | 'soilColumn' | 'soilMoisture'>): string =>
  !p.surfaceEnergy ? 'off' : p.soilColumn ? `soil|${p.soilMoisture}` : 'skin';

/**
 * The planes to write at {@link skinByteOffset}: the skin alone (skinInit),
 * or, with the soil column on, the skin and the soil (soilColumnInit).
 */
export function surfaceInit(
  sw: Float32Array, p: Pick<PhysicsParams, 'surfaceEnergy' | 'soilColumn' | 'soilMoisture' | 'tAmb'>, qAmb: number,
): Float32Array<ArrayBuffer> {
  return p.surfaceEnergy && p.soilColumn ? soilColumnInit(sw, p.tAmb, qAmb, p.soilMoisture) : skinInit(sw, p.tAmb);
}

/** The cell-data words that follow the mask in the `solid` buffer (write at byte offset n · 4). */
export function packCellData(g: CellGrid, data: CellData): Uint32Array<ArrayBuffer> {
  const n = cellCountOf(g);
  const fl = floorSlotsOf(g);
  const words = new Uint32Array(n + 2 * fl);
  new Float32Array(words.buffer, 0, n).set(data.lad);
  new Float32Array(words.buffer, n * 4, fl).set(data.sw);
  words.set(data.groundRow, n + fl);
  return words;
}

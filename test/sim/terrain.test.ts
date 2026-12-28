// Slice terrain (docs/physics.md "Terrain (slice)") and the slice's static cell data:
// the rasterized ground, what stands on it, emitters kept above it, crowns
// and insolation.
import { describe, expect, it } from 'vitest';
import { clampAllEmitters, createEmitter } from '../../src/sim/emitters';
import { defaultParams, type Params } from '../../src/sim/params';
import { cellDataKey, sliceCellData, sliceCrowns, sliceLad } from '../../src/sim/cellData';
import { rasterizeSolids } from '../../src/sim/solids';
import {
  TERRAIN_EDGE_COLS,
  TERRAIN_KINDS,
  TERRAIN_MASK,
  groundHeightAt,
  groundNormal,
  terrainHeight,
  terrainProfile,
  terrainRows,
} from '../../src/sim/terrain';
import { at } from '../helpers';

const withTerrain = (terrain: Params['terrain'], rise = 2): Params => ({ ...defaultParams(), terrain, terrainRise: rise });

describe('terrain profiles', () => {
  it('flat is flat, and every profile spans [0, rise]', () => {
    expect(terrainHeight('flat', 3, 32, 10)).toBe(0);
    for (const kind of TERRAIN_KINDS) {
      for (let x = 0; x <= 32; x += 0.5) {
        const z = terrainHeight(kind, 2, 32, x);
        expect(z).toBeGreaterThanOrEqual(0);
        expect(z).toBeLessThanOrEqual(2);
      }
    }
    expect(terrainHeight('slope', 2, 32, 0)).toBe(0);
    expect(terrainHeight('slope', 2, 32, 32)).toBe(2);
    expect(terrainHeight('hill', 2, 32, 16)).toBe(2);
    expect(terrainHeight('valley', 2, 32, 16)).toBe(0);
  });

  it('rasterizes to whole rows, level across the edge columns, below the open top', () => {
    for (const kind of ['slope', 'hill', 'valley'] as const) {
      const p = withTerrain(kind, 3);
      const rows = terrainRows(p);
      expect(rows.length).toBe(p.nx);
      for (let i = 0; i <= TERRAIN_EDGE_COLS; i++) expect(at(rows, i)).toBe(at(rows, TERRAIN_EDGE_COLS));
      for (let i = p.nx - 1 - TERRAIN_EDGE_COLS; i < p.nx; i++) expect(at(rows, i)).toBe(at(rows, p.nx - 1 - TERRAIN_EDGE_COLS));
      for (const r of rows) expect(r).toBeLessThanOrEqual(p.ny / 2 - 2);
    }
    expect([...terrainRows(withTerrain('flat'))].every((r) => r === 0)).toBe(true);
    expect([...terrainRows(withTerrain('slope', 0))].every((r) => r === 0)).toBe(true);
  });

  it('the slope climbs monotonically and its normal leans downhill', () => {
    const p = withTerrain('slope');
    const rows = terrainRows(p);
    for (let i = 1; i < rows.length; i++) expect(at(rows, i)).toBeGreaterThanOrEqual(at(rows, i - 1));
    // Rising to the right, 2 m over 80 % of 32 m: the normal leans left by
    // atan(2 / 25.6) in every column of the slope, not only where a row steps.
    const tilt = Math.atan(2 / 25.6);
    for (const i of [p.nx >> 2, (p.nx >> 1) + 1, (3 * p.nx) >> 2]) {
      const [nx, ny] = groundNormal(p, i);
      expect(nx).toBeCloseTo(-Math.sin(tilt), 9);
      expect(Math.hypot(nx, ny)).toBeCloseTo(1, 12);
    }
    expect(groundNormal(p, 0)).toEqual([0, 1]); // level edge columns
    expect(groundNormal(p, p.nx - 1)).toEqual([0, 1]);
    expect(groundNormal(p, 10)).toEqual([0, 1]); // level foot of the slope
    expect(groundNormal(withTerrain('flat'), 100)).toEqual([0, 1]);
  });

  it('the scene profile is the rasterized ground', () => {
    const p = withTerrain('hill');
    const solids = rasterizeSolids(p);
    const prof = terrainProfile(solids, 128);
    expect(prof.length).toBe(128);
    expect(Math.max(...prof)).toBeCloseTo(Math.max(...solids.terrain) * solids.h, 5);
    expect(groundHeightAt(solids, 16)).toBe(at(solids.terrain, Math.floor(16 / solids.h)) * solids.h);
  });
});

describe('terrain in the solid mask', () => {
  it('fills each column up to its ground row with terrain cells, and only those', () => {
    const p = withTerrain('slope');
    const s = rasterizeSolids(p);
    for (let i = 0; i < p.nx; i++) {
      const top = at(s.terrain, i);
      for (let j = 0; j < top; j++) expect(at(s.mask, j * p.nx + i)).toBe(TERRAIN_MASK);
      expect(at(s.mask, top * p.nx + i)).not.toBe(TERRAIN_MASK);
    }
  });

  it('houses and trunks stand on the ground', () => {
    const p = withTerrain('slope');
    const s = rasterizeSolids(p);
    for (const b of s.boxes) {
      // a box starts at or below the ground under it (it is not floating)...
      let lowest = Infinity;
      for (let i = 0; i < p.nx; i++) {
        const x = (i + 0.5) * s.h;
        if (Math.abs(x - b.cx) < 0.5 * s.h) lowest = Math.min(lowest, at(s.terrain, i));
      }
      if (Number.isFinite(lowest)) expect(b.j0).toBeLessThanOrEqual(lowest);
      expect(b.base).toBeGreaterThanOrEqual(0);
    }
    // ...and the flat yard is unchanged: everything starts at row 0.
    for (const b of rasterizeSolids(defaultParams()).boxes) expect(b.j0).toBe(0);
  });

  it('obstacles off still keeps the terrain solid', () => {
    const p = { ...withTerrain('hill'), solidObstacles: false };
    const s = rasterizeSolids(p);
    expect(s.solidCells).toBe(0);
    expect([...s.mask].filter((v) => v === TERRAIN_MASK).length).toBeGreaterThan(0);
  });

  it('emitters are lifted above the ground', () => {
    const p = withTerrain('slope', 3);
    p.emitters = [createEmitter('water', 30, 0.2)];
    clampAllEmitters(p);
    const rows = terrainRows(p);
    const h = p.domainW / p.nx;
    expect(at(p.emitters, 0).y).toBeGreaterThan(at(rows, Math.floor(30 / h)) * h);
  });
});

describe('slice cell data', () => {
  it('puts leaves in fluid cells inside the crowns only', () => {
    const p = defaultParams();
    const s = rasterizeSolids(p);
    const crowns = sliceCrowns(s);
    expect(crowns.length).toBeGreaterThan(0);
    const lad = sliceLad(p, s, 1.5);
    let leafy = 0;
    for (let k = 0; k < lad.length; k++) {
      if (at(lad, k) > 0) {
        leafy++;
        expect(at(lad, k)).toBe(1.5);
        expect(at(s.mask, k)).toBe(0);
      }
    }
    expect(leafy).toBeGreaterThan(100);
    expect([...sliceLad(p, s, 0)].every((v) => v === 0)).toBe(true);
  });

  it('shades the ground under the crowns and marks ground under solids', () => {
    const p = { ...defaultParams(), surfaceEnergy: true, sunAngleDeg: 0, canopyLad: 2 };
    const s = rasterizeSolids(p);
    const d = sliceCellData(p, s);
    const sw = [...d.sw];
    const open = Math.max(...sw);
    expect(Math.min(...sw.filter((v) => v >= 0))).toBeLessThan(0.9 * open); // crown shade
    expect(sw.some((v) => v === -1)).toBe(sw.some((_, i) => at(s.mask, i) !== 0)); // trunk / house feet
  });

  it('lights a uniform slope uniformly: its steps do not shade the next column', () => {
    // Before the march followed the true surface, every column behind a riser
    // (every ~13th on this slope) got the diffuse light only.
    const p = { ...withTerrain('slope', 2), surfaceEnergy: true, sunAngleDeg: 35, solidObstacles: false, canopyLad: 0 };
    const d = sliceCellData(p, rasterizeSolids(p));
    const h = p.domainW / p.nx;
    const slope = [...d.sw].filter((_, i) => (i + 0.5) * h > 0.12 * p.domainW && (i + 0.5) * h < 0.88 * p.domainW);
    expect(slope.length).toBeGreaterThan(300);
    expect(Math.min(...slope)).toBeGreaterThan(0.999 * Math.max(...slope));
    // The slope rises toward +x; a sun on the +x side sees it lean away
    // (less than level ground), a sun on the -x side sees it face the beam.
    expect(at(d.sw, p.nx >> 1)).toBeLessThan(at(d.sw, 2));
    const west = { ...p, sunAngleDeg: -35 };
    const dw = sliceCellData(west, rasterizeSolids(west));
    expect(at(dw.sw, p.nx >> 1)).toBeGreaterThan(at(dw.sw, 2));
  });

  it('a house still shades sloping ground', () => {
    const p = { ...withTerrain('slope', 2), surfaceEnergy: true, sunAngleDeg: 60, canopyLad: 0 };
    const d = sliceCellData(p, rasterizeSolids(p));
    const open = Math.max(...d.sw);
    expect([...d.sw].some((v) => v >= 0 && v < 0.5 * open)).toBe(true);
  });

  it('changes key with the inputs that change it', () => {
    const p = { ...defaultParams(), surfaceEnergy: true };
    expect(cellDataKey({ ...p, sunAngleDeg: 10 })).not.toBe(cellDataKey(p));
    expect(cellDataKey({ ...p, canopyLad: 2.5 })).not.toBe(cellDataKey(p));
    expect(cellDataKey({ ...p, sunFlux: 500 })).not.toBe(cellDataKey(p));
    expect(cellDataKey({ ...p, rhAmb: 50 })).toBe(cellDataKey(p));
    // Without the surface energy balance the sunlight is not computed at all.
    const off = defaultParams();
    expect(cellDataKey({ ...off, sunAngleDeg: 10, sunFlux: 500 })).toBe(cellDataKey(off));
    expect(cellDataKey({ ...off, surfaceEnergy: true })).not.toBe(cellDataKey(off));
    expect([...sliceCellData(off, rasterizeSolids(off)).sw].every((v) => v === 0)).toBe(true);
  });
});

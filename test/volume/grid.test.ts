import { describe, expect, it } from 'vitest';
import {
  DEFAULT_VOLUME_GRID,
  VOLUME_DOMAIN,
  VOLUME_GRIDS,
  VOLUME_MAX_DROPLETS,
  VOL_BYTES,
  cellCount,
  checkVolumeBuffers,
  formatBytes,
  gridById,
  largestVolumeBuffer,
  levelDims,
  spacing,
  volumeBufferTable,
} from '../../src/volume/grid';
import { accWetBufferSlots, wetBufferSlots } from '../../src/physics/cellData';
import { SOIL_FIELDS } from '../../src/physics/soil';
import { volumeCellGrid } from '../../src/volume/cellData';
import { at } from '../helpers';

const yard = gridById('yard');

describe('grid table', () => {
  it('has unique ids and a valid default', () => {
    const ids = VOLUME_GRIDS.map((g) => g.id);
    expect(new Set(ids).size).toBe(ids.length);
    expect(ids).toContain(DEFAULT_VOLUME_GRID);
  });

  it('gridById falls back to the first entry', () => {
    expect(gridById('fine').id).toBe('fine');
    expect(gridById('nope')).toBe(at(VOLUME_GRIDS, 0));
  });

  it('cellCount and spacing follow the domain', () => {
    expect(cellCount(yard)).toBe(96 * 24 * 48);
    const [hx, hy, hz] = spacing(yard);
    expect(hx).toBeCloseTo(VOLUME_DOMAIN.w / 96, 12);
    expect(hy).toBeCloseTo(VOLUME_DOMAIN.h / 24, 12);
    expect(hz).toBeCloseTo(VOLUME_DOMAIN.d / 48, 12);
  });

  it('the default grid has cubic cells; the slab does not', () => {
    const [hx, hy, hz] = spacing(yard);
    expect(hx).toBeCloseTo(hy, 12);
    expect(hx).toBeCloseTo(hz, 12);
    const [sx, , sz] = spacing(gridById('slab'));
    expect(sz / sx).toBeGreaterThan(2);
  });
});

describe('levelDims', () => {
  it('halves every axis while all are even and ny ≥ 4', () => {
    expect(levelDims(yard)).toEqual([[96, 24, 48], [48, 12, 24], [24, 6, 12], [12, 3, 6]]);
  });

  it('respects the requested level count', () => {
    expect(levelDims(yard, 2)).toHaveLength(2);
    expect(levelDims(yard, 1)).toEqual([[96, 24, 48]]);
  });

  it('stops before an odd axis or a thin ny', () => {
    const odd = { id: 'odd', label: '', nx: 12, ny: 8, nz: 6 };
    expect(levelDims(odd, 8)).toEqual([[12, 8, 6], [6, 4, 3]]);
    const thin = { id: 'thin', label: '', nx: 16, ny: 2, nz: 16 };
    expect(levelDims(thin, 8)).toEqual([[16, 2, 16]]);
  });
});

describe('volumeBufferTable', () => {
  const rows = volumeBufferTable(yard);
  const row = (prefix: string) => {
    const r = rows.find((x) => x.name.startsWith(prefix));
    if (!r) throw new Error(`no row ${prefix}`);
    return r;
  };

  it('sizes every row as count × stride', () => {
    for (const r of rows) expect(r.bytes).toBe(r.count * r.stride);
  });

  it('sizes the main fields from the cell count', () => {
    const n = cellCount(yard);
    expect(row('vel0').bytes).toBe(n * VOL_BYTES.vel);
    expect(row('T0').bytes).toBe(n * VOL_BYTES.scalar);
    expect(row('droplets').bytes).toBe(VOLUME_MAX_DROPLETS * VOL_BYTES.droplet);
    // Wetness, skin temperature and the soil column per floor cell, canopy water per cell:
    // what createVolumeFields allocates (src/physics/cellData.ts).
    const cells = volumeCellGrid(yard);
    expect(row('wet').count).toBe(wetBufferSlots(cells, yard.nx * yard.nz));
    expect(row('wet').count).toBe((2 + SOIL_FIELDS) * yard.nx * yard.nz + n);
    expect(row('accWet').count).toBe(accWetBufferSlots(cells, yard.nx * yard.nz));
    expect(row('accWet').count).toBe(2 * yard.nx * yard.nz + n);
    // The mask, leaf area per cell, sunlight and ground row per floor cell.
    expect(row('solid').count).toBe(2 * n + 2 * yard.nx * yard.nz);
    expect(row('turb').bytes).toBe(n * VOL_BYTES.turb);
    expect(row('coalescence partners').count).toBe(VOLUME_MAX_DROPLETS);
  });

  it('lists a graph and fields row for each pressure level', () => {
    const dims = levelDims(yard);
    dims.forEach(([x, y, z], i) => {
      expect(row(`pressure L${i} graph`).count).toBe(x * y * z);
      expect(row(`pressure L${i} p0`).count).toBe(x * y * z);
    });
  });

  it('marks the readback staging buffers as not storage-bound', () => {
    for (const r of rows) expect(r.storage).toBe(!r.name.startsWith('probe readback'));
  });

  it('scales the droplet rows with maxDroplets', () => {
    const small = volumeBufferTable(yard, 1000).find((r) => r.name === 'droplets');
    expect(small?.bytes).toBe(1000 * VOL_BYTES.droplet);
  });
});

describe('checkVolumeBuffers', () => {
  const rows = volumeBufferTable(yard);
  const biggest = Math.max(...rows.map((r) => r.bytes));
  const roomy = { maxStorageBufferBindingSize: 2 ** 31, maxBufferSize: 2 ** 32 };

  it('accepts a roomy adapter', () => {
    expect(checkVolumeBuffers(rows, roomy)).toBeNull();
  });

  it('reports the first buffer over maxBufferSize', () => {
    const problem = checkVolumeBuffers(rows, { ...roomy, maxBufferSize: biggest - 1 });
    expect(problem?.limit).toBe('maxBufferSize');
    expect(problem?.row.bytes).toBe(biggest);
  });

  it('only applies the storage-binding limit to storage buffers', () => {
    const problem = checkVolumeBuffers(rows, { ...roomy, maxStorageBufferBindingSize: biggest - 1 });
    expect(problem?.limit).toBe('maxStorageBufferBindingSize');
    expect(problem?.row.storage).toBe(true);
    // The same limit never rejects a staging-only row.
    const staging = rows.filter((r) => !r.storage);
    expect(checkVolumeBuffers(staging, { ...roomy, maxStorageBufferBindingSize: 1 })).toBeNull();
  });
});

describe('largestVolumeBuffer / formatBytes', () => {
  it('is the maximum row across every offered grid', () => {
    const expected = Math.max(...VOLUME_GRIDS.flatMap((g) => volumeBufferTable(g).map((r) => r.bytes)));
    expect(largestVolumeBuffer()).toBe(expected);
  });

  it('formats bytes, KiB and MiB', () => {
    expect(formatBytes(512)).toBe('512 B');
    expect(formatBytes(1536)).toBe('1.5 KiB');
    expect(formatBytes(3 * 1024 * 1024)).toBe('3.00 MiB');
  });
});

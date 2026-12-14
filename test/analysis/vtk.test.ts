import { describe, expect, it } from 'vitest';
import { fieldsToVtk, parseLegacyVtk, writeLegacyVtk } from '../../src/analysis/vtk';
import { qSat } from '../../src/physics/params';

describe('legacy VTK', () => {
  it('writes a big-endian STRUCTURED_POINTS file that reads back', () => {
    const bytes = writeLegacyVtk(
      { title: 'test\nrun', dims: [2, 3, 1], origin: [0.5, 0.5, 0], spacing: [1, 1, 1] },
      [
        { kind: 'scalar', name: 'T', type: 'float', data: [1, 2, 3, 4, 5, 6.5] },
        { kind: 'scalar', name: 'solid', type: 'int', data: [0, 1, 0, 0, 1, 1] },
        { kind: 'vector', name: 'vel', data: Array.from({ length: 18 }, (_, i) => i / 4) },
      ],
    );
    const head = new TextDecoder().decode(bytes.subarray(0, 400));
    expect(head.startsWith('# vtk DataFile Version 3.0\ntest run\nBINARY\nDATASET STRUCTURED_POINTS\nDIMENSIONS 2 3 1\n')).toBe(true);
    const at = head.indexOf('LOOKUP_TABLE default\n') + 'LOOKUP_TABLE default\n'.length;
    expect(new DataView(bytes.buffer).getFloat32(at, false)).toBe(1);
    const back = parseLegacyVtk(bytes);
    expect(back.grid.dims).toEqual([2, 3, 1]);
    expect(back.grid.origin).toEqual([0.5, 0.5, 0]);
    expect(back.fields.T!.data).toEqual([1, 2, 3, 4, 5, 6.5]);
    expect(back.fields.solid).toMatchObject({ type: 'int', data: [0, 1, 0, 0, 1, 1] });
    expect(back.fields.vel!.data[17]).toBe(17 / 4);
  });

  it('rejects wrong sizes and unsafe names', () => {
    const grid = { title: 't', dims: [2, 2, 1] as const, origin: [0, 0, 0] as const, spacing: [1, 1, 1] as const };
    expect(() => writeLegacyVtk(grid, [{ kind: 'scalar', name: 'a', type: 'float', data: [1] }])).toThrow();
    expect(() => writeLegacyVtk(grid, [{ kind: 'scalar', name: 'a b', type: 'float', data: [1, 2, 3, 4] }])).toThrow();
  });

  it('dumps a slice as a one-cell-thick slab at cell centres', () => {
    const n = 3 * 2;
    const bytes = fieldsToVtk({
      dim: 2, n: [3, 2, 1], h: [0.5, 0.25, 1],
      vel: Array.from({ length: n * 2 }, (_, i) => (i % 2 ? 0 : 3)),
      T: new Array<number>(n).fill(25), q: new Array<number>(n).fill(0.01), p: new Array<number>(n).fill(0),
      mask: [1, 1, 1, 0, 0, 0], tAmb: 30, qAmb: 0.005, time: 1.5,
    }, 'slice');
    const v = parseLegacyVtk(bytes);
    expect(v.grid.dims).toEqual([3, 2, 1]);
    expect(v.grid.origin).toEqual([0.25, 0.125, 0]);
    expect(v.grid.title).toBe('slice t=1.500 s');
    expect(v.fields.speed_m_s!.data[0]).toBe(3);
    expect(v.fields.velocity_m_s!.data.slice(0, 3)).toEqual([3, 0, 0]);
    expect(v.fields.delta_T_K!.data[4]).toBe(-5);
    expect(v.fields.humidity_g_kg!.data[0]).toBeCloseTo(10, 4);
    expect(v.fields.relative_humidity_pct!.data[0]).toBeCloseTo(100 * 0.01 / qSat(25), 3);
    expect(v.fields.solid!.data).toEqual([1, 1, 1, 0, 0, 0]);
  });
});

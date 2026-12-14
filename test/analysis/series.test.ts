import { describe, expect, it } from 'vitest';
import { SeriesStore, parseCsv } from '../../src/analysis/series';

describe('SeriesStore', () => {
  it('exports exactly the stored values', () => {
    const s = new SeriesStore();
    s.ensure({ key: 'a', label: 'A', unit: 'm' });
    const f32 = new Float32Array([0.1, 1 / 3, 2.5e-7, -1234.5678]);
    f32.forEach((v, i) => s.push(i / 60, i + 1, { a: v, b: i % 2 ? null : v * 7 }));
    const { header, rows } = parseCsv(s.toCsv());
    expect(header).toEqual(['time_s', 'frame', 'a', 'b']);
    expect(rows.map((r) => r[0])).toEqual(s.time);
    expect(rows.map((r) => r[1])).toEqual(s.frame);
    expect(rows.map((r) => r[2])).toEqual(s.data('a'));
    expect(rows.map((r) => r[3])).toEqual(s.data('b'));
    expect(s.data('b')![1]).toBeNull();
  });

  it('pads late columns and drops removed ones', () => {
    const s = new SeriesStore();
    s.push(0, 1, { a: 1 });
    s.ensure({ key: 'late', label: 'late', unit: '' });
    s.push(1, 2, { a: 2, late: 5 });
    expect(s.data('late')).toEqual([null, 5]);
    s.remove('a');
    expect(s.toCsv()).toBe('time_s,frame,late\n0,1,\n1,2,5\n');
    expect(() => s.toCsv(['nope'])).toThrow();
    expect(() => s.ensure({ key: 'a,b', label: '', unit: '' })).toThrow();
  });

  it('keeps a bounded history', () => {
    const s = new SeriesStore(100);
    for (let i = 0; i < 250; i++) s.push(i, i, { a: i });
    expect(s.length).toBeLessThanOrEqual(100);
    expect(s.data('a')![s.length - 1]).toBe(249);
    expect(s.time[0]).toBe(s.data('a')![0]);
    s.setLast('a', -1);
    expect(s.data('a')![s.length - 1]).toBe(-1);
    s.clear();
    expect(s.length).toBe(0);
    expect(s.data('a')).toEqual([]);
  });
});

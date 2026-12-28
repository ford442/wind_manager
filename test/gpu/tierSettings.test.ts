// What a page remembers about its GPU: benchmark results by version, the render scale.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  parseScaleChoice, readScaleChoice, recalledBenchmark, rememberBenchmark, saveScaleChoice, saveTierChoice,
} from '../../src/gpu/tierSettings';

let store: Map<string, string>;
beforeEach(() => {
  store = new Map();
  vi.stubGlobal('localStorage', {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => { store.set(k, v); },
    removeItem: (k: string) => { store.delete(k); },
  });
});
afterEach(() => vi.unstubAllGlobals());

describe('remembered benchmark', () => {
  it('is recalled for the same page and adapter only', () => {
    rememberBenchmark('slice', 'gpu a', 'medium');
    expect(recalledBenchmark('slice', 'gpu a')).toBe('medium');
    expect(recalledBenchmark('slice', 'gpu b')).toBeNull();
    expect(recalledBenchmark('volume', 'gpu a')).toBeNull();
  });
  it('of an older benchmark is ignored', () => {
    store.set('wind_manager.slice.bench', JSON.stringify({ adapter: 'gpu a', tier: 'high' }));
    expect(recalledBenchmark('slice', 'gpu a')).toBeNull();
  });
  it('is forgotten by the Auto tier', () => {
    rememberBenchmark('slice', 'gpu a', 'medium');
    saveTierChoice('slice', 'auto');
    expect(recalledBenchmark('slice', 'gpu a')).toBeNull();
  });
});

describe('render scale choice', () => {
  it('is automatic until one is chosen, per page', () => {
    expect(readScaleChoice('slice')).toBe('auto');
    saveScaleChoice('slice', 0.7);
    expect(readScaleChoice('slice')).toBe(0.7);
    expect(readScaleChoice('volume')).toBe('auto');
    saveScaleChoice('slice', 'auto');
    expect(readScaleChoice('slice')).toBe('auto');
  });
  it('takes only the scales on offer', () => {
    for (const raw of [null, '', 'NaN', '0', '3', '-1', '0.71']) expect(parseScaleChoice(raw)).toBe('auto');
    expect(parseScaleChoice('0.5')).toBe(0.5);
  });
});

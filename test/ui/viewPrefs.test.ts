// Display preferences (src/ui/viewPrefs.ts): URL first, then storage, then
// the system's reduced-motion setting; harness pages read the URL only.
import { afterEach, describe, expect, it, vi } from 'vitest';
import { readViewPrefs, setPalette, setReduceMotion, viewPrefs } from '../../src/ui/viewPrefs';

function fakeStorage() {
  const m = new Map<string, string>();
  return {
    getItem: (k: string) => m.get(k) ?? null,
    setItem: (k: string, v: string) => { m.set(k, v); },
    removeItem: (k: string) => { m.delete(k); },
  };
}

afterEach(() => vi.unstubAllGlobals());

describe('readViewPrefs', () => {
  it('defaults: classic palette, motion from the system', () => {
    expect(readViewPrefs('', false)).toEqual({ palette: 'classic', reduceMotion: false });
    expect(readViewPrefs('', true)).toEqual({ palette: 'classic', reduceMotion: true });
  });

  it('the URL wins', () => {
    expect(readViewPrefs('?palette=cvd&motion=full', true)).toEqual({ palette: 'cvd', reduceMotion: false });
    expect(readViewPrefs('?motion=reduce', false).reduceMotion).toBe(true);
    expect(readViewPrefs('?palette=rainbow', false).palette).toBe('classic');
  });

  it('remembers choices, which beat the system setting', () => {
    vi.stubGlobal('localStorage', fakeStorage());
    setPalette('cvd');
    setReduceMotion(false);
    expect(viewPrefs).toMatchObject({ palette: 'cvd', reduceMotion: false });
    expect(readViewPrefs('', true)).toEqual({ palette: 'cvd', reduceMotion: false });
    expect(readViewPrefs('?palette=classic', true).palette).toBe('classic');
  });

  it('harness pages ignore storage and the system setting', () => {
    vi.stubGlobal('localStorage', fakeStorage());
    setPalette('cvd');
    setReduceMotion(true);
    expect(readViewPrefs('?harness', true, false)).toEqual({ palette: 'classic', reduceMotion: false });
    expect(readViewPrefs('?harness&palette=cvd', true, false).palette).toBe('cvd');
  });

  it('survives storage that throws', () => {
    vi.stubGlobal('localStorage', { getItem: () => { throw new Error('denied'); }, setItem: () => { throw new Error('denied'); } });
    expect(() => setPalette('classic')).not.toThrow();
    expect(readViewPrefs('', false)).toEqual({ palette: 'classic', reduceMotion: false });
  });
});

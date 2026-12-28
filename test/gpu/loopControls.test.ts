// The HUD's words for the sim's speed.
import { describe, expect, it } from 'vitest';
import { describeRenderScale, describeSpeed } from '../../src/gpu/loopControls';

describe('describeSpeed', () => {
  it('says how fast the sim runs, and when the GPU cannot keep up', () => {
    expect(describeSpeed({ speed: 1, kept: 1, behind: false }, false)).toBe('real time');
    expect(describeSpeed({ speed: 0.25, kept: 1, behind: false }, false)).toBe('¼× real time');
    expect(describeSpeed({ speed: 2, kept: 0.6, behind: true }, false)).toBe('1.20× real time (this GPU cannot keep up with 2×)');
    expect(describeSpeed({ speed: 1, kept: 0.5, behind: true }, true)).toBe('paused');
  });
});

describe('describeRenderScale', () => {
  it('gives the share and the size', () => {
    expect(describeRenderScale({ renderScale: 0.85, width: 1020, height: 255 })).toBe('85 % · 1020 × 255 px');
  });
});

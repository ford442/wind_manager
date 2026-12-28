// Spans shared by several recordings, and which passes carry their timestamps.
import { describe, expect, it } from 'vitest';
import { passTimestamps, spanPart } from '../../src/gpu/profiler';

const querySet = {} as GPUQuerySet;
const span = { querySet, begin: 4, end: 5 };

describe('span timestamps', () => {
  it('one pass carries both ends', () => {
    expect(passTimestamps(span, true, true)).toEqual({ querySet, beginningOfPassWriteIndex: 4, endOfPassWriteIndex: 5 });
  });
  it('over three simulation frames, the first starts the span and the last ends it', () => {
    const frames = [0, 1, 2].map((i) => spanPart(span, i === 0, i === 2));
    // Two substeps each: the first and last pass of a frame.
    expect(frames.map((t) => [passTimestamps(t, true, false), passTimestamps(t, false, true)])).toEqual([
      [{ querySet, beginningOfPassWriteIndex: 4 }, undefined],
      [undefined, undefined],
      [undefined, { querySet, endOfPassWriteIndex: 5 }],
    ]);
  });
  it('is absent in a frame that is not sampled', () => {
    expect(spanPart(undefined, true, true)).toBeUndefined();
    expect(passTimestamps(undefined, true, true)).toBeUndefined();
  });
});

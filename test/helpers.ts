/**
 * Bounds-checked element read for tests. `noUncheckedIndexedAccess` types a
 * plain `a[i]` as `T | undefined`; in a test an out-of-range index is a bug
 * that should fail loudly rather than turn into NaN.
 */
export function at<T>(a: ArrayLike<T>, i: number): T {
  const v = a[i];
  if (v === undefined) throw new RangeError(`index ${i} out of range for length ${a.length}`);
  return v;
}

/** Largest absolute value. */
export const maxAbs = (v: ArrayLike<number>): number => {
  let m = 0;
  for (let i = 0; i < v.length; i++) m = Math.max(m, Math.abs(at(v, i)));
  return m;
};

/** Euclidean norm. */
export const l2 = (v: ArrayLike<number>): number => {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += at(v, i) ** 2;
  return Math.sqrt(s);
};

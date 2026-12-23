/** A guard for the string union listed in `values` (checks `<select>` values). */
export const oneOf = <const T extends readonly string[]>(values: T) =>
  (v: string): v is T[number] => values.includes(v);

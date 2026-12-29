/** Wording shared by both apps' notes on a scene. */

/** A length for a note: two digits of centimetres below a metre. */
export const shortLength = (m: number): string => (m < 1 ? `${Number((m * 100).toPrecision(2))} cm` : `${Number(m.toFixed(2))} m`);

export interface ThinObject {
  readonly name: string;
  /** Its thinnest side (m). */
  readonly size: number;
}

/** Objects thinner than a cell of `cell` metres, in one line; null when there are none. */
export function thinNote(thin: readonly ThinObject[], cell: number): string | null {
  const [first] = thin;
  if (!first) return null;
  if (thin.length === 1) {
    return `${first.name} is ${shortLength(first.size)} thick, thinner than a cell (${shortLength(cell)}): it may not block the wind as drawn.`
      + ' The grid makes it one cell thick.';
  }
  const names = thin.map((t) => `${t.name} (${shortLength(t.size)})`);
  return `${names.slice(0, -1).join(', ')} and ${names.at(-1)} are thinner than a cell (${shortLength(cell)}):`
    + ' they may not block the wind as drawn. The grid makes them one cell thick.';
}

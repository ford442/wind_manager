/**
 * Column store of time series: one row per sampled frame. The live charts
 * draw these very arrays and the CSV export writes them, so what is on screen
 * and what is exported are the same numbers by construction.
 */

export interface ColumnSpec {
  /** CSV header and lookup key (no commas or quotes). */
  key: string;
  /** Short label for charts and tables. */
  label: string;
  unit: string;
}

export type Cell = number | null;

export class SeriesStore {
  /** Sim time (s) of each row. */
  readonly time: number[] = [];
  /** Sim frame of each row. */
  readonly frame: number[] = [];
  private readonly cols = new Map<string, { spec: ColumnSpec; data: Cell[] }>();

  /**
   * @param capacity rows kept; past it the oldest tenth is dropped at once
   *   (default: 15 minutes at 60 samples per second).
   */
  constructor(readonly capacity = 54000) {}

  get length(): number {
    return this.time.length;
  }

  /** Columns in insertion order. */
  columns(): ColumnSpec[] {
    return [...this.cols.values()].map((c) => c.spec);
  }

  has(key: string): boolean {
    return this.cols.has(key);
  }

  /** The live array of a column (null where it had no value). */
  data(key: string): Cell[] | undefined {
    return this.cols.get(key)?.data;
  }

  spec(key: string): ColumnSpec | undefined {
    return this.cols.get(key)?.spec;
  }

  /** Add a column (rows recorded before it get null). No-op if it exists. */
  ensure(spec: ColumnSpec): void {
    if (this.cols.has(spec.key)) return;
    if (/[",\n\r]/.test(spec.key)) throw new Error(`series: column key ${JSON.stringify(spec.key)} is not CSV-safe`);
    this.cols.set(spec.key, { spec, data: new Array<Cell>(this.length).fill(null) });
  }

  remove(key: string): void {
    this.cols.delete(key);
  }

  /** Append a row; columns missing from `values` get null, unknown keys are added. */
  push(time: number, frame: number, values: Readonly<Record<string, Cell>>): void {
    for (const key of Object.keys(values)) {
      if (!this.cols.has(key)) this.ensure({ key, label: key, unit: '' });
    }
    this.time.push(time);
    this.frame.push(frame);
    for (const [key, col] of this.cols) col.data.push(values[key] ?? null);
    if (this.length > this.capacity) this.dropOldest(Math.ceil(this.capacity / 10));
  }

  /** Overwrite one value of the last row. */
  setLast(key: string, value: Cell): void {
    const col = this.cols.get(key);
    if (col && col.data.length > 0) col.data[col.data.length - 1] = value;
  }

  clear(): void {
    this.time.length = 0;
    this.frame.length = 0;
    for (const col of this.cols.values()) col.data.length = 0;
  }

  private dropOldest(n: number): void {
    this.time.splice(0, n);
    this.frame.splice(0, n);
    for (const col of this.cols.values()) col.data.splice(0, n);
  }

  /**
   * CSV (RFC 4180, `\n` line ends): `time_s,frame,<keys>`, one row per
   * sample. Numbers are written in JavaScript's shortest round-trip form, so
   * parsing the file gives back exactly the stored values; null is empty.
   */
  toCsv(keys: readonly string[] = [...this.cols.keys()]): string {
    const cols = keys.map((k) => {
      const c = this.cols.get(k);
      if (!c) throw new Error(`series: no column ${k}`);
      return c.data;
    });
    const lines = [['time_s', 'frame', ...keys].join(',')];
    for (let r = 0; r < this.length; r++) {
      const row = [fmt(this.time[r]!), fmt(this.frame[r]!)];
      for (const c of cols) row.push(fmt(c[r] ?? null));
      lines.push(row.join(','));
    }
    return `${lines.join('\n')}\n`;
  }
}

function fmt(v: Cell): string {
  return v === null || !Number.isFinite(v) ? '' : String(v);
}

/** Parse what {@link SeriesStore.toCsv} writes (numbers only; empty → null). */
export function parseCsv(text: string): { header: string[]; rows: Cell[][] } {
  const lines = text.split('\n').filter((l) => l.length > 0);
  const header = (lines.shift() ?? '').split(',');
  const rows = lines.map((l) => l.split(',').map((x) => (x === '' ? null : Number(x))));
  return { header, rows };
}

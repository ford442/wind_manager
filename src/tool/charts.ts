import uPlot from 'uplot';
import 'uplot/dist/uPlot.min.css';
import type { Cell } from '../analysis/series';

/**
 * Live line charts (uPlot). Series colors are the validated categorical
 * order on the app's dark surface (#0d1520): scenario A is slot 1, B slot 2;
 * within a chart a second measure of the same scenario (theory, gust front)
 * is dashed, never a new hue. Probes take the slots after the scenarios
 * (validated as their own run of six), so blue and orange always mean A and
 * B; in a comparison B's probe lines are dashed. One y-axis per chart: two
 * units → two charts.
 */
export const SERIES_COLORS = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263'] as const;
export const SCENARIO_COLORS = { A: SERIES_COLORS[0], B: SERIES_COLORS[1] } as const;
/** One hue per probe, in placement order; probes past the sixth are not charted (they stay in the CSV). */
export const PROBE_COLORS = SERIES_COLORS.slice(2);

const AXIS = '#7c8ea3';
const GRID = '#1b2635';

export interface LineSpec {
  label: string;
  color: string;
  dash?: boolean;
}

export type ChartData = [number[], ...(Cell | undefined)[][]];

export class LiveChart {
  private plot: uPlot | null = null;
  private lines: LineSpec[] = [];
  private current: ChartData = [[]];
  private readonly resize: ResizeObserver;

  constructor(
    private readonly el: HTMLElement,
    private readonly title: string,
    private unit: string,
    private readonly height = 170,
  ) {
    this.resize = new ResizeObserver(() => {
      if (this.plot) this.plot.setSize({ width: this.width(), height: this.height });
    });
    this.resize.observe(el);
  }

  private width(): number {
    return Math.max(200, Math.floor(this.el.clientWidth));
  }

  /** What the chart draws now: x (sim time, s) then one array per line. */
  get data(): ChartData {
    return this.current;
  }

  get labels(): string[] {
    return this.lines.map((l) => l.label);
  }

  /** Set the lines and their data; the plot is rebuilt only when the lines change. */
  update(lines: LineSpec[], data: ChartData, unit = this.unit): void {
    const same = this.plot && unit === this.unit && lines.length === this.lines.length &&
      lines.every((l, i) => l.label === this.lines[i]!.label && l.color === this.lines[i]!.color && !!l.dash === !!this.lines[i]!.dash);
    this.current = data;
    if (same) {
      this.plot!.setData(data as uPlot.AlignedData);
      return;
    }
    this.plot?.destroy();
    this.lines = lines.map((l) => ({ ...l }));
    this.unit = unit;
    const fmt = (v: number | null | undefined) => (v === null || v === undefined ? '—' : formatValue(v));
    this.plot = new uPlot({
      title: `${this.title}${unit ? ` (${unit})` : ''}`,
      width: this.width(),
      height: this.height,
      scales: { x: { time: false } },
      // A dashed line's legend marker is dashed too: identity is not hue alone.
      legend: { live: true, markers: { dash: (u, i) => (u.series[i]?.dash ? 'dashed' : 'solid') } },
      cursor: { drag: { x: true, y: false } },
      axes: [
        { stroke: AXIS, grid: { stroke: GRID, width: 1 }, ticks: { stroke: GRID }, label: 'sim time (s)', labelSize: 18, font: '11px ui-sans-serif, system-ui', labelFont: '11px ui-sans-serif, system-ui' },
        { stroke: AXIS, grid: { stroke: GRID, width: 1 }, ticks: { stroke: GRID }, size: 52, font: '11px ui-sans-serif, system-ui' },
      ],
      series: [
        { label: 't (s)', value: (_u, v) => (v === null ? '—' : v.toFixed(2)) },
        ...lines.map((l) => ({
          label: l.label,
          stroke: l.color,
          width: 2,
          ...(l.dash ? { dash: [6, 4] } : {}),
          spanGaps: false,
          points: { show: false },
          value: (_u: uPlot, v: number | null) => fmt(v),
        })),
      ],
    }, data as uPlot.AlignedData, this.el);
  }

  destroy(): void {
    this.resize.disconnect();
    this.plot?.destroy();
    this.plot = null;
  }
}

/** 3 significant digits, no exponent for everyday magnitudes. */
export function formatValue(v: number): string {
  if (!Number.isFinite(v)) return '—';
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 1e5 || a < 1e-3) return v.toExponential(2);
  return String(Number(v.toPrecision(3)));
}

/**
 * One x-axis for series sampled at different times (scenario A and B):
 * each table is `[x, ...ys]` with x ascending. A single table is returned
 * as is (the chart then draws the store's own arrays).
 */
export function alignTables(tables: ChartData[]): ChartData {
  if (tables.length === 1) return tables[0]!;
  return uPlot.join(tables as uPlot.AlignedData[]) as unknown as ChartData;
}

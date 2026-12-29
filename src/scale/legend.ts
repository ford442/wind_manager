/**
 * The colour scale as a picture: a gradient with ticks, the unit and a mark at
 * ambient. One drawing function (`drawLegend`) serves the page's legend and
 * the one burned into PNG / WebM exports.
 */

import { cssColor, rampColor, type Rgb } from './palette';
import {
  SCALE_FIELDS, decimalsFor, formatNumber, niceTicks, type AmbientMark, type ResolvedRange, type ScaleFieldId,
} from './fields';

export interface RampLegend {
  kind: 'ramp';
  /** "Temperature − ambient (K)". */
  title: string;
  /** "fixed range", "automatic range" or "typed limits". */
  note: string;
  /** The colours along the bar, lower limit first. */
  stops: Rgb[];
  ticks: { at: number; label: string }[];
  /** Where ambient falls on the bar (0 … 1), null when it is off the scale. */
  ambientAt: number | null;
  ambientLabel: string;
  /** For screen readers. */
  description: string;
}

export interface SwatchLegend {
  kind: 'swatches';
  title: string;
  note: string;
  swatches: { color: Rgb; label: string }[];
  description: string;
}

export type LegendModel = RampLegend | SwatchLegend;

const MODE_NOTE = { fixed: 'fixed range', auto: 'automatic range', typed: 'typed limits' } as const;
export const RAMP_STOPS = 64;

export function buildLegend(
  id: ScaleFieldId, range: ResolvedRange, cvd: boolean, ambient: AmbientMark, prefix = '',
  note: string = MODE_NOTE[range.mode],
): RampLegend {
  const spec = SCALE_FIELDS[id];
  const { lo, hi } = range;
  const span = hi - lo;
  const at = (v: number) => (v - lo) / span;
  const stops = Array.from({ length: RAMP_STOPS }, (_, i) => {
    const v = lo + (span * i) / (RAMP_STOPS - 1);
    return rampColor(spec.ramp, spec.diverging, v, lo, hi, cvd);
  });
  const digits = decimalsFor(span);
  const signed = (v: number) => (spec.diverging && v > 0 ? '+' : '') + formatNumber(v, digits);
  const clampedLo = spec.floor === undefined || lo > spec.floor;
  const clampedHi = spec.ceiling === undefined || hi < spec.ceiling;
  const ends = [
    { at: 0, label: (clampedLo ? '≤ ' : '') + signed(lo) },
    { at: 1, label: (clampedHi ? '≥ ' : '') + signed(hi) },
  ];
  // Interior ticks, clear of the end labels.
  const inner = niceTicks(lo, hi)
    .filter((v) => at(v) > 0.14 && at(v) < 0.86)
    .map((v) => ({ at: at(v), label: signed(v) }));
  if (spec.diverging && !inner.some((t) => t.label === formatNumber(0, digits)) && at(0) > 0.07 && at(0) < 0.93) {
    inner.push({ at: at(0), label: formatNumber(0, digits) });
    inner.sort((a, b) => a.at - b.at);
  }
  const ambientAt = ambient.value >= lo - span * 1e-9 && ambient.value <= hi + span * 1e-9 ? at(ambient.value) : null;
  const where = ambientAt === null ? `${ambient.label}, off the scale` : `${ambient.label} marked at ${signed(ambient.value)}`;
  return {
    kind: 'ramp',
    title: `${prefix}${spec.label} (${spec.unit})`,
    note,
    stops,
    ticks: [ends[0]!, ...inner, ends[1]!],
    ambientAt,
    ambientLabel: ambient.label,
    description:
      `${prefix}Colour scale: ${spec.label.replace('−', 'minus')} in ${spec.unit}, from ${signed(lo)} to ${signed(hi)} ` +
      `(${note}). ${spec.meaning(cvd)}; values beyond an end take its colour. ${where}.`,
  };
}

/**
 * The ground moisture view mixes several things into its colour, so its key is
 * the three ground states (render.wgsl `fs_overlay` mode 4, before they are
 * shaded by the moisture index).
 */
export const MOISTURE_SWATCHES: readonly { color: Rgb; label: string }[] = [
  { color: [0.12, 0.16, 0.10], label: 'dry ground' },
  { color: [0.04, 0.34, 0.44], label: 'vapour stain' },
  { color: [0.015, 0.08, 0.16], label: 'puddle' },
];

export function moistureLegend(prefix = ''): SwatchLegend {
  return {
    kind: 'swatches',
    title: `${prefix}Ground moisture`,
    note: 'ground colours, shaded by wetness',
    swatches: MOISTURE_SWATCHES.map((s) => ({ ...s })),
    description: `${prefix}Ground moisture view: the ground is coloured from dry, through a stain where vapour landed, ` +
      'to dark puddles; the air above is faintly tinted by relative humidity.',
  };
}

// --- drawing -------------------------------------------------------------------

/** Height (CSS px at scale 1) of one drawn legend. */
export const LEGEND_HEIGHT = 62;
const FONT = 'ui-sans-serif, system-ui, sans-serif';
const INK = '#dbe4ee';
const MUTED = '#8fa1b8';

/** Draw `m` at (x, y), `width` device px wide; `scale` device px per CSS px. */
export function drawLegend(
  g: CanvasRenderingContext2D, x: number, y: number, width: number, scale: number, m: LegendModel,
): void {
  const s = (v: number) => v * scale;
  g.save();
  g.textBaseline = 'alphabetic';
  g.textAlign = 'left';
  g.fillStyle = INK;
  g.font = `600 ${s(12)}px ${FONT}`;
  g.fillText(m.title, x, y + s(12), width);
  const titleW = g.measureText(m.title).width;
  g.font = `${s(11)}px ${FONT}`;
  g.fillStyle = MUTED;
  g.textAlign = 'right';
  if (titleW + g.measureText(m.note).width + s(12) <= width) g.fillText(m.note, x + width, y + s(12));
  if (m.kind === 'swatches') {
    g.textAlign = 'left';
    let cx = x;
    for (const w of m.swatches) {
      g.fillStyle = cssColor(w.color);
      g.fillRect(cx, y + s(20), s(14), s(14));
      g.strokeStyle = MUTED;
      g.lineWidth = s(1);
      g.strokeRect(cx, y + s(20), s(14), s(14));
      g.fillStyle = INK;
      g.fillText(w.label, cx + s(19), y + s(31));
      cx += s(19) + g.measureText(w.label).width + s(18);
    }
    g.restore();
    return;
  }
  const barY = y + s(19);
  const barH = s(13);
  const n = m.stops.length;
  for (let i = 0; i < n; i++) {
    // Each stop covers the values around it; the two end ones half a step.
    const x0 = x + (width * Math.max(0, i - 0.5)) / (n - 1);
    const x1 = x + (width * Math.min(n - 1, i + 0.5)) / (n - 1);
    g.fillStyle = cssColor(m.stops[i]!);
    g.fillRect(x0, barY, x1 - x0 + 0.5, barH);
  }
  g.strokeStyle = 'rgba(219, 228, 238, 0.35)';
  g.lineWidth = s(1);
  g.strokeRect(x, barY, width, barH);
  g.fillStyle = INK;
  g.strokeStyle = INK;
  for (const t of m.ticks) {
    const tx = x + t.at * width;
    g.beginPath();
    g.moveTo(tx, barY + barH);
    g.lineTo(tx, barY + barH + s(3));
    g.stroke();
    g.textAlign = t.at <= 0.001 ? 'left' : t.at >= 0.999 ? 'right' : 'center';
    g.fillText(t.label, tx, barY + barH + s(15));
  }
  if (m.ambientAt !== null) {
    const ax = x + m.ambientAt * width;
    g.strokeStyle = '#0a0f14';
    g.fillStyle = '#f8fafc';
    g.lineWidth = s(1);
    g.beginPath();
    g.moveTo(ax - s(5), barY - s(5));
    g.lineTo(ax + s(5), barY - s(5));
    g.lineTo(ax, barY + s(3));
    g.closePath();
    g.fill();
    g.stroke();
  }
  g.fillStyle = MUTED;
  g.textAlign = 'left';
  const label = `▼ ${m.ambientLabel}${m.ambientAt === null ? ' (off the scale)' : ''}`;
  const lw = g.measureText(label).width;
  const lx = m.ambientAt === null ? x : Math.max(x, Math.min(x + width - lw, x + m.ambientAt * width - s(5)));
  g.fillText(label, lx, barY + barH + s(29), width);
  g.restore();
}

/**
 * The legends shown under a view: one `<canvas role="img">` per model, redrawn
 * only when what it shows or its size changes.
 */
export class LegendView {
  private items: { canvas: HTMLCanvasElement; key: string }[] = [];

  constructor(private readonly host: HTMLElement) {}

  update(models: readonly LegendModel[]): void {
    while (this.items.length > models.length) this.items.pop()!.canvas.remove();
    while (this.items.length < models.length) {
      const canvas = document.createElement('canvas');
      canvas.className = 'legend';
      canvas.setAttribute('role', 'img');
      this.host.append(canvas);
      this.items.push({ canvas, key: '' });
    }
    this.host.hidden = models.length === 0;
    models.forEach((m, i) => {
      const item = this.items[i]!;
      const cssW = item.canvas.clientWidth;
      if (cssW <= 0) return;
      const dpr = Math.min(3, window.devicePixelRatio || 1);
      const key = JSON.stringify([m, cssW, dpr]);
      if (key === item.key) return;
      item.key = key;
      item.canvas.width = Math.round(cssW * dpr);
      item.canvas.height = Math.round(LEGEND_HEIGHT * dpr);
      item.canvas.setAttribute('aria-label', m.description);
      item.canvas.title = m.description;
      const g = item.canvas.getContext('2d');
      if (!g) return;
      // A little room at the sides for the ambient mark at the ends.
      const pad = 6 * dpr;
      drawLegend(g, pad, 0, item.canvas.width - 2 * pad, dpr, m);
    });
  }
}

import type { ProbeDef, ProbeKind } from '../instruments/layout';
import { MAX_PROBES } from '../instruments/layout';
import { PROBE_COLORS } from './charts';

const KIND_LABEL: Record<ProbeKind, string> = {
  anemometer: 'anemometer',
  thermometer: 'thermometer',
  hygrometer: 'hygrometer',
};

/** Shared probe list: ids `p1`, `p2`, … (CSV column prefixes), never reused within a page. */
export class ProbeSet {
  readonly list: ProbeDef[] = [];
  private next = 1;
  onChange: () => void = () => {};

  add(kind: ProbeKind, x: number, y: number, z = 0): ProbeDef | null {
    if (this.list.length >= MAX_PROBES) return null;
    const p: ProbeDef = { id: `p${this.next++}`, kind, x, y, z };
    this.list.push(p);
    this.onChange();
    return p;
  }

  remove(id: string): void {
    const i = this.list.findIndex((p) => p.id === id);
    if (i < 0) return;
    this.list.splice(i, 1);
    this.onChange();
  }

  set(defs: readonly Omit<ProbeDef, 'id'>[]): void {
    this.list.length = 0;
    for (const d of defs.slice(0, MAX_PROBES)) this.list.push({ id: `p${this.next++}`, ...d });
    this.onChange();
  }

  clear(): void {
    this.list.length = 0;
    this.onChange();
  }

  /** `P1 anemometer (12.0, 0.5)` */
  describe(p: ProbeDef, dim: 2 | 3): string {
    const pos = dim === 2 ? `${p.x.toFixed(2)}, ${p.y.toFixed(2)}` : `${p.x.toFixed(2)}, ${p.y.toFixed(2)}, ${p.z.toFixed(2)}`;
    return `${p.id.toUpperCase()} ${KIND_LABEL[p.kind]} (${pos} m)`;
  }
}

/** The removable chips of the probe list. */
export function renderProbeChips(el: HTMLElement, probes: ProbeSet, dim: 2 | 3): void {
  el.replaceChildren(...probes.list.map((p, i) => {
    const chip = document.createElement('span');
    chip.className = 'probe-chip';
    // The probe's chart hue (none past the charted few: CSV only).
    const color = PROBE_COLORS[i];
    if (color) {
      const swatch = document.createElement('span');
      swatch.className = 'swatch';
      swatch.style.background = color;
      chip.append(swatch);
    }
    chip.append(probes.describe(p, dim));
    const del = document.createElement('button');
    del.type = 'button';
    del.textContent = '×';
    del.title = `Remove ${p.id.toUpperCase()}`;
    del.addEventListener('click', () => probes.remove(p.id));
    chip.append(del);
    return chip;
  }));
}

/** Markers over a slice canvas whose pixels span [0, domainW] × [0, domainH]. */
export function renderSliceMarkers(wrap: HTMLElement, probes: readonly ProbeDef[], domainW: number, domainH: number): void {
  for (const m of wrap.querySelectorAll('.probe-marker')) m.remove();
  for (const p of probes) {
    const m = document.createElement('div');
    m.className = 'probe-marker';
    m.style.left = `${(100 * p.x) / domainW}%`;
    m.style.top = `${100 * (1 - p.y / domainH)}%`;
    const label = document.createElement('span');
    label.textContent = p.id.toUpperCase();
    m.append(label);
    wrap.append(m);
  }
}

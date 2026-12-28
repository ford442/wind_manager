/**
 * The slice's colour scales: the range each scenario's frame is drawn with,
 * the legend under the canvases and the range control. A and B share one
 * range per field, so they stay comparable.
 */

import type { OverlayScale } from '../render/overlays';
import {
  ambientMark, assignScales, sliceOverlayField, type ResolvedRange, type ScaleFieldId, type ScaleSettings,
} from '../scale/fields';
import { createRangeControl } from '../scale/control';
import { LegendView, buildLegend, moistureLegend, type LegendModel } from '../scale/legend';
import { ScaleStore } from '../scale/store';
import { windVector } from '../physics/wind';
import type { Params } from '../sim/params';
import { viewPrefs } from '../ui/viewPrefs';
import type { ScenarioGpu, ScenarioId, SliceGpu } from './gpu';
import type { SliceSession } from './session';

export interface SliceScales {
  readonly store: ScaleStore;
  /** A new displayed frame: A and B are drawn with the same limits. */
  beginFrame: () => void;
  /** What scenario `id`'s frame is drawn with. */
  overlayScale: (id: ScenarioId, p: Params) => OverlayScale;
  /** Route each scenario renderer's extents into the automatic range. */
  bind: (r: SliceGpu) => void;
  /** The legends of what is on screen (page and exports). */
  legends: () => LegendModel[];
  /** Bring the legends and the range control up to date. */
  sync: () => void;
  /** Take a loaded state's settings. */
  load: (settings: ScaleSettings | undefined) => void;
}

export function setupSliceScales(
  session: SliceSession,
  opts: { legendHost: HTMLElement; controlHost: HTMLElement; changed: () => void },
): SliceScales {
  const store = new ScaleStore(session.scales);
  const view = new LegendView(opts.legendHost);
  /** The limits of this displayed frame, per field. */
  const frame = new Map<ScaleFieldId, ResolvedRange>();
  const range = (field: ScaleFieldId): ResolvedRange => {
    let r = frame.get(field);
    if (!r) frame.set(field, (r = store.range(field)));
    return r;
  };

  function legends(): LegendModel[] {
    const cvd = viewPrefs.palette === 'cvd';
    const each = session.active().map((id) => {
      const p = session.paramsOf(id);
      const prefix = session.compare ? `${id} · ` : '';
      if (p.overlay === 4) return { key: 'moisture', make: (s: string) => moistureLegend(s), prefix };
      const field = sliceOverlayField(p.overlay);
      if (!field) return null;
      const w = windVector(p);
      const mark = ambientMark(field, { tAmb: p.tAmb, rhAmb: p.rhAmb, windSpeed: Math.hypot(w.x) });
      return {
        key: `${field} ${mark.value} ${mark.label}`,
        make: (s: string) => buildLegend(field, range(field), cvd, mark, s),
        prefix,
      };
    });
    const shown = each.filter((e) => e !== null);
    // Both scenarios reading the same scale: one legend.
    if (shown.length === 2 && shown[0]!.key === shown[1]!.key) return [shown[0]!.make('')];
    return shown.map((e) => e.make(e.prefix));
  }

  const control = createRangeControl(opts.controlHost, store, {
    field: () => sliceOverlayField(session.params.overlay),
    changed: () => {
      frame.clear();
      opts.changed();
    },
  });

  return {
    store,
    beginFrame: () => frame.clear(),
    overlayScale(id, p) {
      const field = sliceOverlayField(p.overlay);
      const measure = field !== null && store.wantsExtent(field);
      if (!measure) store.drop(id);
      if (!field) return { field, lo: 0, hi: 1, measure };
      const { lo, hi } = range(field);
      return { field, lo, hi, measure };
    },
    bind(r) {
      const bind = (id: ScenarioId, g: ScenarioGpu | null) => {
        if (g) g.renderer.onExtent = (field, extent) => store.setExtent(id, field, extent);
      };
      bind('A', r.a);
      bind('B', r.b);
    },
    legends,
    sync() {
      if (!session.compare) store.drop('B');
      view.update(legends());
      control.sync();
    },
    load(settings) {
      assignScales(session.scales, settings);
      store.auto.clear();
      frame.clear();
    },
  };
}

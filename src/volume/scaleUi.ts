/**
 * The yard's colour scales: the range the slice is drawn with, the legends
 * under the canvas (the slice's field, and the mist's temperature tint when it
 * is on) and the range control.
 */

import { createRangeControl } from '../scale/control';
import { ambientMark, type ResolvedRange, type ScaleFieldId } from '../scale/fields';
import { LegendView, buildLegend, type LegendModel } from '../scale/legend';
import { ScaleStore } from '../scale/store';
import { viewPrefs } from '../ui/viewPrefs';
import type { VolumeParams } from './params';
import type { YardRenderer } from './scene';

/** The slice is on screen: as the side view, or in the yard. */
export const sliceShown = (p: VolumeParams): boolean => p.viewMode !== 'yard' || p.sliceInScene;

/** The least tint contrast the mist shader uses (yard_mist.wgsl). */
const MIN_CONTRAST = 0.2;

export interface YardScales {
  readonly store: ScaleStore;
  /** What the next frame's slice is drawn with. */
  frameScale: () => { lo: number; hi: number; measure: boolean };
  /** Route the renderer's extents into the automatic range. */
  bind: (renderer: YardRenderer) => void;
  /** The legends of what is on screen (page and exports). */
  legends: () => LegendModel[];
  /** Bring the legends and the range control up to date. */
  sync: () => void;
}

export function setupYardScales(
  params: VolumeParams,
  opts: { legendHost: HTMLElement; controlHost: HTMLElement; changed: () => void },
): YardScales {
  const store = new ScaleStore(params.scales);
  const view = new LegendView(opts.legendHost);
  /** The limits of the frame on screen, so the legend names the colours drawn. */
  let drawn: { field: ScaleFieldId; range: ResolvedRange } | null = null;

  const markOf = (field: ScaleFieldId) =>
    ambientMark(field, { tAmb: params.tAmb, rhAmb: params.rhAmb, windSpeed: params.windSpeed });

  function legends(): LegendModel[] {
    const cvd = viewPrefs.palette === 'cvd';
    const out: LegendModel[] = [];
    const field = params.sideField;
    if (sliceShown(params)) {
      const range = drawn?.field === field ? drawn.range : store.range(field);
      out.push(buildLegend(field, range, cvd, markOf(field)));
    }
    if (params.showThermal && params.showVolume && params.viewMode !== 'side') {
      const c = Math.max(params.volumeContrast, MIN_CONTRAST);
      out.push(buildLegend('temp', { lo: -c, hi: c, mode: 'typed' }, cvd, markOf('temp'), 'Mist tint · ', 'tint contrast'));
    }
    return out;
  }

  const control = createRangeControl(opts.controlHost, store, {
    field: () => (sliceShown(params) ? params.sideField : null),
    changed: () => {
      drawn = null;
      opts.changed();
    },
  });

  return {
    store,
    frameScale() {
      const field = params.sideField;
      const measure = sliceShown(params) && store.wantsExtent(field);
      if (!measure) store.drop('yard');
      const range = store.range(field);
      drawn = { field, range };
      return { lo: range.lo, hi: range.hi, measure };
    },
    bind(renderer) {
      renderer.onExtent = (field, extent) => store.setExtent('yard', field, extent);
    },
    legends,
    sync() {
      view.update(legends());
      control.sync();
    },
  };
}

/**
 * The colour ranges a page is drawing with: the settings (shared by every view
 * that shows a field, so A/B stay comparable) and the automatic ranges, fed by
 * the extents each view measured.
 */

import {
  AutoRange, SCALE_FIELDS, rangeSetting, resolveRange, unionExtent,
  type Extent, type ResolvedRange, type ScaleFieldId, type ScaleSettings,
} from './fields';

export class ScaleStore {
  /** Saved with the state; change in place (the views hold this object). */
  readonly settings: ScaleSettings;
  readonly auto = new AutoRange();
  /** The last extent each view (A, B, yard) reported, and of which field. */
  private readonly measured = new Map<string, { field: ScaleFieldId; extent: Extent }>();

  constructor(settings: ScaleSettings = {}, private readonly clock: () => number = () => performance.now() / 1000) {
    this.settings = settings;
  }

  /** `view` measured `field` (null: no fluid cell). The views showing one field share their union. */
  setExtent(view: string, field: ScaleFieldId, extent: Extent | null): void {
    if (!extent) {
      this.measured.delete(view);
      return;
    }
    this.measured.set(view, { field, extent });
    let union: Extent | null = null;
    for (const m of this.measured.values()) if (m.field === field) union = unionExtent(union, m.extent);
    this.auto.setExtent(field, union!, this.clock());
  }

  /** Forget a view's extent (it is gone, or it shows something else now). */
  drop(view: string): void {
    this.measured.delete(view);
  }

  range(field: ScaleFieldId): ResolvedRange {
    return resolveRange(this.settings, field, this.auto, this.clock());
  }

  /**
   * Harness and GPU checks: the automatic limits of `field` from the extent the
   * frame `step` draws reports, unsmoothed. The field's setting is put back.
   */
  async measureAuto(field: ScaleFieldId, step: () => Promise<unknown>): Promise<{ lo: number; hi: number }> {
    const prev = this.settings[field];
    const [lo, hi] = SCALE_FIELDS[field].fixed;
    this.settings[field] = { mode: 'auto', lo, hi };
    this.auto.clear();
    try {
      await step();
      // The readback is delivered a little after the frame.
      for (let tries = 0; tries < 500; tries++) {
        const r = this.auto.range(field, this.clock());
        if (r) return { lo: r[0], hi: r[1] };
        await new Promise((resolve) => setTimeout(resolve, 20));
      }
      throw new Error(`no extent of ${field} arrived`);
    } finally {
      if (prev) this.settings[field] = prev;
      else delete this.settings[field];
      this.auto.clear();
    }
  }

  /** The views must measure this field's extent. */
  wantsExtent(field: ScaleFieldId): boolean {
    return rangeSetting(this.settings, field).mode === 'auto';
  }
}

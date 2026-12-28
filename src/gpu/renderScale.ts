/**
 * Render resolution that follows the GPU's load.
 *
 * The governor picks one of a few scales of the canvas's own resolution
 * (width and height), so that a frame's GPU work fits a 60 fps frame. It
 * changes how many pixels are drawn and nothing else: grid, drop pool and
 * every simulated value belong to the quality tier (src/gpu/tiers.ts).
 *
 * With `timestamp-query` it knows what a frame costs and what part of that
 * follows the pixel count, so it can tell whether a sharper scale would fit
 * before trying it ({@link RenderScaleGovernor.sample}). Without, it only
 * sees how often frames appear, which vsync hides ({@link RenderScaleGovernor.frame}):
 * it tries, checks whether that helped, and remembers what did not.
 */

/** Sharpest first. */
export const RENDER_SCALES = [1, 0.85, 0.7, 0.6, 0.5] as const;

/** GPU ms per displayed frame to stay under: a 60 fps frame less the browser's own share. */
export const GPU_BUDGET_MS = 15;
/** A sharper scale must fit this share of the budget, so that taking it cannot call for going back. */
const RAISE_SHARE = 0.85;
/** Below this share of the frame, drawing fewer pixels would not buy enough to be worth the blur. */
const PIXEL_SHARE = 0.2;
/** Profiler samples in a row (about two a second) before a change. */
const LOWER_AFTER = 3;
const RAISE_AFTER = 6;

/** Without timestamps: frames per window, and the frame interval (ms) that counts as slow (under 45 fps). */
const WINDOW_FRAMES = 60;
const SLOW_MS = 22;
const SLOW_WINDOWS = 2;
const GOOD_WINDOWS = 10;
/** An interval has to shrink by this much for fewer pixels to have helped. */
const HELPED = 0.95;

/** GPU time of one displayed frame. */
export interface FrameCost {
  /** Passes whose cost follows the pixel count. */
  pixelMs: number;
  /** Everything else. */
  otherMs: number;
}

const LAST = RENDER_SCALES.length - 1;

export class RenderScaleGovernor {
  private index = 0;
  private over = 0;
  private under = 0;
  /** Samples to skip after a change (one may still be in flight at the old size). */
  private settling = 0;

  private frames = 0;
  private sum = 0;
  private slowWindows = 0;
  private goodWindows = 0;
  /** Lowering in progress: where it started, and the interval there. */
  private lowering: { from: number; ms: number } | null = null;
  /** The last change was a try at a sharper scale. */
  private raised = false;
  /** Scales found useless to go below, or too slow to go above. */
  private coarsest = LAST;
  private sharpest = 0;

  get scale(): number {
    return RENDER_SCALES[this.index]!;
  }

  /** The load changed for a known reason (canvas size, tier): forget what was learnt about the old one. */
  reset(): void {
    this.over = this.under = 0;
    this.frames = this.sum = 0;
    this.slowWindows = this.goodWindows = 0;
    this.lowering = null;
    this.raised = false;
    this.coarsest = LAST;
    this.sharpest = 0;
  }

  /** A profiler sample; true when the scale changed. */
  sample({ pixelMs, otherMs }: FrameCost): boolean {
    if (this.settling > 0) {
      this.settling--;
      return false;
    }
    // At another scale, if the pixel passes cost in proportion to the pixels.
    // Part of them does not, so this is the most a sharper scale can cost and
    // the least a coarser one can.
    const pixelAt = (i: number) => pixelMs * (RENDER_SCALES[i]! / this.scale) ** 2;
    const over = (i: number) => {
      const total = otherMs + pixelAt(i);
      return total > GPU_BUDGET_MS && pixelAt(i) > PIXEL_SHARE * total;
    };
    this.over = this.index < LAST && over(this.index) ? this.over + 1 : 0;
    this.under = this.index > 0 && otherMs + pixelAt(this.index - 1) <= GPU_BUDGET_MS * RAISE_SHARE ? this.under + 1 : 0;
    if (this.over >= LOWER_AFTER) {
      let to = this.index + 1;
      while (to < LAST && over(to)) to++;
      return this.move(to);
    }
    if (this.under >= RAISE_AFTER) return this.move(this.index - 1);
    return false;
  }

  /** Without timestamps: a displayed frame came `ms` after the last one; true when the scale changed. */
  frame(ms: number): boolean {
    this.sum += Math.min(ms, 100);
    if (++this.frames < WINDOW_FRAMES) return false;
    const mean = this.sum / this.frames;
    this.frames = this.sum = 0;
    return mean > SLOW_MS ? this.slowWindow(mean) : this.goodWindow();
  }

  private slowWindow(mean: number): boolean {
    this.goodWindows = 0;
    if (this.raised) {
      this.sharpest = this.index + 1;
      return this.move(this.sharpest);
    }
    if (this.lowering) {
      // Vsync rounds intervals up, so a small step may show nothing: judge at the bottom.
      if (this.index < this.coarsest) return this.move(this.index + 1);
      const { from, ms } = this.lowering;
      this.lowering = null;
      if (mean <= ms * HELPED) return false;
      this.coarsest = from;
      return this.move(from);
    }
    if (++this.slowWindows < SLOW_WINDOWS || this.index >= this.coarsest) return false;
    this.lowering = { from: this.index, ms: mean };
    return this.move(this.index + 1);
  }

  private goodWindow(): boolean {
    this.slowWindows = 0;
    this.lowering = null;
    this.raised = false;
    if (++this.goodWindows < GOOD_WINDOWS || this.index <= this.sharpest) return false;
    const changed = this.move(this.index - 1);
    this.raised = true;
    return changed;
  }

  private move(index: number): boolean {
    this.over = this.under = 0;
    this.slowWindows = this.goodWindows = 0;
    this.settling = 1;
    this.raised = false;
    if (index === this.index) return false;
    this.index = index;
    return true;
  }
}

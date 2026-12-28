/**
 * How many simulation frames a displayed frame runs.
 *
 * A simulation frame is a fixed `dt × substeps` of sim time, so a run is a
 * function of its frame count and never of the display. This clock only
 * decides *when* those frames run: it collects the real time that passed and
 * hands it out in whole simulation frames, so a run takes the same real time
 * on a 30, 60 or 144 Hz display.
 *
 * It never spirals. A displayed frame longer than {@link LONGEST_FRAME}
 * counts as that long, and when catching up is itself what makes the frames
 * long, the clock stops catching up for a while. The sim then runs slower
 * than real time ({@link FrameClock.kept}) instead of the page freezing.
 */

/** Speeds the panels offer (× real time). */
export const SPEEDS = [0.25, 0.5, 1, 2] as const;

/** Real time one displayed frame may hand to the sim (s): below 24 fps the sim slows down. */
export const LONGEST_FRAME = 1 / 24;
/** Simulation frames one displayed frame may run. */
export const MAX_STEPS = 8;
/**
 * A simulation frame runs this fraction of a frame early. Vsync timestamps
 * jitter; without it a 60 Hz display would sometimes run 0 frames, then 2.
 */
const SNAP = 1 / 8;
/** Long displayed frames in a row, each running several simulation frames, before the clock stops catching up. */
const OVERLOAD_FRAMES = 4;
/** Seconds until it tries to catch up again: doubles each time that fails. */
const RETRY_MIN = 2;
const RETRY_MAX = 32;
/** Shares of sim time are measured over this much real time (s); below `ON_TIME` twice in a row is "behind". */
const WINDOW = 1;
const ON_TIME = 0.9;

export class FrameClock {
  /** Sim seconds per real second. */
  speed = 1;
  /** Share of the sim time asked for that ran, over the last second (1: keeping up). */
  kept = 1;

  /** Sim time handed out but not run yet (s); slightly negative after a frame that ran early. */
  private owed = 0;
  /** Simulation frames of the last displayed frame. */
  private ran = 0;
  private limit = MAX_STEPS;
  private slowFrames = 0;
  private retry = RETRY_MIN;
  private retryIn = 0;
  private calm = 0;
  private wanted = 0;
  private lost = 0;
  private lateWindows = 0;

  /** The machine cannot run the sim at {@link speed} (sustained, not one slow frame). */
  get behind(): boolean {
    return this.lateWindows >= 2;
  }

  /**
   * `elapsed` real seconds passed since the last displayed frame: how many
   * simulation frames of `step` sim seconds to run now.
   */
  advance(elapsed: number, step: number): number {
    if (!(elapsed > 0) || !(step > 0)) {
      this.ran = 0;
      return 0;
    }
    this.watchLoad(elapsed);
    const real = Math.min(elapsed, LONGEST_FRAME);
    this.owed += real * this.speed;
    const due = Math.max(0, Math.floor(this.owed / step + SNAP));
    // What the limit cuts off is dropped, not run later.
    this.owed -= due * step;
    this.ran = Math.min(due, this.limit);
    this.measure(elapsed * this.speed, (elapsed - real) * this.speed + (due - this.ran) * step);
    return this.ran;
  }

  /** The sim is not running (paused, or the page was hidden): forget the time that passes. */
  rest(): void {
    this.owed = 0;
    this.ran = 0;
    this.slowFrames = 0;
    this.wanted = 0;
    this.lost = 0;
    this.lateWindows = 0;
    this.kept = 1;
  }

  /** `elapsed` is what the previous displayed frame, with its `ran` simulation frames, took. */
  private watchLoad(elapsed: number): void {
    if (elapsed <= LONGEST_FRAME) this.slowFrames = 0;
    else if (this.ran > 1) this.slowFrames++;
    if (this.slowFrames >= OVERLOAD_FRAMES) {
      this.limit = Math.max(1, this.ran >> 1);
      this.slowFrames = 0;
      this.calm = 0;
      this.retryIn = this.retry;
      this.retry = Math.min(RETRY_MAX, this.retry * 2);
    } else if (this.limit < MAX_STEPS) {
      this.retryIn -= elapsed;
      if (this.retryIn <= 0) this.limit = MAX_STEPS;
    } else {
      this.calm += elapsed;
      if (this.calm > RETRY_MAX) this.retry = RETRY_MIN;
    }
  }

  private measure(wanted: number, lost: number): void {
    this.wanted += wanted;
    this.lost += lost;
    if (this.wanted < WINDOW * this.speed) return;
    this.kept = 1 - this.lost / this.wanted;
    this.lateWindows = this.kept < ON_TIME ? this.lateWindows + 1 : 0;
    this.wanted = 0;
    this.lost = 0;
  }
}

/** Due every `n` counts (and at every new count while `eager`), whatever the counter's stride. */
export class CountInterval {
  private last = 0;

  constructor(private readonly n: number) {}

  due(count: number, eager = false): boolean {
    if (count === this.last) return false;
    // A smaller count: the run was reset.
    if (!eager && count > this.last && count - this.last < this.n) return false;
    this.last = count;
    return true;
  }
}

// The fixed-step clock: the same sim time per real second on every display,
// and no spiral when the machine cannot keep up.
import { describe, expect, it } from 'vitest';
import { CountInterval, FrameClock, LONGEST_FRAME, MAX_STEPS } from '../../src/gpu/frameClock';

const STEP = 1 / 60; // dt 1/120 × 2 substeps

/** Displayed frames at `hz` for `seconds`, each up to `jitter` s early or late; the steps of each. */
function play(clock: FrameClock, hz: number, seconds: number, { step = STEP, jitter = 0 } = {}): number[] {
  const steps: number[] = [];
  let last = 0;
  for (let i = 1; i <= Math.round(hz * seconds); i++) {
    const now = i / hz + jitter * Math.sin(i * 12.9898);
    steps.push(clock.advance(now - last, step));
    last = now;
  }
  return steps;
}
const sum = (xs: readonly number[]) => xs.reduce((a, b) => a + b, 0);

describe('FrameClock', () => {
  for (const hz of [30, 60, 90, 120, 144, 240]) {
    it(`runs real time at ${hz} Hz`, () => {
      const clock = new FrameClock();
      expect(sum(play(clock, hz, 10)) * STEP).toBeCloseTo(10, 1);
      expect(clock.behind).toBe(false);
      expect(clock.kept).toBeCloseTo(1, 6);
    });
  }

  it('follows the speed setting at any refresh rate', () => {
    for (const hz of [30, 60, 144]) {
      for (const speed of [0.25, 0.5, 2]) {
        const clock = new FrameClock();
        clock.speed = speed;
        expect(sum(play(clock, hz, 10)) * STEP, `${speed}× at ${hz} Hz`).toBeCloseTo(10 * speed, 1);
        expect(clock.behind).toBe(false);
      }
    }
  });

  it('runs exactly one frame per refresh at 60 Hz, through vsync jitter', () => {
    const steps = play(new FrameClock(), 60, 10, { jitter: 0.0009 });
    expect(new Set(steps)).toEqual(new Set([1]));
  });

  it('alternates evenly at 120 Hz', () => {
    const steps = play(new FrameClock(), 120, 2, { jitter: 0.0005 });
    for (let i = 0; i + 1 < steps.length; i += 2) expect(steps[i]! + steps[i + 1]!).toBe(1);
  });

  it('keeps real time for other frame lengths', () => {
    for (const step of [1 / 480, 1 / 90, 1 / 30, 0.2]) {
      expect(sum(play(new FrameClock(), 60, 10, { step })) * step, `step ${step}`).toBeGreaterThan(9.7);
    }
  });

  it('drops the time of one long frame instead of catching up', () => {
    const clock = new FrameClock();
    play(clock, 60, 1);
    expect(clock.advance(5, STEP)).toBeLessThanOrEqual(Math.ceil(LONGEST_FRAME / STEP));
    expect(sum(play(clock, 60, 1))).toBeLessThanOrEqual(61);
    // One slow frame is not "this GPU cannot keep up".
    expect(clock.behind).toBe(false);
  });

  it('never runs more than MAX_STEPS', () => {
    const clock = new FrameClock();
    clock.speed = 2;
    expect(Math.max(...play(clock, 60, 1, { step: 1 / 480 }))).toBe(MAX_STEPS);
  });

  /** A GPU that takes `sim` s per simulation frame and `draw` s per displayed one, on a 60 Hz display. */
  function load(clock: FrameClock, sim: number, draw: number, seconds: number) {
    const intervals: number[] = [];
    let steps = 0;
    let ran = 0;
    for (let t = 0; t < seconds;) {
      const dt = Math.max(1, Math.ceil(((draw + ran * sim) * 60) - 1e-9)) / 60;
      ran = clock.advance(dt, STEP);
      steps += ran;
      t += dt;
      intervals.push(dt);
    }
    return { rate: (steps * STEP) / seconds, fps: intervals.length / seconds };
  }

  it('stops catching up when that is what makes the frames slow', () => {
    const clock = new FrameClock();
    const { rate, fps } = load(clock, 0.05, 0.01, 60);
    // One simulation frame per displayed one gives 15 fps; three each would give 6.
    expect(fps).toBeGreaterThan(13);
    expect(rate).toBeLessThan(0.4);
    expect(clock.behind).toBe(true);
    expect(clock.kept).toBeLessThan(0.5);
  });

  it('is back at real time soon after a heavy load ends', () => {
    const clock = new FrameClock();
    load(clock, 0.05, 0.01, 60);
    play(clock, 60, 33);
    expect(sum(play(clock, 30, 10)) * STEP).toBeCloseTo(10, 1);
    expect(clock.behind).toBe(false);
  });

  it('forgets the time that passes while the sim rests', () => {
    const clock = new FrameClock();
    play(clock, 144, 1);
    clock.rest();
    expect(clock.advance(0, STEP)).toBe(0);
    expect(clock.advance(STEP, STEP)).toBe(1);
  });
});

describe('CountInterval', () => {
  it('is due every n counts whatever the stride, and never twice for one count', () => {
    const every = new CountInterval(6);
    expect([0, 1, 5, 6, 6, 8, 13, 15, 19].filter((c) => every.due(c))).toEqual([6, 13, 19]);
  });
  it('is due after a reset, and at each new count while eager', () => {
    const every = new CountInterval(6);
    every.due(100);
    expect(every.due(2)).toBe(true);
    expect(every.due(3, true)).toBe(true);
    expect(every.due(3, true)).toBe(false);
  });
});

import type { FrameClock } from './frameClock';
import { SPEEDS } from './frameClock';
import { RENDER_SCALES } from './renderScale';
import { parseScaleChoice, type ScaleChoice } from './tierSettings';

/** What both panels share about the frame loop: speed, single step, render resolution. */

interface LoopApp {
  readonly clock: FrameClock;
  readonly renderScale: number;
  readonly scaleChoice: ScaleChoice;
  readonly width: number;
  readonly height: number;
  setRenderScale: (choice: ScaleChoice) => void;
  stepOnce: () => void;
}

const SPEED_LABEL: Readonly<Record<number, string>> = { 0.25: '¼×', 0.5: '½×', 1: '1×', 2: '2×' };
const speedLabel = (speed: number): string => SPEED_LABEL[speed] ?? `${speed}×`;
const percent = (x: number): string => `${Math.round(x * 100)} %`;

/** One line for the HUD: the sim's speed against the wall clock, and whether the machine keeps up. */
export function describeSpeed(clock: Pick<FrameClock, 'speed' | 'kept' | 'behind'>, paused: boolean): string {
  if (paused) return 'paused';
  const asked = clock.speed === 1 ? 'real time' : `${speedLabel(clock.speed)} real time`;
  if (!clock.behind) return asked;
  return `${(clock.speed * clock.kept).toFixed(2)}× real time (this GPU cannot keep up with ${speedLabel(clock.speed)})`;
}

/** One line for the HUD: the share of the canvas's resolution drawn, and its size in pixels. */
export function describeRenderScale(app: Pick<LoopApp, 'renderScale' | 'width' | 'height'>): string {
  return `${percent(app.renderScale)} · ${app.width} × ${app.height} px`;
}

/** Wire the speed menu, the Step button and the render-scale menu. `pause` pauses the sim (both scenarios). */
export function bindLoopControls(
  els: { speed: HTMLSelectElement; step: HTMLButtonElement; scale: HTMLSelectElement },
  app: LoopApp,
  pause: () => void,
): { sync: () => void } {
  for (const s of SPEEDS) els.speed.add(new Option(speedLabel(s), String(s)));
  els.speed.value = String(app.clock.speed);
  els.speed.addEventListener('change', () => {
    const v = Number(els.speed.value);
    if (SPEEDS.some((s) => s === v)) app.clock.speed = v;
  });
  els.step.addEventListener('click', () => {
    pause();
    app.stepOnce();
  });
  els.scale.add(new Option('Auto', 'auto'));
  for (const s of RENDER_SCALES) els.scale.add(new Option(percent(s), String(s)));
  els.scale.addEventListener('change', () => app.setRenderScale(parseScaleChoice(els.scale.value)));
  return { sync: () => { els.scale.value = String(app.scaleChoice); } };
}

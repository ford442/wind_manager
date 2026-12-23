import { burstTargetLabel, triggerBurst } from '../sim/burst';
import type { Params } from '../sim/params';
import { $, $button, $input, findById, isFormControl, setText } from './dom';

function isTypingTarget(el: EventTarget | null): boolean {
  return isFormControl(el) || (el instanceof HTMLElement && el.isContentEditable);
}

export function syncBurstUI(params: Params): void {
  const btn = findById('emit-burst', HTMLButtonElement);
  const status = findById('burst-status', HTMLElement);
  if (!btn || !status) return;

  // Sliders follow the params (a share link or replay may have changed them).
  const duration = findById('burst-duration', HTMLInputElement);
  const multiplier = findById('burst-multiplier', HTMLInputElement);
  if (duration && document.activeElement !== duration) {
    duration.value = String(params.burstDuration);
    setText('burst-duration-val', `${params.burstDuration.toFixed(2)} s`);
  }
  if (multiplier && document.activeElement !== multiplier) {
    multiplier.value = String(params.burstMultiplier);
    setText('burst-multiplier-val', `×${params.burstMultiplier}`);
  }

  const active = params.burstRemaining > 0;
  btn.classList.toggle('active', active);
  btn.disabled = params.emitters.length === 0;

  if (active) {
    status.textContent =
      `Bursting ${burstTargetLabel(params)} · ${params.burstRemaining.toFixed(2)} s · ×${params.burstMultiplier}`;
  } else if (params.emitters.length === 0) {
    status.textContent = 'Add an emitter to burst';
  } else {
    status.textContent =
      `Space or Burst — ${burstTargetLabel(params)} for ${params.burstDuration.toFixed(2)} s at ×${params.burstMultiplier}`;
  }
}

/** `onBurst`: a burst was triggered (the replay recorder logs it). */
export function setupBurst(params: Params, onBurst?: () => void): void {
  const btn = $button('emit-burst');
  const duration = $input('burst-duration');
  const durationVal = $('burst-duration-val');
  const multiplier = $input('burst-multiplier');
  const multiplierVal = $('burst-multiplier-val');

  const fire = () => {
    if (!triggerBurst(params)) return;
    onBurst?.();
    syncBurstUI(params);
  };

  btn.addEventListener('click', fire);

  duration.value = String(params.burstDuration);
  durationVal.textContent = `${params.burstDuration.toFixed(2)} s`;
  duration.addEventListener('input', () => {
    params.burstDuration = parseFloat(duration.value);
    durationVal.textContent = `${params.burstDuration.toFixed(2)} s`;
    syncBurstUI(params);
  });

  multiplier.value = String(params.burstMultiplier);
  multiplierVal.textContent = `×${params.burstMultiplier}`;
  multiplier.addEventListener('input', () => {
    params.burstMultiplier = parseFloat(multiplier.value);
    multiplierVal.textContent = `×${params.burstMultiplier}`;
    syncBurstUI(params);
  });

  window.addEventListener('keydown', (e) => {
    if (e.code !== 'Space' && e.key !== ' ') return;
    if (e.repeat || isTypingTarget(e.target)) return;
    e.preventDefault();
    fire();
  });

  syncBurstUI(params);
}

import type { GpuAppState } from './app';

/**
 * The `#gpu-error` panel both pages share. Hidden while the app runs; shows
 * why WebGPU is unavailable, that a lost device is being replaced, or that a
 * GPU error stopped the app, with a button that calls `GpuApp.restart`
 * (hidden while a recovery is under way).
 *
 * Markup: `<div id="gpu-error"><strong class="title"></strong>
 * <span class="msg"></span> <button class="restart" type="button"></button></div>`.
 */
export function bindGpuStatusPanel(
  el: HTMLElement,
  app: { restart: () => void; readonly generation: number },
): (state: GpuAppState, message: string) => void {
  const title = el.querySelector<HTMLElement>('.title');
  const msg = el.querySelector<HTMLElement>('.msg');
  const button = el.querySelector<HTMLButtonElement>('button.restart');
  button?.addEventListener('click', () => app.restart());
  return (state, message) => {
    const show = state === 'failed' || state === 'stopped' || state === 'recovering';
    el.style.display = show ? 'block' : 'none';
    if (!show) return;
    if (title) {
      // 'failed' after a device was ever ready means recovery gave up.
      title.textContent = state === 'stopped' ? 'GPU error.' :
        state === 'recovering' || app.generation > 0 ? 'GPU device lost.' : 'WebGPU unavailable.';
    }
    if (msg) msg.textContent = message;
    if (button) {
      button.hidden = state === 'recovering';
      button.textContent = state === 'failed' ? 'Retry' : 'Restart GPU';
    }
  };
}

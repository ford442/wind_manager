import { findById } from './dom';

export function setupHelp(): void {
  const panel = findById('help-panel', HTMLDetailsElement);
  if (!panel) return;

  if (new URLSearchParams(location.search).has('help')) {
    panel.open = true;
  }

  panel.querySelectorAll<HTMLElement>('[data-preset]').forEach((el) => {
    el.addEventListener('click', () => {
      const id = el.dataset.preset;
      if (!id) return;
      const select = findById('preset-select', HTMLSelectElement);
      const loadBtn = findById('preset-load', HTMLButtonElement);
      if (select && loadBtn) {
        select.value = id;
        select.dispatchEvent(new Event('change'));
        loadBtn.click();
        panel.open = false;
      }
    });
  });
}

import type { Params } from '../sim/params';
import { syncAdvancedUI } from './advanced';
import { applyPreset, presetHint, SIM_PRESETS } from '../sim/presets';
import { syncControlsUI } from './controls';
import { syncEmitterPanelUI } from './emitterPanel';
import { $, $button, $select, createEl } from './dom';

export function setupPresets(
  params: Params,
  {
    onApply,
  }: {
    onApply: () => void;
  },
): void {
  const select = $select('preset-select');
  const loadBtn = $button('preset-load');
  const hint = $('preset-hint');

  select.innerHTML = '';
  for (const preset of SIM_PRESETS) {
    select.appendChild(createEl('option', { value: preset.id, textContent: preset.label }));
  }

  function showHint(id: string): void {
    const preset = SIM_PRESETS.find((p) => p.id === id);
    hint.textContent = preset ? presetHint(preset, params) : '';
  }

  function loadSelected(): void {
    const preset = SIM_PRESETS.find((p) => p.id === select.value);
    if (!preset) return;
    applyPreset(params, preset);
    syncControlsUI(params);
    syncAdvancedUI(params);
    syncEmitterPanelUI(params);
    onApply();
    showHint(preset.id);
  }

  select.addEventListener('change', () => showHint(select.value));
  loadBtn.addEventListener('click', loadSelected);

  select.value = 'default';
  showHint('default');
}

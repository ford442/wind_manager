import type { InstrumentSettings } from '../instruments/layout';
import { $input } from '../ui/dom';

/** The panel inputs of the diagnostics settings (both pages use the same ids). */
export function bindInstrumentSettings(settings: InstrumentSettings, onChange: () => void): void {
  const bind = (id: string, key: keyof InstrumentSettings) => {
    const el = $input(id);
    el.value = String(settings[key]);
    el.addEventListener('change', () => {
      const v = Number(el.value);
      if (Number.isFinite(v) && v > 0) settings[key] = v;
      el.value = String(settings[key]);
      onChange();
    });
  };
  bind('inst-dtv', 'coldDtv');
  bind('inst-layer', 'layerH');
  bind('inst-gust', 'frontSpeed');
  bind('inst-k', 'froudeK');
}

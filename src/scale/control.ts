/**
 * The range control beside the legend: fixed, automatic or typed limits for
 * the field on screen. Native controls, so keyboard, touch and screen readers
 * work as for any form.
 */

import { createEl } from '../ui/dom';
import {
  RANGE_MODES, SCALE_FIELDS, isRangeMode, rangeProblem, rangeSetting, type RangeMode, type ScaleFieldId,
} from './fields';
import type { ScaleStore } from './store';

const MODE_LABEL: Readonly<Record<RangeMode, string>> = {
  fixed: 'Fixed', auto: 'Automatic', typed: 'Typed limits',
};

/** A limit as the number inputs show it (three significant digits). */
export function limitText(v: number): string {
  return String(Number(v.toPrecision(3)));
}

export interface RangeControl {
  /** Follow the field on screen (null: none) and its current limits. */
  sync: () => void;
}

export function createRangeControl(
  host: HTMLElement,
  store: ScaleStore,
  opts: { field: () => ScaleFieldId | null; changed: () => void },
): RangeControl {
  const mode = createEl('select', { id: 'scale-mode' });
  for (const m of RANGE_MODES) mode.add(new Option(MODE_LABEL[m], m));
  const limit = (id: string) => createEl('input', { id, type: 'number', inputMode: 'decimal' });
  const lo = limit('scale-lo');
  const hi = limit('scale-hi');
  const error = createEl('span', { className: 'scale-error' });
  error.setAttribute('role', 'alert');
  const field = createEl('span', { className: 'scale-field' });
  const box = createEl('fieldset', { className: 'scale-range' });
  const legend = createEl('legend', { textContent: 'Colour range: ' });
  legend.append(field);
  const labelled = (text: string, control: HTMLElement) => {
    const l = createEl('label', { textContent: `${text} ` });
    l.append(control);
    return l;
  };
  box.append(legend, labelled('Mode', mode), labelled('Lower', lo), labelled('Upper', hi), error);
  host.replaceChildren(box);

  mode.addEventListener('change', () => {
    const id = opts.field();
    if (!id || !isRangeMode(mode.value)) return;
    const spec = SCALE_FIELDS[id];
    const prev = rangeSetting(store.settings, id);
    let { lo: tLo, hi: tHi } = prev;
    if (mode.value === 'typed') {
      // Start from what is on screen.
      const shown = store.range(id);
      tLo = Number(limitText(shown.lo));
      tHi = Number(limitText(shown.hi));
      if (rangeProblem(spec, tLo, tHi)) [tLo, tHi] = spec.fixed;
    }
    store.settings[id] = { mode: mode.value, lo: tLo, hi: tHi };
    error.textContent = '';
    opts.changed();
    sync();
  });

  for (const input of [lo, hi]) {
    input.addEventListener('change', () => {
      const id = opts.field();
      if (!id) return;
      const spec = SCALE_FIELDS[id];
      const a = lo.value.trim() === '' ? NaN : Number(lo.value);
      const b = hi.value.trim() === '' ? NaN : Number(hi.value);
      const problem = rangeProblem(spec, a, b);
      error.textContent = problem ?? '';
      input.setAttribute('aria-invalid', String(Boolean(problem)));
      if (problem) return;
      lo.removeAttribute('aria-invalid');
      hi.removeAttribute('aria-invalid');
      store.settings[id] = { mode: 'typed', lo: a, hi: b };
      opts.changed();
    });
  }

  let shownField: ScaleFieldId | null | undefined;
  function sync(): void {
    const id = opts.field();
    host.hidden = id === null;
    if (id !== shownField) {
      shownField = id;
      error.textContent = '';
      lo.removeAttribute('aria-invalid');
      hi.removeAttribute('aria-invalid');
    }
    if (!id) return;
    const spec = SCALE_FIELDS[id];
    const setting = rangeSetting(store.settings, id);
    const typed = setting.mode === 'typed';
    if (field.textContent !== `${spec.label} (${spec.unit})`) field.textContent = `${spec.label} (${spec.unit})`;
    if (document.activeElement !== mode) mode.value = setting.mode;
    const shown = store.range(id);
    for (const [input, v] of [[lo, shown.lo], [hi, shown.hi]] as const) {
      input.step = String(spec.step);
      input.disabled = !typed;
      // Do not overwrite what is being typed, nor a rejected entry still shown with its reason.
      if (document.activeElement === input || (typed && error.textContent)) continue;
      const text = limitText(v);
      if (input.value !== text) input.value = text;
    }
  }

  return { sync };
}

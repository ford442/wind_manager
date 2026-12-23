import {
  previewAdvancedWarnings,
  resetAdvancedToDefaults,
  sanitizeAdvancedParams,
  type AdvancedKey,
} from '../sim/advanced';
import type { Params } from '../sim/params';
import { PHYSICS_SCHEMA, type NumericPhysicsKey } from '../physics/params';
import { $, $input, setText } from './dom';

type SliderSpec = {
  id: string;
  key: AdvancedKey;
  min: number;
  max: number;
  step: number;
  fmt: (v: number, p: Params) => string;
};

/** A slider for one of the shared physics settings: range, step and format from the schema. */
const physics = (id: string, key: AdvancedKey & NumericPhysicsKey): SliderSpec => {
  const s = PHYSICS_SCHEMA[key];
  return { id, key, min: s.min, max: s.max, step: s.step, fmt: (v) => s.format(v) };
};

const SLIDERS: SliderSpec[] = [
  physics('adv-dt', 'dt'),
  physics('adv-substeps', 'substeps'),
  physics('adv-pressure', 'pressureCycles'),
  physics('adv-damp', 'damp'),
  physics('adv-relax', 'relax'),
  {
    id: 'adv-domain-w',
    key: 'domainW',
    min: 8,
    max: 40,
    step: 0.5,
    fmt: (v) => `${v.toFixed(1)} m`,
  },
  {
    id: 'adv-domain-h',
    key: 'domainH',
    min: 4,
    max: 12,
    step: 0.25,
    fmt: (v) => `${v.toFixed(2)} m`,
  },
  {
    id: 'adv-nx',
    key: 'nx',
    min: 128,
    max: 512,
    step: 8,
    fmt: (v) => `${v}`,
  },
  {
    id: 'adv-ny',
    key: 'ny',
    min: 64,
    max: 256,
    step: 8,
    fmt: (v) => `${v}`,
  },
];

function setAdvancedParam(params: Params, key: AdvancedKey, value: number): void {
  params[key] = value;
}

function cellLabel(p: Params): string {
  const h = (p.domainW / p.nx) * 1000;
  return `cell ≈ ${h.toFixed(1)} mm · ${p.nx}×${p.ny}`;
}

function showMessages(warnings: string[], adjusted: string[], extra?: string): void {
  const el = $('advanced-warnings');
  const parts: string[] = [];
  if (extra) parts.push(extra);
  for (const a of adjusted) parts.push(`↳ ${a}`);
  for (const w of warnings) parts.push(`⚠ ${w}`);
  el.textContent = parts.join('\n');
  el.classList.toggle('has-warn', warnings.length > 0 || adjusted.length > 0 || !!extra);
}

/** The input's range comes from the spec (before any value is written: a value is snapped to the step). */
function applyRange(el: HTMLInputElement, spec: SliderSpec): void {
  el.min = String(spec.min);
  el.max = String(spec.max);
  el.step = String(spec.step);
}

export function syncAdvancedUI(params: Params): void {
  for (const spec of SLIDERS) {
    const el = $input(spec.id);
    const label = $(spec.id + '-val');
    applyRange(el, spec);
    const val = params[spec.key];
    el.value = String(val);
    label.textContent = spec.fmt(val, params);
  }
  setText('adv-cell-val', cellLabel(params));
  showMessages(previewAdvancedWarnings(params), []);
}

export function setupAdvanced(
  params: Params,
  {
    onApply,
    onPause,
  }: {
    onApply: (result: ReturnType<typeof sanitizeAdvancedParams>) => void;
    onPause: () => void;
  },
): { notifyInstability: (message: string) => void } {
  for (const spec of SLIDERS) {
    const el = $input(spec.id);
    const label = $(spec.id + '-val');
    applyRange(el, spec);
    el.addEventListener('input', () => {
      const raw = parseFloat(el.value);
      const value =
        spec.key === 'substeps' || spec.key === 'pressureCycles' || spec.key === 'nx' || spec.key === 'ny'
          ? Math.round(raw)
          : raw;
      setAdvancedParam(params, spec.key, value);
      label.textContent = spec.fmt(params[spec.key], params);
      setText('adv-cell-val', cellLabel(params));
      showMessages(previewAdvancedWarnings(params), []);
    });
  }

  $('advanced-reset').addEventListener('click', () => {
    resetAdvancedToDefaults(params);
    syncAdvancedUI(params);
    showMessages([], [], 'Advanced values reset — click Apply to run.');
  });

  $('advanced-apply').addEventListener('click', () => {
    const prev = { nx: params.nx, ny: params.ny };
    const result = sanitizeAdvancedParams(params, prev);
    syncAdvancedUI(params);
    showMessages(result.warnings, result.adjusted, 'Applied — simulation reset.');
    onApply(result);
  });

  syncAdvancedUI(params);

  return {
    notifyInstability(message: string) {
      onPause();
      showMessages(
        previewAdvancedWarnings(params),
        [],
        `⛔ ${message} Simulation paused — try smaller dt, more substeps, or more pressure cycles.`,
      );
    },
  };
}

export type AdvancedControls = ReturnType<typeof setupAdvanced>;

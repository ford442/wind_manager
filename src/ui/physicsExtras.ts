import { PHYSICS_SCHEMA, type NumericPhysicsKey, type PhysicsKey, type PhysicsParams } from '../physics/params';
import { formatPhysics, physicsRange } from './physicsRange';

/**
 * The "Extended physics" panel of both apps, built from the shared schema
 * (src/physics/params.ts): one toggle per term and the term's sliders under
 * it, shown only while the term is on. Each app adds its own rows (the slice's
 * terrain and sun angle; the volume's sun is the renderer's).
 */

type BooleanPhysicsKey = Exclude<PhysicsKey, NumericPhysicsKey>;

export interface ExtraGroup {
  readonly toggle: BooleanPhysicsKey;
  readonly sliders: readonly NumericPhysicsKey[];
  /** One line under the toggle (formula / caveat). */
  readonly note: string;
  /** Shown inside this term's body (an earlier group): it only runs with that term on. */
  readonly requires?: BooleanPhysicsKey;
}

export const EXTRA_GROUPS: readonly ExtraGroup[] = [
  {
    toggle: 'turbulence', sliders: ['smagorinskyCs'],
    note: 'ν_t = (C_s Δ)² |S| — subgrid eddies mix the cold outflow with warm air and drain its energy.',
  },
  {
    toggle: 'vortConfinement', sliders: ['vortEps'],
    note: 'Not physics: f = ε Δ (N × ω) puts back eddies the grid smooths away.',
  },
  {
    toggle: 'canopyDrag', sliders: ['canopyCd', 'canopyLad'],
    note: 'F = −C_d · LAD · |u| u in crowns; leaves catch spray and evaporate it.',
  },
  {
    toggle: 'coalescence', sliders: ['coalescenceEff'],
    note: 'Drops sharing a cell merge with K = E π (r₁ + r₂)² |Δv|.',
  },
  {
    toggle: 'surfaceEnergy', sliders: ['sunFlux'],
    note: 'Sun-heated ground skin: C dT_s/dt = SW − LW − H − G − LE.',
  },
  {
    toggle: 'soilColumn', sliders: ['soilMoisture'], requires: 'surfaceEnergy',
    note: '40 cm of loam in 4 layers under the skin store water and heat: spray soaks in, drains and evaporates later.',
  },
];

export type PanelStyle = 'slice' | 'volume';

/** An app-specific row under a group: built once, synced with the panel. */
export interface ExtraRow {
  /** The group it belongs under (shown with it), or null for always shown. */
  readonly group: BooleanPhysicsKey | null;
  readonly el: HTMLElement;
  readonly sync: () => void;
}

function toggleRow(style: PanelStyle, label: string, title: string): { row: HTMLElement; input: HTMLInputElement } {
  const input = document.createElement('input');
  input.type = 'checkbox';
  if (style === 'slice') {
    const row = document.createElement('div');
    row.className = 'toggle-row';
    row.style.marginBottom = '6px';
    const span = document.createElement('span');
    span.textContent = label;
    row.append(input, span);
    row.title = title;
    return { row, input };
  }
  const row = document.createElement('label');
  row.className = 'row';
  row.textContent = `${label} `;
  row.title = title;
  row.append(input);
  return { row, input };
}

/** A labelled range input in the app's style; `val` shows the formatted value. */
export function rangeRow(style: PanelStyle, label: string): { row: HTMLElement; input: HTMLInputElement; val: HTMLElement } {
  const input = document.createElement('input');
  input.type = 'range';
  const val = document.createElement('span');
  if (style === 'slice') {
    const row = document.createElement('div');
    row.className = 'slider';
    const head = document.createElement('div');
    head.className = 'row';
    const name = document.createElement('span');
    name.textContent = label;
    head.append(name, val);
    row.append(head, input);
    return { row, input, val };
  }
  const row = document.createElement('label');
  row.className = 'row';
  row.textContent = `${label} `;
  val.className = 'val';
  row.append(input, val);
  return { row, input, val };
}

/** A labelled select in the app's style. */
export function selectRow(style: PanelStyle, label: string): { row: HTMLElement; select: HTMLSelectElement } {
  const select = document.createElement('select');
  const row = document.createElement(style === 'slice' ? 'div' : 'label');
  if (style === 'slice') {
    row.className = 'slider';
    const head = document.createElement('div');
    head.className = 'row';
    const name = document.createElement('span');
    name.textContent = label;
    head.append(name);
    row.append(head, select);
  } else {
    row.className = 'row';
    row.textContent = `${label} `;
    row.append(select);
  }
  return { row, select };
}

function noteEl(style: PanelStyle, text: string): HTMLElement {
  const el = document.createElement('div');
  el.className = 'hint';
  el.textContent = text;
  if (style === 'slice') {
    el.style.fontSize = '11px';
    el.style.opacity = '0.75';
    el.style.margin = '0 0 8px 22px';
  }
  return el;
}

/**
 * Fill `host` with the extended-physics controls bound to `params`. `onChange`
 * runs after every edit (share links, UI sync). Returns the sync function that
 * re-reads `params` into the controls (after a preset or a loaded state).
 */
export function buildPhysicsExtras(
  host: HTMLElement,
  params: PhysicsParams,
  style: PanelStyle,
  extras: readonly ExtraRow[] = [],
  onChange: () => void = () => {},
): () => void {
  const syncers: (() => void)[] = [];
  const bodies = new Map<BooleanPhysicsKey, HTMLElement>();
  for (const g of EXTRA_GROUPS) {
    const spec = PHYSICS_SCHEMA[g.toggle];
    const { row, input } = toggleRow(style, spec.label, spec.doc);
    const parent = (g.requires && bodies.get(g.requires)) || host;
    parent.append(row);
    const body = document.createElement('div');
    body.append(noteEl(style, g.note));
    for (const key of g.sliders) {
      const s = PHYSICS_SCHEMA[key];
      const r = rangeRow(style, s.label);
      physicsRange(r.input, key);
      r.input.title = s.doc;
      r.input.addEventListener('input', () => {
        params[key] = Number(r.input.value);
        r.val.textContent = formatPhysics(key, params[key]);
        onChange();
      });
      body.append(r.row);
      syncers.push(() => {
        r.input.value = String(params[key]);
        r.val.textContent = formatPhysics(key, params[key]);
      });
    }
    for (const x of extras.filter((e) => e.group === g.toggle)) {
      body.append(x.el);
      syncers.push(x.sync);
    }
    parent.append(body);
    bodies.set(g.toggle, body);
    const show = () => { body.style.display = params[g.toggle] ? '' : 'none'; };
    input.addEventListener('change', () => {
      params[g.toggle] = input.checked;
      show();
      onChange();
    });
    syncers.push(() => {
      input.checked = params[g.toggle];
      show();
    });
  }
  for (const x of extras.filter((e) => e.group === null)) {
    host.append(x.el);
    syncers.push(x.sync);
  }
  const sync = () => { for (const s of syncers) s(); };
  sync();
  return sync;
}

import { createEl } from '../ui/dom';
import { EXAMPLE_SCENES } from './defaults';
import type { ObjectPatch, SceneEditor } from './editor';
import {
  BOX_KINDS, KIND_LABEL, MAX_BASE, SIZE_LIMITS, STYLES, objectName, type BoxKind, type BoxObject, type SceneObject,
} from './objects';

/**
 * The scene editor's controls, the same on both pages: edit mode, adding,
 * undo, examples, a list of the objects and number fields for the selected one.
 * Everything the canvas does with a pointer can be done here as well.
 */
export interface ScenePanelOptions {
  /** Where the controls go. */
  host: HTMLElement;
  editor: SceneEditor;
  /** Edit mode was switched (also by {@link ScenePanel.setActive}). */
  onActive: (on: boolean) => void;
  /** Add an object of `kind`; returns what happened, for the status line. */
  add: (kind: BoxKind) => string;
  /** What the grid makes of the scene that is not what is drawn. */
  notes: () => string[];
  /** Extra controls: `tools` beside the add buttons, `details` under the selected object's fields. */
  tools?: HTMLElement;
  details?: HTMLElement;
  /** How to edit on the canvas, shown in edit mode. */
  hint: string;
}

export interface ScenePanel {
  readonly active: boolean;
  setActive: (on: boolean) => void;
  /** Show a message; errors are spoken at once. */
  status: (message: string, isError?: boolean) => void;
  sync: () => void;
}

type FieldKey = 'x' | 'z' | 'w' | 'd' | 'h' | 'y' | 'yaw' | 'scale';

/** The fields `o` has, with their labels (a wall is "long" in the yard and "thick" in the slice). */
function fieldsOf(o: SceneObject, app: 'slice' | 'yard'): Partial<Record<FieldKey, string>> {
  const yard = app === 'yard';
  const at = { x: 'x', ...(yard && { z: 'z' }) };
  if (o.kind === 'model') return { ...at, yaw: 'Turn (°)', scale: 'Scale' };
  if (o.kind === 'tree') return { ...at, h: 'Height', w: 'Trunk' };
  const long = o.kind === 'wall' || o.kind === 'fence';
  return {
    ...at,
    w: long ? (yard ? 'Length' : 'Thickness') : 'Width',
    ...(yard && { d: long ? 'Thickness' : 'Depth' }),
    h: o.kind === 'house' ? 'Wall height' : 'Height',
    ...(o.kind === 'block' && { y: 'Above ground' }),
    ...(yard && { yaw: 'Turn (°)' }),
  };
}

function range(o: SceneObject, k: FieldKey): readonly [number, number] | null {
  if (k === 'yaw') return [-360, 360];
  if (k === 'y') return [0, MAX_BASE];
  if (o.kind === 'model' || k === 'x' || k === 'z' || k === 'scale') return null;
  return SIZE_LIMITS[o.kind][k];
}

const STYLE_LABEL: Partial<Record<BoxKind, readonly string[]>> = {
  house: ['Blue-grey', 'Sand, with a chimney', 'White'],
  tree: ['Tall', 'Small', 'Broad', 'Slim', 'Large, sways most'],
};

// A scale can be far below 0.001 (a model saved in millimetres).
const show = (v: number) => String(Number(Math.abs(v) < 0.1 ? v.toPrecision(3) : v.toFixed(3)));

export function setupScenePanel(opts: ScenePanelOptions): ScenePanel {
  const { editor, host } = opts;
  const app = editor.app;
  let active = false;

  const button = (text: string, title: string, run: () => void): HTMLButtonElement => {
    const b = createEl('button', { type: 'button', textContent: text, title });
    b.addEventListener('click', run);
    return b;
  };

  const toggle = button('Edit scene', 'Add, move, resize and delete what the wind hits', () => setActive(!active));
  toggle.id = 'scene-toggle';
  toggle.setAttribute('aria-pressed', 'false');
  const undo = button('Undo', 'Undo the last edit (Ctrl+Z)', () => say(editor.undo() ? 'Undone.' : 'Nothing to undo.'));
  undo.id = 'scene-undo';
  const redo = button('Redo', 'Redo (Ctrl+Shift+Z)', () => say(editor.redo() ? 'Redone.' : 'Nothing to redo.'));
  redo.id = 'scene-redo';
  const reset = button('Default scene', 'Back to the built-in houses and trees', () => {
    editor.reset();
    say('The default scene is back. Undo returns to yours.');
  });
  reset.id = 'scene-reset';

  const examples = createEl('select', { id: 'scene-example', title: 'Replace the scene with an example (undo brings yours back)' }, [
    createEl('option', { value: '', textContent: 'Load an example…' }),
    ...EXAMPLE_SCENES.map((s) => createEl('option', { value: s.id, textContent: s.label })),
  ]);
  examples.setAttribute('aria-label', 'Example scenes');
  examples.addEventListener('change', () => {
    const scene = EXAMPLE_SCENES.find((s) => s.id === examples.value);
    examples.value = '';
    if (!scene) return;
    editor.load(scene[app]);
    say(`${scene.label}: ${scene.note}`);
  });

  const adds = BOX_KINDS.map((kind) => {
    const b = button(`+ ${KIND_LABEL[kind]}`, `Add a ${KIND_LABEL[kind].toLowerCase()} to the scene`, () => say(opts.add(kind)));
    b.dataset.add = kind;
    return b;
  });

  const list = createEl('select', { id: 'scene-object' });
  list.setAttribute('aria-label', 'Object to edit');
  list.addEventListener('change', () => editor.select(list.value === '' ? null : Number(list.value)));
  const duplicate = button('Duplicate', 'A copy beside it (D)', () => {
    const r = editor.duplicate();
    say(r.ok ? `${editor.name()} added.` : r.reason, !r.ok);
  });
  duplicate.id = 'scene-duplicate';
  const remove = button('Delete', 'Remove it from the scene (Delete)', () => {
    const name = editor.name();
    if (editor.remove()) say(`${name} removed.`);
  });
  remove.id = 'scene-delete';

  const inputs = (['x', 'z', 'w', 'd', 'h', 'y', 'yaw', 'scale'] as const).map((key) => {
    const input = createEl('input', { type: 'number', id: `scene-${key}` });
    const name = createEl('span');
    const row = createEl('label', { className: 'scene-field', hidden: true }, [name, input]);
    input.addEventListener('change', () => {
      const v = input.valueAsNumber;
      if (editor.selected !== null && Number.isFinite(v)) {
        const r = editor.patch(editor.selected, { [key]: v } as ObjectPatch);
        if (!r.ok) say(r.reason, true);
      }
      sync();
    });
    return { key, input, name, row };
  });
  const style = createEl('select', { id: 'scene-style' });
  const styleRow = createEl('label', { className: 'scene-field', hidden: true }, [createEl('span', { textContent: 'Look' }), style]);
  style.addEventListener('change', () => {
    if (editor.selected !== null) editor.patch(editor.selected, { style: Number(style.value) });
  });

  const status = createEl('div', { className: 'scene-status', id: 'scene-status' });
  status.setAttribute('role', 'status');
  const notes = createEl('ul', { className: 'scene-notes', id: 'scene-notes' });
  notes.setAttribute('aria-label', 'Notes on the scene');

  const fields = createEl('div', { className: 'scene-row scene-fields' }, [
    ...inputs.map((i) => i.row), styleRow, ...(opts.details ? [opts.details] : []),
  ]);
  const body = createEl('div', { className: 'scene-body', hidden: true }, [
    createEl('div', { className: 'scene-row' }, [...adds, ...(opts.tools ? [opts.tools] : [])]),
    createEl('div', { className: 'scene-row' }, [list, duplicate, remove]),
    fields,
    createEl('div', { className: 'hint', textContent: opts.hint }),
  ]);
  host.classList.add('scene-editor');
  host.append(
    createEl('div', { className: 'scene-row' }, [toggle, undo, redo, reset, examples]),
    body, status, notes,
  );

  function say(message: string, isError = false): void {
    status.classList.toggle('bad', isError);
    status.setAttribute('role', isError ? 'alert' : 'status');
    status.textContent = message;
  }

  function setActive(on: boolean): void {
    if (on === active) return;
    if (!on) {
      const r = editor.commit();
      if (!r.ok) say(r.reason, true);
    }
    active = on;
    toggle.setAttribute('aria-pressed', String(on));
    toggle.classList.toggle('active', on);
    toggle.textContent = on ? 'Done editing' : 'Edit scene';
    body.hidden = !on;
    if (!on) editor.select(null);
    opts.onActive(on);
    sync();
  }

  let listed = '';
  let noted = '';
  function sync(): void {
    undo.disabled = !editor.canUndo;
    redo.disabled = !editor.canRedo;
    reset.disabled = editor.isDefault;
    const { scene } = editor;
    const names = scene.map((_, i) => objectName(scene, i));
    if (names.join('\n') !== listed) {
      listed = names.join('\n');
      list.replaceChildren(
        createEl('option', { value: '', textContent: names.length ? 'Select an object…' : 'The scene is empty' }),
        ...names.map((name, i) => createEl('option', { value: String(i), textContent: name })),
      );
    }
    const o = editor.object;
    list.value = editor.selected === null ? '' : String(editor.selected);
    duplicate.disabled = !o;
    remove.disabled = !o;
    fields.hidden = !o;
    if (o) syncFields(o);
    // The notes settle with the drag: they would flicker all along it. The
    // default scene's are for whoever starts to change it.
    if (editor.dragging) return;
    const lines = active || !editor.isDefault ? opts.notes() : [];
    if (lines.join('\n') !== noted) {
      noted = lines.join('\n');
      notes.replaceChildren(...lines.map((line) => createEl('li', { textContent: line })));
    }
  }

  function syncFields(o: SceneObject): void {
    const labels = fieldsOf(o, app);
    for (const { key, input, name, row } of inputs) {
      const label = labels[key];
      row.hidden = label === undefined;
      if (label === undefined) continue;
      name.textContent = key === 'yaw' || key === 'scale' ? label : `${label} (m)`;
      const lim = range(o, key);
      input.min = lim ? String(lim[0]) : '';
      input.max = lim ? String(lim[1]) : '';
      input.step = key === 'yaw' ? '5' : key === 'scale' ? 'any' : '0.05';
      const v = show((o as BoxObject & { scale?: number })[key] ?? 0);
      if (input.value !== v) input.value = v;
    }
    const looks = o.kind === 'model' ? undefined : STYLE_LABEL[o.kind];
    styleRow.hidden = !looks || o.kind === 'model' || STYLES[o.kind] < 2;
    if (looks && o.kind !== 'model') {
      if (style.dataset.kind !== o.kind) {
        style.dataset.kind = o.kind;
        style.replaceChildren(...looks.map((text, i) => createEl('option', { value: String(i), textContent: text })));
      }
      style.value = String(o.style);
    }
  }

  editor.onUpdate(sync);
  return {
    get active() {
      return active;
    },
    setActive,
    status: say,
    sync,
  };
}

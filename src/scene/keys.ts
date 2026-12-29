import type { SceneEditor } from './editor';
import { SIZE_LIMITS, objectSize, type BoxKind, type SceneObject } from './objects';

/**
 * Keyboard editing while the canvas has focus: the edits the pointer makes, one
 * key at a time. The panel's buttons and number fields do the same without it.
 *
 *   N / P            select the next / previous object
 *   arrows           move it 0.1 m (Shift: 0.5 m); in the slice, up and down lift a block
 *   [ / ]            narrower / wider        - / =   lower / higher
 *   , / .            yard: turn it 5° (Shift: 45°)
 *   H W F T B        add a house, wall, fence, tree or block
 *   D                duplicate               Delete  remove
 *   Ctrl+Z, Ctrl+Shift+Z / Ctrl+Y            undo, redo
 *   Escape           clear the selection, then stop editing
 */
export interface SceneKey {
  key: string;
  shiftKey?: boolean;
  ctrlKey?: boolean;
  altKey?: boolean;
  metaKey?: boolean;
}

export interface SceneKeyActions {
  /** Add an object of `kind` where the app puts new ones; returns what happened. */
  add: (kind: BoxKind) => string;
  /** Leave edit mode. */
  exit: () => void;
}

const ADD: Readonly<Record<string, BoxKind>> = { h: 'house', w: 'wall', f: 'fence', t: 'tree', b: 'block' };

const m = (v: number) => `${v.toFixed(2)} m`;

/** "House 2 at x 8.90 m, z 3.50 m, turned 45°". */
export function describePlace(editor: SceneEditor, o: SceneObject): string {
  const parts = [`x ${m(o.x)}`];
  if (editor.app === 'yard') parts.push(`z ${m(o.z)}`);
  if (o.kind === 'block' && o.y > 0) parts.push(`${m(o.y)} above the ground`);
  if (o.yaw) parts.push(`turned ${o.yaw}°`);
  return `${editor.name()} at ${parts.join(', ')}`;
}

/** What one key did, for the page to announce; null when the key is not the editor's. */
export function sceneEditorKey(editor: SceneEditor, e: SceneKey, actions: SceneKeyActions): string | null {
  if (e.altKey) return null;
  const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  if (e.ctrlKey || e.metaKey) {
    if (key === 'y' || (key === 'z' && e.shiftKey)) return editor.redo() ? 'Redone.' : 'Nothing to redo.';
    if (key === 'z') return editor.undo() ? 'Undone.' : 'Nothing to undo.';
    return null;
  }
  // Any other edit would pull the object out from under the pointer.
  if (editor.dragging && (key === 'Delete' || key === 'Backspace' || (key.length === 1 && key !== ' '))) return 'Let go of the object first.';
  const step = e.shiftKey ? 0.5 : 0.1;

  const change = (patch: (o: SceneObject) => Parameters<SceneEditor['patch']>[1] | string, say: (o: SceneObject) => string): string => {
    const o = editor.object;
    if (!o || editor.selected === null) return 'No object selected: press N to select one, or H, W, F, T or B to add one.';
    const p = patch(o);
    if (typeof p === 'string') return p;
    const r = editor.patch(editor.selected, p);
    return r.ok ? say(editor.object ?? o) : r.reason;
  };
  const place = (o: SceneObject) => describePlace(editor, o);
  const move = (dx: number, up: number): string => change((o) => {
    if (dx !== 0) return { x: o.x + dx };
    if (editor.app === 'yard') return { z: o.z - up };
    return o.kind === 'block' ? { y: Math.max(0, o.y + up) } : 'Only blocks can be lifted off the ground.';
  }, place);
  const size = (k: 'w' | 'h', d: number): string => change((o) => {
    if (o.kind === 'model') return { scale: o.scale * (d > 0 ? 1.1 : 1 / 1.1) };
    const [lo, hi] = SIZE_LIMITS[o.kind][k];
    return { [k]: Math.max(lo, Math.min(hi, o[k] + d)) };
  }, (o) => {
    const s = objectSize(o);
    return `${editor.name()}: ${m(s.w)} wide, ${m(s.h)} high`;
  });
  const turn = (d: number): string => change(
    (o) => (o.kind === 'tree' ? 'A tree looks the same from every side.' : { yaw: o.yaw + d }), place,
  );
  const cycle = (d: 1 | -1): string => {
    editor.cycle(d);
    return editor.object ? `${describePlace(editor, editor.object)} selected` : 'The scene is empty.';
  };

  switch (key) {
    case 'ArrowLeft': return move(-step, 0);
    case 'ArrowRight': return move(step, 0);
    case 'ArrowUp': return move(0, step);
    case 'ArrowDown': return move(0, -step);
    case '[': case '{': return size('w', -step);
    case ']': case '}': return size('w', step);
    case '-': case '_': return size('h', -step);
    case '=': case '+': return size('h', step);
    case ',': case '<': return editor.app === 'yard' ? turn(e.shiftKey ? -45 : -5) : null;
    case '.': case '>': return editor.app === 'yard' ? turn(e.shiftKey ? 45 : 5) : null;
    case 'n': return cycle(1);
    case 'p': return cycle(-1);
    case 'd': {
      const r = editor.duplicate();
      return r.ok ? `Copied: ${place(editor.object!)}` : r.reason;
    }
    case 'Delete': case 'Backspace': {
      const name = editor.name();
      return editor.remove() ? `${name} removed.` : 'No object selected.';
    }
    case 'Escape':
      if (editor.dragging) {
        editor.cancel();
        return 'Move given up.';
      }
      if (editor.selected !== null) {
        editor.select(null);
        return 'Selection cleared. Press Escape again to stop editing.';
      }
      actions.exit();
      return 'Scene editing off.';
    default: {
      const kind = ADD[key];
      return kind ? actions.add(kind) : null;
    }
  }
}

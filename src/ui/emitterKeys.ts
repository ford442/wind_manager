import type { Params } from '../sim/params';
import {
  MAX_EMITTERS,
  addEmitter,
  clampEmitterPosition,
  getSelectedEmitter,
  removeSelectedEmitter,
  selectEmitter,
} from '../sim/emitters';

/**
 * Keyboard control of the slice's emitters while the canvas has focus: the
 * same edits the pointer makes, one key at a time.
 *
 *   arrows        move the selected emitter 0.1 m (Shift: 0.5 m)
 *   [ / ]         tilt it 5° left / right (Shift: 15°), within ±45°
 *   N / P         select the next / previous emitter
 *   W / A         add a water spray / an air stream at the middle of the yard
 *   Delete        remove the selected emitter
 *   Escape        clear the selection
 *
 * Space (spray burst) is handled by src/ui/burst.ts for the whole page.
 */

export const KEY_STEP_M = 0.1;
export const KEY_STEP_FAST_M = 0.5;
export const KEY_TILT_DEG = 5;
export const KEY_TILT_FAST_DEG = 15;

export interface EmitterKey {
  key: string;
  shiftKey?: boolean;
  ctrlKey?: boolean;
  altKey?: boolean;
  metaKey?: boolean;
}

/** What one key did, for the page to announce; null when the key is not ours. */
export function emitterKey(p: Params, e: EmitterKey): string | null {
  if (e.ctrlKey || e.altKey || e.metaKey) return null;
  const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  const step = e.shiftKey ? KEY_STEP_FAST_M : KEY_STEP_M;
  const tilt = e.shiftKey ? KEY_TILT_FAST_DEG : KEY_TILT_DEG;
  const selected = () => getSelectedEmitter(p) ?? selectFirst(p);

  const move = (dx: number, dy: number) => {
    const em = selected();
    if (!em) return 'No emitters: press W or A to add one.';
    em.x += dx;
    em.y += dy;
    clampEmitterPosition(em, p);
    return `${describe(p, em.id)} at x ${em.x.toFixed(2)} m, y ${em.y.toFixed(2)} m`;
  };
  const turn = (d: number) => {
    const em = selected();
    if (!em) return 'No emitters: press W or A to add one.';
    em.angleDeg = Math.max(-45, Math.min(45, em.angleDeg + d));
    return `${describe(p, em.id)} tilted ${Math.round(em.angleDeg)}°`;
  };
  const cycle = (d: number) => {
    if (!p.emitters.length) return 'No emitters: press W or A to add one.';
    const i = p.emitters.findIndex((em) => em.id === p.selectedEmitterId);
    const next = p.emitters[(i < 0 ? (d > 0 ? 0 : p.emitters.length - 1) : (i + d + p.emitters.length) % p.emitters.length)]!;
    selectEmitter(p, next.id);
    return `${describe(p, next.id)} selected, at x ${next.x.toFixed(2)} m, y ${next.y.toFixed(2)} m`;
  };
  const add = (type: 'water' | 'air') => {
    if (p.emitters.length >= MAX_EMITTERS) return `All ${MAX_EMITTERS} emitters are in use.`;
    const em = addEmitter(p, type, p.domainW / 2, type === 'water' ? 0.3 : 1);
    return em ? `${describe(p, em.id)} added at x ${em.x.toFixed(2)} m, y ${em.y.toFixed(2)} m` : null;
  };

  switch (key) {
    case 'ArrowLeft': return move(-step, 0);
    case 'ArrowRight': return move(step, 0);
    case 'ArrowUp': return move(0, step);
    case 'ArrowDown': return move(0, -step);
    case '[': case '{': return turn(-tilt);
    case ']': case '}': return turn(tilt);
    case 'n': return cycle(1);
    case 'p': return cycle(-1);
    case 'w': return add('water');
    case 'a': return add('air');
    case 'Delete': case 'Backspace': {
      const em = getSelectedEmitter(p);
      if (!em) return 'No emitter selected.';
      const name = describe(p, em.id);
      removeSelectedEmitter(p);
      return `${name} removed`;
    }
    case 'Escape':
      if (!p.selectedEmitterId) return null;
      selectEmitter(p, null);
      return 'Selection cleared';
    default:
      return null;
  }
}

function selectFirst(p: Params) {
  const first = p.emitters[0] ?? null;
  if (first) selectEmitter(p, first.id);
  return first;
}

/** "Water spray 2 of 3", as the panel's emitter list numbers them. */
function describe(p: Params, id: string): string {
  const i = p.emitters.findIndex((e) => e.id === id);
  const em = p.emitters[i];
  if (!em) return 'Emitter';
  return `${em.type === 'water' ? 'Water spray' : 'Air stream'} ${i + 1} of ${p.emitters.length}`;
}

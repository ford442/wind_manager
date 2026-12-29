import {
  MAX_MODELS, MAX_OBJECTS, MAX_YARD_TREES, normalizeObject, objectName, sceneKey, type BoxObject, type ModelObject, type Scene, type SceneObject,
} from './objects';

/**
 * Editing a scene: the selection, the edits and their undo history. No DOM and
 * no GPU; each app supplies a {@link SceneHost}, a canvas controller that turns
 * pointers into edits, and shows the same panel (src/scene/panel.ts).
 *
 * The scene lives in the app's parameters. Every edit puts a new list there and
 * calls {@link SceneHost.changed}; a drag is many edits and one undo step.
 */
export interface SceneHost {
  readonly app: 'slice' | 'yard';
  /** The parameters being edited: `scene` null is the built-in layout. */
  readonly params: { scene: Scene | null };
  /** The built-in layout as it stands in the domain now. */
  defaults: () => Scene;
  /** An example's object for the domain as it is now (the slice's can be narrower than the examples are laid out for). */
  adapt?: (o: SceneObject) => SceneObject;
  /** `o` moved (and shrunk if it must be) so all of it can be solid: clear of the open edges. */
  fit: (o: SceneObject) => SceneObject;
  /** The scene changed. `settled` is false while a drag is still going. */
  changed: (settled: boolean) => void;
  /** Why the app cannot take `scene` (an imported model too detailed for the grid), or null. */
  check?: (scene: Scene) => string | null;
  /** Which history the edits belong to (the slice keeps one per A/B scenario). */
  slot?: () => string;
}

/** Undo steps kept. */
export const MAX_HISTORY = 100;

interface History {
  past: (Scene | null)[];
  future: (Scene | null)[];
  /** The scene the history leads to: another one in the parameters came from outside (a link, a preset). */
  known: string;
}

export type EditResult = { ok: true } | { ok: false; reason: string };
const OK: EditResult = { ok: true };

/** The changes a panel field or a key makes to one object. */
export type ObjectPatch = Partial<Omit<BoxObject, 'kind'>> & Partial<Pick<ModelObject, 'scale' | 'solid'>>;

export class SceneEditor {
  /** Index of the selected object. */
  selected: number | null = null;
  private readonly histories = new Map<string, History>();
  private readonly listeners: (() => void)[] = [];
  /** The scene at the start of the drag under way. */
  private before: { scene: Scene | null; slot: string } | null = null;

  constructor(private readonly host: SceneHost) {}

  get app(): 'slice' | 'yard' {
    return this.host.app;
  }

  /** The objects, whether or not they were ever edited. */
  get scene(): Scene {
    return this.host.params.scene ?? this.host.defaults();
  }

  get isDefault(): boolean {
    return this.host.params.scene === null;
  }

  get object(): SceneObject | null {
    return this.selected === null ? null : this.scene[this.selected] ?? null;
  }

  get dragging(): boolean {
    return this.before !== null;
  }

  name(index = this.selected): string {
    return index === null ? 'Nothing' : objectName(this.scene, index);
  }

  /** Called after every change of the scene, the selection or the history. */
  onUpdate(listener: () => void): void {
    this.listeners.push(listener);
  }

  private notify(): void {
    for (const l of this.listeners) l();
  }

  private get slot(): string {
    return this.host.slot?.() ?? '';
  }

  private get history(): History {
    const { slot } = this;
    let h = this.histories.get(slot);
    if (!h) {
      h = { past: [], future: [], known: sceneKey(this.host.params.scene) };
      this.histories.set(slot, h);
    }
    return h;
  }

  get canUndo(): boolean {
    return this.history.past.length > 0;
  }

  get canRedo(): boolean {
    return this.history.future.length > 0;
  }

  /** The parameters were replaced (a link, a preset, the other scenario): drop what no longer applies. */
  sync(): void {
    const b = this.before;
    if (b && b.slot !== this.slot) {
      // The other scenario came up during a drag: what was dragged so far stays, as one step of its own.
      this.before = null;
      const its = this.histories.get(b.slot);
      if (its && its.known !== sceneKey(b.scene)) this.push(its, b.scene);
    }
    const h = this.history;
    const now = sceneKey(this.host.params.scene);
    if (now !== h.known) {
      this.before = null;
      h.past = [];
      h.future = [];
      h.known = now;
    }
    if (this.selected !== null && this.selected >= this.scene.length) this.selected = null;
    this.notify();
  }

  select(index: number | null): void {
    const next = index !== null && index >= 0 && index < this.scene.length ? index : null;
    if (next === this.selected) return;
    this.selected = next;
    this.notify();
  }

  /** Select the next (`d` 1) or previous (-1) object, wrapping around. */
  cycle(d: 1 | -1): number | null {
    const n = this.scene.length;
    if (n === 0) return null;
    this.select(this.selected === null ? (d > 0 ? 0 : n - 1) : (this.selected + d + n) % n);
    return this.selected;
  }

  /** Start a drag: everything until {@link commit} is one undo step. */
  begin(): void {
    this.before ??= { scene: this.host.params.scene, slot: this.slot };
  }

  private put(scene: Scene | null, settled: boolean): void {
    this.host.params.scene = scene;
    this.history.known = sceneKey(scene);
    if (this.selected !== null && this.selected >= this.scene.length) this.selected = null;
    this.host.changed(settled);
    this.notify();
  }

  private record(before: Scene | null): void {
    if (sceneKey(before) !== sceneKey(this.host.params.scene)) this.push(this.history, before);
  }

  private push(h: History, before: Scene | null): void {
    h.past.push(before);
    if (h.past.length > MAX_HISTORY) h.past.shift();
    h.future = [];
  }

  /** End the drag that {@link begin} started. Where the app cannot take what it led to, it is given up. */
  commit(): EditResult {
    const b = this.before;
    if (!b) return OK;
    const { scene } = this.host.params;
    const problem = scene && sceneKey(scene) !== sceneKey(b.scene) ? this.host.check?.(scene) : null;
    if (problem) {
      this.cancel();
      return { ok: false, reason: problem };
    }
    this.before = null;
    this.record(b.scene);
    this.host.changed(true);
    this.notify();
    return OK;
  }

  /** Give the drag up: back to the scene it started from. */
  cancel(): void {
    const b = this.before;
    if (!b) return;
    this.before = null;
    this.put(b.scene, true);
  }

  /** Put `scene` in place as one undo step (or as part of the drag under way, checked at its end). A refused one changes nothing. */
  apply(scene: Scene | null): EditResult {
    const problem = scene && !this.before ? this.host.check?.(scene) : null;
    if (problem) return { ok: false, reason: problem };
    const before = this.host.params.scene;
    this.host.params.scene = scene;
    if (!this.before) this.record(before);
    this.put(scene, !this.before);
    return OK;
  }

  /** The scene as an editable list: the built-in layout is written out on the first edit. */
  private list(): SceneObject[] {
    return this.host.params.scene ? [...this.host.params.scene] : this.host.defaults().map(normalizeObject);
  }

  /** Change object `index`; the result is kept within the domain. */
  patch(index: number, patch: ObjectPatch): EditResult {
    const list = this.list();
    const old = list[index];
    if (!old) return OK;
    const next = normalizeObject(this.host.fit(normalizeObject({ ...old, ...patch } as SceneObject)));
    if (JSON.stringify(next) === JSON.stringify(old)) return OK;
    list[index] = next;
    return this.apply(list);
  }

  /** Whether `objects` can join the scene, and why not. */
  room(objects: readonly SceneObject[]): EditResult {
    const now = this.scene;
    const free = MAX_OBJECTS - now.length;
    if (objects.length > free) {
      return {
        ok: false,
        reason: objects.length === 1
          ? `The scene is full: it holds ${MAX_OBJECTS} objects.`
          : `That makes ${objects.length} objects, and the scene has room for ${free} more (${MAX_OBJECTS} in all).`,
      };
    }
    if (this.app === 'yard') {
      const over = (kind: SceneObject['kind'], most: number) => {
        const count = (l: readonly SceneObject[]) => l.filter((o) => o.kind === kind).length;
        return count(objects) > 0 && count(now) + count(objects) > most;
      };
      if (over('tree', MAX_YARD_TREES)) return { ok: false, reason: `The yard holds ${MAX_YARD_TREES} trees at most.` };
      if (over('model', MAX_MODELS)) return { ok: false, reason: `The yard holds ${MAX_MODELS} imported models at most.` };
    }
    return OK;
  }

  /** Add objects and select the last one. Nothing is added when they do not all fit. */
  add(objects: readonly SceneObject[]): EditResult {
    const room = this.room(objects);
    if (!room.ok || objects.length === 0) return room;
    const list = this.list();
    for (const o of objects) list.push(normalizeObject(this.host.fit(normalizeObject(o))));
    const selected = this.selected;
    this.selected = list.length - 1;
    const result = this.apply(list);
    if (!result.ok) this.selected = selected;
    return result;
  }

  remove(index = this.selected): boolean {
    const list = this.list();
    if (index === null || !list[index]) return false;
    list.splice(index, 1);
    if (this.selected === index) this.selected = null;
    else if (this.selected !== null && this.selected > index) this.selected--;
    this.apply(list);
    return true;
  }

  /** A copy of the selected object beside it. */
  duplicate(): EditResult {
    const o = this.object;
    if (!o) return { ok: false, reason: 'Nothing is selected.' };
    const copy = { ...o, x: o.x + 1, ...(this.app === 'yard' && { z: o.z + 1 }) };
    return this.add([copy]);
  }

  /** Replace the whole scene (an example); one undo step. */
  load(scene: Scene): void {
    this.selected = null;
    this.apply(scene.map((o) => normalizeObject(this.host.adapt?.(o) ?? o)));
  }

  /** Back to the built-in layout; one undo step. */
  reset(): void {
    this.selected = null;
    if (!this.isDefault) this.apply(null);
  }

  undo(): boolean {
    return this.step('past', 'future');
  }

  redo(): boolean {
    return this.step('future', 'past');
  }

  private step(from: 'past' | 'future', to: 'past' | 'future'): boolean {
    if (this.before) return false;
    const h = this.history;
    const scene = h[from].pop();
    if (scene === undefined) return false;
    h[to].push(this.host.params.scene);
    this.put(scene, true);
    return true;
  }
}

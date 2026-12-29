import { describe, expect, it, vi } from 'vitest';
import { EXAMPLE_SCENES, defaultYardScene, newObject } from '../../src/scene/defaults';
import { MAX_HISTORY, SceneEditor, type SceneHost } from '../../src/scene/editor';
import { sceneEditorKey, type SceneKey } from '../../src/scene/keys';
import { MAX_OBJECTS, normalizeObject, sceneKey, type BoxObject, type Scene } from '../../src/scene/objects';
import { VOLUME_GRIDS } from '../../src/volume/grid';
import { fitYard } from '../../src/volume/sceneYard';

function setup(more: Partial<SceneHost> = {}): { editor: SceneEditor; params: { scene: Scene | null }; changed: ReturnType<typeof vi.fn> } {
  const params: { scene: Scene | null } = { scene: null };
  const changed = vi.fn<(settled: boolean) => void>();
  const editor = new SceneEditor({
    app: 'yard', params, defaults: defaultYardScene, fit: (o) => fitYard(o, VOLUME_GRIDS[0]!), changed, ...more,
  });
  return { editor, params, changed };
}
const wall = (x = 16) => newObject('wall', 'yard', x, 8);

describe('SceneEditor', () => {
  it('leaves the default scene unwritten until something changes', () => {
    const { editor, params } = setup();
    editor.select(1);
    editor.patch(1, { x: editor.object!.x });
    expect(params.scene === null || sceneKey(params.scene) === sceneKey(defaultYardScene().map(normalizeObject))).toBe(true);
    editor.reset();
    expect(params.scene).toBeNull();
    expect(editor.isDefault).toBe(true);
  });

  it('changes one object and makes a new list, leaving the others alone', () => {
    const { editor, params, changed } = setup();
    editor.select(0);
    expect(editor.patch(0, { x: 12.34567 }).ok).toBe(true);
    const first = params.scene!;
    expect(first[0]).toMatchObject({ kind: 'house', x: 12.3457 });
    expect(first.slice(1)).toEqual(defaultYardScene().map(normalizeObject).slice(1));
    editor.patch(0, { x: 13 });
    expect(params.scene).not.toBe(first);
    expect(first[0]).toMatchObject({ x: 12.3457 });
    expect(changed).toHaveBeenCalledTimes(2);
    expect(changed).toHaveBeenLastCalledWith(true);
  });

  it('undoes and redoes back to the very same scenes, the default included', () => {
    const { editor, params } = setup();
    const seen = [params.scene];
    editor.add([wall()]);
    seen.push(params.scene);
    editor.patch(editor.selected!, { yaw: 30 });
    seen.push(params.scene);
    editor.remove();
    seen.push(params.scene);
    editor.load(EXAMPLE_SCENES[0]!.yard);
    seen.push(params.scene);
    for (let i = seen.length - 2; i >= 0; i--) {
      expect(editor.undo()).toBe(true);
      expect(params.scene).toBe(seen[i]);
    }
    expect(editor.undo()).toBe(false);
    for (let i = 1; i < seen.length; i++) {
      expect(editor.redo()).toBe(true);
      expect(params.scene).toBe(seen[i]);
    }
    expect(editor.canRedo).toBe(false);
    editor.undo();
    editor.add([wall(9)]);
    expect(editor.canRedo).toBe(false);
  });

  it('makes a drag one step, tells the app it has not settled, and can give it up', () => {
    const { editor, params, changed } = setup();
    editor.add([wall()]);
    const before = params.scene;
    changed.mockClear();
    editor.begin();
    for (const x of [17, 18, 19]) editor.patch(editor.selected!, { x });
    expect(changed.mock.calls).toEqual([[false], [false], [false]]);
    expect(editor.undo()).toBe(false); // not in the middle of it
    editor.commit();
    expect(changed).toHaveBeenLastCalledWith(true);
    expect(editor.object).toMatchObject({ x: 19 });
    editor.undo();
    expect(params.scene).toBe(before);

    editor.select(params.scene!.length - 1);
    editor.begin();
    editor.patch(editor.selected!, { x: 22 });
    editor.cancel();
    expect(params.scene).toBe(before);
    expect(editor.canRedo).toBe(true);
    // A click that moves nothing is no step.
    editor.begin();
    editor.commit();
    expect(editor.canRedo).toBe(true);
  });

  it('keeps edited objects clear of the open edges', () => {
    const { editor } = setup();
    editor.add([wall(500)]);
    expect(editor.object!.x).toBeLessThanOrEqual(32 - 1 - 2);
    editor.patch(editor.selected!, { z: -40, yaw: 90 });
    expect(editor.object!.z).toBeGreaterThanOrEqual(1 + 2);
  });

  it('refuses what does not fit in the scene, without changing it', () => {
    const { editor, params } = setup();
    const many = Array.from({ length: MAX_OBJECTS }, () => wall());
    const full = editor.add(many);
    expect(full).toMatchObject({ ok: false, reason: expect.stringMatching(/room for 55 more/) as string });
    expect(params.scene).toBeNull();
    expect(editor.add(many.slice(0, MAX_OBJECTS - 9)).ok).toBe(true);
    expect(editor.add([wall()])).toEqual({ ok: false, reason: 'The scene is full: it holds 64 objects.' });
    editor.load([]);
    expect(editor.add(Array.from({ length: 17 }, () => newObject('tree', 'yard', 8, 8)))).toMatchObject({ ok: false });
    expect(params.scene).toEqual([]);
  });

  it('refuses a scene the app cannot take, and keeps the selection and the history', () => {
    const { editor, params } = setup({ check: (s) => (s.length > 10 ? 'Too much.' : null) });
    editor.select(3);
    expect(editor.add([wall()]).ok).toBe(true);
    const [scene, selected] = [params.scene, editor.selected];
    expect(editor.add([wall()])).toEqual({ ok: false, reason: 'Too much.' });
    expect([params.scene, editor.selected]).toEqual([scene, selected]);
    editor.undo();
    expect(params.scene).toBeNull();
  });

  it('checks where a drag ends, and takes it back when the app cannot take that', () => {
    const { editor, params } = setup({ check: (s) => (s.some((o) => o.yaw === 45) ? 'Too much at an angle.' : null) });
    editor.add([wall()]);
    const before = params.scene;
    editor.begin();
    expect(editor.patch(editor.selected!, { yaw: 45 }).ok).toBe(true);
    expect(editor.commit()).toEqual({ ok: false, reason: 'Too much at an angle.' });
    expect(params.scene).toBe(before);
    expect(editor.dragging).toBe(false);
    editor.begin();
    editor.patch(editor.selected!, { yaw: 45 });
    editor.patch(editor.selected!, { yaw: 50 });
    expect(editor.commit()).toEqual({ ok: true });
    editor.undo();
    expect(params.scene).toBe(before);
  });

  it('ends a drag when the other scenario or another scene comes up under it', () => {
    let slot = 'a';
    const { editor, params } = setup({ slot: () => slot });
    editor.add([wall()]);
    const a = params.scene;
    editor.begin();
    editor.patch(editor.selected!, { x: 20 });
    const dragged = params.scene;
    slot = 'b';
    params.scene = null;
    editor.sync();
    expect([editor.dragging, editor.canUndo, params.scene]).toEqual([false, false, null]);
    expect(editor.commit()).toEqual({ ok: true });
    expect(params.scene).toBeNull();
    // Back in the first one, what was dragged so far is one step.
    slot = 'a';
    params.scene = dragged;
    editor.sync();
    editor.undo();
    expect(params.scene).toBe(a);
    editor.begin();
    params.scene = [normalizeObject(wall(9))];
    editor.sync();
    expect(editor.dragging).toBe(false);
  });

  it('lays an example out for the domain it is loaded into', () => {
    const { editor, params } = setup({ adapt: (o) => ({ ...o, x: o.x / 4 }) });
    editor.load(EXAMPLE_SCENES[2]!.yard);
    expect(params.scene!.map((o) => o.x)).toEqual(EXAMPLE_SCENES[2]!.yard.map((o) => o.x / 4));
  });

  it('forgets the history when another scene is loaded from outside', () => {
    const { editor, params } = setup();
    editor.add([wall()]);
    editor.sync();
    expect(editor.canUndo).toBe(true);
    params.scene = [normalizeObject(wall(9))];
    editor.sync();
    expect([editor.canUndo, editor.selected]).toEqual([false, null]);
  });

  it('keeps one history per slot, and no more steps than its limit', () => {
    let slot = 'a';
    const { editor, params } = setup({ slot: () => slot });
    const kept: Record<string, Scene | null> = { a: null, b: null };
    const swap = (to: string) => {
      kept[slot] = params.scene;
      slot = to;
      params.scene = kept[to]!;
      editor.sync();
    };
    editor.add([wall()]);
    swap('b');
    expect(editor.canUndo).toBe(false);
    swap('a');
    expect(editor.canUndo).toBe(true);
    for (let i = 0; i < MAX_HISTORY + 20; i++) editor.patch(editor.scene.length - 1, { x: 10 + 0.05 * (i % 7), yaw: i % 90 });
    let steps = 0;
    while (editor.undo()) steps++;
    expect(steps).toBe(MAX_HISTORY);
  });
});

describe('keyboard editing', () => {
  const press = (editor: SceneEditor, key: string, more: Partial<SceneKey> = {}) => {
    const exit = vi.fn();
    const said = sceneEditorKey(editor, { key, ...more }, {
      exit, add: (kind) => (editor.add([newObject(kind, 'yard', 16, 8)]).ok ? `${editor.name()} added.` : 'no'),
    });
    return { said, exit };
  };

  it('does everything the pointer does', () => {
    const { editor, params } = setup();
    expect(press(editor, 'w').said).toBe('Wall 1 added.');
    const at = () => editor.object as BoxObject;
    press(editor, 'ArrowRight');
    press(editor, 'ArrowUp', { shiftKey: true });
    expect([at().x, at().z]).toEqual([16.1, 7.5]);
    press(editor, '.');
    press(editor, '<', { shiftKey: true });
    expect(at().yaw).toBe(320);
    press(editor, ']');
    press(editor, '=');
    expect([at().w, at().h]).toEqual([4.1, 2.1]);
    expect(press(editor, 'd').said).toMatch(/^Copied: Wall 2 at x 17\.10 m, z 8\.50 m, turned 320°$/);
    expect(press(editor, 'Delete').said).toBe('Wall 2 removed.');
    const n = params.scene!.length;
    press(editor, 'z', { ctrlKey: true });
    expect(params.scene).toHaveLength(n + 1);
    press(editor, 'Z', { ctrlKey: true, shiftKey: true });
    expect(params.scene).toHaveLength(n);
  });

  it('takes only Escape, and moves, while the pointer holds an object', () => {
    const { editor, params } = setup();
    press(editor, 'w');
    const before = params.scene;
    editor.begin();
    editor.patch(editor.selected!, { x: 20 });
    for (const key of ['Delete', 'd', 'n', 'h']) expect(press(editor, key).said).toBe('Let go of the object first.');
    expect(press(editor, 'Shift').said).toBeNull();
    expect(press(editor, 'Escape').said).toBe('Move given up.');
    expect(params.scene).toBe(before);
  });

  it('walks through the objects, and leaves in two steps', () => {
    const { editor } = setup();
    expect(press(editor, 'n').said).toMatch(/^House 1 at .* selected$/);
    expect(press(editor, 'p').said).toMatch(/^Fence 1 at .* selected$/);
    const first = press(editor, 'Escape');
    expect(first.said).toMatch(/Selection cleared/);
    expect(first.exit).not.toHaveBeenCalled();
    expect(press(editor, 'Escape').exit).toHaveBeenCalled();
  });

  it('explains itself when nothing is selected, and leaves other keys to the page', () => {
    const { editor, params } = setup();
    expect(press(editor, 'ArrowLeft').said).toMatch(/press N to select/);
    expect(params.scene).toBeNull();
    for (const key of ['q', 'Tab', 'Enter', '1']) expect(press(editor, key).said).toBeNull();
    expect(press(editor, 's', { ctrlKey: true }).said).toBeNull();
    expect(press(editor, 'h', { altKey: true }).said).toBeNull();
  });
});

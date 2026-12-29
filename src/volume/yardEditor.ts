import { SceneEditor, type EditResult } from '../scene/editor';
import { defaultYardScene, newObject } from '../scene/defaults';
import { sceneEditorKey } from '../scene/keys';
import {
  footprintHalf, objectSize, sceneKey, type BoxKind, type ModelObject, type Scene, type SceneObject,
} from '../scene/objects';
import { setupScenePanel, type ScenePanel } from '../scene/panel';
import { createEl } from '../ui/dom';
import type { V3, YardCamera } from './camera';
import type { VolumeFields } from './fields';
import { VOLUME_DOMAIN, gridById, spacing } from './grid';
import { yardRay } from './input';
import { MAX_MODEL_BYTES, readModel, type ModelStore, type StoredModel } from './models';
import type { VolumeParams } from './params';
import { viewports } from './scene';
import {
  colliderProblem, fitYard, importScale, missingModels, objectBox, rayBox, sceneYard, yardSceneNotes, type ObjectBox,
} from './sceneYard';
import { placeYard, volumeGround, type VolumeGround } from './terrain';
import type { ColliderObject } from './voxelize';
import { turner } from './yardModel';

/**
 * The yard's scene editor. In edit mode a pointer on an object belongs to it:
 * drag to move the object over the ground, drag its handle to turn it;
 * anywhere else the camera keeps the pointer. A dropped `.glb` becomes an object
 * like any other. The page rebuilds the yard from the scene before the next step
 * (src/volume/main.ts `syncScene`).
 */
export interface YardEditor {
  readonly active: boolean;
  /** The pointer event is the editor's, not the camera's. */
  claims: (e: MouseEvent) => boolean;
  /** The parameters were replaced: show the scene they hold. */
  sync: () => void;
  /** Every displayed frame: the outline follows the camera. */
  frame: () => void;
  /** The scene on screen was voxelized, or could not be (`error`). */
  settled: (error?: string) => void;
  /** Add a file the user picked or dropped, or put a missing model back; where nothing changes, why. */
  importFile: (name: string, bytes: Uint8Array<ArrayBuffer>, at?: readonly [number, number]) => EditResult;
}

const SVG = 'http://www.w3.org/2000/svg';
/** Pointer reach of the handle (CSS px). */
const REACH = { fine: 12, coarse: 24 };
/** The handle stands this far (m) from the object. */
const HANDLE_OUT = 0.8;
const SNAP = 0.05;
const TURN_SNAP = 5;
/** A press that moves less (CSS px) is a click. */
const CLICK_SLOP = 5;
const megabytes = (n: number) => `${(n / 2 ** 20).toFixed(1)} MB`;

type Drag =
  /** `y`: height (m) of the horizontal plane the pointer moves on; (dx, dz): from there to the object. */
  | { mode: 'move'; index: number; y: number; dx: number; dz: number }
  | { mode: 'turn'; index: number; y: number };

export function setupYardEditor(
  params: VolumeParams,
  camera: YardCamera,
  models: ModelStore,
  deps: {
    canvas: HTMLCanvasElement;
    wrap: HTMLElement;
    host: HTMLElement;
    /** The current GPU set (null without a device), and whether its mask is of the current scene. */
    solids: () => { fields: VolumeFields; colliders: readonly ColliderObject[]; current: boolean } | null;
    /** The scene changed: rebuild what is on screen (also while paused). */
    changed: () => void;
  },
): YardEditor {
  const { canvas, wrap } = deps;
  const grid = () => gridById(params.gridId);
  const cell = () => spacing(grid());
  let groundFor = '';
  let groundNow: VolumeGround | null = null;
  function ground(): VolumeGround {
    const key = `${params.terrain} ${params.terrainRise} ${params.gridId}`;
    if (!groundNow || key !== groundFor) {
      groundNow = volumeGround(params.terrain, params.terrainRise, grid());
      groundFor = key;
    }
    return groundNow;
  }

  /** The imports the grid was last found to take: moving one about does not change that. */
  let checked = '';
  function check(scene: Scene): string | null {
    const imports = scene.filter((o): o is ModelObject => o.kind === 'model');
    if (imports.length === 0) return null;
    const key = `${params.gridId} ${scene.length} ${imports.map((o) => `${o.model} ${o.scale} ${o.yaw} ${o.solid.join()}`).join('|')}`;
    if (key === checked) return null;
    const problem = colliderProblem(placeYard(sceneYard(scene, cell(), models), ground()).colliders, grid(), cell());
    if (!problem) checked = key;
    return problem;
  }

  const editor = new SceneEditor({
    app: 'yard',
    params,
    defaults: defaultYardScene,
    fit: (o) => fitYard(o, grid()),
    check,
    changed: () => deps.changed(),
  });

  // --- imported models -----------------------------------------------------------

  const fileInput = createEl('input', { type: 'file', accept: '.glb,.gltf,model/gltf-binary,model/gltf+json', hidden: true, id: 'scene-import-file' });
  const importButton = createEl('button', {
    type: 'button', id: 'scene-import', textContent: 'Import .glb…',
    title: `Add a glTF model (.glb, up to ${megabytes(MAX_MODEL_BYTES)}), or drop the file on the yard. It stays on this device.`,
  });
  importButton.addEventListener('click', () => fileInput.click());
  fileInput.addEventListener('change', () => {
    const file = fileInput.files?.[0];
    if (file) void readFile(file);
    fileInput.value = '';
  });
  const tools = createEl('span', { className: 'scene-row' }, [importButton, fileInput]);

  const partList = createEl('fieldset', { className: 'scene-parts', id: 'scene-parts' });
  const allParts = (solid: boolean) => {
    const o = editor.object;
    const model = o?.kind === 'model' ? models.get(o.model) : undefined;
    if (model) setSolid(solid ? model.parts.map((_, i) => i) : []);
  };
  const everything = createEl('button', { type: 'button', textContent: 'All solid' });
  everything.addEventListener('click', () => allParts(true));
  const nothing = createEl('button', { type: 'button', textContent: 'None' });
  nothing.addEventListener('click', () => allParts(false));
  const details = createEl('div', { className: 'scene-row', hidden: true }, [
    createEl('span', { textContent: 'Solid parts' }), everything, nothing, partList,
  ]);
  partList.setAttribute('aria-label', 'Parts of the model that block the wind');

  function setSolid(solid: readonly number[]): void {
    if (editor.selected === null) return;
    const r = editor.patch(editor.selected, { solid });
    if (!r.ok) panel.status(r.reason, true);
    syncParts();
  }

  let partsOf = '';
  function syncParts(): void {
    const o = editor.object;
    const model = o?.kind === 'model' ? models.get(o.model) : undefined;
    details.hidden = !model;
    if (!model || o?.kind !== 'model') return;
    if (partsOf !== model.id) {
      partsOf = model.id;
      partList.replaceChildren(...model.parts.map((p, i) => {
        const box = createEl('input', { type: 'checkbox' });
        box.dataset.part = String(i);
        box.addEventListener('change', () => {
          const now = editor.object;
          if (now?.kind !== 'model') return;
          setSolid(box.checked ? [...now.solid, i].sort((a, b) => a - b) : now.solid.filter((k) => k !== i));
        });
        return createEl('label', {
          className: 'scene-check', title: `${p.triangles.toLocaleString('en')} triangles, ${p.closed ? 'closed' : 'open surface'}`,
        }, [box, p.name]);
      }));
    }
    const solid = new Set(o.solid);
    partList.querySelectorAll('input').forEach((box, i) => { box.checked = solid.has(i); });
  }
  editor.onUpdate(syncParts);

  async function readFile(file: File, at?: readonly [number, number]): Promise<void> {
    panel.setActive(true);
    // Before a byte of it is read.
    if (file.size > MAX_MODEL_BYTES) {
      refuse(file.name, `the file is ${megabytes(file.size)}; at most ${megabytes(MAX_MODEL_BYTES)} can be imported`);
      return;
    }
    panel.status(`Reading ${file.name}…`);
    try {
      importFile(file.name, new Uint8Array(await file.arrayBuffer()), at);
    } catch (e) {
      refuse(file.name, e instanceof Error ? e.message : String(e));
    }
  }

  function refuse(name: string, why: string): EditResult {
    const reason = `Could not import ${name}: ${why.replace(/^glTF: /, '').replace(/\.$/, '')}. The scene is unchanged.`;
    panel.status(reason, true);
    return { ok: false, reason };
  }

  function importFile(name: string, bytes: Uint8Array<ArrayBuffer>, at?: readonly [number, number]): EditResult {
    let model: StoredModel;
    try {
      model = readModel(bytes, name);
    } catch (e) {
      return refuse(name, e instanceof Error ? e.message : String(e));
    }
    const missing = !models.get(model.id);
    const waiting = editor.scene.filter((o) => o.kind === 'model' && o.model === model.id).length;
    if (missing) models.add(model);
    if (missing && waiting) {
      const problem = check(editor.scene);
      if (problem) {
        models.remove(model.id);
        return refuse(model.name, problem);
      }
      panel.status(`${model.name} is back in the yard.`);
      deps.changed();
      panel.sync();
      return { ok: true };
    }
    const scale = importScale(model.size, grid());
    const [x, z] = at ?? place(model.size[0] * scale, model.size[2] * scale);
    const r = editor.add([{
      kind: 'model', x, z, yaw: 0, model: model.id, name: model.name, scale, size: model.size, solid: model.solid,
    }]);
    if (!r.ok) {
      if (missing) models.remove(model.id);
      return refuse(model.name, r.reason);
    }
    const s = objectSize(editor.object!);
    panel.status(`${model.name} added: ${model.parts.length} part${model.parts.length > 1 ? 's' : ''}, `
      + `${model.triangles.toLocaleString('en')} triangles, ${s.w.toFixed(1)} × ${s.h.toFixed(1)} × ${s.d.toFixed(1)} m`
      + `${scale === 1 ? '' : `, scaled ×${scale} to suit the yard`}.`);
    return r;
  }

  // Dropped anywhere else, a file would replace the page.
  const carriesFile = (e: DragEvent) => e.dataTransfer?.types.includes('Files') ?? false;
  for (const type of ['dragover', 'drop'] as const) {
    window.addEventListener(type, (e) => { if (carriesFile(e)) e.preventDefault(); });
  }
  let over = 0;
  const showDrop = (on: boolean) => {
    if (!on) over = 0;
    wrap.classList.toggle('dropping', on);
  };
  wrap.addEventListener('dragenter', (e) => { if (carriesFile(e)) { over++; showDrop(true); } });
  wrap.addEventListener('dragleave', (e) => { if (carriesFile(e) && --over <= 0) showDrop(false); });
  wrap.addEventListener('drop', (e) => {
    showDrop(false);
    const file = e.dataTransfer?.files[0];
    if (!file) return;
    e.preventDefault();
    const ray = yardRay(canvas, camera, params, e.clientX, e.clientY);
    const hit = ray && camera.groundHit(ray);
    void readFile(file, hit ? [hit[0], hit[2]] : undefined);
  });

  // --- the panel -------------------------------------------------------------------

  /** A place for something `w` × `d` m near the middle of the view that touches nothing. */
  function place(w: number, d: number): [number, number] {
    const vp = viewports(params, canvas.width, canvas.height).yard;
    const hit = vp && camera.groundHit(camera.ray(0, 0, vp[2] / vp[3]));
    const inside = (v: number, half: number, length: number) => Math.max(half + 1.2, Math.min(length - half - 1.2, v));
    const cx = inside(hit ? hit[0] : VOLUME_DOMAIN.w / 2, w / 2, VOLUME_DOMAIN.w);
    const cz = inside(hit ? hit[2] : VOLUME_DOMAIN.d / 2, d / 2, VOLUME_DOMAIN.d);
    const taken = editor.scene.map((o) => ({ x: o.x, z: o.z, half: footprintHalf(o) }));
    const free = (x: number, z: number) => taken.every((t) =>
      Math.abs(x - t.x) > t.half[0] + w / 2 + 0.3 || Math.abs(z - t.z) > t.half[1] + d / 2 + 0.3);
    // Rings of candidates half a metre apart.
    for (let r = 0; r < 24; r++) {
      const n = Math.max(1, r * 6);
      for (let i = 0; i < n; i++) {
        const a = (i / n) * 2 * Math.PI;
        const x = cx + r * 0.5 * Math.cos(a);
        const z = cz + r * 0.5 * Math.sin(a);
        if (x === inside(x, w / 2, VOLUME_DOMAIN.w) && z === inside(z, d / 2, VOLUME_DOMAIN.d) && free(x, z)) return [snap(x), snap(z)];
      }
    }
    return [snap(cx), snap(cz)];
  }

  function add(kind: BoxKind): string {
    const { w, d } = newObject(kind, 'yard', 0, 0);
    const r = editor.add([newObject(kind, 'yard', ...place(w, d))]);
    if (!r.ok) return r.reason;
    const o = editor.object!;
    return `${editor.name()} added at x ${o.x.toFixed(2)} m, z ${o.z.toFixed(2)} m.`;
  }

  const panel: ScenePanel = setupScenePanel({
    host: deps.host,
    editor,
    add,
    onActive(on) {
      if (!on) drag = null;
      canvas.style.cursor = '';
      frame();
    },
    notes() {
      const s = deps.solids();
      const solids = s && s.current && params.solidObstacles ? { mask: s.fields.mask, colliders: s.colliders } : null;
      return [
        ...(params.solidObstacles ? [] : ['Obstacles are off: the scene is drawn but does not block the wind.']),
        ...yardSceneNotes(editor.scene, grid(), cell(), models, solids),
      ];
    },
    tools,
    details,
    hint: 'Drag an object to move it over the ground and its round handle to turn it; drag elsewhere to look around.'
      + ' With the canvas focused: N / P select, arrows move (Shift: faster), , . turn, [ ] width, - = height, H W F T B add,'
      + ' D duplicates, Delete removes, Ctrl+Z undoes, Esc ends. Drop a .glb file on the yard to import it.',
  });

  // --- the pointer -----------------------------------------------------------------

  let drag: Drag | null = null;
  let pointer: number | null = null;
  /** A press that was not on an object: a click there clears the selection. */
  let press: { id: number; x: number; y: number } | null = null;

  const snap = (v: number): number => Math.round(v / SNAP) * SNAP;
  const rayAt = (e: MouseEvent, clamp = false) => yardRay(canvas, camera, params, e.clientX, e.clientY, clamp);
  const box = (o: SceneObject): ObjectBox => objectBox(o, ground());
  /** Where the ray meets the horizontal plane at height `y`. */
  function onPlane(ray: { o: V3; d: V3 }, y: number): [number, number] | null {
    if (Math.abs(ray.d[1]) < 1e-3) return null;
    const t = (y - ray.o[1]) / ray.d[1];
    return t > 0 && t < 100 ? [ray.o[0] + ray.d[0] * t, ray.o[2] + ray.d[2] * t] : null;
  }

  /** The turning handle of the selected object: beside it, along its own x axis. */
  function handle(): { from: V3; at: V3 } | null {
    const o = editor.object;
    if (!o || o.kind === 'tree') return null;
    const b = box(o);
    const turn = turner(o.yaw);
    const y = b.y0 + 0.2;
    const point = (r: number): V3 => {
      const [dx, dz] = turn(r, 0);
      return [o.x + dx, y, o.z + dz];
    };
    return { from: point(b.hw), at: point(b.hw + HANDLE_OUT) };
  }

  const reach = (e: MouseEvent) => ('pointerType' in e && e.pointerType === 'touch' ? REACH.coarse : REACH.fine);

  function onHandle(e: MouseEvent): boolean {
    const h = handle();
    const at = h && project(h.at);
    const from = h && project(h.from);
    if (!at || !from) return false;
    // Seen from far off the handle is close to the object, which a finger must still be able to take.
    const near = Math.min(reach(e), Math.max(7, 0.7 * Math.hypot(at[0] - from[0], at[1] - from[1])));
    const r = canvas.getBoundingClientRect();
    return Math.hypot(e.clientX - r.left - at[0], e.clientY - r.top - at[1]) <= near;
  }

  function pick(e: MouseEvent): { index: number; t: number; ray: { o: V3; d: V3 } } | null {
    const ray = rayAt(e);
    if (!ray) return null;
    // Nothing behind a rise of the ground.
    const hit = camera.groundHit(ray);
    const limit = hit ? Math.hypot(hit[0] - ray.o[0], hit[1] - ray.o[1], hit[2] - ray.o[2]) + 0.5 : Infinity;
    let best: { index: number; t: number } | null = null;
    // Thin things are easier to hit by finger with a margin.
    const grow = reach(e) === REACH.coarse ? 0.25 : 0.08;
    editor.scene.forEach((o, index) => {
      const t = rayBox(ray, box(o), grow);
      if (t !== null && t <= limit && (!best || t < best.t)) best = { index, t };
    });
    const found = best as { index: number; t: number } | null;
    return found && { ...found, ray };
  }

  /** Left button, first finger, no modifier that pans the camera. */
  const mine = (e: MouseEvent) => panel.active && e.button === 0 && !e.shiftKey && !(e instanceof PointerEvent && !e.isPrimary);

  function claims(e: MouseEvent): boolean {
    // A second finger during a drag is not the camera's either.
    return drag !== null || (mine(e) && (onHandle(e) || pick(e) !== null));
  }

  canvas.addEventListener('pointerdown', (e) => {
    if (!mine(e)) return;
    canvas.focus({ preventScroll: true });
    press = null;
    const turning = onHandle(e);
    const hit = turning ? null : pick(e);
    if (!turning && !hit) {
      press = { id: e.pointerId, x: e.clientX, y: e.clientY };
      return;
    }
    e.preventDefault();
    if (hit) {
      editor.select(hit.index);
      const o = editor.object!;
      // On a plane through the point taken hold of, but well below the eye, where it would stop short.
      const y = Math.max(box(o).y0, Math.min(hit.ray.o[1] + hit.ray.d[1] * hit.t, hit.ray.o[1] - 1));
      const p = onPlane(hit.ray, y);
      if (!p) return;
      drag = { mode: 'move', index: hit.index, y, dx: o.x - p[0], dz: o.z - p[1] };
    } else {
      drag = { mode: 'turn', index: editor.selected!, y: handle()!.at[1] };
    }
    pointer = e.pointerId;
    try {
      canvas.setPointerCapture(e.pointerId);
    } catch { /* the pointer is already gone (or synthetic) */ }
    editor.begin();
  });

  canvas.addEventListener('pointermove', (e) => {
    if (!panel.active) return;
    if (!drag || e.pointerId !== pointer) {
      if (e.pointerType !== 'touch' && e.buttons === 0) {
        canvas.style.cursor = onHandle(e) ? 'grab' : pick(e) ? 'move' : '';
      }
      return;
    }
    const ray = rayAt(e, true);
    const p = ray && onPlane(ray, drag.y);
    const o = editor.scene[drag.index];
    if (!p || !o) return;
    if (drag.mode === 'move') {
      editor.patch(drag.index, { x: snap(p[0] + drag.dx), z: snap(p[1] + drag.dz) });
      return;
    }
    const step = e.shiftKey ? 0.5 : TURN_SNAP;
    const yaw = (Math.atan2(-(p[1] - o.z), p[0] - o.x) * 180) / Math.PI;
    editor.patch(drag.index, { yaw: Math.round(yaw / step) * step });
  });

  const up = (e: PointerEvent, cancelled: boolean) => {
    if (press?.id === e.pointerId) {
      if (!cancelled && panel.active && Math.hypot(e.clientX - press.x, e.clientY - press.y) < CLICK_SLOP) editor.select(null);
      press = null;
    }
    if (!drag || e.pointerId !== pointer) return;
    drag = null;
    pointer = null;
    if (cancelled) editor.cancel();
    else editor.commit();
  };
  canvas.addEventListener('pointerup', (e) => up(e, false));
  canvas.addEventListener('pointercancel', (e) => up(e, true));

  // Before the camera's listener on the window: keys the editor takes do not move the view.
  canvas.addEventListener('keydown', (e) => {
    if (!panel.active) return;
    const message = sceneEditorKey(editor, e, { add, exit: () => panel.setActive(false) });
    if (message === null) return;
    if (e.key === 'Escape') drag = null;
    e.preventDefault();
    e.stopPropagation();
    panel.status(message);
  });

  // --- the outline -------------------------------------------------------------------

  const svg = document.createElementNS(SVG, 'svg');
  svg.setAttribute('class', 'scene-overlay');
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('hidden', '');
  wrap.append(svg);
  /** What the outline was last drawn for. */
  let drawn = '';

  /** World (m) → CSS pixels on the canvas; null behind the eye. */
  function project(p: V3): [number, number] | null {
    const vp = viewports(params, canvas.width, canvas.height).yard;
    if (!vp) return null;
    const m = camera.viewProj(vp[2] / vp[3]).viewProj;
    const row = (r: number) => m[r]! * p[0] + m[4 + r]! * p[1] + m[8 + r]! * p[2] + m[12 + r]!;
    const w = row(3);
    if (w <= 1e-3) return null;
    const x = vp[0] + ((row(0) / w + 1) / 2) * vp[2];
    const y = vp[1] + ((1 - row(1) / w) / 2) * vp[3];
    return [(x / canvas.width) * canvas.clientWidth, (y / canvas.height) * canvas.clientHeight];
  }

  const line = (a: V3, b: V3): string => {
    const [p, q] = [project(a), project(b)];
    return p && q ? `M${p[0].toFixed(1)} ${p[1].toFixed(1)}L${q[0].toFixed(1)} ${q[1].toFixed(1)}` : '';
  };

  function boxPath(o: SceneObject): string {
    const b = box(o);
    const turn = turner(b.yaw);
    const corner = (i: number, y: number): V3 => {
      const [sx, sz] = [[-1, -1], [1, -1], [1, 1], [-1, 1]][i % 4]! as [number, number];
      const [dx, dz] = turn(sx * b.hw, sz * b.hd);
      return [b.x + dx, y, b.z + dz];
    };
    return [0, 1, 2, 3].map((i) =>
      line(corner(i, b.y0), corner(i + 1, b.y0)) + line(corner(i, b.y1), corner(i + 1, b.y1)) + line(corner(i, b.y0), corner(i, b.y1))).join('');
  }

  function frame(): void {
    const { scene } = editor;
    const lost = scene.filter((o) => o.kind === 'model' && !models.get(o.model));
    const shown = panel.active || lost.length > 0;
    const vp = viewports(params, canvas.width, canvas.height).yard;
    const key = shown && vp
      ? [sceneKey(params.scene), editor.selected, panel.active, lost.length, groundFor, params.terrain, params.terrainRise,
        canvas.clientWidth, canvas.clientHeight, ...vp, ...camera.viewProj(vp[2] / vp[3]).viewProj].join()
      : 'hidden';
    if (key === drawn) return;
    drawn = key;
    svg.toggleAttribute('hidden', key === 'hidden');
    if (key === 'hidden') return;
    const els: SVGElement[] = [];
    const path = (cls: string, d: string) => {
      const el = document.createElementNS(SVG, 'path');
      el.setAttribute('class', cls);
      el.setAttribute('d', d);
      els.push(el);
    };
    for (const o of lost) path('obj missing', boxPath(o));
    const o = panel.active ? editor.object : null;
    if (o) {
      path('obj sel', boxPath(o));
      const h = handle();
      const at = h && project(h.at);
      if (at) {
        path('stem', line(h.from, h.at));
        const c = document.createElementNS(SVG, 'circle');
        c.setAttribute('class', 'handle');
        c.setAttribute('cx', at[0].toFixed(1));
        c.setAttribute('cy', at[1].toFixed(1));
        c.setAttribute('r', '7');
        els.push(c);
      }
    }
    // Only over the yard's part of the canvas.
    svg.style.clipPath = `inset(0 0 ${(100 * (1 - vp![3] / canvas.height)).toFixed(2)}% 0)`;
    svg.replaceChildren(...els);
  }

  // With the edit as well as with the camera: the page may be too busy to draw a frame.
  editor.onUpdate(frame);

  let failed = false;
  panel.sync();
  return {
    get active() {
      return panel.active;
    },
    claims,
    frame,
    importFile,
    sync() {
      if (missingModels(params.scene, models).length) checked = '';
      editor.sync();
    },
    settled(error) {
      if (error === undefined && failed) panel.status('');
      failed = error !== undefined;
      if (error !== undefined) panel.status(`${error.replace(/^voxelize: /, '')}. The wind still sees the scene before this change.`, true);
      panel.sync();
    },
  };
}

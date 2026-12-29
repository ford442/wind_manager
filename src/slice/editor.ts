import { SceneEditor } from '../scene/editor';
import { defaultSliceScene, newObject } from '../scene/defaults';
import { sceneEditorKey } from '../scene/keys';
import { footprintHalf, type BoxKind, type BoxObject } from '../scene/objects';
import { setupScenePanel, type ScenePanel } from '../scene/panel';
import { cellSize } from '../sim/params';
import { DOMAIN } from '../render/sceneData';
import { sliceSceneNotes, solidBoxes, type SolidBox } from '../sim/solids';
import { groundHeightAt, terrainRows } from '../sim/terrain';
import { createEl } from '../ui/dom';
import { canvasToWorld } from '../ui/emitter';
import type { ScenarioId } from './gpu';
import { fitSlice, bodyRect, handleNear, handlesOf, objectAt, resized, snap, type Handle, type Rect } from './sceneGeometry';
import type { SliceSession } from './session';
import { BRUSH_SIZE, minBrush, strokeBlocks, tilesAlong, type Tile } from './wallBrush';

/**
 * The slice's scene editor. In edit mode the canvas belongs to it: drag an
 * object to move it, drag a handle to resize it, or paint walls with the brush.
 * The mask follows at the next displayed frame (`Fields.show`), also while
 * paused, and the pressure levels with it.
 */
export interface SliceEditor {
  readonly active: boolean;
  /** Leave edit mode (another mode takes the canvas). */
  exit: () => void;
  /** A key on the canvas while editing: whether the editor took it. The panel's status says what it did. */
  key: (e: KeyboardEvent) => boolean;
  /** The parameters were replaced: show the scene they hold. */
  sync: () => void;
}

/** How near a pointer must come to a handle or an edge (CSS px). */
const REACH = { fine: 8, coarse: 20 };
const HANDLE_SIZE = 10;
const SVG = 'http://www.w3.org/2000/svg';

type Drag =
  | { mode: 'move'; index: number; dx: number; dy: number }
  | { mode: 'resize'; index: number; handle: Handle; ground: number }
  | { mode: 'paint'; tiles: Map<string, Tile>; x: number; y: number; size: number };

export function setupSliceEditor(
  session: SliceSession,
  deps: {
    canvases: Record<ScenarioId, HTMLCanvasElement>;
    wraps: Record<ScenarioId, HTMLElement>;
    host: HTMLElement;
    /** Edit mode is on: whoever else uses the canvas pointer lets go. */
    onActive: (on: boolean) => void;
    /** The scene changed: the link follows. */
    changed: () => void;
  },
): SliceEditor {
  const { params } = session;
  const editor = new SceneEditor({
    app: 'slice',
    params,
    defaults: () => defaultSliceScene(params.domainW, params.domainH),
    fit: (o) => fitSlice(params, o),
    adapt: (o) => fitSlice(params, { ...o, x: (o.x / DOMAIN.w) * params.domainW }),
    changed: (settled) => { if (settled) deps.changed(); },
    slot: () => session.editing,
  });

  // --- the brush -------------------------------------------------------------------

  const brushToggle = createEl('button', {
    type: 'button', id: 'scene-brush', textContent: 'Wall brush', title: 'Paint walls on the slice: drag to draw, release to place',
  });
  brushToggle.setAttribute('aria-pressed', 'false');
  const brushSize = createEl('input', {
    type: 'range', id: 'scene-brush-size',
    min: String(BRUSH_SIZE.min), max: String(BRUSH_SIZE.max), step: String(BRUSH_SIZE.step), value: String(BRUSH_SIZE.default),
  });
  const brushLabel = createEl('span');
  const brushRow = createEl('label', { className: 'scene-field', hidden: true }, [brushLabel, brushSize]);
  const tools = createEl('span', { className: 'scene-row' }, [brushToggle, brushRow]);
  let brush = false;
  const tileSize = () => Math.max(minBrush(cellSize(params)), brushSize.valueAsNumber);
  const showBrushSize = () => { brushLabel.textContent = `Brush ${tileSize().toFixed(2)} m`; };
  brushSize.addEventListener('input', showBrushSize);
  function setBrush(on: boolean): void {
    brush = on;
    brushToggle.setAttribute('aria-pressed', String(on));
    brushRow.hidden = !on;
    showBrushSize();
    if (on) {
      editor.select(null);
      panel.status('Drag on the slice to paint a wall.');
    }
  }
  brushToggle.addEventListener('click', () => setBrush(!brush));

  // --- the panel -------------------------------------------------------------------

  function add(kind: BoxKind): string {
    const w = newObject(kind, 'slice', 0, 0).w;
    const o = newObject(kind, 'slice', freeSpot(w), 0);
    const r = editor.add([o]);
    if (!r.ok) return r.reason;
    setBrush(false);
    return `${editor.name()} added at x ${editor.object!.x.toFixed(2)} m.`;
  }

  /** The x nearest the middle (or the selected object) where something `w` wide touches nothing. */
  function freeSpot(w: number): number {
    const from = editor.object?.x ?? params.domainW / 2;
    const spans = editor.scene.map((o) => [o.x - footprintHalf(o)[0], o.x + footprintHalf(o)[0]] as const);
    const margin = 0.4;
    for (let k = 0; k < params.domainW / 0.5; k++) {
      const x = snap(from + (k % 2 === 0 ? 1 : -1) * Math.ceil(k / 2) * 0.5);
      if (x < w / 2 + 0.5 || x > params.domainW - w / 2 - 0.5) continue;
      if (spans.every(([a, b]) => x + w / 2 + margin < a || x - w / 2 - margin > b)) return x;
    }
    return from;
  }

  const panel: ScenePanel = setupScenePanel({
    host: deps.host,
    editor,
    add,
    onActive(on) {
      deps.host.classList.toggle('editing', on);
      if (!on) {
        drag = null;
        painted([]);
        setBrush(false);
      }
      deps.onActive(on);
      draw();
    },
    notes: () => [
      ...(params.solidObstacles ? [] : ['Obstacles are off: the scene is drawn but does not block the wind.']),
      ...sliceSceneNotes(params),
    ],
    tools,
    hint: 'Drag an object to move it and its round handles to resize it. With the canvas focused: N / P select, arrows move'
      + ' (Shift: faster), [ ] width, - = height, H W F T B add, D duplicates, Delete removes, Ctrl+Z undoes, Esc ends.',
  });

  // --- outlines --------------------------------------------------------------------

  const svgEl = <K extends keyof SVGElementTagNameMap>(tag: K, cls: string): SVGElementTagNameMap[K] => {
    const el = document.createElementNS(SVG, tag);
    el.setAttribute('class', cls);
    return el;
  };
  const overlays = (['A', 'B'] as const).map((id) => {
    const svg = svgEl('svg', 'scene-overlay');
    svg.setAttribute('aria-hidden', 'true');
    svg.setAttribute('hidden', '');
    const objects = svgEl('g', 'objects');
    const paint = svgEl('g', 'paint');
    svg.append(objects, paint);
    deps.wraps[id].append(svg);
    return { id, svg, objects, paint };
  });
  const pct = (v: number) => `${(v * 100).toFixed(3)}%`;
  /** Place an SVG rect over `r` (metres). */
  function placeRect(el: SVGRectElement, r: Rect): void {
    const { domainW: W, domainH: H } = params;
    el.setAttribute('x', pct(r.x0 / W));
    el.setAttribute('y', pct(1 - r.y1 / H));
    el.setAttribute('width', pct((r.x1 - r.x0) / W));
    el.setAttribute('height', pct((r.y1 - r.y0) / H));
  }

  let boxes: SolidBox[] = [];
  function draw(): void {
    const on = panel.active;
    if (on) boxes = solidBoxes(params);
    for (const o of overlays) {
      const mine = on && o.id === session.editing;
      o.svg.toggleAttribute('hidden', !mine);
      if (!mine) {
        o.objects.replaceChildren();
        continue;
      }
      const els: SVGElement[] = [];
      for (const b of boxes) {
        if (!b.inside) continue;
        const el = svgEl('rect', b.id === editor.selected ? 'obj sel' : 'obj');
        placeRect(el, bodyRect(b));
        els.push(el);
      }
      const sel = editor.selected === null ? undefined : boxes[editor.selected];
      if (sel?.inside) {
        for (const h of handlesOf(sel)) {
          const c = svgEl('circle', 'handle');
          c.setAttribute('cx', pct(h.x / params.domainW));
          c.setAttribute('cy', pct(1 - h.y / params.domainH));
          c.setAttribute('r', String(HANDLE_SIZE / 2));
          els.push(c);
        }
      }
      o.objects.replaceChildren(...els);
    }
  }
  editor.onUpdate(draw);

  /** Show the tiles painted so far. */
  function painted(tiles: Iterable<Tile>, size = 0): void {
    for (const o of overlays) {
      o.paint.replaceChildren(...(o.id !== session.editing ? [] : [...tiles].map((t) => {
        const el = svgEl('rect', 'brush');
        placeRect(el, { x0: t.i * size, x1: (t.i + 1) * size, y0: t.j * size, y1: (t.j + 1) * size });
        return el;
      })));
    }
  }

  // --- the pointer -----------------------------------------------------------------

  let drag: Drag | null = null;
  let pointer: number | null = null;
  /** The scenario the drag began in. */
  let dragIn: ScenarioId = 'A';

  /** `px` CSS pixels in metres on `canvas`, per axis (the canvas may be stretched). */
  function metres(canvas: HTMLCanvasElement, px: number): [number, number] {
    const r = canvas.getBoundingClientRect();
    return [(px / Math.max(1, r.width)) * params.domainW, (px / Math.max(1, r.height)) * params.domainH];
  }

  function handleAt(canvas: HTMLCanvasElement, x: number, y: number, px: number): Handle | null {
    const sel = editor.selected === null ? undefined : boxes[editor.selected];
    if (!sel?.inside) return null;
    return handleNear(sel, x, y, ...metres(canvas, px));
  }

  const pick = (canvas: HTMLCanvasElement, x: number, y: number, px: number) =>
    objectAt(boxes, x, y, metres(canvas, px / 2)[0]);
  const reach = (e: PointerEvent) => (e.pointerType === 'mouse' ? REACH.fine : REACH.coarse);
  /** Height (m) of the ground object `b` stands on. */
  const groundUnder = (b: SolidBox): number => highestGround(b.x0, b.x1);
  function highestGround(x0: number, x1: number): number {
    const h = cellSize(params);
    const g = { nx: params.nx, h, terrain: terrainRows(params) };
    let top = 0;
    for (let x = x0 + h / 2; x < x1; x += h) top = Math.max(top, groundHeightAt(g, x));
    return top;
  }

  function down(canvas: HTMLCanvasElement, e: PointerEvent): void {
    if (!panel.active || !e.isPrimary || (e.pointerType === 'mouse' && e.button !== 0)) return;
    e.preventDefault();
    canvas.focus({ preventScroll: true });
    pointer = e.pointerId;
    dragIn = session.editing;
    canvas.setPointerCapture(e.pointerId);
    const { x, y } = canvasToWorld(e.clientX, e.clientY, canvas, params);
    if (brush) {
      drag = { mode: 'paint', tiles: new Map(), x, y, size: tileSize() };
      paintTo(drag, x, y);
      return;
    }
    const handle = handleAt(canvas, x, y, reach(e));
    if (handle && editor.selected !== null) {
      drag = { mode: 'resize', index: editor.selected, handle, ground: groundUnder(boxes[editor.selected]!) };
      editor.begin();
      return;
    }
    const hit = pick(canvas, x, y, reach(e));
    editor.select(hit);
    if (hit === null) return;
    const o = editor.scene[hit] as BoxObject;
    drag = { mode: 'move', index: hit, dx: x - o.x, dy: y - o.y };
    editor.begin();
  }

  function paintTo(d: Extract<Drag, { mode: 'paint' }>, x: number, y: number): void {
    const [W, H] = [params.domainW, params.domainH];
    const [cx, cy] = [Math.max(0, Math.min(W, x)), Math.max(0, Math.min(H, y))];
    for (const t of tilesAlong(d.x, d.y, cx, cy, d.size)) d.tiles.set(`${t.i},${t.j}`, t);
    d.x = cx;
    d.y = cy;
    painted(d.tiles.values(), d.size);
  }

  function dragTo(x: number, y: number): void {
    if (!drag) return;
    if (drag.mode === 'paint') {
      paintTo(drag, x, y);
      return;
    }
    const o = editor.scene[drag.index] as BoxObject | undefined;
    if (!o) return;
    if (drag.mode === 'resize') {
      editor.patch(drag.index, resized(o, drag.handle, x, y, drag.ground));
      return;
    }
    // Blocks lift off the ground, and settle back onto it from near by.
    const lift = o.kind === 'block' ? snap(y - drag.dy) : 0;
    editor.patch(drag.index, { x: snap(x - drag.dx), y: lift < 0.12 ? 0 : lift });
  }

  function finish(cancelled: boolean): void {
    const d = drag;
    drag = null;
    pointer = null;
    if (!d) return;
    if (d.mode !== 'paint') {
      if (cancelled) editor.cancel();
      else editor.commit();
      return;
    }
    painted([]);
    if (cancelled) return;
    const blocks = strokeBlocks([...d.tiles.values()], d.size, highestGround);
    const r = editor.add(blocks);
    if (!r.ok) panel.status(`${r.reason} Use a wider brush, or delete some objects.`, true);
    else if (blocks.length) panel.status(`Wall painted: ${blocks.length} block${blocks.length > 1 ? 's' : ''}.`);
  }

  function cursor(canvas: HTMLCanvasElement, e: PointerEvent): void {
    if (e.pointerType === 'touch') return;
    const { x, y } = canvasToWorld(e.clientX, e.clientY, canvas, params);
    const handle = drag?.mode === 'resize' ? drag.handle : handleAt(canvas, x, y, REACH.fine);
    canvas.style.cursor = brush ? 'crosshair'
      : handle ? (handle === 'left' || handle === 'right' ? 'ew-resize' : 'ns-resize')
        : pick(canvas, x, y, REACH.fine) !== null ? 'move' : 'default';
  }

  for (const id of ['A', 'B'] as const) {
    const canvas = deps.canvases[id];
    canvas.addEventListener('pointerdown', (e) => down(canvas, e));
    canvas.addEventListener('pointermove', (e) => {
      if (!panel.active) return;
      if (e.pointerId === pointer && drag) {
        for (const ev of e.getCoalescedEvents?.() ?? [e]) {
          const { x, y } = canvasToWorld(ev.clientX, ev.clientY, canvas, params);
          dragTo(x, y);
        }
      }
      cursor(canvas, e);
    });
    canvas.addEventListener('pointerup', (e) => { if (e.pointerId === pointer) finish(false); });
    canvas.addEventListener('pointercancel', (e) => { if (e.pointerId === pointer) finish(true); });
  }

  panel.sync();
  return {
    get active() {
      return panel.active;
    },
    exit: () => panel.setActive(false),
    key(e) {
      if (!panel.active) return false;
      if (e.key === 'Escape' && drag) {
        panel.status(drag.mode === 'paint' ? 'Stroke given up.' : 'Move given up.');
        finish(true);
        return true;
      }
      const message = sceneEditorKey(editor, e, { add, exit: () => panel.setActive(false) });
      if (message !== null) panel.status(message);
      return message !== null;
    },
    sync() {
      showBrushSize();
      editor.sync();
      // Another scenario or scene came up under the pointer: what it held is not there any more.
      if (drag && (drag.mode === 'paint' ? dragIn !== session.editing : !editor.dragging)) {
        drag = null;
        pointer = null;
        painted([]);
      }
    },
  };
}

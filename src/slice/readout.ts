/**
 * The slice's hover / tap readout. Hovering with a mouse or pen reads the point
 * under it; "Read values" pins a point instead, moved by tapping, dragging or
 * the arrow keys (the canvas then places no emitters). With A/B running, both
 * scenarios are read at the same point.
 */

import type { ProbeReading } from '../instruments/layout';
import { createReadCursor, createReadoutPanel, type ReadoutRow } from '../scale/readoutView';
import { describeReading } from '../scale/readoutText';
import { formatNumber } from '../scale/fields';
import type { ReadoutPoint } from '../instruments/readout';
import { canvasToWorld } from '../ui/emitter';
import type { ScenarioGpu, ScenarioId, SliceGpu } from './gpu';
import type { SliceSession } from './session';

/** Arrow-key steps (m); Shift takes the large one. */
const STEP = 0.1;
const COARSE_STEP = 1;
/** Keyboard and tap readings are spoken once the point has rested this long (ms). */
const ANNOUNCE_MS = 450;

const HINT = 'Hover over the slice to read it, or press “Read values” to pin a point (tap, drag or arrow keys).';

export interface SliceReadout {
  /** Read mode is on: the canvases' pointer is the readout's, not the emitters'. */
  readonly active: boolean;
  /** Leave read mode (another mode takes the canvas). */
  exit: () => void;
  /** Route each scenario's readings here. */
  bind: (r: SliceGpu) => void;
  /** After a frame's submit: sample the point again if the fields moved on. */
  afterSubmit: (r: SliceGpu) => void;
  /** Keep the crosshair and the panel in step with the page (A/B, sizes). */
  sync: () => void;
}

export function setupSliceReadout(
  session: SliceSession,
  opts: {
    canvases: Record<ScenarioId, HTMLCanvasElement>;
    wraps: Record<ScenarioId, HTMLElement>;
    panel: HTMLElement;
    toggle: HTMLButtonElement;
  },
): SliceReadout {
  const panel = createReadoutPanel(opts.panel, HINT);
  let active = false;
  /** The point read (m), pinned in read mode and hovered otherwise. */
  let point: ReadoutPoint | null = null;
  const readings = new Map<ScenarioId, { point: ReadoutPoint; reading: ProbeReading }>();
  const asked = new Map<ScenarioId, string>();
  let announceTimer = 0;

  const cursors = (['A', 'B'] as const).map((id) => ({
    id,
    cursor: createReadCursor(opts.wraps[id], {
      step: (dx, dy, coarse) => {
        const s = coarse ? COARSE_STEP : STEP;
        const at = point ?? centre();
        moveTo(at.x + dx * s, at.y + dy * s);
        announceSoon();
      },
      read: () => announceSoon(0),
      exit: () => {
        setActive(false);
        opts.toggle.focus();
      },
    }),
  }));

  const where = (p: ReadoutPoint) => `x ${formatNumber(p.x, 2)} m, y ${formatNumber(p.y, 2)} m`;
  const centre = (): ReadoutPoint => ({ x: session.params.domainW / 2, y: session.params.domainH / 4, z: 0 });

  function moveTo(x: number, y: number): void {
    const p = session.params;
    point = { x: Math.min(p.domainW, Math.max(0, x)), y: Math.min(p.domainH, Math.max(0, y)), z: 0 };
    sync();
    for (const id of session.active()) {
      const g = session.gpuOf(id);
      if (g) sample(id, g, true);
    }
  }

  function clear(): void {
    point = null;
    readings.clear();
    asked.clear();
    sync();
  }

  function sample(id: ScenarioId, g: ScenarioGpu, moved: boolean): void {
    if (!point) return;
    // Only when something can have changed: the frame or the point.
    const key = `${g.sim.frame} ${point.x} ${point.y}`;
    if (!moved && asked.get(id) === key) return;
    asked.set(id, key);
    g.readout.request(g.sim.getFields(), point);
  }

  const rows = (): ReadoutRow[] => session.active().map((id) => {
    const r = readings.get(id);
    return {
      label: session.compare ? id : null,
      text: r ? describeReading(r.reading, session.paramsOf(id).tAmb, 2) : null,
    };
  });

  function render(): void {
    if (!point) {
      panel.clear();
      return;
    }
    const first = readings.get(session.active()[0]!);
    panel.show(where(first?.point ?? point), rows());
  }

  function announceSoon(delay = ANNOUNCE_MS): void {
    clearTimeout(announceTimer);
    announceTimer = window.setTimeout(announce, delay);
  }

  function announce(): void {
    if (!point) return;
    const current = session.active().every((id) => {
      const r = readings.get(id);
      return r && r.point.x === point!.x && r.point.y === point!.y;
    });
    // The reading of this point is still on its way.
    if (!current) {
      announceSoon(100);
      return;
    }
    const spoken = session.active().map((id, i) => {
      const text = rows()[i]!.text!.spoken;
      return session.compare ? `Scenario ${id}: ${text}` : text;
    });
    panel.announce(`At ${where(point).replace(/ m\b/g, ' metres')}. ${spoken.join('. ')}.`);
  }

  function sync(): void {
    const p = session.params;
    for (const { id, cursor } of cursors) {
      cursor.setActive(active);
      const wrap = opts.wraps[id];
      if (!point || wrap.hidden) cursor.hide();
      else cursor.place((point.x / p.domainW) * wrap.clientWidth, (1 - point.y / p.domainH) * wrap.clientHeight);
    }
    render();
  }

  function setActive(on: boolean): void {
    active = on;
    opts.toggle.setAttribute('aria-pressed', String(on));
    opts.toggle.classList.toggle('active', on);
    for (const id of ['A', 'B'] as const) opts.wraps[id].classList.toggle('reading', on);
    if (!on) {
      clearTimeout(announceTimer);
      clear();
      return;
    }
    const start = point ?? centre();
    moveTo(start.x, start.y);
    cursors.find((c) => c.id === session.editing)!.cursor.element.focus();
    announceSoon();
  }

  opts.toggle.addEventListener('click', () => setActive(!active));

  for (const id of ['A', 'B'] as const) {
    const canvas = opts.canvases[id];
    let dragging: number | null = null;
    const at = (e: PointerEvent) => {
      const w = canvasToWorld(e.clientX, e.clientY, canvas, session.paramsOf(id));
      moveTo(w.x, w.y);
    };
    canvas.addEventListener('pointerdown', (e) => {
      if (!active || !e.isPrimary || (e.pointerType === 'mouse' && e.button !== 0)) return;
      e.preventDefault();
      dragging = e.pointerId;
      canvas.setPointerCapture(e.pointerId);
      at(e);
      announceSoon();
    });
    canvas.addEventListener('pointermove', (e) => {
      if (active) {
        if (e.pointerId === dragging) {
          at(e);
          announceSoon();
        }
      } else if (e.pointerType !== 'touch') at(e);
    });
    const end = (e: PointerEvent) => {
      if (e.pointerId === dragging) dragging = null;
    };
    canvas.addEventListener('pointerup', end);
    canvas.addEventListener('pointercancel', end);
    canvas.addEventListener('pointerleave', () => {
      if (!active) clear();
    });
  }

  return {
    get active() {
      return active;
    },
    exit() {
      if (active) setActive(false);
    },
    bind(r) {
      const bind = (id: ScenarioId, g: ScenarioGpu | null) => {
        readings.delete(id);
        asked.delete(id);
        if (!g) return;
        g.readout.onReading = (p, reading) => {
          // Hovering ended while it was on its way.
          if (!point) return;
          readings.set(id, { point: p, reading });
          render();
        };
      };
      bind('A', r.a);
      bind('B', r.b);
    },
    afterSubmit(r) {
      if (!point) return;
      sample('A', r.a, false);
      if (session.compare && r.b) sample('B', r.b, false);
    },
    sync,
  };
}

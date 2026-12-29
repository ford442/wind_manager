/**
 * The yard's hover / tap readout, on the side view. A mouse or pen over it
 * reads the point underneath; a click or tap (or "Read values", for the
 * keyboard) pins a point, moved by dragging or the arrow keys. The strip is
 * the readout's: the camera does not take its pointer (src/volume/input.ts).
 */

import type { ProbeReading } from '../instruments/layout';
import type { Readout, ReadoutPoint } from '../instruments/readout';
import { formatNumber } from '../scale/fields';
import { createReadCursor, createReadoutPanel } from '../scale/readoutView';
import { describeReading } from '../scale/readoutText';
import type { VolumeFields } from './fields';
import { VOLUME_DOMAIN } from './grid';
import type { VolumeParams } from './params';
import { viewports } from './scene';
import { pixelOfPoint, pointAtPixel, sliceCoords, slicePoint, sliceWidth, type Rect } from './sideSlice';

/** Arrow-key steps (m); Shift takes the large one. */
const STEP = 0.1;
const COARSE_STEP = 1;
/** Keyboard and pointer readings are spoken once the point has rested this long (ms). */
const ANNOUNCE_MS = 450;

const HINT = 'Point at the side view to read it; click, tap or “Read values” pins a point (drag or arrow keys move it).';
const HIDDEN_HINT = 'The readout reads the side view: choose a layout that shows it.';

export interface YardReadoutGpu {
  fields: VolumeFields;
  sim: { readonly frame: number };
  readout: Readout;
}

export interface YardReadout {
  /** The pointer at (clientX, clientY) is on the side view, so not the camera's. */
  claims: (clientX: number, clientY: number) => boolean;
  /** After a device build or a grid change: route readings here and forget the old ones. */
  bind: (r: YardReadoutGpu) => void;
  /** After a frame's submit: sample the point again if the fields moved on. */
  afterSubmit: (r: YardReadoutGpu) => void;
  /** Keep the crosshair and the panel in step with the page. */
  sync: () => void;
}

export function setupYardReadout(
  params: VolumeParams,
  resources: () => YardReadoutGpu | null,
  opts: { canvas: HTMLCanvasElement; wrap: HTMLElement; panel: HTMLElement; toggle: HTMLButtonElement },
): YardReadout {
  const { canvas, toggle } = opts;
  const panel = createReadoutPanel(opts.panel, HINT);
  let pinned = false;
  /** The point read, as (metres across the slice, height): it follows the slice when that moves. */
  let at: [number, number] | null = null;
  let last: { point: ReadoutPoint; reading: ProbeReading } | null = null;
  let asked = '';
  let announceTimer = 0;
  let dragging: number | null = null;

  const side = (): Rect | null => viewports(params, canvas.width, canvas.height).side;
  const point = (): ReadoutPoint | null => (at ? slicePoint(params, Math.min(at[0], sliceWidth(params)), at[1]) : null);
  const centre = (): [number, number] => [sliceWidth(params) / 2, VOLUME_DOMAIN.h / 4];
  const where = (p: ReadoutPoint) => `x ${formatNumber(p.x, 2)} m, y ${formatNumber(p.y, 2)} m, z ${formatNumber(p.z, 2)} m`;
  const text = () => (last ? describeReading(last.reading, params.tAmb, 3) : null);

  /** Client coordinates → canvas pixels. */
  function canvasPixel(clientX: number, clientY: number): [number, number] {
    const r = canvas.getBoundingClientRect();
    return [((clientX - r.left) / r.width) * canvas.width, ((clientY - r.top) / r.height) * canvas.height];
  }

  function claims(clientX: number, clientY: number): boolean {
    const s = side();
    if (!s) return false;
    const [px, py] = canvasPixel(clientX, clientY);
    return px >= s[0] && py >= s[1] && px <= s[0] + s[2] && py <= s[1] + s[3];
  }

  /** The point of the slice under the pointer (`clamp`: the nearest one, for drags). */
  function under(clientX: number, clientY: number, clamp: boolean): [number, number] | null {
    const s = side();
    if (!s) return null;
    const p = pointAtPixel(params, s, ...canvasPixel(clientX, clientY), clamp);
    return p && sliceCoords(params, p);
  }

  function moveTo(along: number, up: number): void {
    at = [
      Math.min(sliceWidth(params), Math.max(0, along)),
      Math.min(VOLUME_DOMAIN.h, Math.max(0, up)),
    ];
    const r = resources();
    if (r) sample(r);
    sync();
  }

  function clear(): void {
    at = null;
    last = null;
    asked = '';
    sync();
  }

  function sample(r: YardReadoutGpu): void {
    const p = point();
    if (!p) return;
    // Only when something can have changed: the frame or the point.
    const key = `${r.sim.frame} ${p.x} ${p.y} ${p.z}`;
    if (asked === key) return;
    asked = key;
    r.readout.request(r.fields, p);
  }

  function announceSoon(delay = ANNOUNCE_MS): void {
    clearTimeout(announceTimer);
    announceTimer = window.setTimeout(announce, delay);
  }

  function announce(): void {
    const p = point();
    if (!p) return;
    // The reading of this point is still on its way.
    if (!last || last.point.x !== p.x || last.point.y !== p.y || last.point.z !== p.z) {
      if (resources()) announceSoon(100);
      return;
    }
    panel.announce(`At ${where(p).replace(/ m\b/g, ' metres')}. ${text()!.spoken}.`);
  }

  function sync(): void {
    const s = side();
    toggle.disabled = !s;
    if (!s && (pinned || at)) {
      pinned = false;
      at = null;
      last = null;
      asked = '';
    }
    toggle.setAttribute('aria-pressed', String(pinned));
    toggle.classList.toggle('active', pinned);
    cursor.setActive(pinned);
    const p = point();
    if (!s || !p) {
      cursor.hide();
      panel.clear(s ? undefined : HIDDEN_HINT);
      return;
    }
    const [px, py] = pixelOfPoint(params, s, p);
    cursor.place((px / canvas.width) * canvas.clientWidth, (py / canvas.height) * canvas.clientHeight);
    panel.show(where(last?.point ?? p), [{ label: null, text: text() }]);
  }

  function pin(point_: [number, number]): void {
    pinned = true;
    moveTo(...point_);
    cursor.element.focus({ preventScroll: true });
    announceSoon();
  }

  function unpin(): void {
    pinned = false;
    clearTimeout(announceTimer);
    clear();
  }

  const cursor = createReadCursor(opts.wrap, {
    step: (dx, dy, coarse) => {
      const s = coarse ? COARSE_STEP : STEP;
      const [along, up] = at ?? centre();
      moveTo(along + dx * s, up + dy * s);
      announceSoon();
    },
    read: () => announceSoon(0),
    exit: () => {
      unpin();
      toggle.focus();
    },
  });

  toggle.addEventListener('click', () => {
    if (pinned) unpin();
    else pin(at ?? centre());
  });

  canvas.addEventListener('pointerdown', (e) => {
    if (!e.isPrimary || (e.pointerType === 'mouse' && e.button !== 0) || !claims(e.clientX, e.clientY)) return;
    const p = under(e.clientX, e.clientY, false);
    if (!p) return;
    e.preventDefault();
    dragging = e.pointerId;
    try {
      canvas.setPointerCapture(e.pointerId);
    } catch { /* the pointer is already gone (or synthetic) */ }
    pin(p);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (e.pointerId === dragging) {
      const p = under(e.clientX, e.clientY, true);
      if (p) {
        moveTo(...p);
        announceSoon();
      }
    } else if (!pinned && e.pointerType !== 'touch') {
      // Hovering only: a camera drag passing over the strip reads nothing.
      const p = e.buttons === 0 ? under(e.clientX, e.clientY, false) : null;
      if (p) moveTo(...p);
      else if (at) clear();
    }
  });
  const end = (e: PointerEvent) => {
    if (e.pointerId === dragging) dragging = null;
  };
  canvas.addEventListener('pointerup', end);
  canvas.addEventListener('pointercancel', end);
  canvas.addEventListener('pointerleave', () => {
    if (!pinned) clear();
  });

  return {
    claims,
    bind(r) {
      last = null;
      asked = '';
      r.readout.onReading = (p, reading) => {
        // Hovering ended while it was on its way.
        if (!at) return;
        last = { point: p, reading };
        sync();
      };
    },
    afterSubmit(r) {
      if (at) sample(r);
    },
    sync,
  };
}

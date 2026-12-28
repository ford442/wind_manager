/**
 * The readout's page parts: the panel with the values (and a live region for
 * screen readers), and the crosshair that marks the point read. In read mode
 * the crosshair is a focusable button that the arrow keys move.
 */

import { createEl } from '../ui/dom';
import type { ReadingText } from './readoutText';

export interface ReadoutRow {
  /** "A" / "B" when two scenarios run, else null. */
  label: string | null;
  text: ReadingText | null;
}

export interface ReadoutPanel {
  /** `position` as shown; `rows` one per view. */
  show: (position: string, rows: readonly ReadoutRow[]) => void;
  /** Back to the hint, or `message`. */
  clear: (message?: string) => void;
  /** Say `text` to a screen reader (not shown). */
  announce: (text: string) => void;
}

const COLUMNS = ['Wind', 'Temperature', 'T − ambient', 'RH'] as const;

export function createReadoutPanel(host: HTMLElement, hint: string): ReadoutPanel {
  const position = createEl('div', { className: 'readout-pos', textContent: hint });
  const table = createEl('table', { className: 'readout-table', hidden: true });
  const caption = createEl('caption', { className: 'sr-only', textContent: 'Values at the point read' });
  const head = createEl('thead');
  const body = createEl('tbody');
  table.append(caption, head, body);
  const live = createEl('div', { className: 'sr-only' });
  live.setAttribute('aria-live', 'polite');
  host.replaceChildren(position, table, live);
  let labelled: boolean | null = null;

  const cell = (row: HTMLTableRowElement, tag: 'th' | 'td', text: string) => {
    const c = createEl(tag, { textContent: text });
    row.append(c);
    return c;
  };

  return {
    show(where, rows) {
      const withLabels = rows.some((r) => r.label !== null);
      if (withLabels !== labelled) {
        labelled = withLabels;
        const tr = createEl('tr');
        for (const h of withLabels ? ['', ...COLUMNS] : COLUMNS) cell(tr, 'th', h).scope = 'col';
        head.replaceChildren(tr);
      }
      if (position.textContent !== where) position.textContent = where;
      table.hidden = false;
      while (body.rows.length > rows.length) body.deleteRow(-1);
      while (body.rows.length < rows.length) body.insertRow();
      rows.forEach((r, i) => {
        const tr = body.rows[i]!;
        const values = [...(withLabels ? [r.label ?? ''] : []),
          r.text?.wind ?? '…', r.text?.temperature ?? '…', r.text?.anomaly ?? '…', r.text?.humidity ?? '…'];
        while (tr.cells.length > values.length) tr.deleteCell(-1);
        while (tr.cells.length < values.length) tr.insertCell();
        values.forEach((v, k) => {
          if (tr.cells[k]!.textContent !== v) tr.cells[k]!.textContent = v;
        });
      });
    },
    clear(message = hint) {
      table.hidden = true;
      if (position.textContent !== message) position.textContent = message;
    },
    announce(text) {
      // Emptied first, so the same words are spoken again.
      live.textContent = '';
      live.textContent = text;
    },
  };
}

export interface ReadCursor {
  readonly element: HTMLButtonElement;
  /** Put it at (left, top) CSS px in its parent. */
  place: (left: number, top: number) => void;
  hide: () => void;
  /** In read mode it takes focus and keys; else it only marks the hovered point. */
  setActive: (on: boolean) => void;
}

export function createReadCursor(
  parent: HTMLElement,
  opts: {
    /** An arrow key: one step right (dx) or up (dy); `coarse` with Shift. */
    step: (dx: number, dy: number, coarse: boolean) => void;
    /** Enter or Space: read the point aloud. */
    read: () => void;
    /** Escape: leave read mode. */
    exit: () => void;
  },
): ReadCursor {
  const element = createEl('button', { type: 'button', className: 'read-cursor', hidden: true, tabIndex: -1 });
  element.setAttribute(
    'aria-label',
    'Readout position: arrow keys move it (Shift for larger steps), Enter reads the values aloud, Escape leaves',
  );
  parent.append(element);
  const ARROWS: Record<string, readonly [number, number]> = {
    ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1],
  };
  element.addEventListener('keydown', (e) => {
    const move = ARROWS[e.key];
    if (move) opts.step(move[0], move[1], e.shiftKey);
    else if (e.key === 'Enter' || e.key === ' ') opts.read();
    else if (e.key === 'Escape') opts.exit();
    else return;
    // The page's shortcuts (camera, emitters) stay out of it.
    e.preventDefault();
    e.stopPropagation();
  });
  return {
    element,
    place(left, top) {
      element.style.left = `${left}px`;
      element.style.top = `${top}px`;
      element.hidden = false;
    },
    hide() {
      element.hidden = true;
    },
    setActive(on) {
      element.tabIndex = on ? 0 : -1;
      // Just a mark on the picture while only hovering.
      element.setAttribute('aria-hidden', String(!on));
      element.classList.toggle('active', on);
    },
  };
}

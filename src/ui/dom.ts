/**
 * Typed DOM lookup and creation. Every lookup checks the element's type at run
 * time, so a renamed id or a changed tag fails here, by name, not later.
 */

/** A DOM element class, e.g. `HTMLInputElement`. */
export type ElementClass<T extends Element> = new () => T;

function checked<T extends Element>(el: Element | null, type: ElementClass<T>, what: string): T | null {
  if (el === null) return null;
  if (!(el instanceof type)) {
    throw new TypeError(`${what} is <${el.tagName.toLowerCase()}>, expected ${type.name}`);
  }
  return el;
}

/** The element with `id`, or null when the page does not have it. */
export function findById<T extends Element>(id: string, type: ElementClass<T>): T | null {
  return checked(document.getElementById(id), type, `#${id}`);
}

/** The element with `id`; throws when it is missing. */
export function byId<T extends Element>(id: string, type: ElementClass<T>): T {
  const el = findById(id, type);
  if (el === null) throw new Error(`#${id} missing`);
  return el;
}

/** The first match of `selector`; throws when there is none. */
export function bySelector<T extends Element>(selector: string, type: ElementClass<T>): T {
  const el = checked(document.querySelector(selector), type, selector);
  if (el === null) throw new Error(`${selector} missing`);
  return el;
}

export const $ = (id: string): HTMLElement => byId(id, HTMLElement);
export const $input = (id: string): HTMLInputElement => byId(id, HTMLInputElement);
export const $button = (id: string): HTMLButtonElement => byId(id, HTMLButtonElement);
export const $select = (id: string): HTMLSelectElement => byId(id, HTMLSelectElement);
export const $canvas = (id: string): HTMLCanvasElement => byId(id, HTMLCanvasElement);
export const $table = (id: string): HTMLTableElement => byId(id, HTMLTableElement);
export const $textarea = (id: string): HTMLTextAreaElement => byId(id, HTMLTextAreaElement);

/**
 * A new `<tag>` with `props` assigned in the order written (an input's `type`
 * and range go before its `value`), then `children` appended.
 */
export function createEl<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  props: Partial<HTMLElementTagNameMap[K]> = {},
  children: readonly (Node | string)[] = [],
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  Object.assign(el, props);
  if (children.length > 0) el.append(...children);
  return el;
}

/**
 * A listener for async work: what `run` rejects with (or throws) goes to
 * `onError` instead of becoming an unhandled rejection.
 */
export function asyncListener(run: () => Promise<void>, onError: (e: unknown) => void): () => void {
  return () => {
    run().catch(onError);
  };
}

/** Whether focus or a key press belongs to a form control (page shortcuts stay out of it). */
export function isFormControl(target: EventTarget | null): boolean {
  return target instanceof HTMLInputElement
    || target instanceof HTMLTextAreaElement
    || target instanceof HTMLSelectElement;
}

/** Set text on a known stats/label element; no-op if missing (diagnostics path). */
export function setText(id: string, text: string): void {
  const el = document.getElementById(id);
  if (el) el.textContent = text;
}

export function setTextClass(id: string, className: string, add: boolean): void {
  const el = document.getElementById(id);
  if (el) el.classList.toggle(className, add);
}

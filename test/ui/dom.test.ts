import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { $, $input, asyncListener, bySelector, createEl, findById, isFormControl, setText } from '../../src/ui/dom';

// Node has no DOM: stand-ins for the few classes and methods the helpers touch.
class FakeElement {
  textContent = '';
  readonly children: unknown[] = [];
  constructor(readonly tagName = 'DIV') {}
  append(...nodes: unknown[]) { this.children.push(...nodes); }
}
class FakeInput extends FakeElement { constructor() { super('INPUT'); } }
class FakeSelect extends FakeElement { constructor() { super('SELECT'); } }
class FakeTextArea extends FakeElement { constructor() { super('TEXTAREA'); } }

const elements = new Map<string, FakeElement>();

beforeEach(() => {
  elements.clear();
  elements.set('box', new FakeElement());
  elements.set('field', new FakeInput());
  vi.stubGlobal('HTMLElement', FakeElement);
  vi.stubGlobal('HTMLInputElement', FakeInput);
  vi.stubGlobal('HTMLSelectElement', FakeSelect);
  vi.stubGlobal('HTMLTextAreaElement', FakeTextArea);
  vi.stubGlobal('document', {
    getElementById: (id: string) => elements.get(id) ?? null,
    querySelector: (s: string) => elements.get(s.slice(1)) ?? null,
    createElement: (tag: string) => new FakeElement(tag.toUpperCase()),
  });
});
afterEach(() => vi.unstubAllGlobals());

describe('element lookup', () => {
  it('returns the element of the expected type', () => {
    expect($('field')).toBe(elements.get('field'));
    expect($input('field')).toBe(elements.get('field'));
  });

  it('throws by name for a missing element', () => {
    expect(() => $('nope')).toThrow('#nope missing');
    expect(() => bySelector('.nope', HTMLElement)).toThrow('.nope missing');
  });

  it('throws for an element of another type, also on the optional lookup', () => {
    expect(() => $input('box')).toThrow('#box is <div>');
    expect(() => findById('box', HTMLInputElement)).toThrow(TypeError);
  });

  it('gives null, or does nothing, where the element is optional', () => {
    expect(findById('nope', HTMLElement)).toBeNull();
    expect(() => setText('nope', 'x')).not.toThrow();
    setText('box', 'x');
    expect(elements.get('box')!.textContent).toBe('x');
  });
});

describe('createEl', () => {
  it('assigns properties and appends children', () => {
    const el = createEl('span', { textContent: 'a' }, ['b']) as unknown as FakeElement;
    expect([el.tagName, el.textContent, el.children]).toEqual(['SPAN', 'a', ['b']]);
  });
});

describe('isFormControl', () => {
  it('accepts inputs, selects and textareas only', () => {
    const targets = [new FakeInput(), new FakeSelect(), new FakeTextArea(), new FakeElement(), null];
    expect(targets.map((t) => isFormControl(t as unknown as EventTarget | null)))
      .toEqual([true, true, true, false, false]);
  });
});

describe('asyncListener', () => {
  it('hands a rejection, or a synchronous throw, to onError', async () => {
    const seen: unknown[] = [];
    const onError = (e: unknown) => seen.push(e);
    asyncListener(() => Promise.reject(new Error('later')), onError)();
    asyncListener(async () => { throw new Error('now'); }, onError)();
    asyncListener(async () => {}, onError)();
    await new Promise((r) => setTimeout(r));
    expect(seen.map((e) => (e as Error).message).sort()).toEqual(['later', 'now']);
  });
});

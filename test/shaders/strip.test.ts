import { describe, expect, it } from 'vitest';
import { allShaderModules } from '../../src/shaders/modules';
import { stripWgsl } from '../../tools/wgslStripPlugin';

describe('stripWgsl (what the production build ships)', () => {
  it('drops comments and indentation and keeps every line', () => {
    const src = '// top\nfn f() {\n    let a = 1; // tail\n\t/* one\n /* nested */\n two */ let b = a/*x*/+a;\n}\n';
    expect(stripWgsl(src)).toBe('\nfn f() {\nlet a = 1;\n\n\nlet b = a +a;\n}\n');
  });

  it('leaves division alone and refuses an unterminated block comment', () => {
    expect(stripWgsl('let q = a / b; // a/b')).toBe('let q = a / b;');
    expect(() => stripWgsl('fn f() {} /* open')).toThrow(/unterminated/);
  });

  it('keeps the line count and the tokens of every shader part', () => {
    // Line comments are the only kind in src/shaders, so this is an independent oracle.
    const tokens = (s: string) => s.replace(/\/\/[^\n]*/g, '').split(/\s+/).filter(Boolean);
    const parts = new Map(allShaderModules().flatMap((m) => m.parts.map((p) => [p.name, p.code] as const)));
    for (const [name, code] of parts) {
      const out = stripWgsl(code);
      expect(out.split('\n').length, name).toBe(code.split('\n').length);
      expect(out, name).not.toMatch(/\/\/|\/\*/);
      expect(tokens(out), name).toEqual(tokens(code));
    }
  });
});

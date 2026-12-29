import { readFile } from 'node:fs/promises';
import type { Plugin } from 'vite';

/**
 * WGSL without comments, indentation or trailing space. Every line break is
 * kept, so the `file:line` of a compile error still points into the source
 * file (the column then counts from the first non-blank character).
 *
 * WGSL has no string or character literals, so `//` and `/*` always open a
 * comment. Block comments nest.
 */
export function stripWgsl(source: string): string {
  let out = '';
  let depth = 0;
  for (let i = 0; i < source.length; i++) {
    const two = source.slice(i, i + 2);
    if (two === '/*') {
      // A comment separates tokens, so it leaves a space behind.
      if (depth === 0) out += ' ';
      depth++;
      i++;
    } else if (depth > 0) {
      if (two === '*/') {
        depth--;
        i++;
      } else if (source[i] === '\n') {
        out += '\n';
      }
    } else if (two === '//') {
      const end = source.indexOf('\n', i);
      i = (end < 0 ? source.length : end) - 1;
    } else {
      out += source[i];
    }
  }
  if (depth > 0) throw new Error('unterminated /* comment in WGSL');
  return out.split('\n').map((line) => line.trim()).join('\n');
}

/**
 * `import src from './x.wgsl?raw'` yields {@link stripWgsl} of the file.
 * `vite build` uses it (vite.config.ts), and so does `check:wgsl`, which
 * therefore validates the text that ships. The dev server keeps the comments.
 */
export function wgslStripPlugin(): Plugin {
  return {
    name: 'wind-manager:strip-wgsl',
    // Before Vite's own `?raw` loader.
    enforce: 'pre',
    async load(id) {
      const [file = '', query] = id.split('?');
      if (!file.endsWith('.wgsl') || query !== 'raw') return null;
      this.addWatchFile(file);
      const code = stripWgsl(await readFile(file, 'utf8'));
      return { code: `export default ${JSON.stringify(code)};`, moduleType: 'js' };
    },
  };
}

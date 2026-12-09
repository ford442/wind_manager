/**
 * Byte offsets of a WGSL struct's members under the WGSL host-shareable layout
 * rules (alignment and size of scalars, vectors, matrices and fixed arrays).
 * Tests compare these with the hand-written offset tables the TypeScript side
 * writes uniforms with, so the two cannot drift.
 */

interface TypeLayout { size: number; align: number }

const roundUp = (k: number, n: number) => Math.ceil(n / k) * k;

function typeLayout(t: string, consts: Record<string, number>): TypeLayout {
  const ty = t.replace(/\s+/g, '');
  if (/^(f32|u32|i32)$/.test(ty)) return { size: 4, align: 4 };
  const vec = /^vec([234])(?:<(?:f32|u32|i32)>|[fui])$/.exec(ty);
  if (vec) {
    const n = Number(vec[1]);
    return { size: 4 * n, align: n === 2 ? 8 : 16 };
  }
  const mat = /^mat([234])x([234])(?:<f32>|f)$/.exec(ty);
  if (mat) {
    const cols = Number(mat[1]);
    const col = typeLayout(`vec${mat[2]}f`, consts);
    return { size: cols * roundUp(col.align, col.size), align: col.align };
  }
  const arr = /^array<(.+),(\w+)>$/.exec(ty);
  if (arr) {
    const el = typeLayout(arr[1]!, consts);
    const n = /^\d+$/.test(arr[2]!) ? Number(arr[2]) : consts[arr[2]!.replace(/u$/, '')];
    if (n === undefined) throw new Error(`wgslLayout: unknown array length ${arr[2]}`);
    return { size: n * roundUp(el.align, el.size), align: el.align };
  }
  throw new Error(`wgslLayout: unsupported type ${t}`);
}

/** Offsets of every member of `struct name` in `source`, plus its total `BYTE_LENGTH`. */
export function wgslStructOffsets(
  source: string,
  name: string,
  consts: Record<string, number> = {},
): Record<string, number> {
  const m = new RegExp(`struct\\s+${name}\\s*\\{([\\s\\S]*?)\\n\\}`).exec(source);
  if (!m) throw new Error(`wgslLayout: struct ${name} not found`);
  const body = m[1]!.replace(/\/\/[^\n]*/g, '');
  const out: Record<string, number> = {};
  let offset = 0;
  let align = 1;
  for (const field of body.split(/,\s*\n/)) {
    const f = /^\s*(\w+)\s*:\s*([\s\S]+?)\s*,?\s*$/.exec(field);
    if (!f) continue;
    const l = typeLayout(f[2]!, consts);
    offset = roundUp(l.align, offset);
    out[f[1]!] = offset;
    offset += l.size;
    align = Math.max(align, l.align);
  }
  out.BYTE_LENGTH = roundUp(align, offset);
  return out;
}

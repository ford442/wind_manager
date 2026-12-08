import type { WgslSource } from '../shaders/wgsl';

/**
 * WGSL module compilation with per-file error lines, and validation scopes
 * around pipeline creation. Every module in both apps is built from named
 * parts joined with `\n` (`scripts/validate-wgsl.mjs` rebuilds the same text).
 */

/** One named piece of a concatenated WGSL module (for mapping error lines back). */
export interface WgslPart {
  name: string;
  code: WgslSource | string;
}

/** Thrown when a shader module fails to compile; `message` lists `file:line:col` errors. */
export class ShaderCompileError extends Error {
  constructor(
    readonly label: string,
    readonly lines: string[],
  ) {
    super(`Shader "${label}" failed to compile:\n${lines.join('\n')}`);
    this.name = 'ShaderCompileError';
  }
}

/** Thrown when a validation error scope around pipeline creation catches an error. */
export class PipelineValidationError extends Error {
  constructor(label: string, detail: string) {
    super(`Pipeline "${label}" failed validation: ${detail}`);
    this.name = 'PipelineValidationError';
  }
}

function lineCount(code: string): number {
  let n = 1;
  for (let i = 0; i < code.length; i++) if (code.charCodeAt(i) === 10) n++;
  return n;
}

/** Map a 1-based line in the joined module to `part:line`. Parts are joined with `\n`. */
function locate(parts: readonly WgslPart[], line: number): { name: string; line: number } {
  let start = 1;
  for (const part of parts) {
    const n = lineCount(part.code);
    if (line < start + n) return { name: part.name, line: line - start + 1 };
    start += n;
  }
  return { name: parts[parts.length - 1]?.name ?? '?', line };
}

/**
 * Create a shader module from named WGSL parts (joined with `\n`), await its
 * compilation info, and throw {@link ShaderCompileError} with per-file line
 * numbers if it has errors. Warnings are logged. Call before pipeline creation
 * so a WGSL mistake fails at init instead of as an uncaptured error mid-frame.
 */
export async function compileShaderModule(
  device: GPUDevice,
  label: string,
  parts: readonly WgslPart[],
): Promise<GPUShaderModule> {
  const code = parts.map((p) => p.code).join('\n');
  // Scope the creation so a WGSL error is reported once, below, with mapped
  // line numbers instead of also reaching the device's `uncapturederror`.
  // Push/create/pop back to back (no await between) so concurrent compiles
  // never share a scope; the stack is per-device, not per-call.
  device.pushErrorScope('validation');
  const module = device.createShaderModule({ label, code });
  const scopePromise = device.popErrorScope();
  const [info, scoped] = await Promise.all([module.getCompilationInfo(), scopePromise]);
  const errors: string[] = [];
  for (const msg of info.messages) {
    const where = msg.lineNum > 0 ? locate(parts, msg.lineNum) : null;
    const loc = where ? `${where.name}:${where.line}:${msg.linePos}` : label;
    const text = `${loc}: ${msg.type}: ${msg.message}`;
    if (msg.type === 'error') {
      errors.push(text);
    } else {
      console.warn(`[wind_manager] ${text}`);
    }
  }
  if (errors.length === 0 && scoped) errors.push(`${label}: ${scoped.message}`);
  if (errors.length > 0) {
    for (const e of errors) console.error(`[wind_manager] ${e}`);
    throw new ShaderCompileError(label, errors);
  }
  return module;
}

/**
 * Run synchronous pipeline creation inside a `validation` error scope and throw
 * {@link PipelineValidationError} if anything inside failed.
 */
export async function withValidationScope<T>(
  device: GPUDevice,
  label: string,
  create: () => T,
): Promise<T> {
  device.pushErrorScope('validation');
  let result: T;
  try {
    result = create();
  } catch (thrown) {
    await device.popErrorScope();
    throw thrown;
  }
  const error = await device.popErrorScope();
  if (error) throw new PipelineValidationError(label, error.message);
  return result;
}

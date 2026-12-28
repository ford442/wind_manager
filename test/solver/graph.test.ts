// The pass scheduler: one pipeline per pass, one bind group per (pass, view),
// dispatch sizes from the pass.
import { describe, expect, it } from 'vitest';
import { compilePasses, PassScheduler, type ComputePass } from '../../src/solver/graph';
import type { ShaderModuleSpec } from '../../src/shaders/modules';

const buf = (label: string) => ({ label }) as unknown as GPUBuffer;

function fakeDevice(broken = '') {
  const log: string[] = [];
  const device = {
    pushErrorScope: () => undefined,
    popErrorScope: () => Promise.resolve(null),
    createShaderModule: ({ label }: { label: string }) => {
      log.push(`module ${label}`);
      return { label, getCompilationInfo: () => Promise.resolve({ messages: [] }) };
    },
    createComputePipelineAsync: ({ label }: { label: string }) => {
      log.push(`pipeline ${label}`);
      if (label === broken) return Promise.reject(new Error('bad layout'));
      return Promise.resolve({ label, getBindGroupLayout: () => ({}) });
    },
    createBindGroup: ({ label, entries }: { label: string; entries: GPUBindGroupEntry[] }) => {
      log.push(`group ${label} ${entries.map((e) => `${e.binding}:${(e.resource as { buffer: { label: string } }).buffer.label}`).join(',')}`);
      return { label };
    },
  };
  return { device: device as unknown as GPUDevice, log };
}

const spec: ShaderModuleSpec = { name: 'm', parts: [{ name: 'a.wgsl', code: '' }], entryPoints: ['a', 'b'] };

interface View { src: GPUBuffer; dst: GPUBuffer }
const pass = (entry: string): ComputePass<View, number> => ({
  name: entry, module: spec, entry,
  bindings: (v) => ({ 1: v.src, 2: v.dst }),
  dispatch: (n) => [Math.ceil(n / 64), 2],
});

describe('compilePasses', () => {
  it('compiles each module once and makes one pipeline per pass', async () => {
    const { device, log } = fakeDevice();
    const passes = await compilePasses(device, 'test', { a: pass('a'), b: pass('b') });
    expect(log).toEqual(['module m', 'pipeline a', 'pipeline b']);
    expect(passes.a.pipeline).toBeDefined();
  });
  it('rejects an entry point the module does not declare', async () => {
    const { device } = fakeDevice();
    await expect(compilePasses(device, 'test', { c: pass('c') })).rejects.toThrow(/does not declare/);
  });
  it('names the pass whose pipeline fails', async () => {
    const { device } = fakeDevice('b');
    await expect(compilePasses(device, 'test', { a: pass('a'), b: pass('b') })).rejects.toThrow(/"test: b".*bad layout/);
  });
});

describe('PassScheduler', () => {
  it('reuses a bind group per (pass, view) and dispatches the pass size', async () => {
    const { device, log } = fakeDevice();
    const passes = await compilePasses(device, 'test', { a: pass('a') });
    const s = new PassScheduler(device);
    const even: View = { src: buf('x0'), dst: buf('x1') };
    const odd: View = { src: even.dst, dst: even.src };
    const calls: unknown[][] = [];
    const enc = {
      setPipeline: () => undefined,
      setBindGroup: () => undefined,
      dispatchWorkgroups: (...a: unknown[]) => calls.push(a),
    } as unknown as GPUComputePassEncoder;
    for (let i = 0; i < 3; i++) {
      s.run(enc, passes.a, even, 100);
      s.run(enc, passes.a, odd, 100);
    }
    expect(log.filter((l) => l.startsWith('group'))).toEqual(['group a 1:x0,2:x1', 'group a 1:x1,2:x0']);
    expect(calls[0]).toEqual([2, 2, 1]);
    s.reset();
    s.run(enc, passes.a, even, 100);
    expect(log.filter((l) => l.startsWith('group'))).toHaveLength(3);
  });
});

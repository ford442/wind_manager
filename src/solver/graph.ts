import { PipelineValidationError, compileShaderModule } from '../gpu/shader';
import type { ShaderModuleSpec } from '../shaders/modules';

/** Workgroup counts for one dispatch (missing axes are 1). */
export type Workgroups = readonly [x: number, y?: number, z?: number];

/** binding index → buffer, for one bind group (group 0). */
export type BindingTable = Readonly<Record<number, GPUBuffer>>;

/**
 * One compute stage of the solver: which module and entry point it runs,
 * what it binds, and how many workgroups it dispatches.
 *
 * `bindings` reads a *view*: an object naming the buffers a dispatch works
 * on (e.g. one half of the vel/T/q ping-pong, or one multigrid level). The
 * scheduler caches one bind group per (pass, view object), so a caller that
 * keeps its view objects for as long as the buffers live allocates nothing
 * per frame. The table must list exactly the bindings the entry point uses
 * (pipelines use `layout: 'auto'`).
 */
export interface ComputePass<V extends object, G> {
  readonly name: string;
  readonly module: ShaderModuleSpec;
  readonly entry: string;
  readonly bindings: (view: V) => BindingTable;
  readonly dispatch: (grid: G) => Workgroups;
}

/** A pass with its pipeline (see {@link compilePasses}). */
export interface CompiledPass<V extends object, G> extends ComputePass<V, G> {
  readonly pipeline: GPUComputePipeline;
}

type PassMap = Record<string, ComputePass<never, never>>;
type Compiled<P extends PassMap> = {
  readonly [K in keyof P]: P[K] extends ComputePass<infer V, infer G> ? CompiledPass<V, G> : never;
};

/**
 * Compile the modules the passes use (each once, concurrently), then one
 * pipeline per pass, also concurrently and without blocking the page. A bad
 * shader or layout fails here with file:line errors rather than mid-frame.
 */
export async function compilePasses<P extends PassMap>(
  device: GPUDevice,
  label: string,
  passes: P,
): Promise<Compiled<P>> {
  const specs = new Map<string, ShaderModuleSpec>();
  for (const p of Object.values(passes)) {
    if (!p.module.entryPoints.includes(p.entry)) {
      throw new Error(`${label}: pass "${p.name}" runs "${p.entry}", which ${p.module.name} does not declare`);
    }
    specs.set(p.module.name, p.module);
  }
  const modules = new Map(
    await Promise.all(
      [...specs.values()].map(async (s) => [s.name, await compileShaderModule(device, s.name, s.parts)] as const),
    ),
  );
  const compiled = await Promise.all(
    (Object.entries(passes) as [string, ComputePass<object, unknown>][]).map(async ([key, p]) => {
      try {
        const pipeline = await device.createComputePipelineAsync({
          label: p.name,
          layout: 'auto',
          compute: { module: modules.get(p.module.name)!, entryPoint: p.entry },
        });
        return [key, { ...p, pipeline }] as const;
      } catch (e) {
        throw new PipelineValidationError(`${label}: ${p.name}`, e instanceof Error ? e.message : String(e));
      }
    }),
  );
  return Object.fromEntries(compiled) as Compiled<P>;
}

/**
 * Records passes into a compute pass encoder. Bind groups are created on
 * first use per (pass, view) and reused while the view object lives.
 */
export class PassScheduler {
  private groups = new WeakMap<object, Map<CompiledPass<never, never>, GPUBindGroup>>();

  constructor(private readonly device: GPUDevice) {}

  /** Forget every cached bind group (call when the buffers are replaced). */
  reset(): void {
    this.groups = new WeakMap();
  }

  bindGroup<V extends object, G>(pass: CompiledPass<V, G>, view: V): GPUBindGroup {
    let perView = this.groups.get(view);
    if (!perView) {
      perView = new Map();
      this.groups.set(view, perView);
    }
    const key = pass as unknown as CompiledPass<never, never>;
    let group = perView.get(key);
    if (!group) {
      const table = pass.bindings(view);
      group = this.device.createBindGroup({
        label: pass.name,
        layout: pass.pipeline.getBindGroupLayout(0),
        entries: Object.entries(table).map(([binding, buffer]) => ({
          binding: Number(binding),
          resource: { buffer },
        })),
      });
      perView.set(key, group);
    }
    return group;
  }

  run<V extends object, G>(enc: GPUComputePassEncoder, pass: CompiledPass<V, G>, view: V, grid: G): void {
    const [x, y = 1, z = 1] = pass.dispatch(grid);
    enc.setPipeline(pass.pipeline);
    enc.setBindGroup(0, this.bindGroup(pass, view));
    enc.dispatchWorkgroups(x, y, z);
  }
}

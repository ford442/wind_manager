import type { Params } from '../sim/params';
import { createFields } from '../sim/fields';
import { createDroplets, type Droplets } from '../sim/droplets';
import { createTracerSystem, type TracerSystem } from '../sim/tracers';
import { createSim, type Sim } from '../sim/step';
import { createRenderer, type Renderer } from '../render/overlays';
import { createFieldDiagnosticsBuffers, type FieldDiagnosticsBuffers } from '../render/fieldDiagnostics';
import { createEnvironmentRenderer, type EnvironmentRenderer } from '../render/environment';
import { configureWebGPUCanvas, getWebGPUContext } from '../gpu/canvas';
import { SLICE_VARIANT } from '../solver/variant';
import { createInstruments, type Instruments } from '../instruments/gpu';
import { createReadout, type Readout } from '../instruments/readout';

/**
 * The slice's GPU resources: one set per scenario, on one device. Every buffer
 * and texture made here is released by the matching destroy function, so
 * switching A/B on and off, or stepping down a tier, holds nothing back.
 */

export type ScenarioId = 'A' | 'B';

/** One scenario's GPU resources. */
export interface ScenarioGpu {
  drops: Droplets;
  tracers: TracerSystem;
  sim: Sim;
  renderer: Renderer;
  env: EnvironmentRenderer;
  diagnostics: FieldDiagnosticsBuffers;
  instruments: Instruments;
  /** Point samples for the hover / tap readout. */
  readout: Readout;
}

/** Every GPU resource of the slice on one device. */
export interface SliceGpu {
  device: GPUDevice;
  format: GPUTextureFormat;
  a: ScenarioGpu;
  b: ScenarioGpu | null;
  /** Where B draws: its canvas, or an offscreen texture in the harness. */
  targetB: { context: GPUCanvasContext | null; texture: GPUTexture | null };
}

export async function buildScenarioGpu(device: GPUDevice, format: GPUTextureFormat, params: Params, label: string): Promise<ScenarioGpu> {
  const fields = createFields(device, params);
  const drops = createDroplets(device, params);
  const tracers = await createTracerSystem(device);
  const instruments = await createInstruments(device, SLICE_VARIANT, label);
  instruments.allocate(fields);
  const sim = await createSim(device, fields, drops, tracers, params, () => instruments.budget);
  instruments.setFields(fields, sim.params);
  const readout = await createReadout(device, SLICE_VARIANT, label);
  readout.bind(sim.params);
  const renderer = await createRenderer(device, format, fields, drops, tracers, params);
  const env = await createEnvironmentRenderer(device, format);
  const diagnostics = createFieldDiagnosticsBuffers(device, params.nx * params.ny);
  return { drops, tracers, sim, renderer, env, diagnostics, instruments, readout };
}

export function destroyScenarioGpu(g: ScenarioGpu): void {
  g.sim.getFields().destroy();
  g.sim.destroy();
  g.drops.destroy();
  g.tracers.destroy();
  g.renderer.destroy();
  g.env.destroy();
  g.diagnostics.destroy();
  g.instruments.destroy();
  g.readout.destroy();
}

/** Where scenario B draws: a page canvas, or (no frame loop) a texture of this size. */
export type TargetB = { canvas: HTMLCanvasElement } | { offscreen: { width: number; height: number } };

/** Give a built scenario B its place on `r` and somewhere to draw. */
export function attachScenarioB(r: SliceGpu, b: ScenarioGpu, target: TargetB): void {
  r.b = b;
  if ('offscreen' in target) {
    r.targetB.texture = r.device.createTexture({
      label: 'scenario B offscreen',
      size: [target.offscreen.width, target.offscreen.height],
      format: r.format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
  } else {
    r.targetB.context = getWebGPUContext(target.canvas);
    configureWebGPUCanvas(r.targetB.context, r.device, r.format);
  }
}

/** Release scenario B (if it runs). */
export function detachScenarioB(r: SliceGpu): void {
  if (r.b) destroyScenarioGpu(r.b);
  r.b = null;
  r.targetB.texture?.destroy();
  r.targetB = { context: null, texture: null };
}

export function destroySliceGpu(r: SliceGpu): void {
  destroyScenarioGpu(r.a);
  detachScenarioB(r);
}

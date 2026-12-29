import { cellSize, qAmb, type Params } from '../sim/params';
import type { Droplets } from '../sim/droplets';
import type { Fields } from '../sim/fields';
import { MAX_EMITTERS } from '../sim/emitters';
import { tracerPoolSize, type TracerSystem } from '../sim/tracers';
import {
  EMITTER_VIS_LAYOUT, RENDER_PARAMS_LAYOUT, packEmitterVis, packRenderParams,
} from './renderUniforms';
import { UniformWriter } from '../sim/uniformWriter';
import { blendedColorTarget, opaqueColorTarget, renderPipeline } from './webgpu';
import { compileShaderModule, withValidationScope } from '../gpu/shader';
import { passTimestamps, type PassTiming } from '../gpu/profiler';

import { sliceRenderModule } from '../shaders/modules';
import { viewPrefs } from '../ui/viewPrefs';
import { ReadbackRing } from '../gpu/readbackRing';
import { decodeExtent, pressureScale, shaderUnit, type Extent, type ScaleFieldId } from '../scale/fields';

const ARROW_STRIDE = 8;
const EMITTER_VERTS = 93;

/** The colour range of the overlay a frame shows (null field: no scale, any limits will do). */
export interface OverlayScale {
  field: ScaleFieldId | null;
  /** Limits in the field's display unit (src/scale/fields.ts). */
  lo: number;
  hi: number;
  /** Also measure the field's extent over the fluid cells (the automatic range). */
  measure: boolean;
}

export interface Renderer {
  rebuildBindGroups: (f: Fields) => void;
  /**
   * Record the field render pass into `enc` (not submitted). `drawAfter` runs
   * inside the same pass after the field layers, e.g. the stylized environment.
   */
  draw: (
    enc: GPUCommandEncoder,
    view: GPUTextureView,
    p: Params,
    f: Fields,
    canvasW: number,
    canvasH: number,
    /**
     * Seconds on the app's frame clock (animates the wet-ground sparkle).
     * Not the wall clock, so a replayed run draws the same frames.
     */
    clock: number,
    scale: OverlayScale,
    drawAfter?: (pass: GPURenderPassEncoder) => void,
    /** Optional GPU timestamps around this render pass. */
    timing?: PassTiming,
  ) => void;
  /** After the frame is submitted: deliver the extents `draw` asked for. */
  collect: () => void;
  /** Extents of fields drawn with `measure`, a frame or two later (null: no fluid cell). */
  onExtent: ((field: ScaleFieldId, extent: Extent | null) => void) | null;
  /** Release the uniforms the renderer made (not the fields, drops or tracers). */
  destroy: () => void;
}

/**
 * Field overlay renderer: temperature / humidity / velocity false-color, droplets,
 * arrows, tracers, and emitter gizmos. Composites into the WebGPU canvas each frame.
 *
 * `rebuildBindGroups` is called every draw because `fields.vel0` / `T0` / `q0`
 * may change after the sim ping-pong swap. Render uniforms are packed by
 * `renderUniforms.ts`.
 */
export async function createRenderer(
  device: GPUDevice,
  format: GPUTextureFormat,
  fields: Fields,
  drops: Droplets,
  tracers: TracerSystem,
  _params: Params,
): Promise<Renderer> {
  const spec = sliceRenderModule();
  const module = await compileShaderModule(device, spec.name, spec.parts);

  const {
    overlayPipe,
    pressurePipe,
    arrowPipe,
    dropPipe,
    emitterPipe,
    streakPipe,
    tracerDotPipe,
    extentPipe,
  } = await withValidationScope(device, 'render', () => {
    const overlayPipe = renderPipeline(device, {
      label: 'overlay',
      layout: 'auto',
      vertex: { module, entryPoint: 'vs_fullscreen' },
      fragment: { module, entryPoint: 'fs_overlay', targets: [opaqueColorTarget(format)] },
      primitive: { topology: 'triangle-list' },
    });
    const pressurePipe = renderPipeline(device, {
      label: 'pressure overlay',
      layout: 'auto',
      vertex: { module, entryPoint: 'vs_fullscreen' },
      fragment: { module, entryPoint: 'fs_pressure', targets: [opaqueColorTarget(format)] },
      primitive: { topology: 'triangle-list' },
    });
    const arrowPipe = renderPipeline(device, {
      label: 'arrows',
      layout: 'auto',
      vertex: { module, entryPoint: 'vs_arrows' },
      fragment: { module, entryPoint: 'fs_arrows', targets: [blendedColorTarget(format)] },
      primitive: { topology: 'line-list' },
    });
    const dropPipe = renderPipeline(device, {
      label: 'droplets',
      layout: 'auto',
      vertex: { module, entryPoint: 'vs_drops' },
      fragment: { module, entryPoint: 'fs_drops', targets: [blendedColorTarget(format)] },
      primitive: { topology: 'triangle-list' },
    });
    const emitterPipe = renderPipeline(device, {
      label: 'emitter',
      layout: 'auto',
      vertex: { module, entryPoint: 'vs_emitter' },
      fragment: { module, entryPoint: 'fs_emitter', targets: [blendedColorTarget(format)] },
      primitive: { topology: 'triangle-list' },
    });
    const streakPipe = renderPipeline(device, {
      label: 'tracer_streaks',
      layout: 'auto',
      vertex: { module, entryPoint: 'vs_tracer_streaks' },
      fragment: { module, entryPoint: 'fs_tracers', targets: [blendedColorTarget(format)] },
      primitive: { topology: 'line-list' },
    });
    const tracerDotPipe = renderPipeline(device, {
      label: 'tracer_dots',
      layout: 'auto',
      vertex: { module, entryPoint: 'vs_tracer_dots' },
      fragment: { module, entryPoint: 'fs_tracers', targets: [blendedColorTarget(format)] },
      primitive: { topology: 'triangle-list' },
    });
    const extentPipe = device.createComputePipeline({
      label: 'overlay extent',
      layout: 'auto',
      compute: { module, entryPoint: 'cs_extent' },
    });
    return { overlayPipe, pressurePipe, arrowPipe, dropPipe, emitterPipe, streakPipe, tracerDotPipe, extentPipe };
  });

  const uniform = device.createBuffer({
    size: RENDER_PARAMS_LAYOUT.BYTE_LENGTH,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const emitterBuf = device.createBuffer({
    size: MAX_EMITTERS * EMITTER_VIS_LAYOUT.STRIDE,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });

  const extentBuf = device.createBuffer({
    label: 'overlay extent',
    size: 8,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
  const extentRing = new ReadbackRing<ScaleFieldId>(device, 8, 3, 'overlay extent');

  let extentBG: GPUBindGroup;
  let overlayBG: GPUBindGroup;
  let pressureBG: GPUBindGroup;
  let arrowBG: GPUBindGroup;
  let dropBG: GPUBindGroup;
  let emitterBG: GPUBindGroup;
  let streakBG: GPUBindGroup;
  let tracerDotBG: GPUBindGroup;
  let boundVel0: GPUBuffer | null = null;
  let boundT0: GPUBuffer | null = null;
  let boundQ0: GPUBuffer | null = null;
  let boundWet: GPUBuffer | null = null;
  let boundQDep: GPUBuffer | null = null;
  let boundSolid: GPUBuffer | null = null;
  let boundP: GPUBuffer | null = null;

  function rebuildBindGroups(f: Fields): void {
    if (
      boundVel0 === f.vel0 &&
      boundT0 === f.T0 &&
      boundQ0 === f.q0 &&
      boundWet === f.wet &&
      boundQDep === f.qDep &&
      boundSolid === f.solid &&
      boundP === f.p0
    ) {
      return;
    }
    boundVel0 = f.vel0;
    boundT0 = f.T0;
    boundQ0 = f.q0;
    boundWet = f.wet;
    boundQDep = f.qDep;
    boundSolid = f.solid;
    boundP = f.p0;
    const tracerEntries: GPUBindGroupEntry[] = [
      { binding: 0, resource: { buffer: uniform } },
      { binding: 1, resource: { buffer: f.vel0 } },
      { binding: 7, resource: { buffer: tracers.pool } },
    ];
    overlayBG = device.createBindGroup({
      layout: overlayPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniform } },
        { binding: 1, resource: { buffer: f.vel0 } },
        { binding: 2, resource: { buffer: f.T0 } },
        { binding: 3, resource: { buffer: f.q0 } },
        { binding: 6, resource: { buffer: f.wet } },
        { binding: 8, resource: { buffer: f.qDep } },
        { binding: 9, resource: { buffer: f.solid } },
      ],
    });
    pressureBG = device.createBindGroup({
      layout: pressurePipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniform } },
        { binding: 9, resource: { buffer: f.solid } },
        { binding: 10, resource: { buffer: f.p0 } },
      ],
    });
    extentBG = device.createBindGroup({
      layout: extentPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniform } },
        { binding: 1, resource: { buffer: f.vel0 } },
        { binding: 2, resource: { buffer: f.T0 } },
        { binding: 3, resource: { buffer: f.q0 } },
        { binding: 9, resource: { buffer: f.solid } },
        { binding: 10, resource: { buffer: f.p0 } },
        { binding: 11, resource: { buffer: extentBuf } },
      ],
    });
    arrowBG = device.createBindGroup({
      layout: arrowPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniform } },
        { binding: 1, resource: { buffer: f.vel0 } },
      ],
    });
    dropBG = device.createBindGroup({
      layout: dropPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniform } },
        { binding: 4, resource: { buffer: drops.pool } },
      ],
    });
    emitterBG = device.createBindGroup({
      layout: emitterPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniform } },
        { binding: 5, resource: { buffer: emitterBuf } },
      ],
    });
    streakBG = device.createBindGroup({
      layout: streakPipe.getBindGroupLayout(0),
      entries: tracerEntries,
    });
    tracerDotBG = device.createBindGroup({
      layout: tracerDotPipe.getBindGroupLayout(0),
      entries: tracerEntries,
    });
  }

  rebuildBindGroups(fields);

  const params = new UniformWriter(RENDER_PARAMS_LAYOUT.BYTE_LENGTH);
  const emitVis = new UniformWriter(MAX_EMITTERS * EMITTER_VIS_LAYOUT.STRIDE);

  /** Record the extent reduction of the shown field (skipped while every readback is in flight). */
  function measureExtent(enc: GPUCommandEncoder, field: ScaleFieldId, cells: number): void {
    if (!extentRing.free) return;
    enc.clearBuffer(extentBuf);
    const pass = enc.beginComputePass({ label: 'overlay extent' });
    pass.setPipeline(extentPipe);
    pass.setBindGroup(0, extentBG);
    pass.dispatchWorkgroups(Math.ceil(cells / 64));
    pass.end();
    extentRing.copy(enc, extentBuf, field);
  }

  const renderer: Renderer = {
    rebuildBindGroups,
    onExtent: null,

    collect() {
      extentRing.collect((data, field) => {
        // In the field's display unit, like the range.
        const e = decodeExtent(new Uint32Array(data));
        const unit = shaderUnit(field);
        renderer.onExtent?.(field, e && { min: e.min * unit, max: e.max * unit });
      });
    },

    draw(enc, view, p, f, canvasW, canvasH, clock, scale, drawAfter, timing) {
      const unit = scale.field ? shaderUnit(scale.field) : 1;
      packRenderParams(params, {
        nx: p.nx,
        ny: p.ny,
        h: cellSize(p),
        mode: p.overlay,
        tAmb: p.tAmb,
        qAmb: qAmb(p),
        canvasW,
        canvasH,
        showWet: p.showWetGround,
        // Reduced motion holds the wet-ground glints still.
        time: viewPrefs.reduceMotion ? 0 : clock,
        maxTracers: tracerPoolSize(p),
        tracerLife: p.tracerLifetime,
        showTracers: p.showTracers,
        showStreaks: p.showTracerStreaks,
        showGroundMoisture: p.showGroundMoisture,
        cvdPalette: viewPrefs.palette === 'cvd',
        rangeLo: scale.lo / unit,
        rangeHi: scale.hi / unit,
        pressureScale: pressureScale(p.dt),
      });
      device.queue.writeBuffer(uniform, 0, params.buffer);
      if (scale.measure && scale.field) measureExtent(enc, scale.field, p.nx * p.ny);

      p.emitters.slice(0, MAX_EMITTERS).forEach((em, i) => {
        packEmitterVis(emitVis, i, em, em.id === p.selectedEmitterId);
      });
      device.queue.writeBuffer(emitterBuf, 0, emitVis.buffer);

      const timestampWrites = passTimestamps(timing, true, true);
      const pass = enc.beginRenderPass({
        colorAttachments: [{
          view,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0.03, g: 0.04, b: 0.06, a: 1 },
        }],
        ...(timestampWrites && { timestampWrites }),
      });

      // The pressure field has a pipeline of its own (render.wgsl `fs_pressure`).
      pass.setPipeline(p.overlay === 7 ? pressurePipe : overlayPipe);
      pass.setBindGroup(0, p.overlay === 7 ? pressureBG : overlayBG);
      pass.draw(3);

      if (p.showTracers) {
        const n = tracerPoolSize(p);
        if (p.showTracerStreaks) {
          pass.setPipeline(streakPipe);
          pass.setBindGroup(0, streakBG);
          pass.draw(n * 2);
        }
        pass.setPipeline(tracerDotPipe);
        pass.setBindGroup(0, tracerDotBG);
        pass.draw(n * 6);
      }

      if (p.showDroplets) {
        pass.setPipeline(dropPipe);
        pass.setBindGroup(0, dropBG);
        pass.draw(6 * p.maxDroplets);
      }

      if (p.showArrows) {
        const instances =
          Math.floor(p.nx / ARROW_STRIDE) * Math.floor(p.ny / ARROW_STRIDE);
        pass.setPipeline(arrowPipe);
        pass.setBindGroup(0, arrowBG);
        pass.draw(6, instances);
      }

      if (p.emitters.length > 0) {
        pass.setPipeline(emitterPipe);
        pass.setBindGroup(0, emitterBG);
        pass.draw(EMITTER_VERTS, p.emitters.length);
      }

      drawAfter?.(pass);

      pass.end();
    },

    destroy() {
      uniform.destroy();
      emitterBuf.destroy();
      extentBuf.destroy();
      extentRing.destroy();
    },
  };
  return renderer;
}

import { cellSize, qAmb, type Params } from '../sim/params';
import type { Droplets } from '../sim/droplets';
import type { Fields } from '../sim/fields';
import { MAX_EMITTERS } from '../sim/emitters';
import { tracerPoolSize, type TracerSystem } from '../sim/tracers';
import { blendedColorTarget, opaqueColorTarget, renderPipeline } from './webgpu';
import { compileShaderModule, withValidationScope } from '../gpu/shader';
import type { PassTiming } from '../gpu/profiler';

import { sliceRenderModule } from '../shaders/modules';
import { viewPrefs } from '../ui/viewPrefs';

const RPARAM_BYTES = 64;
const EMITTER_VIS_BYTES = 32;
const ARROW_STRIDE = 8;
const EMITTER_VERTS = 93;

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
    drawAfter?: (pass: GPURenderPassEncoder) => void,
    /** Optional GPU timestamps around this render pass. */
    timing?: PassTiming,
  ) => void;
}

/**
 * Field overlay renderer: temperature / humidity / velocity false-color, droplets,
 * arrows, tracers, and emitter gizmos. Composites into the WebGPU canvas each frame.
 *
 * `rebuildBindGroups` is called every draw because `fields.vel0` / `T0` / `q0`
 * may change after the sim ping-pong swap. Render uniforms (64-byte `RParams`)
 * are still packed manually in `draw` — see follow-up to mirror `simParamsUniform.ts`.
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
    arrowPipe,
    dropPipe,
    emitterPipe,
    streakPipe,
    tracerDotPipe,
  } = await withValidationScope(device, 'render', () => {
    const overlayPipe = renderPipeline(device, {
      label: 'overlay',
      layout: 'auto',
      vertex: { module, entryPoint: 'vs_fullscreen' },
      fragment: { module, entryPoint: 'fs_overlay', targets: [opaqueColorTarget(format)] },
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
    return { overlayPipe, arrowPipe, dropPipe, emitterPipe, streakPipe, tracerDotPipe };
  });

  const uniform = device.createBuffer({
    size: RPARAM_BYTES,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const emitterBuf = device.createBuffer({
    size: MAX_EMITTERS * EMITTER_VIS_BYTES,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });

  let overlayBG: GPUBindGroup;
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

  function rebuildBindGroups(f: Fields): void {
    if (
      boundVel0 === f.vel0 &&
      boundT0 === f.T0 &&
      boundQ0 === f.q0 &&
      boundWet === f.wet &&
      boundQDep === f.qDep &&
      boundSolid === f.solid
    ) {
      return;
    }
    boundVel0 = f.vel0;
    boundT0 = f.T0;
    boundQ0 = f.q0;
    boundWet = f.wet;
    boundQDep = f.qDep;
    boundSolid = f.solid;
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

  const data = new ArrayBuffer(RPARAM_BYTES);
  const dv = new DataView(data);
  const emitVis = new ArrayBuffer(MAX_EMITTERS * EMITTER_VIS_BYTES);
  const ev = new DataView(emitVis);

  return {
    rebuildBindGroups,

    draw(enc, view, p, f, canvasW, canvasH, clock, drawAfter, timing) {
      let o = 0;
      dv.setUint32(o, p.nx, true); o += 4;
      dv.setUint32(o, p.ny, true); o += 4;
      dv.setFloat32(o, cellSize(p), true); o += 4;
      dv.setUint32(o, p.overlay, true); o += 4;
      dv.setFloat32(o, p.tAmb, true); o += 4;
      dv.setFloat32(o, qAmb(p), true); o += 4;
      dv.setFloat32(o, canvasW, true); o += 4;
      dv.setFloat32(o, canvasH, true); o += 4;
      dv.setFloat32(o, p.showWetGround ? 1 : 0, true); o += 4;
      // Reduced motion holds the wet-ground glints still.
      dv.setFloat32(o, viewPrefs.reduceMotion ? 0 : clock, true); o += 4;
      const pool = tracerPoolSize(p);
      dv.setUint32(o, pool, true); o += 4;
      dv.setFloat32(o, p.tracerLifetime, true); o += 4;
      dv.setFloat32(o, p.showTracers ? 1 : 0, true); o += 4;
      dv.setFloat32(o, p.showTracerStreaks ? 1 : 0, true); o += 4;
      dv.setFloat32(o, p.showGroundMoisture ? 1 : 0, true); o += 4;
      dv.setUint32(o, viewPrefs.palette === 'cvd' ? 1 : 0, true);
      device.queue.writeBuffer(uniform, 0, data);

      for (let i = 0; i < MAX_EMITTERS; i++) {
        const em = p.emitters[i];
        let eo = i * EMITTER_VIS_BYTES;
        if (em) {
          ev.setFloat32(eo, em.x, true); eo += 4;
          ev.setFloat32(eo, em.y, true); eo += 4;
          ev.setFloat32(eo, (em.angleDeg * Math.PI) / 180, true); eo += 4;
          ev.setFloat32(eo, (em.spreadDeg * Math.PI) / 180, true); eo += 4;
          ev.setFloat32(eo, em.id === p.selectedEmitterId ? 1 : 0, true); eo += 4;
          ev.setFloat32(eo, em.type === 'air' ? 1 : 0, true);
        }
      }
      device.queue.writeBuffer(emitterBuf, 0, emitVis);

      const pass = enc.beginRenderPass({
        colorAttachments: [{
          view,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0.03, g: 0.04, b: 0.06, a: 1 },
        }],
        ...(timing && { timestampWrites: { querySet: timing.querySet, beginningOfPassWriteIndex: timing.begin, endOfPassWriteIndex: timing.end } }),
      });

      pass.setPipeline(overlayPipe);
      pass.setBindGroup(0, overlayBG);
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
  };
}

import { readBufferOnce } from '../gpu/readback';
import { compileShaderModule } from '../gpu/shader';
import { cellIndex, type CellGrid } from '../physics/cellData';
import { PHYS } from '../physics/constants';
import { SOIL_FIELDS, SOIL_LAYERS, type SoilColumn } from '../physics/soil';
import { solverModule } from '../shaders/modules';
import type { SolverVariant } from './variant';

/**
 * Run the solver's `soil_column` kernel (apply_scatter.wgsl) once on synthetic
 * columns, for GPU parity checks against soilStep (src/physics/soil.ts): the
 * harnesses of both apps expose it (scripts/gpu-check.mjs). Scratch buffers
 * are laid out like the app's (src/physics/cellData.ts) for its current grid,
 * with case i in floor slot i, standing on flat ground in fluid; every other
 * slot has no skin (sunlight < 0) and is skipped. The app's own buffers are
 * not touched.
 */

/** One column and the air cell over it. */
export interface SoilKernelCase {
  column: SoilColumn;
  /** Absorbed sunlight (W/m²). */
  sw: number;
  /** Air temperature (°C), humidity (kg/kg) and wind speed (m/s) of the cell above. */
  ta: number;
  qa: number;
  speed: number;
  /** Water reaching the soil this step (kg/m²); quantized as deposit_rain does. */
  rain: number;
}

export interface SoilKernelResult {
  column: SoilColumn;
  /** The air cell after the step. */
  ta: number;
  qa: number;
  /** What the kernel received of `rain` after the fixed-point accumulator (kg/m²). */
  rain: number;
  /** The ground's wetness slot after the step. */
  wetness: number;
}

export interface SoilKernelGrid {
  /** [nx, ny] or [nx, ny, nz], as the uniform says. */
  readonly n: readonly number[];
  /** The variant's surface wetness slots S (the `wet` layout's first block). */
  readonly surfaceSlots: number;
  /** Bytes per `VelCell` (vec2f in the slice, vec4f in the volume). */
  readonly velStride: number;
}

/** The value the kernel reads back from deposit_rain's fixed point. */
export const quantizeRain = (kgM2: number): number =>
  Math.fround(Math.round(Math.min(Math.max(kgM2, 0), 1) * PHYS.SCALE_RAIN)) / PHYS.SCALE_RAIN;

export async function runSoilKernel(
  device: GPUDevice,
  variant: SolverVariant,
  /** The app's `Params` uniform for its current grid (its dt, t_amb and spacing are used). */
  uniform: ArrayBuffer,
  grid: SoilKernelGrid,
  cases: readonly SoilKernelCase[],
): Promise<SoilKernelResult[]> {
  const g: CellGrid = { n: grid.n, h: grid.n.map(() => 1) };
  const n = grid.n.reduce((a, b) => a * b, 1);
  const nx = grid.n[0]!;
  const fl = nx * (grid.n[2] ?? 1);
  if (cases.length > fl) throw new Error(`runSoilKernel: ${cases.length} cases, ${fl} floor slots`);
  const S = grid.surfaceSlots;
  const skin = S + n;
  const ground = (f: number): number => cellIndex(g, g.n.length === 2 ? [f % nx, 0] : [f % nx, 0, Math.floor(f / nx)]);

  const vel = new Float32Array((n * grid.velStride) / 4);
  const tf = new Float32Array(n);
  const qf = new Float32Array(n);
  const solid = new Uint32Array(2 * n + 2 * fl);
  const sw = new Float32Array(solid.buffer, 2 * n * 4, fl).fill(-1);
  const wet = new Float32Array(skin + (1 + SOIL_FIELDS) * fl);
  const accWet = new Int32Array(skin + fl);
  cases.forEach((c, f) => {
    const k = ground(f);
    vel[(k * grid.velStride) / 4] = c.speed;
    tf[k] = c.ta;
    qf[k] = c.qa;
    sw[f] = c.sw;
    wet[skin + f] = c.column.ts;
    wet[skin + fl + f] = c.column.pond;
    for (let i = 0; i < SOIL_LAYERS; i++) {
      wet[skin + (2 + i) * fl + f] = c.column.theta[i]!;
      wet[skin + (2 + SOIL_LAYERS + i) * fl + f] = c.column.temp[i]!;
    }
    accWet[skin + f] = Math.round(Math.min(Math.max(c.rain, 0), 1) * PHYS.SCALE_RAIN);
  });

  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const made: GPUBuffer[] = [];
  const upload = (label: string, data: ArrayBufferView<ArrayBuffer>, u = usage): GPUBuffer => {
    const b = device.createBuffer({ label: `soil kernel ${label}`, size: Math.max(16, data.byteLength), usage: u });
    device.queue.writeBuffer(b, 0, data);
    made.push(b);
    return b;
  };
  try {
    const params = upload('params', new Uint8Array(uniform), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const b = {
      vel: upload('vel', vel), tf: upload('T', tf), qf: upload('q', qf), solid: upload('solid', solid),
      wet: upload('wet', wet), accWet: upload('accWet', accWet),
    };
    const spec = solverModule(variant, 'apply_scatter');
    const module = await compileShaderModule(device, spec.name, spec.parts);
    const pipeline = await device.createComputePipelineAsync({
      label: 'soil kernel', layout: 'auto', compute: { module, entryPoint: 'soil_column' },
    });
    const bind = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: params } },
        { binding: 1, resource: { buffer: b.vel } },
        { binding: 2, resource: { buffer: b.tf } },
        { binding: 3, resource: { buffer: b.qf } },
        { binding: 5, resource: { buffer: b.solid } },
        { binding: 7, resource: { buffer: b.wet } },
        { binding: 8, resource: { buffer: b.accWet } },
      ],
    });
    const enc = device.createCommandEncoder({ label: 'soil kernel' });
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bind);
    pass.dispatchWorkgroups(Math.ceil(fl / 64));
    pass.end();
    device.queue.submit([enc.finish()]);

    const wetOut = new Float32Array(await readBufferOnce(device, b.wet, wet.byteLength));
    const tOut = new Float32Array(await readBufferOnce(device, b.tf, tf.byteLength));
    const qOut = new Float32Array(await readBufferOnce(device, b.qf, qf.byteLength));
    return cases.map((c, f) => ({
      column: {
        ts: wetOut[skin + f]!,
        pond: wetOut[skin + fl + f]!,
        theta: Array.from({ length: SOIL_LAYERS }, (_, i) => wetOut[skin + (2 + i) * fl + f]!),
        temp: Array.from({ length: SOIL_LAYERS }, (_, i) => wetOut[skin + (2 + SOIL_LAYERS + i) * fl + f]!),
      },
      ta: tOut[ground(f)]!,
      qa: qOut[ground(f)]!,
      rain: quantizeRain(c.rain),
      wetness: wetOut[f]!,
    }));
  } finally {
    for (const buf of made) buf.destroy();
  }
}

/** Every floor slot's column as the `wet` buffer holds it (`wet` read from the skin plane on). */
export interface SoilReadout {
  /** Absorbed sunlight per slot (W/m²; < 0: no skin, no column). */
  sw: number[];
  /** Ground wetness (0–1). */
  wetness: number[];
  ts: number[];
  pond: number[];
  /** theta[i][f], temp[i][f]: layer i of floor slot f. */
  theta: number[][];
  temp: number[][];
}

/** Read the skin and soil planes (and the ground wetness) of `wet`. */
export async function readSoil(
  device: GPUDevice, wetBuf: GPUBuffer, surfaceSlots: number, cells: number, floorSlots: number, sw: Float32Array,
): Promise<SoilReadout> {
  const skin = surfaceSlots + cells;
  const all = new Float32Array(await readBufferOnce(device, wetBuf, (skin + (1 + SOIL_FIELDS) * floorSlots) * 4));
  const plane = (p: number) => Array.from(all.subarray(skin + p * floorSlots, skin + (p + 1) * floorSlots));
  return {
    sw: Array.from(sw),
    wetness: Array.from(all.subarray(0, floorSlots)),
    ts: plane(0),
    pond: plane(1),
    theta: Array.from({ length: SOIL_LAYERS }, (_, i) => plane(2 + i)),
    temp: Array.from({ length: SOIL_LAYERS }, (_, i) => plane(2 + SOIL_LAYERS + i)),
  };
}

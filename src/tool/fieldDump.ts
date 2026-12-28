import type { FieldDump } from '../analysis/vtk';
import { readBufferOnce } from '../gpu/readback';

/** The field buffers a dump reads; both apps' field sets provide them. */
export interface DumpBuffers {
  vel0: GPUBuffer;
  T0: GPUBuffer;
  q0: GPUBuffer;
  solid: GPUBuffer;
  /** Cell count. */
  readonly n: number;
  /** Floor slots (one per ground column). */
  readonly floorSlots: number;
}

/** A {@link FieldDump} plus the ground row of every floor column (the instruments read it). */
export type SimDump = FieldDump & { groundRow: Uint32Array };

/**
 * Read a run's fields back from the GPU, for the VTK export and the CPU twin of
 * the instruments. `pressure` is the finest level's `p0`.
 */
export async function readFieldDump(
  device: GPUDevice,
  f: DumpBuffers,
  pressure: GPUBuffer,
  dim: FieldDump['dim'],
  /** Called once the copies are back: the grid, ambient and time the dump is labelled with. */
  meta: () => Pick<FieldDump, 'n' | 'h' | 'tAmb' | 'qAmb' | 'time'>,
): Promise<SimDump> {
  const n = f.n;
  // vec2f velocities in 2D, vec4f in 3D.
  const velBytes = dim === 2 ? 8 : 16;
  const read = (b: GPUBuffer, bytes: number) => readBufferOnce(device, b, bytes);
  const [vel, T, q, p, solid] = await Promise.all([
    read(f.vel0, n * velBytes), read(f.T0, n * 4), read(f.q0, n * 4), read(pressure, n * 4), read(f.solid, f.solid.size),
  ]);
  const words = new Uint32Array(solid);
  return {
    dim,
    ...meta(),
    vel: new Float32Array(vel),
    T: new Float32Array(T),
    q: new Float32Array(q),
    p: new Float32Array(p),
    mask: words.subarray(0, n),
    groundRow: words.slice(2 * n + f.floorSlots, 2 * n + 2 * f.floorSlots),
  };
}
